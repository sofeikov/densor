"""Direct parallel safetensors shard loader, HTTP Range reader, and path guards for workers."""

from __future__ import annotations

import importlib
import stat
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ..enums import (
    Backend,
    MemoryTier,
)
from ..logging_utils import get_logger
from ..protocol import (
    name_to_dtype,
    unpack_tensor,
)
from ..safetensors_http import (
    HttpRangeNotSupportedError,
    RangeRequest,
    coalesce_byte_ranges,
    redact_url,
    resolve_http_range_concurrency,
    resolve_http_range_max_span_bytes,
    resolve_http_range_merge_gap_bytes,
    validate_http_url,
)
from .core import _WorkerCore
from .hardware import (
    _is_oom_error,
)
from .host_memory import HostMemoryError
from .store import (
    ShardStore,
    TierMoveStats,
)

logger = get_logger(__name__)


def _normalize_http_headers(raw: Any) -> dict[str, str]:
    """Normalize optional HTTP header mapping from a ``LOAD_SHARDS`` descriptor.

    Args:
        raw: Optional header mapping from RPC metadata.

    Returns:
        Normalized ``dict[str, str]`` containing string header keys and values.
    """
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): str(v) for k, v in raw.items() if k is not None and v is not None}


def _frozen_headers(headers: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """Convert an HTTP header mapping to a hashable canonical tuple for grouping.

    Args:
        headers: Header dictionary.

    Returns:
        Sorted tuple of ``(key, value)`` pairs.
    """
    return tuple(sorted(headers.items()))


class _WorkerSafetensorsMixin(_WorkerCore):
    """Direct ``LOAD_SHARDS`` safetensors loader mixin for ``DensorWorker``."""

    @staticmethod
    def _is_valid_safetensors_path(resolved_path: Path, *, from_hf: bool) -> bool:
        """Return whether ``resolved_path`` is an allowed safetensors file or HF cache blob.

        Args:
            resolved_path: Resolved candidate file path.
            from_hf: Whether the path was returned by ``huggingface_hub.hf_hub_download``.

        Returns:
            ``True`` if the file has a ``.safetensors`` suffix or is a resolved HF blob.
        """
        if resolved_path.suffix.lower() == ".safetensors":
            return True
        if from_hf:
            return True
        return len(resolved_path.name) >= 32 and (
            resolved_path.parent.name == "blobs" or resolved_path.parent.parent.name == "blobs"
        )

    def _check_allowed_load_roots(self, candidate: Path) -> None:
        """Enforce ``self.allowed_load_roots`` and non-loopback load guards.

        Args:
            candidate: Resolved path to validate.

        Raises:
            PermissionError: If non-loopback reads are blocked without an allowlist
                or if ``candidate`` escapes all configured roots.
        """
        if self.allowed_load_roots is None:
            if self.require_allowed_load_roots:
                raise PermissionError(
                    "Filesystem LOAD_SHARDS reads are disabled on non-loopback workers without "
                    "--allowed-load-roots (pass --allowed-load-roots <dirs> or "
                    "--allow-unrestricted-load-roots to allow)."
                )
            return
        if not any(candidate.is_relative_to(root) for root in self.allowed_load_roots):
            raise PermissionError(f"Safetensors path {candidate} is outside allowed_load_roots")

    def _local_reads_disabled(self) -> bool:
        """Return whether local filesystem ``LOAD_SHARDS`` reads are disabled on this worker.

        Returns:
            ``True`` when running non-loopback without ``allowed_load_roots`` or opt-out.
        """
        return self.allowed_load_roots is None and self.require_allowed_load_roots

    def _resolve_worker_shard_path(self, desc: dict[str, Any]) -> Path | None:
        """Resolve a ``LOAD_SHARDS`` descriptor path locally or via HuggingFace Hub cache.

        Args:
            desc: Shard descriptor dictionary from ``LOAD_SHARDS``.

        Returns:
            Validated local :class:`Path`, or ``None`` if the file is absent locally
            so the controller should fall back to chunked streaming or P2P scatter.

        Raises:
            PermissionError: If the path falls outside ``allowed_load_roots``.
            ValueError: If an existing path is not a regular ``.safetensors`` file.
        """
        raw_path = str(desc["path"])
        cand = Path(raw_path).expanduser()
        if self._local_reads_disabled():
            self._check_allowed_load_roots(cand)
        if cand.exists():
            resolved = cand.resolve()
            self._check_allowed_load_roots(resolved)
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Safetensors path is not a regular file: {resolved}")
            is_safetensors_symlink = bool(desc.get("hf_repo_id")) or cand.suffix.lower() == ".safetensors"
            if not self._is_valid_safetensors_path(resolved, from_hf=is_safetensors_symlink):
                raise ValueError(f"Invalid safetensors file suffix: {resolved}")
            return resolved

        hf_repo_id = desc.get("hf_repo_id")
        hf_filename = desc.get("hf_filename")
        if hf_repo_id and hf_filename:
            resolved_hf = self._resolve_hf_cached_file(desc)
            if resolved_hf is not None:
                return resolved_hf

        if self.allowed_load_roots is not None:
            self._check_allowed_load_roots(cand.resolve(strict=False))
        return None

    def _resolve_hf_cached_file(self, desc: dict[str, Any]) -> Path | None:
        """Resolve a shard file via ``huggingface_hub.hf_hub_download`` and enforce root guards.

        Args:
            desc: Descriptor carrying ``hf_repo_id`` and ``hf_filename``.

        Returns:
            Validated resolved :class:`Path`, or ``None`` if resolution failed.

        Raises:
            PermissionError: If the resolved file escapes ``allowed_load_roots`` or local reads are disabled.
            ValueError: If the resolved path is not a valid regular safetensors file.
        """
        hf_repo_id = desc.get("hf_repo_id")
        hf_filename = desc.get("hf_filename")
        if not hf_repo_id or not hf_filename:
            return None
        hf_rev = str(desc["hf_revision"]) if desc.get("hf_revision") is not None else None
        hf_local_only = bool(desc.get("hf_local_files_only", False))
        cache_key = (str(hf_repo_id), hf_rev, str(hf_filename), hf_local_only)
        resolved_hf = self._hf_file_cache.get(cache_key)
        if resolved_hf is None or not resolved_hf.exists():
            try:
                hf_hub: Any = importlib.import_module("huggingface_hub")
                dl_path = hf_hub.hf_hub_download(
                    repo_id=str(hf_repo_id),
                    filename=str(hf_filename),
                    revision=hf_rev,
                    local_files_only=hf_local_only,
                )
                resolved_hf = Path(dl_path).resolve()
                self._hf_file_cache[cache_key] = resolved_hf
            except Exception as exc:
                logger.debug(
                    "Worker %s HF resolution failed for %s/%s: %s",
                    self.name,
                    hf_repo_id,
                    hf_filename,
                    exc,
                )
                resolved_hf = None
        if resolved_hf is not None and resolved_hf.exists():
            self._check_allowed_load_roots(resolved_hf)
            st = resolved_hf.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Safetensors path is not a regular file: {resolved_hf}")
            if not self._is_valid_safetensors_path(resolved_hf, from_hf=True):
                raise ValueError(f"Invalid safetensors file suffix: {resolved_hf}")
            return resolved_hf
        return None

    def _try_local_path_for_http_desc(self, desc: dict[str, Any]) -> Path | None:
        """Return an allowed existing local shard path for an HTTP-enabled descriptor if present.

        Unlike :meth:`_resolve_worker_shard_path`, this helper never raises when local
        reads are disabled or the path escapes ``allowed_load_roots``; it returns ``None``
        so the caller proceeds to the validated HTTP Range fetch.

        Args:
            desc: Shard descriptor that also carries ``http_url``.

        Returns:
            Validated local :class:`Path` if directly readable, otherwise ``None``.
        """
        raw_path = str(desc.get("path") or "").strip()
        if not raw_path or self._local_reads_disabled():
            return None
        cand = Path(raw_path).expanduser()
        try:
            if not cand.exists():
                return None
            resolved = cand.resolve()
            if self.allowed_load_roots is not None and not any(
                resolved.is_relative_to(root) for root in self.allowed_load_roots
            ):
                return None
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode):
                return None
            is_safetensors_symlink = bool(desc.get("hf_repo_id")) or cand.suffix.lower() == ".safetensors"
            if not self._is_valid_safetensors_path(resolved, from_hf=is_safetensors_symlink):
                return None
            return resolved
        except OSError:
            return None

    def _alloc_load_buffer(
        self, sid: int, shape: tuple[int, ...], dtype: torch.dtype, target_tier: MemoryTier
    ) -> tuple[MemoryTier, torch.Tensor | None]:
        """Allocate the buffer that receives one loaded shard.

        A shard for Tier-0 passes through a host buffer. When the free RAM is too low for it, the
        shard goes to the device without one. A shard for Tier-1 then goes to Tier-2, if it is on.

        Args:
            sid: Destination shard identifier.
            shape: Final shard shape.
            dtype: Final shard dtype.
            target_tier: Target tier.

        Returns:
            Target tier, and the buffer. The buffer is an uninitialized host or device tensor, or
            ``None`` for Tier-2.

        Raises:
            HostMemoryError: If the RAM is too low and Tier-2 is off.
        """
        if target_tier == MemoryTier.TIER2:
            return target_tier, None
        if target_tier == MemoryTier.TIER1:
            with self.lock:
                try:
                    return target_tier, self.store._alloc_tier1_tensor(shape, dtype, protect={sid})
                except HostMemoryError:
                    if not self.store.tier2_enabled:
                        raise
                self.store._check_tier2_budget(ShardStore._shape_nbytes(shape, dtype))
                return MemoryTier.TIER2, None
        try:
            return target_tier, self.store._alloc_host_tensor(shape, dtype)
        except HostMemoryError:
            pass
        with self.lock:
            self.store.evict_for_budget(ShardStore._shape_nbytes(shape, dtype), protect={sid})
            dev = self._target_device(dtype)
            buffer, _ = self._run_with_oom_retry_locked(
                lambda: torch.empty(shape, dtype=dtype, device=dev), protect={sid}
            )
            return target_tier, buffer

    def _commit_loaded_host_locked(
        self,
        sid: int,
        host: torch.Tensor,
        nbytes_out: int,
        target_tier: MemoryTier,
        rec_req: dict[str, Any],
        *,
        redirected: bool = False,
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Commit a staged CPU host tensor into Tier-0 or Tier-1 under ``self.lock``.

        Args:
            sid: Destination shard identifier.
            host: Staged tensor with final shape and dtype, from :meth:`_alloc_load_buffer`.
            nbytes_out: Output tensor byte footprint.
            target_tier: Target tier (``TIER0`` or ``TIER1``).
            rec_req: Shard metadata dictionary used for OOM fallback placement.
            redirected: Whether ``TIER1`` was chosen only because Tier-0 was full. Then the shard goes to
                Tier-0 if another load has filled Tier-1 since.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        ram_budget = self.store.ram_budget
        if redirected and ram_budget is not None and self.store.tier1_bytes() + nbytes_out > ram_budget:
            target_tier = MemoryTier.TIER0
        # A long load is one request, so each shard shows that the worker is not idle.
        self._last_activity_mono = time.monotonic()
        if target_tier == MemoryTier.TIER1:
            self.store.put_tier1(sid, host, count_direct=True)
            return self.store.tier_of(sid), TierMoveStats()
        dev = self._target_device(host.dtype)
        in_vram = host.device.type != Backend.CPU
        stats = self.store.evict_for_budget(nbytes_out, protect={sid}, in_vram=in_vram)
        if dev.type == Backend.CPU:
            dev_t = host
        else:
            is_pinned = self.store._is_tensor_pinned(host)
            try:
                dev_t, oom_stats = self._run_with_oom_retry_locked(
                    lambda: host.to(device=dev, non_blocking=(dev.type == Backend.CUDA and is_pinned)),
                    protect={sid},
                )
                stats = stats + oom_stats
            except Exception as exc:
                if not _is_oom_error(exc) or not self.store.host_tier_enabled:
                    raise
                stats = stats + self._store_shard_locked(
                    sid,
                    host,
                    rec_req,
                    protect={sid},
                    force_tier1=True,
                    count_direct_tier1=True,
                )
                return self.store.tier_of(sid), stats
        if dev_t is host:
            stats = stats + self.store.put_tier0(sid, host, protect={sid})
        else:
            stats = stats + self.store.put_tier0(sid, dev_t, protect={sid})
            del host
        return self.store.tier_of(sid), stats

    def _commit_source_tensor(
        self,
        sid: int,
        shape: tuple[int, ...],
        final_dtype: torch.dtype,
        nbytes_out: int,
        src_view: torch.Tensor,
        desc: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Commit a materialized CPU source tensor slice into Tier-0, Tier-1, or Tier-2.

        Args:
            sid: Destination shard identifier.
            shape: Expected shard shape.
            final_dtype: Target scalar dtype.
            nbytes_out: Output byte footprint.
            src_view: Materialized CPU tensor matching ``shape``.
            desc: Originating shard descriptor.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        with self.lock:
            self._remove_shard_locked(sid)
            target_tier = self._choose_target_tier_locked(nbytes_out, desc.get("tier"))
            redirected = desc.get("tier") is None and target_tier == MemoryTier.TIER0 and self.store.loads_to_tier1(nbytes_out)
            if redirected:
                target_tier = MemoryTier.TIER1
            if target_tier == MemoryTier.TIER2:
                self.store._check_tier2_budget(nbytes_out)
            elif target_tier == MemoryTier.TIER1:
                self.store._make_ram_room(nbytes_out, protect={sid})
        target_tier, host = self._alloc_load_buffer(sid, shape, final_dtype, target_tier)
        rec_req = {
            "storage_id": desc.get("storage_id"),
            "session_id": desc.get("session_id"),
            "owner_pid": desc.get("owner_pid"),
            "start": desc.get("start"),
            "end": desc.get("end"),
            "tier": str(target_tier),
        }
        if target_tier == MemoryTier.TIER2:
            entry = self.store._create_tier2_entry(sid, shape, final_dtype, fallocate=True)
            assert entry.tensor is not None
            try:
                src_copy = src_view if tuple(src_view.shape) == shape else src_view.reshape(shape)
                self.store._copy_tensor_into(entry.tensor, src_copy.detach())
                del src_view, src_copy
                with self.lock:
                    self.store._check_tier2_budget(entry.nbytes)
                    self.store.tier0.pop(sid, None)
                    self.store.tier1.pop(sid, None)
                    self.store._discard_tier2_entry(sid)
                    self.store.tier2[sid] = entry
                    self._on_shard_tier_change_locked(sid, MemoryTier.TIER2)
                    self._record_shard_meta(sid, entry.tensor, rec_req, tier=MemoryTier.TIER2)
            except Exception:
                entry.close(unlink=True)
                raise
            return MemoryTier.TIER2, TierMoveStats()

        assert host is not None
        self.store._copy_tensor_into(host, src_view)
        del src_view
        with self.lock:
            actual_tier, stats = self._commit_loaded_host_locked(sid, host, nbytes_out, target_tier, rec_req, redirected=redirected)
            self._record_shard_meta(sid, self.store[sid], rec_req, tier=actual_tier)
        return actual_tier, stats

    def _stream_http_shard_into_tier(
        self,
        url: str,
        headers: dict[str, str],
        byte_start: int,
        byte_end: int,
        sid: int,
        shape: tuple[int, ...],
        src_dtype_name: str,
        final_dtype: torch.dtype,
        nbytes_out: int,
        desc: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats, int]:
        """Stream an oversized single shard via chunked HTTP Range directly into target storage.

        Args:
            url: Validated HTTP/HTTPS shard URL.
            headers: Request headers mapping.
            byte_start: Inclusive starting byte offset.
            byte_end: Exclusive ending byte offset.
            sid: Destination shard identifier.
            shape: Final shard shape.
            src_dtype_name: Wire dtype name stored in the remote file.
            final_dtype: Final target dtype.
            nbytes_out: Output tensor byte footprint.
            desc: Originating shard descriptor.

        Returns:
            Tuple of ``(actual_tier, movement_stats, bytes_received)``.
        """
        src_dtype = name_to_dtype(src_dtype_name)
        src_itemsize = torch.empty((), dtype=src_dtype).element_size()
        same_dtype = src_dtype == final_dtype

        with self.lock:
            self._remove_shard_locked(sid)
            target_tier = self._choose_target_tier_locked(nbytes_out, desc.get("tier"))
            redirected = desc.get("tier") is None and target_tier == MemoryTier.TIER0 and self.store.loads_to_tier1(nbytes_out)
            if redirected:
                target_tier = MemoryTier.TIER1
            if target_tier == MemoryTier.TIER2:
                self.store._check_tier2_budget(nbytes_out)
            elif target_tier == MemoryTier.TIER1:
                self.store._make_ram_room(nbytes_out, protect={sid})
        target_tier, host = self._alloc_load_buffer(sid, shape, final_dtype, target_tier)
        rec_req = {
            "storage_id": desc.get("storage_id"),
            "session_id": desc.get("session_id"),
            "owner_pid": desc.get("owner_pid"),
            "start": desc.get("start"),
            "end": desc.get("end"),
            "tier": str(target_tier),
        }

        tier2_entry = None
        if target_tier == MemoryTier.TIER2:
            tier2_entry = self.store._create_tier2_entry(sid, shape, final_dtype, fallocate=True)
            assert tier2_entry.tensor is not None
            dst_tensor = tier2_entry.tensor
        else:
            assert host is not None
            dst_tensor = host

        byte_cursor = 0
        elem_cursor = 0
        pending_tail = bytearray()
        dst_flat_u8 = dst_tensor.view(torch.uint8).reshape(-1) if same_dtype else None
        dst_flat_typed = dst_tensor.reshape(-1) if not same_dtype else None

        def _sink(chunk: bytes) -> None:
            """Write one streamed HTTP byte chunk into the target shard buffer.

            Args:
                chunk: Raw bytes read from the HTTP Range response stream.
            """
            nonlocal byte_cursor, elem_cursor
            if same_dtype:
                assert dst_flat_u8 is not None
                n = len(chunk)
                src_u8 = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
                dst_flat_u8[byte_cursor : byte_cursor + n].copy_(src_u8)
                byte_cursor += n
                return
            assert dst_flat_typed is not None
            if pending_tail:
                pending_tail.extend(chunk)
                buf = bytes(pending_tail)
                pending_tail.clear()
            else:
                buf = chunk
            rem = len(buf) % src_itemsize
            usable = len(buf) - rem
            if usable > 0:
                elems = usable // src_itemsize
                src_chunk = unpack_tensor(buf[:usable], (elems,), src_dtype_name)
                dst_flat_typed[elem_cursor : elem_cursor + elems].copy_(src_chunk.to(dtype=final_dtype))
                elem_cursor += elems
            if rem > 0:
                pending_tail.extend(buf[usable:])

        try:
            received = self._http_range_client.fetch_range_into(
                url,
                byte_start,
                byte_end,
                _sink,
                headers=headers or None,
                allowed_http_hosts=self.allowed_http_hosts,
            )
            if pending_tail:
                raise ValueError(
                    f"Incomplete trailing element ({len(pending_tail)} bytes) streaming {redact_url(url)}"
                )
        except Exception:
            if tier2_entry is not None:
                tier2_entry.close(unlink=True)
            raise

        if tier2_entry is not None:
            assert tier2_entry.tensor is not None
            with self.lock:
                self.store._check_tier2_budget(tier2_entry.nbytes)
                self.store.tier0.pop(sid, None)
                self.store.tier1.pop(sid, None)
                self.store._discard_tier2_entry(sid)
                self.store.tier2[sid] = tier2_entry
                self._on_shard_tier_change_locked(sid, MemoryTier.TIER2)
                self._record_shard_meta(sid, tier2_entry.tensor, rec_req, tier=MemoryTier.TIER2)
            return MemoryTier.TIER2, TierMoveStats(), received

        with self.lock:
            actual_tier, stats = self._commit_loaded_host_locked(sid, dst_tensor, nbytes_out, target_tier, rec_req, redirected=redirected)
            self._record_shard_meta(sid, self.store[sid], rec_req, tier=actual_tier)
        return actual_tier, stats, received

    def _load_http_range_group(
        self,
        url: str,
        headers: dict[str, str],
        items: list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]],
        results_by_idx: dict[int, dict[str, Any]],
    ) -> tuple[TierMoveStats, int, int]:
        """Load a group of ``LOAD_SHARDS`` descriptors sharing one HTTP URL and header set.

        Args:
            url: Validated target HTTP/HTTPS URL.
            headers: Normalized HTTP request headers.
            items: List of ``(result_idx, desc, shape, final_dtype, nbytes_out)``.
            results_by_idx: Output mapping populated with per-descriptor result dicts.

        Returns:
            Tuple of ``(movement_stats, http_requests_made, http_bytes_received)``.

        Raises:
            HttpRangeNotSupportedError: If server lacks Range support and HF fallback is unavailable.
        """
        total_stats = TierMoveStats()
        req_count = 0
        byte_count = 0
        by_idx: dict[int, tuple[dict[str, Any], tuple[int, ...], torch.dtype, int, int, int, str]] = {}
        range_reqs: list[RangeRequest] = []

        for idx, desc, shape, final_dtype, nbytes_out in items:
            byte_start = int(desc.get("byte_start", 0))
            byte_end = int(desc.get("byte_end", byte_start))
            if byte_start < 0 or byte_end < byte_start:
                raise ValueError(f"Invalid HTTP byte range [{byte_start}, {byte_end}) for shard {desc['shard_id']}")
            src_dtype_name = str(desc.get("src_dtype") or desc["dtype"])
            if byte_end == byte_start or nbytes_out == 0:
                sid = int(desc["shard_id"])
                empty_t = torch.empty(shape, dtype=final_dtype, device=Backend.CPU)
                actual_tier, stats = self._commit_source_tensor(sid, shape, final_dtype, 0, empty_t, desc)
                total_stats = total_stats + stats
                results_by_idx[idx] = {
                    "shard_id": sid,
                    "tier": str(actual_tier),
                    "nbytes": 0,
                }
                continue
            by_idx[idx] = (desc, shape, final_dtype, nbytes_out, byte_start, byte_end, src_dtype_name)
            range_reqs.append(RangeRequest(key=idx, byte_start=byte_start, byte_end=byte_end))

        if not range_reqs:
            return total_stats, 0, 0

        merge_gap = resolve_http_range_merge_gap_bytes()
        max_span = resolve_http_range_max_span_bytes()
        concurrency = resolve_http_range_concurrency()
        spans = coalesce_byte_ranges(range_reqs, merge_gap_bytes=merge_gap, max_span_bytes=max_span)

        buffered_spans = [sp for sp in spans if (sp.byte_end - sp.byte_start) <= max_span]
        streaming_spans = [sp for sp in spans if (sp.byte_end - sp.byte_start) > max_span]

        def _fetch_one_span(span_start: int, span_end: int) -> bytes:
            """Fetch one coalesced byte span ``[span_start, span_end)`` over HTTP Range.

            Args:
                span_start: Inclusive starting byte offset.
                span_end: Exclusive ending byte offset.

            Returns:
                Raw byte payload for the requested span.
            """
            data, _ = self._http_range_client.fetch_range(
                url,
                span_start,
                span_end,
                headers=headers or None,
                allowed_http_hosts=self.allowed_http_hosts,
            )
            return data

        try:
            if buffered_spans:
                if len(buffered_spans) == 1 or concurrency <= 1:
                    span_results = [
                        (sp, _fetch_one_span(sp.byte_start, sp.byte_end))
                        for sp in buffered_spans
                    ]
                else:
                    workers_n = min(concurrency, len(buffered_spans))
                    span_results = []
                    with ThreadPoolExecutor(max_workers=workers_n) as pool:
                        fut_map = {
                            pool.submit(_fetch_one_span, sp.byte_start, sp.byte_end): sp
                            for sp in buffered_spans
                        }
                        pending = set(fut_map)
                        while pending:
                            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                            # The end of the ``with`` block waits only for spans that already run.
                            if self._stop_event.is_set():
                                pool.shutdown(wait=False, cancel_futures=True)
                                self._raise_if_closing()
                            span_results.extend((fut_map[fut], fut.result()) for fut in done)

                for sp, payload in span_results:
                    req_count += 1
                    byte_count += len(payload)
                    for r_req in sp.items:
                        self._raise_if_closing()
                        desc, shape, final_dtype, nbytes_out, b_start, b_end, src_dtype_name = by_idx[r_req.key]
                        rel_start = b_start - sp.byte_start
                        rel_end = b_end - sp.byte_start
                        slice_t = unpack_tensor(payload[rel_start:rel_end], shape, src_dtype_name)
                        sid = int(desc["shard_id"])
                        actual_tier, stats = self._commit_source_tensor(
                            sid, shape, final_dtype, nbytes_out, slice_t, desc
                        )
                        total_stats = total_stats + stats
                        results_by_idx[r_req.key] = {
                            "shard_id": sid,
                            "tier": str(actual_tier),
                            "nbytes": nbytes_out,
                        }
                    del payload

            for sp in streaming_spans:
                for r_req in sp.items:
                    desc, shape, final_dtype, nbytes_out, b_start, b_end, src_dtype_name = by_idx[r_req.key]
                    sid = int(desc["shard_id"])
                    actual_tier, stats, rec_bytes = self._stream_http_shard_into_tier(
                        url,
                        headers,
                        b_start,
                        b_end,
                        sid,
                        shape,
                        src_dtype_name,
                        final_dtype,
                        nbytes_out,
                        desc,
                    )
                    req_count += 1
                    byte_count += rec_bytes
                    total_stats = total_stats + stats
                    results_by_idx[r_req.key] = {
                        "shard_id": sid,
                        "tier": str(actual_tier),
                        "nbytes": nbytes_out,
                    }
        except HttpRangeNotSupportedError:
            # Fall back to hf_hub_download only when HF coordinates exist and local reads are permitted.
            can_hf_fallback = (not self._local_reads_disabled()) and all(
                bool(desc.get("hf_repo_id") and desc.get("hf_filename"))
                for desc, *_ in by_idx.values()
            )
            if not can_hf_fallback:
                raise
            logger.warning(
                "Worker %s: server ignored HTTP Range for %s; falling back to hf_hub_download",
                self.name,
                redact_url(url),
            )
            local_fallback_groups: dict[Path, list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]] = {}
            for idx, (desc, shape, final_dtype, nbytes_out, *_rest) in by_idx.items():
                if idx in results_by_idx:
                    continue
                hf_path = self._resolve_hf_cached_file(desc)
                if hf_path is None:
                    raise
                local_fallback_groups.setdefault(hf_path, []).append((idx, desc, shape, final_dtype, nbytes_out))
            total_stats = total_stats + self._load_local_groups(local_fallback_groups, results_by_idx)

        return total_stats, req_count, byte_count

    def _load_local_groups(
        self,
        groups: dict[Path, list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]],
        results_by_idx: dict[int, dict[str, Any]],
    ) -> TierMoveStats:
        """Load grouped local ``.safetensors`` slices with ``safetensors.safe_open``.

        Args:
            groups: Mapping from resolved local file path to descriptor tuples.
            results_by_idx: Output mapping populated with per-descriptor result dicts.

        Returns:
            Aggregated :class:`TierMoveStats`.
        """
        total_stats = TierMoveStats()
        for resolved_path, group_items in groups.items():
            with safe_open(str(resolved_path), framework="pt", device=str(Backend.CPU)) as fh:
                for idx, desc, shape, final_dtype, nbytes_out in group_items:
                    self._raise_if_closing()
                    sid = int(desc["shard_id"])
                    tensor_name = str(desc["name"])
                    start = int(desc.get("start", 0))
                    end = int(desc.get("end", 0))
                    src_view: torch.Tensor
                    if len(shape) == 0:
                        src_view = fh.get_tensor(tensor_name)
                    else:
                        src_view = fh.get_slice(tensor_name)[start:end]
                    if tuple(int(d) for d in src_view.shape) != shape:
                        raise ValueError(
                            f"LOAD_SHARDS shard {sid} shape mismatch from {tensor_name!r} in {resolved_path}: "
                            f"got {tuple(src_view.shape)}, expected {shape}"
                        )
                    actual_tier, stats = self._commit_source_tensor(
                        sid, shape, final_dtype, nbytes_out, src_view, desc
                    )
                    total_stats = total_stats + stats
                    results_by_idx[idx] = {
                        "shard_id": sid,
                        "tier": str(actual_tier),
                        "nbytes": nbytes_out,
                    }
        return total_stats

    def _load_shards(self, req: dict[str, Any]) -> dict[str, Any]:
        """Load assigned safetensors row slices without holding ``self.lock`` during I/O.

        Opens each unique resolved local file once per RPC chunk, slices and casts outside
        ``self.lock``, fetches remote ``http_url`` descriptors via coalesced parallel HTTP
        Range reads, and acquires ``self.lock`` only for budget checks and shard commits.

        Args:
            req: Parsed ``LOAD_SHARDS`` request containing a ``shards`` descriptor list.

        Returns:
            Response dictionary with per-shard tier results (or ``missing_file``
            markers), HTTP Range counters, and aggregated movement stats.

        Raises:
            ValueError: If the request descriptor list or any shard specification is invalid.
            PermissionError: If a path escapes ``allowed_load_roots`` or URL fails validation.
        """
        specs = req.get("shards")
        if not isinstance(specs, list):
            raise ValueError("LOAD_SHARDS requires a list of shard descriptors")
        total_stats = TierMoveStats()
        total_http_reqs = 0
        total_http_bytes = 0
        results_by_idx: dict[int, dict[str, Any]] = {}
        local_groups: dict[Path, list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]] = {}
        http_groups: dict[
            tuple[str, tuple[tuple[str, str], ...]],
            tuple[dict[str, str], list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]],
        ] = {}
        # A checkpoint has many tensors but few files, and a path check can take 100 ms. For example,
        # macOS asks the automounter about each path below /home.
        found: dict[tuple[Any, ...], Path | None] = {}

        def _find_once(find: Callable[[dict[str, Any]], Path | None], desc: dict[str, Any]) -> Path | None:
            """Look up the file of a descriptor once for each request."""
            fields = ("path", "hf_repo_id", "hf_filename", "hf_revision", "hf_local_files_only")
            key = (desc.get("http_url") is not None, *(desc.get(name) for name in fields))
            if key not in found:
                found[key] = find(desc)
            return found[key]

        for idx, desc in enumerate(specs):
            if not isinstance(desc, dict):
                raise ValueError("LOAD_SHARDS entries must be descriptor dictionaries")
            sid = int(desc["shard_id"])
            shape = tuple(int(d) for d in desc["shape"])
            final_dtype = name_to_dtype(desc["dtype"])
            nbytes_out = ShardStore._shape_nbytes(shape, final_dtype)
            http_url_raw = desc.get("http_url")
            if http_url_raw is not None and str(http_url_raw).strip():
                local_hit = _find_once(self._try_local_path_for_http_desc, desc)
                if local_hit is not None:
                    local_groups.setdefault(local_hit, []).append((idx, desc, shape, final_dtype, nbytes_out))
                    continue
                http_url = str(http_url_raw).strip()
                validate_http_url(http_url, allowed_http_hosts=self.allowed_http_hosts)
                hdrs = _normalize_http_headers(desc.get("http_headers"))
                g_key = (http_url, _frozen_headers(hdrs))
                entry = http_groups.get(g_key)
                if entry is None:
                    entry = (hdrs, [])
                    http_groups[g_key] = entry
                entry[1].append((idx, desc, shape, final_dtype, nbytes_out))
                continue

            resolved = _find_once(self._resolve_worker_shard_path, desc)
            if resolved is None:
                results_by_idx[idx] = {
                    "shard_id": sid,
                    "missing_file": True,
                    "path": str(desc["path"]),
                }
                continue
            local_groups.setdefault(resolved, []).append((idx, desc, shape, final_dtype, nbytes_out))

        if local_groups:
            total_stats = total_stats + self._load_local_groups(local_groups, results_by_idx)

        for (http_url, _frozen_hdrs), (hdrs, group_items) in http_groups.items():
            stats, h_reqs, h_bytes = self._load_http_range_group(http_url, hdrs, group_items, results_by_idx)
            total_stats = total_stats + stats
            total_http_reqs += h_reqs
            total_http_bytes += h_bytes

        if total_http_reqs > 0 or total_http_bytes > 0:
            with self.lock:
                self.http_range_requests += total_http_reqs
                self.http_range_bytes += total_http_bytes

        return {
            "ok": True,
            "results": [results_by_idx[i] for i in range(len(specs))],
            "http_range_requests": total_http_reqs,
            "http_range_bytes": total_http_bytes,
            **total_stats.to_rpc_fields(),
        }

    def _load_shards_locked(self, req: dict[str, Any]) -> dict[str, Any]:
        """Delegate ``LOAD_SHARDS`` execution to :meth:`_load_shards`.

        Args:
            req: Parsed ``LOAD_SHARDS`` request dictionary.

        Returns:
            Response dictionary with per-shard tier results and movement stats.
        """
        return self._load_shards(req)
