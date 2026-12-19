"""Direct parallel safetensors shard loader and path guards for workers."""

from __future__ import annotations

import importlib
import stat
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
)
from .core import _WorkerCore
from .hardware import (
    _is_oom_error,
)
from .store import (
    ShardStore,
    TierMoveStats,
)

logger = get_logger(__name__)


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


    def _resolve_worker_shard_path(self, desc: dict[str, Any]) -> Path | None:
        """Resolve a ``LOAD_SHARDS`` descriptor path locally or via HuggingFace Hub cache.

        Args:
            desc: Shard descriptor dictionary from ``LOAD_SHARDS``.

        Returns:
            Validated local :class:`Path`, or ``None`` if the file is absent locally
            so the controller should fall back to chunked streaming.

        Raises:
            PermissionError: If the path falls outside ``allowed_load_roots``.
            ValueError: If an existing path is not a regular ``.safetensors`` file.
        """
        raw_path = str(desc["path"])
        cand = Path(raw_path).expanduser()
        if self.allowed_load_roots is None and self.require_allowed_load_roots:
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

        self._check_allowed_load_roots(cand.resolve(strict=False))
        return None


    def _commit_loaded_host_locked(
        self,
        sid: int,
        host: torch.Tensor,
        nbytes_out: int,
        target_tier: MemoryTier,
        rec_req: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Commit a staged CPU host tensor into Tier-0 or Tier-1 under ``self.lock``.

        Args:
            sid: Destination shard identifier.
            host: Staged CPU tensor with final shape and dtype.
            nbytes_out: Output tensor byte footprint.
            target_tier: Target tier (``TIER0`` or ``TIER1``).
            rec_req: Shard metadata dictionary used for OOM fallback placement.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        if target_tier == MemoryTier.TIER1:
            self.store._make_ram_room(nbytes_out, protect={sid})
            self.store.put_tier1(sid, host, count_direct=True)
            return self.store.tier_of(sid), TierMoveStats()
        stats = self.store.evict_for_budget(nbytes_out, protect={sid})
        dev = self._target_device(host.dtype)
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


    def _store_loaded_view_locked(
        self,
        sid: int,
        shape: tuple[int, ...],
        final_dtype: torch.dtype,
        src_view: torch.Tensor,
        target_tier: MemoryTier,
        rec_req: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Materialize a safetensors slice view into the selected worker memory tier.

        Args:
            sid: Destination shard identifier.
            shape: Final shard shape.
            final_dtype: Final shard dtype (may differ from the file dtype).
            src_view: Source tensor slice for this shard (from ``safetensors.safe_open``).
            target_tier: Desired target memory tier.
            rec_req: Shard metadata dictionary used for OOM fallback placement.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        nbytes_out = ShardStore._shape_nbytes(shape, final_dtype)
        stats = TierMoveStats()
        if target_tier == MemoryTier.TIER2:
            self.store.put_tier2_from_source(sid, shape, final_dtype, src_view)
            return self.store.tier_of(sid), stats
        if target_tier == MemoryTier.TIER1:
            self.store._make_ram_room(nbytes_out, protect={sid})
        host = self.store._alloc_host_tensor(shape, final_dtype)
        self.store._copy_tensor_into(host, src_view)
        del src_view
        return self._commit_loaded_host_locked(sid, host, nbytes_out, target_tier, rec_req)


    def _load_shards(self, req: dict[str, Any]) -> dict[str, Any]:
        """Load assigned safetensors row slices without holding ``self.lock`` during file I/O.

        Opens each unique resolved file once per RPC chunk, slices and casts outside
        ``self.lock``, and acquires ``self.lock`` only for budget checks and shard commits.

        Args:
            req: Parsed ``LOAD_SHARDS`` request containing a ``shards`` descriptor list.

        Returns:
            Response dictionary with per-shard tier results (or ``missing_file``
            markers) and aggregated movement stats.

        Raises:
            ValueError: If the request descriptor list or any shard specification is invalid.
        """
        specs = req.get("shards")
        if not isinstance(specs, list):
            raise ValueError("LOAD_SHARDS requires a list of shard descriptors")
        total_stats = TierMoveStats()
        results_by_idx: dict[int, dict[str, Any]] = {}
        groups: dict[Path, list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]] = {}
        for idx, desc in enumerate(specs):
            if not isinstance(desc, dict):
                raise ValueError("LOAD_SHARDS entries must be descriptor dictionaries")
            sid = int(desc["shard_id"])
            shape = tuple(int(d) for d in desc["shape"])
            final_dtype = name_to_dtype(desc["dtype"])
            nbytes_out = ShardStore._shape_nbytes(shape, final_dtype)
            resolved = self._resolve_worker_shard_path(desc)
            if resolved is None:
                results_by_idx[idx] = {
                    "shard_id": sid,
                    "missing_file": True,
                    "path": str(desc["path"]),
                }
                continue
            groups.setdefault(resolved, []).append((idx, desc, shape, final_dtype, nbytes_out))

        for resolved_path, group_items in groups.items():
            with safe_open(str(resolved_path), framework="pt", device=str(Backend.CPU)) as fh:
                for idx, desc, shape, final_dtype, nbytes_out in group_items:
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
                    with self.lock:
                        self._remove_shard_locked(sid)
                        target_tier = self._choose_target_tier_locked(nbytes_out, desc.get("tier"))
                        if target_tier == MemoryTier.TIER2:
                            self.store._check_tier2_budget(nbytes_out)
                        elif target_tier == MemoryTier.TIER1:
                            self.store._make_ram_room(nbytes_out, protect={sid})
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
                        actual_tier = MemoryTier.TIER2
                        stats = TierMoveStats()
                    else:
                        host = self.store._alloc_host_tensor(shape, final_dtype)
                        self.store._copy_tensor_into(host, src_view)
                        del src_view
                        with self.lock:
                            actual_tier, stats = self._commit_loaded_host_locked(
                                sid, host, nbytes_out, target_tier, rec_req
                            )
                            self._record_shard_meta(sid, self.store[sid], rec_req, tier=actual_tier)
                    total_stats = total_stats + stats
                    results_by_idx[idx] = {
                        "shard_id": sid,
                        "tier": str(actual_tier),
                        "nbytes": nbytes_out,
                    }
        return {
            "ok": True,
            "results": [results_by_idx[i] for i in range(len(specs))],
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

