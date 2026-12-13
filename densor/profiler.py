"""Execution profiler for native GPU ops, CPU fallbacks, Tier-1 DMA spills, and network I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import TYPE_CHECKING, Any, TextIO

from .logging_utils import ensure_logging, get_logger

if TYPE_CHECKING:
    from .runtime import DensorRuntime

logger = get_logger(__name__)


def format_bytes(nbytes: int) -> str:
    """Format a byte count into a concise binary-unit string."""
    val = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{nbytes} B"


@dataclass
class FallbackOpStat:
    """Per-op statistics for ATen ops routed through _cpu_fallback."""

    op_name: str
    calls: int = 0
    total_ms: float = 0.0
    gather_bytes: int = 0
    scatter_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self.gather_bytes + self.scatter_bytes


@dataclass
class ProfileResult:
    """Aggregated telemetry collected during a `with densor.profile():` block."""

    elapsed_ms: float = 0.0
    native_ops: int = 0
    fallback_ops: int = 0
    native_time_ms: float = 0.0
    fallback_time_ms: float = 0.0
    fallback_ops_map: dict[str, FallbackOpStat] = field(default_factory=dict)
    tier0_to_tier1_bytes: int = 0
    tier1_to_tier0_bytes: int = 0
    tier1_evictions: int = 0
    tier1_promotions: int = 0
    tier1_used_bytes: int = 0
    network_tx_bytes: int = 0
    network_rx_bytes: int = 0
    rpc_count: int = 0

    @property
    def total_ops(self) -> int:
        return self.native_ops + self.fallback_ops

    @property
    def native_op_pct(self) -> float:
        total = self.total_ops
        return (self.native_ops / total) * 100.0 if total > 0 else 0.0

    @property
    def fallback_op_pct(self) -> float:
        total = self.total_ops
        return (self.fallback_ops / total) * 100.0 if total > 0 else 0.0

    @property
    def tier1_dma_bytes(self) -> int:
        return self.tier0_to_tier1_bytes + self.tier1_to_tier0_bytes

    @property
    def network_payload_bytes(self) -> int:
        return self.network_tx_bytes + self.network_rx_bytes

    @property
    def fallback_breakdown(self) -> list[FallbackOpStat]:
        return sorted(
            self.fallback_ops_map.values(),
            key=lambda s: (-s.total_ms, -s.total_bytes, s.op_name),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_ms": round(self.elapsed_ms, 3),
            "total_ops": self.total_ops,
            "native_ops": self.native_ops,
            "fallback_ops": self.fallback_ops,
            "native_op_pct": round(self.native_op_pct, 2),
            "native_time_ms": round(self.native_time_ms, 3),
            "fallback_time_ms": round(self.fallback_time_ms, 3),
            "tier0_to_tier1_bytes": self.tier0_to_tier1_bytes,
            "tier1_to_tier0_bytes": self.tier1_to_tier0_bytes,
            "tier1_dma_bytes": self.tier1_dma_bytes,
            "tier1_evictions": self.tier1_evictions,
            "tier1_promotions": self.tier1_promotions,
            "tier1_used_bytes": self.tier1_used_bytes,
            "network_tx_bytes": self.network_tx_bytes,
            "network_rx_bytes": self.network_rx_bytes,
            "network_payload_bytes": self.network_payload_bytes,
            "rpc_count": self.rpc_count,
            "fallback_breakdown": [
                {
                    "op_name": s.op_name,
                    "calls": s.calls,
                    "total_ms": round(s.total_ms, 3),
                    "gather_bytes": s.gather_bytes,
                    "scatter_bytes": s.scatter_bytes,
                    "total_bytes": s.total_bytes,
                }
                for s in self.fallback_breakdown
            ],
        }

    def summary(self, top_k: int = 10) -> str:
        lines = [
            f"[densor.profile] elapsed={self.elapsed_ms:.2f} ms",
            (
                f"  ops: {self.total_ops} total | "
                f"{self.native_ops} native GPU ({self.native_op_pct:.1f}%, {self.native_time_ms:.2f} ms) | "
                f"{self.fallback_ops} _cpu_fallback ({self.fallback_op_pct:.1f}%, {self.fallback_time_ms:.2f} ms)"
            ),
            (
                f"  Tier-1 DMA: {format_bytes(self.tier1_dma_bytes)} total "
                f"(T0->T1={format_bytes(self.tier0_to_tier1_bytes)}, "
                f"T1->T0={format_bytes(self.tier1_to_tier0_bytes)}, "
                f"evictions={self.tier1_evictions}, promotions={self.tier1_promotions}, "
                f"tier1_used={format_bytes(self.tier1_used_bytes)})"
            ),
            (
                f"  Network: {format_bytes(self.network_payload_bytes)} payload "
                f"(tx={format_bytes(self.network_tx_bytes)}, "
                f"rx={format_bytes(self.network_rx_bytes)}, "
                f"rpcs={self.rpc_count})"
            ),
        ]
        top_fallbacks = self.fallback_breakdown[:top_k]
        if not top_fallbacks:
            lines.append("  Top _cpu_fallback ops: none (100% native GPU)")
        else:
            lines.append("  Top _cpu_fallback ops:")
            for stat in top_fallbacks:
                lines.append(
                    f"    - {stat.op_name}: {stat.calls}x, {stat.total_ms:.2f} ms, "
                    f"{format_bytes(stat.total_bytes)} "
                    f"(gather={format_bytes(stat.gather_bytes)}, scatter={format_bytes(stat.scatter_bytes)})"
                )
        return "\n".join(lines)


class DensorProfiler:
    """Context manager profiling native vs fallback ops, Tier-1 spills, and network I/O."""

    def __init__(
        self,
        runtime: DensorRuntime,
        *,
        print_summary: bool = True,
        top_k: int = 10,
        stream: TextIO | None = None,
        sync: bool = True,
    ) -> None:
        self._runtime = runtime
        self._print_summary = print_summary
        self._top_k = top_k
        self._stream = stream
        self._sync = sync
        self._lock = threading.Lock()
        self._t0: float = 0.0
        self._start_tier: dict[str, dict[str, int]] = {}
        self._inline_t0_to_t1: int = 0
        self._inline_t1_to_t0: int = 0
        self._inline_evictions: int = 0
        self._inline_promotions: int = 0
        self.result = ProfileResult()

    def __enter__(self) -> DensorProfiler:
        if self._runtime._cluster is not None:
            self._start_tier = self._runtime._snapshot_tier_stats()
        self._t0 = time.perf_counter()
        self._runtime.register_profiler(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._runtime.unregister_profiler(self)

        if self._sync and self._runtime._cluster is not None:
            try:
                self._runtime.synchronize()
            except Exception:
                if exc_type is None:
                    raise

        self.result.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0

        end_tier: dict[str, dict[str, int]] = {}
        if self._runtime._cluster is not None:
            try:
                end_tier = self._runtime._snapshot_tier_stats()
            except Exception:
                if exc_type is None:
                    raise

        evict_delta = 0
        promote_delta = 0
        evictions_delta = 0
        promotions_delta = 0
        tier1_used = 0
        for name, end in end_tier.items():
            start = self._start_tier.get(name, {})
            evict_delta += max(0, end.get("tier0_to_tier1_bytes", 0) - start.get("tier0_to_tier1_bytes", 0))
            promote_delta += max(0, end.get("tier1_to_tier0_bytes", 0) - start.get("tier1_to_tier0_bytes", 0))
            evictions_delta += max(0, end.get("evictions", 0) - start.get("evictions", 0))
            promotions_delta += max(0, end.get("promotions", 0) - start.get("promotions", 0))
            tier1_used += end.get("tier1_used", 0)

        with self._lock:
            self.result.tier0_to_tier1_bytes = max(evict_delta, self._inline_t0_to_t1)
            self.result.tier1_to_tier0_bytes = max(promote_delta, self._inline_t1_to_t0)
            self.result.tier1_evictions = max(evictions_delta, self._inline_evictions)
            self.result.tier1_promotions = max(promotions_delta, self._inline_promotions)
            self.result.tier1_used_bytes = tier1_used

        if self._print_summary and exc_type is None:
            summary_text = self.summary(top_k=self._top_k)
            if self._stream is not None:
                self._stream.write(summary_text + "\n")
                self._stream.flush()
            else:
                ensure_logging()
                logger.info("\n%s", summary_text)
        return False

    def record_native_op(self, op_name: str, elapsed_ms: float) -> None:
        del op_name
        with self._lock:
            self.result.native_ops += 1
            self.result.native_time_ms += elapsed_ms

    def record_fallback_op(
        self,
        op_name: str,
        elapsed_ms: float,
        gather_bytes: int,
        scatter_bytes: int,
    ) -> None:
        with self._lock:
            self.result.fallback_ops += 1
            self.result.fallback_time_ms += elapsed_ms
            stat = self.result.fallback_ops_map.get(op_name)
            if stat is None:
                stat = FallbackOpStat(op_name=op_name)
                self.result.fallback_ops_map[op_name] = stat
            stat.calls += 1
            stat.total_ms += elapsed_ms
            stat.gather_bytes += gather_bytes
            stat.scatter_bytes += scatter_bytes

    def record_rpc(
        self,
        worker_name: str,
        cmd: str,
        tx_bytes: int,
        rx_bytes: int,
        resp: dict[str, Any],
    ) -> None:
        del worker_name
        if cmd in ("REGISTER_SESSION", "HEARTBEAT", "UNREGISTER_SESSION"):
            return
        with self._lock:
            self.result.rpc_count += 1
            self.result.network_tx_bytes += tx_bytes
            self.result.network_rx_bytes += rx_bytes
            self._inline_t0_to_t1 += int(resp.get("dma_to_tier1_bytes", 0))
            self._inline_t1_to_t0 += int(resp.get("dma_to_tier0_bytes", 0))
            self._inline_evictions += int(resp.get("evictions_delta", 0))
            self._inline_promotions += int(resp.get("promotions_delta", 0))

    @property
    def elapsed_ms(self) -> float:
        return self.result.elapsed_ms

    @property
    def native_ops(self) -> int:
        return self.result.native_ops

    @property
    def fallback_ops(self) -> int:
        return self.result.fallback_ops

    @property
    def total_ops(self) -> int:
        return self.result.total_ops

    @property
    def native_op_pct(self) -> float:
        return self.result.native_op_pct

    @property
    def fallback_op_pct(self) -> float:
        return self.result.fallback_op_pct

    @property
    def native_time_ms(self) -> float:
        return self.result.native_time_ms

    @property
    def fallback_time_ms(self) -> float:
        return self.result.fallback_time_ms

    @property
    def fallback_breakdown(self) -> list[FallbackOpStat]:
        return self.result.fallback_breakdown

    @property
    def tier0_to_tier1_bytes(self) -> int:
        return self.result.tier0_to_tier1_bytes

    @property
    def tier1_to_tier0_bytes(self) -> int:
        return self.result.tier1_to_tier0_bytes

    @property
    def tier1_dma_bytes(self) -> int:
        return self.result.tier1_dma_bytes

    @property
    def tier1_evictions(self) -> int:
        return self.result.tier1_evictions

    @property
    def tier1_promotions(self) -> int:
        return self.result.tier1_promotions

    @property
    def tier1_used_bytes(self) -> int:
        return self.result.tier1_used_bytes

    @property
    def network_tx_bytes(self) -> int:
        return self.result.network_tx_bytes

    @property
    def network_rx_bytes(self) -> int:
        return self.result.network_rx_bytes

    @property
    def network_payload_bytes(self) -> int:
        return self.result.network_payload_bytes

    @property
    def rpc_count(self) -> int:
        return self.result.rpc_count

    def summary(self, top_k: int | None = None) -> str:
        return self.result.summary(top_k=self._top_k if top_k is None else top_k)

    def to_dict(self) -> dict[str, Any]:
        return self.result.to_dict()


def profile(
    print_summary: bool = True,
    top_k: int = 10,
    stream: TextIO | None = None,
    sync: bool = True,
) -> DensorProfiler:
    """Profile native GPU vs _cpu_fallback ops, Tier-1 DMA spills, and network I/O."""
    from .runtime import RUNTIME

    return DensorProfiler(
        RUNTIME,
        print_summary=print_summary,
        top_k=top_k,
        stream=stream,
        sync=sync,
    )
