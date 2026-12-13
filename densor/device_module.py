"""PyTorch device module interface for torch.densor."""

from __future__ import annotations

from typing import Any

from .runtime import RUNTIME


def is_available() -> bool:
    return True


def is_initialized() -> bool:
    return RUNTIME._cluster is not None


def device_count() -> int:
    return 1


def current_device() -> int:
    return RUNTIME._current_device


def set_device(device: Any) -> None:
    idx = int(getattr(device, "index", device) or 0)
    if idx != 0:
        raise ValueError(f"densor exposes a single unified virtual device (densor:0), got {device}")
    RUNTIME._current_device = idx


def synchronize(device: Any = None) -> None:
    RUNTIME.synchronize(device)


def empty_cache() -> None:
    RUNTIME.empty_cache()


def memory_allocated(device: Any = None) -> int:
    return RUNTIME.memory_allocated(device)


def memory_reserved(device: Any = None) -> int:
    return RUNTIME.memory_allocated(device)


def cluster_info() -> list[dict[str, Any]]:
    return RUNTIME.cluster_info()


def total_vram() -> int:
    return sum(int(w["total_vram"]) for w in cluster_info())


def print_status() -> None:
    infos = cluster_info()
    total_b = sum(i["total_vram"] for i in infos)
    used_b = sum(i["used_vram"] for i in infos)
    print(f"Densor Unified Device (densor:0): {used_b / (1024**2):.1f} MiB / {total_b / (1024**2):.1f} MiB across {len(infos)} nodes")
    for idx, i in enumerate(infos):
        print(
            f"  [{idx}] {i['name']} ({i['backend'].upper()} - {i['device_name']}): "
            f"used={i['used_vram'] / (1024**2):.1f} MiB / total={i['total_vram'] / (1024**2):.1f} MiB, "
            f"torch_alloc={i['torch_allocated'] / (1024**2):.1f} MiB, shards={i['num_shards']}"
        )


def _is_in_bad_fork() -> bool:
    return False


def manual_seed(seed: int) -> None:
    pass


def manual_seed_all(seed: int) -> None:
    pass
