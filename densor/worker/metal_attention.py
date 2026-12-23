"""Metal kernel for attention with few queries and many keys."""

from __future__ import annotations

import functools
import math
from typing import Any

import torch

from ..enums import Backend
from ..logging_utils import get_logger

logger = get_logger(__name__)

# The kernel keeps one row of values for each SIMD group in the memory of a threadgroup.
_MAX_WIDTH: int = 256
_THREADS: int = 256
# For more keys, or for more scores of one head, the matrix products are faster, although MPS compiles
# them for each new number of keys.
_MAX_KEYS: int = 8192
_MAX_SCORES: int = 16384

_LOAD_AND_STORE: dict[torch.dtype, str] = {
    torch.bfloat16: """
inline float load(ushort v) { return as_type<float>(uint(v) << 16); }
inline float4 load4(ushort4 v) { return as_type<float4>(uint4(v) << 16); }
inline ushort store(float v) {
  uint bits = as_type<uint>(v);
  return isnan(v) ? ushort(0x7fc0) : ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
""",
    torch.float16: """
inline float load(ushort v) { return float(as_type<half>(v)); }
inline float4 load4(ushort4 v) { return float4(as_type<half4>(v)); }
inline ushort store(float v) { return as_type<ushort>(half(v)); }
""",
}

# One threadgroup calculates one query of one head. Each SIMD group takes every n-th key, and each
# thread takes a part of the numbers of a key and of a value. A SIMD group keeps its largest score,
# and its sums are relative to it. At the end, the threadgroup joins the SIMD groups.
_SOURCE: str = """
#include <metal_stdlib>
using namespace metal;
#define MAX_WIDTH 256
#define MAX_GROUPS 32
#define MAX_PART 64
// The sum of 8192 values must fit into 32 bits, so each value gets this factor.
#define DOWN 0x1p-13f
#define UP 0x1p13f
LOAD_AND_STORE
kernel void attention(
    device ushort* out [[buffer(0)]],
    device const ushort* q [[buffer(1)]],
    device const ushort* k [[buffer(2)]],
    device const ushort* v [[buffer(3)]],
    constant long* n [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    device const MASK* mask [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lanes [[threads_per_simdgroup]]) {
  threadgroup float best[MAX_GROUPS];
  threadgroup float sums[MAX_GROUPS];
  threadgroup float parts[8 * MAX_WIDTH];
  uint heads = uint(n[0]), count = uint(n[1]), shared = uint(n[2]), keys = uint(n[3]);
  uint dim = uint(n[4]), width = uint(n[5]);
  uint query = row % count, head = row / count % heads, batch = row / count / heads;
  uint dim_part = (dim + lanes - 1) / lanes, width_part = (width + lanes - 1) / lanes;
  uint d0 = lane * dim_part, w0 = lane * width_part;
  uint dims = d0 < dim ? min(dim_part, dim - d0) : 0, widths = w0 < width ? min(width_part, width - w0) : 0;
  q += long(batch) * n[6] + long(head) * n[7] + long(query) * n[8] + d0;
  k += long(batch) * n[9] + long(head / shared) * n[10] + d0;
  v += long(batch) * n[12] + long(head / shared) * n[13] + w0;
  mask += long(batch) * n[15] + long(head) * n[16] + long(query) * n[17];

  float ask[MAX_PART], sum_of[MAX_PART];
  for (uint i = 0; i < dims; i++) ask[i] = load(q[i]) * scale;
  for (uint i = 0; i < widths; i++) sum_of[i] = 0;
  bool four = dims == 4 && widths == 4;
  float4 ask4 = four ? float4(ask[0], ask[1], ask[2], ask[3]) : float4(0), sum4 = float4(0);
  float top = -INFINITY, sum = 0;
  for (uint s = group; s < keys; s += groups) {
    device const ushort* key = k + long(s) * n[11];
    device const ushort* value = v + long(s) * n[14];
    float score = 0;
    if (four) score = dot(ask4, load4(ushort4(*(device const packed_ushort4*)key)));
    else for (uint i = 0; i < dims; i++) score += ask[i] * load(key[i]);
    score = simd_sum(score) + BIAS(mask[long(s) * n[18]]);
    if (score == -INFINITY) continue;
    float next = max(top, score), before = exp(top - next), now = exp(score - next);
    top = next;
    sum = sum * before + now;
    if (four) sum4 = sum4 * before + now * (DOWN * load4(ushort4(*(device const packed_ushort4*)value)));
    else for (uint i = 0; i < widths; i++) sum_of[i] = sum_of[i] * before + now * (DOWN * load(value[i]));
  }
  if (four) for (uint i = 0; i < 4; i++) sum_of[i] = sum4[i];

  if (lane == 0) { best[group] = top; sums[group] = sum; }
  for (uint i = 0; i < widths; i++) parts[group * MAX_WIDTH + w0 + i] = sum_of[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float peak = -INFINITY, total = 0, any = 0;
  for (uint g = 0; g < groups; g++) { peak = max(peak, best[g]); any += sums[g]; }
  // A query without any allowed key gives zeros, as in PyTorch on CPU and CUDA. A NaN in the inputs stays.
  bool blocked = peak == -INFINITY && any == 0;
  float weights[MAX_GROUPS];
  for (uint g = 0; g < groups; g++) {
    weights[g] = exp(best[g] - peak);
    total += sums[g] * weights[g];
  }
  for (uint d = group * lanes + lane; d < width; d += groups * lanes) {
    float found = 0;
    for (uint g = 0; g < groups; g++) found += parts[g * MAX_WIDTH + d] * weights[g];
    out[ulong(row) * width + d] = blocked ? ushort(0) : store(found / total * UP);
  }
}
"""


_MASKS: dict[torch.dtype | None, str] = {
    None: "#define MASK ushort\n#define BIAS(value) 0\n",
    torch.bool: "#define MASK uchar\n#define BIAS(value) ((value) ? 0.0f : -INFINITY)\n",
    torch.bfloat16: "#define MASK ushort\n#define BIAS(value) load(value)\n",
    torch.float16: "#define MASK ushort\n#define BIAS(value) load(value)\n",
    torch.float32: "#define MASK float\n#define BIAS(value) (value)\n",
}


@functools.cache
def _library(dtype: torch.dtype, mask: torch.dtype | None) -> Any | None:
    """Compile the kernel for one type of values and one type of mask.

    Args:
        dtype: ``bfloat16`` or ``float16``.
        mask: ``bool``, ``float32``, or ``dtype``, or ``None`` for attention without a mask.

    Returns:
        Compiled Metal library, or ``None`` if this PyTorch or this device cannot run the kernel.
    """
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if compile_shader is None:
        return None
    try:
        library = compile_shader(_SOURCE.replace("LOAD_AND_STORE", _LOAD_AND_STORE[dtype] + _MASKS[mask]))
        kernel = library.attention
        if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < _THREADS:
            return None
    except Exception as exc:
        logger.warning("The Metal attention kernel is not available: %s", exc)
        return None
    return library


def metal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None, *, scale: float | None = None
) -> torch.Tensor | None:
    """Calculate attention for few queries.

    The matrix products of MPS compile a new graph for each new number of keys, and a cache has a new
    number in each step. This kernel is compiled only once.

    Args:
        q: Query tensor ``[B, H, L, D]`` or ``[H, L, D]``.
        k: Key tensor with ``G`` heads. ``G`` divides ``H``.
        v: Value tensor with the heads of ``k``.
        mask: Optional boolean mask, or additive mask in ``float32`` or the type of ``q``. It broadcasts to the scores.
        scale: Optional factor for the scores.

    Returns:
        Attention output, or ``None`` if the kernel does not support these tensors.
    """
    if not (q.ndim == k.ndim == v.ndim) or q.ndim not in (3, 4) or q.dtype not in _LOAD_AND_STORE:
        return None
    if q.ndim == 3:
        if mask is not None and mask.ndim > 3:
            return None
        found = metal_attention(q[None], k[None], v[None], mask, scale=scale)
        return None if found is None else found[0]
    batch, heads, count, dim = q.shape
    groups, keys, width = k.shape[1], k.shape[2], v.shape[3]
    fits = (
        all(t.device.type == Backend.MPS and t.dtype == q.dtype and t.shape[3] > 0 and t.stride(3) == 1 for t in (q, k, v))
        and k.shape == (batch, groups, keys, dim)
        and v.shape == (batch, groups, keys, width)
        and min(batch, heads, count, groups, keys) > 0
        and heads % groups == 0
        and max(dim, width) <= _MAX_WIDTH
        and keys <= _MAX_KEYS
        and count * keys <= _MAX_SCORES
    )
    if not fits:
        return None
    steps = (0, 0, 0, 0)
    if mask is not None:
        if mask.device != q.device or mask.dtype not in (torch.bool, torch.float32, q.dtype) or mask.numel() == 0:
            return None
        try:
            mask = mask.expand(batch, heads, count, keys)
        except RuntimeError:
            return None
        steps = mask.stride()
    library = _library(q.dtype, mask.dtype if mask is not None else None)
    if library is None:
        return None
    out = torch.empty(batch, heads, count, width, dtype=q.dtype, device=q.device)
    sizes = [heads, count, heads // groups, keys, dim, width, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *steps]
    library.attention(
        out,
        q,
        k,
        v,
        sizes,
        scale if scale is not None else 1.0 / math.sqrt(dim),
        mask if mask is not None else q,
        threads=(batch * heads * count * _THREADS,),
        group_size=(_THREADS,),
    )
    return out


__all__ = ["metal_attention"]
