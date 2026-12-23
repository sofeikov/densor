"""Metal kernels for the small operations and the matrix products of a step with few tokens.

PyTorch runs many operations on MPS as graphs. Each graph ends the current command encoder, and the GPU
then waits for some time between two operations. The kernels of this module share one encoder with the
other Metal kernels of PyTorch.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any

import torch

from ..enums import Backend
from ..logging_utils import get_logger

logger = get_logger(__name__)

_MAX_ROWS: int = 12
"""Largest number of rows of a product. The kernel loads all rows for each block of the weight."""
_THREADS: int = 128
_COPY_THREADS: int = 512
_MAX_COPY_DIMS: int = 4
# The kernels of PyTorch are faster for larger tensors. The limit of a join is larger, because
# ``torch.cat`` compiles a graph for each new shape.
_MAX_COPY: int = 1 << 20
_MAX_CAT: int = 1 << 22
_MAX_MEAN_WIDTH: int = 8192
# Each row uses a full threadgroup, so many short rows are slow, and 2**32 threads or more give wrong values.
_MAX_MEAN_ROWS: int = 4096

_TYPES: dict[torch.dtype, tuple[str, str]] = {
    torch.bfloat16: ("ushort", "b"),
    torch.float16: ("ushort", "h"),
    torch.float32: ("float", "f"),
}
_RAW_TYPES: dict[int, str] = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}

_HEADER: str = """
#include <metal_stdlib>
using namespace metal;
inline float load_b(ushort v) { return as_type<float>(uint(v) << 16); }
inline float4 load_b(ushort4 v) { return as_type<float4>(uint4(v) << 16); }
inline ushort store_b(float v) {
  uint bits = as_type<uint>(v);
  return isnan(v) ? ushort(0x7fc0) : ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
inline ushort4 store_b(float4 v) {
  uint4 bits = as_type<uint4>(v);
  return select(ushort4((bits + 0x7fff + ((bits >> 16) & 1)) >> 16), ushort4(0x7fc0), isnan(v));
}
inline float load_h(ushort v) { return float(as_type<half>(v)); }
inline float4 load_h(ushort4 v) { return float4(as_type<half4>(v)); }
inline ushort store_h(float v) { return as_type<ushort>(half(v)); }
inline ushort4 store_h(float4 v) { return as_type<ushort4>(half4(v)); }
inline float load_f(float v) { return v; }
inline float4 load_f(float4 v) { return v; }
inline float store_f(float v) { return v; }
inline float4 store_f(float4 v) { return v; }
"""

# Each SIMD group calculates four outputs. In each block of 128 inputs, each lane multiplies four of them.
_PRODUCT: str = """
template <uint R> kernel void product(
    device ushort* out [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device const ushort* bias [[buffer(3)]],
    constant long* n [[buffer(4)]],
    constant float* factor [[buffer(5)]],
    uint part [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint inputs = uint(n[0]), outputs = uint(n[1]), first = (part * groups + group) * 4;
  if (first >= outputs) return;
  uint count = min(4u, outputs - first);
  device const ushort* row[4];
  for (uint i = 0; i < 4; i++) row[i] = w + long(first + min(i, count - 1)) * n[3];
  float4 sum[R];
  for (uint r = 0; r < R; r++) sum[r] = 0;
  uint blocks = inputs & ~127u;
  for (uint c = lane * 4; c < blocks; c += 128) {
    float4 w0 = LOAD(ushort4(*(device const packed_ushort4*)(row[0] + c)));
    float4 w1 = LOAD(ushort4(*(device const packed_ushort4*)(row[1] + c)));
    float4 w2 = LOAD(ushort4(*(device const packed_ushort4*)(row[2] + c)));
    float4 w3 = LOAD(ushort4(*(device const packed_ushort4*)(row[3] + c)));
    for (uint r = 0; r < R; r++) {
      float4 v = LOAD(ushort4(*(device const packed_ushort4*)(x + long(r) * n[2] + c)));
      sum[r] += float4(dot(w0, v), dot(w1, v), dot(w2, v), dot(w3, v));
    }
  }
  for (uint c = blocks + lane; c < inputs; c += 32)
    for (uint r = 0; r < R; r++)
      sum[r] += LOAD(x[long(r) * n[2] + c]) * float4(LOAD(row[0][c]), LOAD(row[1][c]), LOAD(row[2][c]), LOAD(row[3][c]));
  for (uint r = 0; r < R; r++) {
    float4 found = simd_sum(sum[r]);
    if (lane >= count) continue;
    float value = found[lane];
    if (n[4]) value *= factor[0];
    if (n[4] && factor[1] != 0) value += factor[1] * LOAD(bias[long(r) * n[5] + first + lane]);
    out[ulong(r) * outputs + first + lane] = STORE(value);
  }
}
""" + "\n".join(
    f'template [[host_name("product_{r}")]] kernel void product<{r}>(device ushort*, device const ushort*, '
    "device const ushort*, device const ushort*, constant long*, constant float*, uint, uint, uint, uint);"
    for r in range(1, _MAX_ROWS + 1)
)

# One thread copies up to 16 neighbours.
_COPY: str = """
typedef vec<IN, 4> four;
kernel void copy(
    device OUT* out [[buffer(0)]],
    device const IN* in [[buffer(1)]],
    constant long* n [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]) {
  long width = n[0], first = long(at.x) * 16, last = min(first + 16, width);
  long outer = long(at.z) / n[1], inner = long(at.z) % n[1];
  long to = outer * n[2] + inner * n[3] + long(at.y) * n[4], from = outer * n[6] + inner * n[7] + long(at.y) * n[8];
  if (n[5] == 1 && n[9] == 1 && last - first == 16) {
    device packed_vec<OUT, 4>* target = (device packed_vec<OUT, 4>*)(out + to + first);
    device const packed_vec<IN, 4>* source = (device const packed_vec<IN, 4>*)(in + from + first);
    for (uint i = 0; i < 4; i++) target[i] = CONVERT(four(source[i]));
    return;
  }
  for (long i = first; i < last; i++) out[to + i * n[5]] = CONVERT(in[from + i * n[9]]);
}
"""

# One threadgroup calculates the mean of one row.
_MEAN: str = """
kernel void mean(
    device TYPE* out [[buffer(0)]],
    device const TYPE* in [[buffer(1)]],
    constant long* n [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint at [[thread_position_in_threadgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[32];
  float sum = 0;
  device const TYPE* line = in + long(row) * n[1];
  for (uint i = at; i < uint(n[0]); i += 128) sum += LOAD(line[i]);
  sum = simd_sum(sum);
  if (lane == 0) parts[group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (at > 0) return;
  float total = 0;
  for (uint g = 0; g < groups; g++) total += parts[g];
  out[row] = STORE(total / float(n[0]));
}
"""


# The first kernel adds a mask to scores in place. One thread handles 16 neighbours. In the second kernel, one
# threadgroup finds out whether a row of a mask allows any key.
_ATTENTION_MASK: str = """
kernel void add_mask(
    device float* scores [[buffer(0)]],
    device const IN* mask [[buffer(1)]],
    constant long* n [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
  long row = at.y, first = long(at.x) * 16, keys = n[2];
  device float* out = scores + row * keys + first;
  device const IN* in = mask + row / n[0] / n[1] * n[3] + row / n[0] % n[1] * n[4] + row % n[0] * n[5] + first;
  if (first + 16 <= keys) {
    device packed_vec<float, 4>* target = (device packed_vec<float, 4>*)out;
    device const packed_vec<IN, 4>* source = (device const packed_vec<IN, 4>*)in;
    for (uint i = 0; i < 4; i++) target[i] = ADD4(float4(target[i]), (vec<IN, 4>(source[i])));
    return;
  }
  for (long i = 0; first + i < keys; i++) out[i] = ADD(out[i], in[i]);
}
kernel void allowed_rows(
    device uchar* out [[buffer(0)]],
    device const IN* mask [[buffer(1)]],
    constant long* n [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  device const IN* in = mask + long(row) / n[0] / n[1] * n[3] + long(row) / n[0] % n[1] * n[4] + long(row) % n[0] * n[5];
  bool any = false;
  for (long s = lane; s < n[2] && !any; s += 32) any = ALLOWED(in[s * n[6]]);
  any = simd_any(any);
  if (lane == 0) out[row] = any;
}
"""


def _compile(source: str, threads: int = _THREADS) -> Any | None:
    """Compile Metal source code.

    Args:
        source: Kernels without the header.
        threads: Largest size of a threadgroup.

    Returns:
        Compiled library, or ``None`` if this PyTorch or this device cannot run the kernels.
    """
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if compile_shader is None:
        return None
    try:
        library = compile_shader(_HEADER + source)
        for name in dir(library):
            kernel = getattr(library, name)
            if hasattr(kernel, "thread_execution_width") and (
                kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < threads
            ):
                return None
    except Exception as exc:
        logger.warning("The Metal kernels for small operations are not available: %s", exc)
        return None
    return library


@functools.cache
def _product_library(dtype: torch.dtype) -> Any | None:
    """Compile the matrix product once for a type.

    Args:
        dtype: Type of both matrices and the result.

    Returns:
        Compiled library, or ``None`` if it is not available.
    """
    name = _TYPES[dtype][1]
    return _compile(_PRODUCT.replace("LOAD", f"load_{name}").replace("STORE", f"store_{name}"))


@functools.cache
def _copy_library(source: torch.dtype, target: torch.dtype) -> Any | None:
    """Compile the copy once for a pair of types.

    Args:
        source: Type of the source.
        target: Type of the result.

    Returns:
        Compiled library, or ``None`` if it is not available or if it does not support the types.
    """
    if source == target:
        raw = None if source.is_complex else _RAW_TYPES.get(source.itemsize)
        if raw is None:
            return None
        return _compile(_COPY.replace("OUT", raw).replace("IN", raw).replace("CONVERT", ""), _COPY_THREADS)
    if source not in _TYPES or target not in _TYPES:
        return None
    (from_type, load), (to_type, store) = _TYPES[source], _TYPES[target]
    convert = f"#define CONVERT(value) store_{store}(load_{load}(value))\n"
    return _compile(convert + _COPY.replace("OUT", to_type).replace("IN", from_type), _COPY_THREADS)


@functools.cache
def _mean_library(dtype: torch.dtype) -> Any | None:
    """Compile the mean once for a type.

    Args:
        dtype: Type of the tensor and the result.

    Returns:
        Compiled library, or ``None`` if it is not available.
    """
    kind, name = _TYPES[dtype]
    return _compile(_MEAN.replace("TYPE", kind).replace("LOAD", f"load_{name}").replace("STORE", f"store_{name}"))


@functools.cache
def _mask_library(dtype: torch.dtype) -> Any | None:
    """Compile the kernels for attention masks once for a type.

    Args:
        dtype: Type of the mask.

    Returns:
        Compiled library, or ``None`` if it is not available or if it does not support the type.
    """
    if dtype == torch.bool:
        rules = """
#define ADD4(score, value) select(float4(-INFINITY), score, bool4(value))
#define ADD(score, value) ((value) ? (score) : -INFINITY)
#define ALLOWED(value) ((value) != 0)
"""
        return _compile(rules + _ATTENTION_MASK.replace("IN*", "uchar*").replace("<IN,", "<uchar,"))
    if dtype not in _TYPES:
        return None
    kind, name = _TYPES[dtype]
    rules = f"""
#define ADD4(score, value) ((score) + load_{name}(value))
#define ADD(score, value) ((score) + load_{name}(value))
#define ALLOWED(value) (load_{name}(value) != -INFINITY)
"""
    return _compile(rules + _ATTENTION_MASK.replace("IN*", f"{kind}*").replace("<IN,", f"<{kind},"))


def _mask_layout(mask: torch.Tensor) -> list[int]:
    """Return the sizes and strides of a mask for the kernels.

    Args:
        mask: Mask with at most four dimensions.

    Returns:
        Queries, heads, keys, and the strides of the four dimensions.
    """
    missing = 4 - mask.ndim
    sizes, steps = [1] * missing + list(mask.shape), [0] * missing + list(mask.stride())
    return [sizes[2], sizes[1], sizes[3], *steps]


def metal_add_mask(scores: torch.Tensor, mask: torch.Tensor) -> bool:
    """Add an attention mask to scores in place. A key that is not allowed gets the score ``-inf``.

    Args:
        scores: Contiguous scores ``[..., L, S]`` in ``float32``.
        mask: Boolean or additive mask that broadcasts to the scores.

    Returns:
        Whether the kernel supports these tensors. If not, the scores do not change.
    """
    if scores.device.type != Backend.MPS or mask.device.type != Backend.MPS or scores.dtype != torch.float32:
        return False
    if not 2 <= scores.ndim <= 4 or scores.numel() == 0 or not scores.is_contiguous() or mask.ndim > scores.ndim:
        return False
    keys = scores.shape[-1]
    if mask.ndim == 0 or mask.shape[-1] != keys or (keys > 1 and mask.stride(-1) != 1):
        return False
    library = _mask_library(mask.dtype)
    if library is None:
        return False
    parts = (keys + 15) // 16
    wide = min(parts, _THREADS)
    rows = scores.numel() // keys
    library.add_mask(
        scores, mask, _mask_layout(mask.expand(scores.shape)), threads=(parts, rows), group_size=(wide, min(rows, _THREADS // wide))
    )
    return True


def metal_allowed_rows(mask: torch.Tensor) -> torch.Tensor | None:
    """Tell for each query if an attention mask allows any key.

    PyTorch compiles a graph for each new number of keys, and a decode step always has a new number.

    Args:
        mask: Boolean or additive mask ``[..., L, S]``.

    Returns:
        Boolean tensor ``[..., L, 1]``, or ``None`` if the kernel does not support the mask.
    """
    if mask.device.type != Backend.MPS or not 1 <= mask.ndim <= 4 or mask.numel() == 0:
        return None
    library = _mask_library(mask.dtype)
    if library is None:
        return None
    out = torch.empty((*mask.shape[:-1], 1), dtype=torch.bool, device=mask.device)
    library.allowed_rows(out, mask, _mask_layout(mask), threads=(out.numel() * 32,), group_size=(32,))
    return out


def metal_product(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None, *, beta: float = 1, alpha: float = 1
) -> torch.Tensor | None:
    """Calculate ``a @ b``, or ``beta * bias + alpha * (a @ b)``, for few rows of ``a``.

    Args:
        a: Left matrix with at most 12 rows.
        b: Right matrix. The numbers of each output must be contiguous, as in a ``Linear`` layer.
        bias: Optional tensor that broadcasts to the result.
        beta: Factor of the bias.
        alpha: Factor of the product. It has no effect without a bias.

    Returns:
        The product, or ``None`` if the kernel does not support these tensors.
    """
    if (
        a.device.type != Backend.MPS
        or b.device.type != Backend.MPS
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16)
        or not a.ndim == b.ndim == 2
        or not 0 < a.shape[0] <= _MAX_ROWS
        or a.shape[1] != b.shape[0]
        or 0 in b.shape
        or b.stride(0) != 1
        or (a.stride(1) != 1 and a.shape[1] > 1)
    ):
        return None
    rows, inputs, outputs = a.shape[0], a.shape[1], b.shape[1]
    extra, step = a, 0
    if bias is not None:
        if bias.device != a.device or bias.dtype != a.dtype or bias.shape not in ((outputs,), (1, outputs), (rows, outputs)):
            return None
        if bias.stride(-1) != 1 and outputs > 1:
            return None
        extra, step = bias, bias.stride(0) if bias.ndim == 2 and bias.shape[0] > 1 else 0
    library = _product_library(a.dtype)
    if library is None:
        return None
    out = torch.empty(rows, outputs, dtype=a.dtype, device=a.device)
    per_group = 4 * (_THREADS // 32)
    getattr(library, f"product_{rows}")(
        out,
        a,
        b,
        extra,
        [inputs, outputs, a.stride(0), b.stride(1), int(bias is not None), step],
        [float(alpha), float(beta)],
        threads=((outputs + per_group - 1) // per_group * _THREADS,),
        group_size=(_THREADS,),
    )
    return out


def _joined_dims(shape: Sequence[int], *strides: Sequence[int]) -> tuple[list[int], list[list[int]]] | None:
    """Join neighbouring dimensions, and fill the shape up to four dimensions.

    Args:
        shape: Shape of the copy.
        *strides: Strides of each tensor.

    Returns:
        Four sizes and four strides for each tensor, or ``None`` if more than four dimensions are left.
    """
    sizes: list[int] = []
    steps: list[list[int]] = [[] for _ in strides]
    for dim, size in enumerate(shape):
        if size == 1:
            continue
        if sizes and all(found[-1] == size * stride[dim] for found, stride in zip(steps, strides, strict=True)):
            sizes[-1] *= size
            for found, stride in zip(steps, strides, strict=True):
                found[-1] = stride[dim]
            continue
        sizes.append(size)
        for found, stride in zip(steps, strides, strict=True):
            found.append(stride[dim])
    if len(sizes) > _MAX_COPY_DIMS:
        return None
    missing = _MAX_COPY_DIMS - len(sizes)
    return [1] * missing + sizes, [[0] * missing + found for found in steps]


def _copy_into(out: torch.Tensor, x: torch.Tensor) -> bool:
    """Copy a tensor into another one, which can have another floating-point type.

    Args:
        out: Target of the shape of ``x``. The two tensors must not share memory.
        x: Source, which can be a view.

    Returns:
        Whether the kernel supports these tensors.
    """
    dims = _joined_dims(x.shape, out.stride(), x.stride())
    library = _copy_library(x.dtype, out.dtype) if dims is not None else None
    if dims is None or library is None:
        return False
    sizes, (to, start) = dims
    threads = ((sizes[3] + 15) // 16, sizes[2], sizes[0] * sizes[1])
    # A threadgroup covers several rows, because a narrow row would leave most of its threads without work.
    wide = min(threads[0], _COPY_THREADS)
    high = min(threads[1], _COPY_THREADS // wide)
    group = (wide, high, min(threads[2], _COPY_THREADS // (wide * high)))
    library.copy(out, x, [sizes[3], sizes[1], *to, *start], threads=threads, group_size=group)
    return True


def metal_copy(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
    """Copy a tensor into new, contiguous memory.

    Args:
        x: Source, which can be a view.
        dtype: Type of the result.

    Returns:
        The copy, or ``None`` if the kernel does not support this tensor.
    """
    if x.device.type != Backend.MPS or not 0 < x.numel() <= _MAX_COPY or x.is_conj() or x.is_neg():
        return None
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    return out if _copy_into(out, x) else None


def metal_cat(parts: Sequence[torch.Tensor], dim: int) -> torch.Tensor | None:
    """Join tensors along one dimension.

    ``torch.cat`` compiles a new graph for each new shape. A growing cache has a new shape in each step.

    Args:
        parts: Tensors of one type.
        dim: Dimension that grows.

    Returns:
        The joined tensor, or ``None`` if the kernel does not support these tensors.
    """
    if not parts or any(p.device.type != Backend.MPS or p.dtype != parts[0].dtype or p.ndim != parts[0].ndim for p in parts):
        return None
    first = parts[0]
    if first.ndim == 0 or first.dtype.is_complex or first.element_size() not in _RAW_TYPES:
        return None
    dim %= first.ndim
    shape = list(first.shape)
    if any(p.shape[d] != shape[d] for p in parts for d in range(first.ndim) if d != dim):
        return None
    shape[dim] = sum(p.shape[dim] for p in parts)
    if math.prod(shape) > _MAX_CAT:
        return None
    out = torch.empty(shape, dtype=first.dtype, device=first.device)
    start = 0
    for part in parts:
        size = part.shape[dim]
        if part.numel() > 0 and not _copy_into(out.narrow(dim, start, size), part):
            return None
        start += size
    return out


def join_tensors(parts: Sequence[torch.Tensor], dim: int) -> torch.Tensor:
    """Join tensors along one dimension with the best kernel for their device.

    Args:
        parts: Tensors on one device.
        dim: Dimension that grows.

    Returns:
        Contiguous tensor with its own memory.
    """
    joined = metal_cat(parts, dim)
    return joined if joined is not None else torch.cat(list(parts), dim=dim).contiguous()


def metal_mean(x: torch.Tensor, *, keepdim: bool) -> torch.Tensor | None:
    """Calculate the mean over the last dimension.

    Args:
        x: Floating-point tensor.
        keepdim: Whether the result keeps the last dimension.

    Returns:
        The mean, or ``None`` if the kernel does not support this tensor.
    """
    if x.device.type != Backend.MPS or x.dtype not in _TYPES or x.ndim == 0 or x.numel() == 0 or not x.is_contiguous():
        return None
    if x.shape[-1] > _MAX_MEAN_WIDTH or x.numel() // x.shape[-1] > _MAX_MEAN_ROWS:
        return None
    library = _mean_library(x.dtype)
    if library is None:
        return None
    width = x.shape[-1]
    rows = x.numel() // width
    out = torch.empty((*x.shape[:-1], 1) if keepdim else x.shape[:-1], dtype=x.dtype, device=x.device)
    library.mean(out, x, [width, width], threads=(rows * _THREADS,), group_size=(_THREADS,))
    return out


__all__ = ["join_tensors", "metal_add_mask", "metal_allowed_rows", "metal_cat", "metal_copy", "metal_mean", "metal_product"]
