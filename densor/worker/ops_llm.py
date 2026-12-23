"""LLM worker op executors (SDPA, loss, optimizer, scaled_mm, conv/FP8)."""

from __future__ import annotations

import math
from typing import Any

import torch

from ..enums import (
    Backend,
    RpcCommand,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
    dtype_to_name,
    name_to_dtype,
    pack_tensor,
    unpack_tensor,
)
from .core import _WorkerCore
from .hardware import (
    _is_oom_error,
)
from .matmul import matrix_product
from .metal_attention import metal_attention
from .metal_ops import metal_add_mask, metal_allowed_rows
from .store import (
    TierMoveStats,
)

logger = get_logger(__name__)

# MPS uses another kernel for at most this number of queries and at least this number of keys.
_MPS_VECTOR_QUERIES: int = 8
_MPS_VECTOR_KEYS: int = 1024
# With shared keys, PyTorch needs a copy of the keys. For at most this number of queries, other ways are faster.
_MPS_SHARED_QUERIES: int = 16
# PyTorch has its fast kernel for few queries only for these widths of a head.
_MPS_VECTOR_WIDTHS: tuple[int, ...] = (64, 96, 128)
# Largest number of attention scores that are in memory at one time (0.5 GB in ``float32``).
_MATMUL_SCORES: int = 1 << 27
# With 32-bit numbers, the general kernel of CUDA with shared keys is faster than a copy of the keys for few queries.
_CUDA_SHARED_QUERIES: int = 64
# Random numbers for dropout that are in memory at one time.
_DROPOUT_PART: int = 1 << 22


def _zero_without_keys(rows: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Return zeros for each query without any allowed key.

    Softmax gives NaN for such a query. PyTorch on CPU and CUDA gives zeros, and a batch with padding depends
    on it: one NaN for a padding token would reach all other tokens in the next layer. The function reads only
    the mask, because it is much smaller than the scores of all heads.

    Args:
        rows: Attention output or weights ``[..., L, N]``.
        mask: Boolean or additive attention mask ``[..., L, S]``, or ``None``.

    Returns:
        ``rows``, or a copy with the zeros.
    """
    if mask is None:
        return rows
    allowed = metal_allowed_rows(mask)
    if allowed is None:
        allowed = (mask if mask.dtype == torch.bool else mask != float("-inf")).any(dim=-1, keepdim=True)
    return rows.masked_fill(~allowed, 0.0)


def attention_with_matmul(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Calculate scaled dot-product attention with matrix products.

    The scores have 32 bits, because rounded or too large scores change the result of softmax. The general
    attention kernel of PyTorch on MPS rounds them to the type of the inputs. *Example:* a ``bfloat16``
    score near 100 is a multiple of 0.5, and an error of 0.25 in one score changes its weight by 28%.

    PyTorch 2.8 on MPS can also return NaN or wrong values for few queries and 1024 or more keys, in the
    types with 16 bits. This is the decode step of a language model with a long sequence.

    A long prompt runs in parts, so the scores of all queries are never in memory together. With
    ``is_causal``, a part does not read the keys after its last query.

    Args:
        q: Query tensor ``[..., H, L, D]``.
        k: Key tensor ``[..., H or fewer, S, D]``. With fewer heads, several query heads share one.
        v: Value tensor with the heads of ``k``.
        mask: Optional additive or boolean attention mask.
        is_causal: Whether query ``i`` uses only the keys up to ``i``.
        scale: Optional factor for the scores.

    Returns:
        Attention output ``[..., H, L, D]``.

    Raises:
        ValueError: If the number of key heads does not divide the number of query heads.
    """
    total, keys = q.shape[-2], k.shape[-2]
    rows = max(1, _MATMUL_SCORES // max(1, math.prod(q.shape[:-2]) * keys))
    if total > rows:
        parts: list[torch.Tensor] = []
        for start in range(0, total, rows):
            size = min(rows, total - start)
            seen = min(keys, start + size) if is_causal else keys
            part = mask
            if is_causal:
                part = torch.ones(size, seen, dtype=torch.bool, device=q.device).tril(start)
            elif mask is not None and mask.ndim >= 2 and mask.shape[-2] == total:
                part = mask.narrow(-2, start, size)
            parts.append(attention_with_matmul(q.narrow(-2, start, size), *(t.narrow(-2, 0, seen) for t in (k, v)), part, scale=scale))
        return torch.cat(parts, dim=-2)
    # Other numbers of heads broadcast, as in PyTorch.
    shared = min(q.ndim, k.ndim, v.ndim) >= 3 and k.shape[-3] == v.shape[-3] and q.shape[-3] not in (1, k.shape[-3])
    if shared:
        heads, groups, count = q.shape[-3], k.shape[-3], q.shape[-2]
        if heads % groups:
            raise ValueError(f"{heads} query heads cannot share {groups} key heads")
        # All query heads of one key head become one head with more queries, so no key is copied.
        joined = heads // groups * count
        q = q.reshape(*q.shape[:-3], groups, joined, q.shape[-1])
    factor = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    given = mask
    scores = torch.matmul(q.float() * factor, k.float().transpose(-2, -1))
    if shared:
        scores = scores.reshape(*scores.shape[:-3], heads, count, scores.shape[-1])
    if is_causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    if mask is not None and not metal_add_mask(scores, mask):
        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
    weights = torch.softmax(scores, dim=-1).to(v.dtype)
    if not shared:
        return _zero_without_keys(torch.matmul(weights, v), given)
    found = torch.matmul(weights.reshape(*weights.shape[:-3], groups, joined, weights.shape[-1]), v)
    return _zero_without_keys(found.reshape(*found.shape[:-3], heads, count, found.shape[-1]), given)


def _attention_weights(
    q: torch.Tensor, k: torch.Tensor, mask: torch.Tensor | None, *, is_causal: bool, scale: float
) -> torch.Tensor:
    """Return the weight of each key for each query, before dropout.

    Args:
        q: Query tensor in ``float32``.
        k: Key tensor in ``float32`` with the heads of ``q``.
        mask: Optional additive or boolean attention mask.
        is_causal: Whether query ``i`` uses only the keys up to ``i``.
        scale: Factor for the scores.

    Returns:
        Weights ``[..., H, L, S]`` with a sum of 1 for each query, or 0 for a query without any allowed key.
    """
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        causal = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
    elif mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask.to(device=q.device), float("-inf"))
        else:
            scores = scores + mask.to(device=q.device, dtype=torch.float32)
    return _zero_without_keys(torch.softmax(scores, dim=-1), None if mask is None else mask.to(device=q.device))


def _dropout_mask(
    shape: torch.Size, dropout_p: float, seed: int | None, *, worker: torch.device, target: torch.device
) -> torch.Tensor:
    """Return 1 for each attention weight that dropout keeps, and 0 for the others.

    The forward step and the backward step call this function with one seed, so they get one mask. The
    random numbers come from the device of the worker also when a step runs on the CPU, because each type
    of device has other numbers for one seed.

    Args:
        shape: Shape of the attention weights.
        dropout_p: Probability to drop a weight.
        seed: Optional seed. Without it, each call gives another mask.
        worker: Device of the worker.
        target: Device for the result.

    Returns:
        Mask in ``float32``.
    """
    keep = torch.empty(shape, dtype=torch.float32, device=target)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=worker)
        generator.manual_seed(int(seed))
    # Small parts keep the additional memory small on a full device.
    for part in keep.view(-1).split(_DROPOUT_PART):
        part.copy_(torch.rand(part.shape, generator=generator, device=worker) >= dropout_p)
    return keep


def _with_normal_strides(tensor: torch.Tensor) -> torch.Tensor:
    """Return a tensor with the strides of a new tensor of this shape, with a copy only if it is needed.

    Attention of PyTorch 2.8 on MPS reads wrong numbers from some other layouts. ``contiguous`` alone is
    not enough, because it ignores the stride of a dimension of size 1.

    Args:
        tensor: Any tensor.

    Returns:
        Tensor with the same values.
    """
    return tensor.contiguous().view(tensor.shape)


def _has_gaps(tensor: torch.Tensor) -> bool:
    """Tell if the numbers of a tensor do not fill one block of memory, as in a slice or an expanded tensor.

    Args:
        tensor: Any tensor.

    Returns:
        ``True`` for a layout with gaps or with shared numbers.
    """
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    return span != tensor.numel()


def prepare_for_mps_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, scale: float | None, enable_gqa: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Change the inputs so that the attention kernels of PyTorch 2.8 on MPS give the right values.

    Without an error, these kernels ignore a batch size that differs between the inputs, some strides,
    and a ``scale`` that differs from an earlier call with the same shapes.

    Args:
        q: Query tensor.
        k: Key tensor.
        v: Value tensor.
        scale: Optional factor for the scores. It moves into the queries.
        enable_gqa: Whether query heads can share key heads.

    Returns:
        Queries, keys, and values for a call without ``scale``.
    """
    own = 3 if enable_gqa and min(q.ndim, k.ndim, v.ndim) >= 3 else 2
    if not q.shape[:-own] == k.shape[:-own] == v.shape[:-own]:
        batch = torch.broadcast_shapes(*(t.shape[:-own] for t in (q, k, v)))
        q, k, v = (t.expand(*batch, *t.shape[-own:]) for t in (q, k, v))
    # The kernel for many queries also reads a transposed tensor correctly, so a prompt needs no copy.
    few = q.shape[-2] <= _MPS_VECTOR_QUERIES
    q, k, v = (_with_normal_strides(t) if few or _has_gaps(t) else t for t in (q, k, v))
    factor = 1.0 if scale is None else scale * math.sqrt(q.shape[-1])
    if not math.isclose(factor, 1.0, rel_tol=1e-6):
        q = (q.float() * factor).to(q.dtype)
    return q, k, v


def _copies_are_faster(q: torch.Tensor, mask: torch.Tensor | None) -> bool:
    """Tell if PyTorch attention is faster with a copy of each shared key head.

    The fast kernels of PyTorch do not support shared heads in all cases, and its general kernel can cost
    more than the copies.

    Args:
        q: Query tensor.
        mask: Optional attention mask.

    Returns:
        Whether the worker must repeat the key and value heads.
    """
    if q.device.type == Backend.CPU:
        return q.dtype == torch.float32
    if q.device.type != Backend.CUDA:
        return False
    if q.dtype in (torch.float16, torch.bfloat16):
        return mask is not None
    return q.shape[-2] > _CUDA_SHARED_QUERIES


def attention_with_joined_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run the PyTorch kernel for query heads that share key heads, without copies of the keys.

    All query heads of one key head become one head with more queries. *Example:* 28 query heads with
    one query and 4 key heads become 4 heads with 7 queries.

    Args:
        q: Query tensor ``[..., H, L, D]``.
        k: Key tensor ``[..., G, S, D]``. ``G`` divides ``H``.
        v: Value tensor with the heads of ``k``.
        mask: Optional additive or boolean attention mask.
        is_causal: Whether query ``i`` uses only the keys up to ``i``.

    Returns:
        Attention output ``[..., H, L, D]``.
    """
    heads, groups, count, keys = q.shape[-3], k.shape[-3], q.shape[-2], k.shape[-2]
    joined = heads // groups * count
    if is_causal:
        mask = torch.ones(count, keys, dtype=torch.bool, device=q.device).tril()
    if mask is not None:
        mask = mask.expand(*mask.shape[:-3], heads, count, keys)
        mask = mask.reshape(*mask.shape[:-3], groups, joined, keys)
    found = torch.nn.functional.scaled_dot_product_attention(
        _with_normal_strides(q.reshape(*q.shape[:-3], groups, joined, q.shape[-1])),
        _with_normal_strides(k),
        _with_normal_strides(v),
        attn_mask=mask,
    )
    return found.reshape(*found.shape[:-3], heads, count, found.shape[-1])


def _own_mps_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> torch.Tensor | None:
    """Run attention on MPS without the kernels of PyTorch where these are slower or not exact.

    Args:
        q: Query tensor.
        k: Key tensor.
        v: Value tensor.
        mask: Optional additive or boolean attention mask.
        is_causal: Whether query ``i`` uses only the keys up to ``i``.
        scale: Optional factor for the scores.
        enable_gqa: Whether query heads can share key heads.

    Returns:
        Attention output, or ``None`` if the kernel of PyTorch is the better way.
    """
    many_keys = q.shape[-2] <= _MPS_VECTOR_QUERIES and k.shape[-2] >= _MPS_VECTOR_KEYS
    share = q.shape[-3] // k.shape[-3] if enable_gqa and min(q.ndim, k.ndim) >= 3 else 1
    # The kernels of PyTorch need a copy of shared keys for more than eight joined queries.
    copies = share > 1 and _MPS_VECTOR_QUERIES < share * q.shape[-2] and q.shape[-2] <= _MPS_SHARED_QUERIES
    # With 16-bit inputs, only the fast kernel of PyTorch has exact scores. It has these conditions.
    rounds = q.dtype in (torch.float16, torch.bfloat16) and (
        mask is not None
        or is_causal
        or share * q.shape[-2] > min(_MPS_VECTOR_QUERIES, k.shape[-2])
        or q.shape[-1] not in _MPS_VECTOR_WIDTHS
    )
    if (many_keys or copies or rounds) and q.shape[-2] <= _MPS_SHARED_QUERIES:
        # A large value of a mask in 32 bits can be infinite in 16 bits.
        bias = mask if mask is None or mask.dtype in (torch.bool, q.dtype) else mask.float()
        if is_causal:
            bias = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device).tril()
        found = metal_attention(q, k, v, bias, scale=scale)
        if found is not None:
            return found
    # The kernel of PyTorch gives a result with the width of the queries.
    if many_keys or copies or rounds or v.shape[-1] != q.shape[-1]:
        return attention_with_matmul(q, k, v, mask, is_causal=is_causal, scale=scale)
    return None


class _WorkerLlmOpsMixin(_WorkerCore):
    """Attention, loss, optimizer, FP8, and convolution op executors."""

    def _run_sdpa_bwd_math(
        self,
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        need_q: bool,
        need_k: bool,
        need_v: bool,
        seed: int | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute SDPA gradients analytically without entering PyTorch's autograd engine.

        Using explicit tensor operations inside ``torch.no_grad()`` avoids re-entering
        PyTorch's C++ autograd engine on worker threads when running in-process tests.

        Args:
            grad_out: Upstream gradient tensor matching SDPA output shape.
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            mask: Optional boolean or additive attention mask.
            dropout_p: Attention dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scale factor.
            enable_gqa: Grouped-query attention flag.
            need_q: Whether to compute ``dq``.
            need_k: Whether to compute ``dk``.
            need_v: Whether to compute ``dv``.
            seed: Optional RNG seed matching forward dropout.

        Returns:
            Tuple of ``(dq, dk, dv)``.
        """
        with torch.no_grad():
            hq = int(q.shape[-3])
            hkv = int(k.shape[-3])
            rep = hq // hkv if (enable_gqa and hq != hkv) else 1
            k_use = k.repeat_interleave(rep, dim=-3) if rep > 1 else k
            v_use = v.repeat_interleave(rep, dim=-3) if rep > 1 else v

            scale_f = float(scale) if scale is not None else (1.0 / math.sqrt(float(q.shape[-1])))
            q_f = q.float()
            k_f = k_use.float()
            v_f = v_use.float()
            go_f = grad_out.float()

            probs = _attention_weights(q_f, k_f, mask, is_causal=is_causal, scale=scale_f)
            drop_mask: torch.Tensor | None = None
            if dropout_p > 0.0:
                drop_mask = _dropout_mask(probs.shape, dropout_p, seed, worker=self.device, target=q.device)
                probs_drop = probs * (drop_mask / (1.0 - dropout_p))
            else:
                probs_drop = probs

            dv_rep = torch.matmul(probs_drop.transpose(-2, -1), go_f) if need_v else None
            dq: torch.Tensor | None = None
            dk_rep: torch.Tensor | None = None
            if need_q or need_k:
                dprobs_drop = torch.matmul(go_f, v_f.transpose(-2, -1))
                dprobs = dprobs_drop * (drop_mask / (1.0 - dropout_p)) if drop_mask is not None else dprobs_drop
                dscores = probs * (dprobs - (dprobs * probs).sum(dim=-1, keepdim=True))
                if need_q:
                    dq = (torch.matmul(dscores, k_f) * scale_f).to(dtype=q.dtype)
                if need_k:
                    dk_rep = (torch.matmul(dscores.transpose(-2, -1), q_f) * scale_f).to(dtype=k.dtype)

            def _collapse_gqa(t_rep: torch.Tensor | None, target_dt: torch.dtype) -> torch.Tensor | None:
                """Sum repeated GQA heads back down to ``hkv`` heads."""
                if t_rep is None:
                    return None
                if rep > 1:
                    prefix = t_rep.shape[:-3]
                    tail = t_rep.shape[-2:]
                    return t_rep.view(*prefix, hkv, rep, *tail).sum(dim=-3).to(dtype=target_dt)
                return t_rep.to(dtype=target_dt)

            dk = _collapse_gqa(dk_rep, k.dtype)
            dv = _collapse_gqa(dv_rep, v.dtype)
            return dq, dk, dv


    def _run_sdpa_core(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        seed: int | None,
    ) -> torch.Tensor:
        """Run scaled dot-product attention on a worker device with reproducible seeded dropout.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            mask: Optional additive or boolean attention mask.
            dropout_p: Dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scaling factor.
            enable_gqa: Whether grouped-query attention broadcasting is enabled.
            seed: Optional RNG seed used to synchronize forward/backward dropout masks.

        Returns:
            Attention output tensor.
        """
        def _invoke() -> torch.Tensor:
            """Invoke SDPA with a ``repeat_interleave`` GQA fallback if unsupported."""
            queries, keys, values, additive, factor = q, k, v, mask, scale
            if q.device.type == Backend.MPS:
                queries, keys, values = prepare_for_mps_attention(q, k, v, scale=scale, enable_gqa=enable_gqa)
                factor = None
                if mask is not None and mask.dtype != torch.bool:
                    # The kernel stops the process if the mask has another type than the queries.
                    additive = mask
                    if mask.dtype != q.dtype:
                        # A finite value stays finite, because a query without a finite score gives NaN.
                        limit = torch.finfo(q.dtype).max
                        additive = torch.where(mask.isinf(), mask, mask.clamp(-limit, limit)).to(q.dtype)
            shares = enable_gqa and queries.ndim >= 3 and queries.shape[-3] != keys.shape[-3]
            copy_heads = shares and _copies_are_faster(queries, additive)
            try:
                # More joined queries would use another kernel, which is less exact in 16 bits.
                if q.device.type == Backend.MPS and shares and dropout_p == 0.0:
                    share, rest = divmod(queries.shape[-3], keys.shape[-3])
                    if rest == 0 and share * queries.shape[-2] <= _MPS_VECTOR_QUERIES:
                        return attention_with_joined_heads(queries, keys, values, additive, is_causal=is_causal)
                if not copy_heads:
                    return torch.nn.functional.scaled_dot_product_attention(
                        queries,
                        keys,
                        values,
                        attn_mask=additive,
                        dropout_p=dropout_p,
                        is_causal=is_causal,
                        scale=factor,
                        enable_gqa=enable_gqa,
                    )
            except (NotImplementedError, RuntimeError):
                if not shares:
                    raise
            if queries.shape[-3] % keys.shape[-3]:
                raise ValueError(f"{queries.shape[-3]} query heads cannot share {keys.shape[-3]} key heads")
            copies = queries.shape[-3] // keys.shape[-3]
            return torch.nn.functional.scaled_dot_product_attention(
                queries,
                keys.repeat_interleave(copies, dim=-3),
                values.repeat_interleave(copies, dim=-3),
                attn_mask=additive,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=factor,
            )

        if dropout_p > 0.0 and seed is not None:
            # The backward step makes the same mask again. The kernels of PyTorch do not tell which mask they use.
            if mask is not None and (is_causal or not (mask.dtype == torch.bool or mask.is_floating_point())):
                raise ValueError("Attention needs a boolean or floating-point mask, and no mask with is_causal")
            with torch.no_grad():
                share = q.shape[-3] // k.shape[-3] if enable_gqa and min(q.ndim, k.ndim) >= 3 else 1
                k_all, v_all = (t.repeat_interleave(share, dim=-3) if share > 1 else t for t in (k, v))
                factor = float(scale) if scale is not None else 1.0 / math.sqrt(float(q.shape[-1]))
                probs = _attention_weights(q.float(), k_all.float(), mask, is_causal=is_causal, scale=factor)
                keep = _dropout_mask(probs.shape, dropout_p, seed, worker=self.device, target=q.device)
                return torch.matmul(probs * (keep / (1.0 - dropout_p)), v_all.float()).to(q.dtype)
        if q.device.type != Backend.MPS:
            return _invoke()
        if mask is not None and (is_causal or not (mask.dtype == torch.bool or mask.is_floating_point())):
            raise ValueError("Attention needs a boolean or floating-point mask, and no mask with is_causal")
        if enable_gqa and min(q.ndim, k.ndim) >= 3 and (k.shape[-3] == 0 or q.shape[-3] % k.shape[-3]):
            # The kernel of PyTorch stops the process.
            raise ValueError(f"{q.shape[-3]} query heads cannot share {k.shape[-3]} key heads")
        if q.numel() == 0 or k.shape[-2] == 0:
            return q.new_zeros(*q.shape[:-1], v.shape[-1])
        found = _own_mps_attention(q, k, v, mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa) if dropout_p == 0.0 else None
        return found if found is not None else _zero_without_keys(_invoke(), mask)

    def _handle_attention_loss_opt_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle SDPA, BMM, MM_PARTIAL, NLLLoss, and Fused AdamW RPC commands.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.SDPA_FWD:
            q_id = int(req["q_id"])
            k_id = int(req["k_id"])
            v_id = int(req["v_id"])
            mask_id = req.get("mask_id")
            out_id = int(req["out_id"])
            protect = {q_id, k_id, v_id} | ({int(mask_id)} if mask_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_sdpa_fwd(*, cpu_only: bool) -> torch.Tensor:
                q = self._shard_for_exec(q_id, req.get("q_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else q.device
                k = self._shard_for_exec(k_id, req.get("k_view"), target_dev=comp_dev, cpu_only=cpu_only)
                v = self._shard_for_exec(v_id, req.get("v_view"), target_dev=comp_dev, cpu_only=cpu_only)
                if mask_id is not None:
                    mask: torch.Tensor | None = self._shard_for_exec(
                        int(mask_id), req.get("mask_view"), target_dev=comp_dev, cpu_only=cpu_only
                    )
                else:
                    mask, _ = self._unpack_payload_part(
                        payload, 0, int(req.get("mask_nbytes", 0)), req.get("mask_shape"), req.get("mask_dtype"), comp_dev
                    )
                return self._run_sdpa_core(
                    q,
                    k,
                    v,
                    mask,
                    dropout_p=float(req.get("dropout_p", 0.0)),
                    is_causal=bool(req.get("is_causal", False)),
                    scale=float(req["scale"]) if req.get("scale") is not None else None,
                    enable_gqa=bool(req.get("enable_gqa", False)),
                    seed=req.get("seed"),
                )

            q_mat = self._materialize_view(self.shards[q_id], req.get("q_view"))
            est_out_bytes = self._nbytes(q_mat)
            if any_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                out = _exec_sdpa_fwd(cpu_only=True)
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=q_id,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_sdpa_fwd(cpu_only=False),
                    protect=protect | {out_id},
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(out_id, out, req, src_sid=q_id, protect=protect, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_sdpa_fwd(cpu_only=True)
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=q_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.SDPA_BWD:
            sdpa_grad_id = int(req["grad_id"])
            q_id = int(req["q_id"])
            k_id = int(req["k_id"])
            v_id = int(req["v_id"])
            mask_id = req.get("mask_id")
            dq_id = req.get("dq_id")
            dk_id = req.get("dk_id")
            dv_id = req.get("dv_id")
            protect = {sdpa_grad_id, q_id, k_id, v_id} | ({int(mask_id)} if mask_id is not None else set())
            out_protect = set(protect)
            for oid in (dq_id, dk_id, dv_id):
                if oid is not None:
                    out_protect.add(int(oid))
            stats = self._ensure_many_locked(sorted(protect), out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            need_q = bool(req.get("need_q", True))
            need_k = bool(req.get("need_k", True))
            need_v = bool(req.get("need_v", True))

            def _exec_sdpa_bwd(
                *, cpu_only: bool
            ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                q0 = self._shard_for_exec(q_id, req.get("q_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else q0.device
                grad_out = self._shard_for_exec(sdpa_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                k0 = self._shard_for_exec(k_id, req.get("k_view"), target_dev=comp_dev, cpu_only=cpu_only)
                v0 = self._shard_for_exec(v_id, req.get("v_view"), target_dev=comp_dev, cpu_only=cpu_only)
                if mask_id is not None:
                    mask_t: torch.Tensor | None = self._shard_for_exec(
                        int(mask_id), req.get("mask_view"), target_dev=comp_dev, cpu_only=cpu_only
                    )
                else:
                    mask_t, _ = self._unpack_payload_part(
                        payload, 0, int(req.get("mask_nbytes", 0)), req.get("mask_shape"), req.get("mask_dtype"), comp_dev
                    )
                return self._run_sdpa_bwd_math(
                    grad_out,
                    q0,
                    k0,
                    v0,
                    mask_t,
                    dropout_p=float(req.get("dropout_p", 0.0)),
                    is_causal=bool(req.get("is_causal", False)),
                    scale=float(req["scale"]) if req.get("scale") is not None else None,
                    enable_gqa=bool(req.get("enable_gqa", False)),
                    need_q=need_q,
                    need_k=need_k,
                    need_v=need_v,
                    seed=req.get("seed"),
                )

            if any_host:
                dq, dk, dv = _exec_sdpa_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (dq, dk, dv), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_sdpa_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        dq, dk, dv = _exec_sdpa_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise

            for grad_t, gid_raw, src_id in ((dq, dq_id, q_id), (dk, dk_id, k_id), (dv, dv_id, v_id)):
                if grad_t is not None and gid_raw is not None:
                    gid = int(gid_raw)
                    g_host = (
                        keep_host
                        and self.store.host_tier_enabled
                        and not self.store.fits_in_tier0(self._nbytes(grad_t))
                    )
                    stats = stats + self._store_shard_locked(
                        gid,
                        grad_t,
                        req,
                        src_sid=src_id,
                        protect=out_protect,
                        force_tier1=g_host,
                        count_direct_tier1=g_host,
                    )
            resp: dict[str, Any] = {"ok": True, **stats.to_rpc_fields()}
            return resp, b""

        if cmd == RpcCommand.BMM:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            out_id = int(req["out_id"])
            protect = ({int(a_id)} if a_id is not None else set()) | ({int(b_id)} if b_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            a = self._materialize_view(self.shards[int(a_id)], req.get("a_view")) if a_id is not None else None
            b = self._materialize_view(self.shards[int(b_id)], req.get("b_view")) if b_id is not None else None
            if a is None:
                assert b is not None
                a = unpack_tensor(payload, req["a_shape"], req["a_dtype"]).to(device=b.device)
            elif b is None:
                b = unpack_tensor(payload, req["b_shape"], req["b_dtype"]).to(device=a.device)
            if b.device != a.device:
                b = b.to(a.device)
            out = torch.bmm(a, b)
            if a_id is not None:
                src_sid = int(a_id)
            else:
                assert b_id is not None
                src_sid = int(b_id)
            return self._store_and_resp_locked(out_id, out, req, src_sid=src_sid, protect=protect, stats=stats)

        if cmd == RpcCommand.MM_PARTIAL:
            a_id = int(req["a_id"])
            b_id = int(req["b_id"])
            protect = {a_id, b_id}
            stats = self._ensure_many_locked([a_id, b_id], protect)
            a = self._materialize_view(self.shards[a_id], req.get("a_view"))
            b = self._materialize_view(self.shards[b_id], req.get("b_view"))
            if bool(req.get("transpose_a", True)):
                a = a.transpose(0, 1)
            if b.device != a.device:
                b = b.to(a.device)
            out = matrix_product(a, b)
            out_id = req.get("out_id")
            if out_id is not None:
                return self._store_and_resp_locked(
                    int(out_id), out, req, src_sid=a_id, protect=protect, stats=stats
                )
            self._sync_device()
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
            return resp, pack_tensor(out)

        if cmd == RpcCommand.NLL_LOSS_FWD:
            in_id = int(req["in_id"])
            tgt_id = int(req["target_id"])
            protect = {in_id, tgt_id}
            stats = self._ensure_many_locked([in_id, tgt_id], protect)
            x = self._materialize_view(self.shards[in_id], req.get("in_view"))
            target = self._materialize_view(self.shards[tgt_id], req.get("target_view"))
            if target.device != x.device:
                target = target.to(device=x.device)
            weight, _ = self._unpack_payload_part(
                payload, 0, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            reduction = int(req["reduction"])
            ignore_index = int(req["ignore_index"])
            is_2d = bool(req.get("is_2d", False))
            worker_red = 0 if reduction == 0 else 2
            if is_2d:
                out, _ = torch.ops.aten.nll_loss2d_forward.default(x, target, weight, worker_red, ignore_index)
            else:
                out, _ = torch.ops.aten.nll_loss_forward.default(x, target, weight, worker_red, ignore_index)
            valid_mask = target != ignore_index
            if weight is None:
                local_tw = valid_mask.sum().to(dtype=x.dtype)
            else:
                safe_t = torch.where(valid_mask, target, torch.zeros_like(target))
                local_tw = (weight.index_select(0, safe_t.reshape(-1)).reshape(target.shape) * valid_mask.to(dtype=weight.dtype)).sum()
            out_id = req.get("out_id")
            if reduction == 0 and out_id is not None:
                stats = stats + self._store_shard_locked(int(out_id), out, req, src_sid=in_id, protect=protect | {int(out_id)})
                self._sync_device()
                tw_raw = pack_tensor(local_tw)
                resp = {
                    "ok": True,
                    "out_shape": list(out.shape),
                    "out_dtype": dtype_to_name(out.dtype),
                    "out_nbytes": 0,
                    "tw_shape": list(local_tw.shape),
                    "tw_dtype": dtype_to_name(local_tw.dtype),
                    "tw_nbytes": len(tw_raw),
                    **stats.to_rpc_fields(),
                }
                return resp, tw_raw
            self._sync_device()
            out_raw = pack_tensor(out)
            tw_raw = pack_tensor(local_tw)
            resp = {
                "ok": True,
                "out_shape": list(out.shape),
                "out_dtype": dtype_to_name(out.dtype),
                "out_nbytes": len(out_raw),
                "tw_shape": list(local_tw.shape),
                "tw_dtype": dtype_to_name(local_tw.dtype),
                "tw_nbytes": len(tw_raw),
                **stats.to_rpc_fields(),
            }
            return resp, out_raw + tw_raw

        if cmd == RpcCommand.NLL_LOSS_BWD:
            in_id = int(req["in_id"])
            tgt_id = int(req["target_id"])
            grad_id = req.get("grad_id")
            grad_in_id = int(req["grad_in_id"])
            protect = {in_id, tgt_id} | ({int(grad_id)} if grad_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            x = self._materialize_view(self.shards[in_id], req.get("in_view"))
            target = self._materialize_view(self.shards[tgt_id], req.get("target_view"))
            if target.device != x.device:
                target = target.to(device=x.device)
            offset = 0
            if grad_id is not None:
                grad_out = self._materialize_view(self.shards[int(grad_id)], req.get("grad_view"))
            else:
                g_t, offset = self._unpack_payload_part(
                    payload, offset, int(req["grad_nbytes"]), req["grad_shape"], req["grad_dtype"], x.device
                )
                assert g_t is not None
                grad_out = g_t
            weight, offset = self._unpack_payload_part(
                payload, offset, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            tw, _ = self._unpack_payload_part(
                payload, offset, int(req["tw_nbytes"]), req["tw_shape"], req["tw_dtype"], x.device
            )
            assert tw is not None
            reduction = int(req["reduction"])
            ignore_index = int(req["ignore_index"])
            if bool(req.get("is_2d", False)):
                out = torch.ops.aten.nll_loss2d_backward.default(
                    grad_out, x, target, weight, reduction, ignore_index, tw
                )
            else:
                out = torch.ops.aten.nll_loss_backward.default(
                    grad_out, x, target, weight, reduction, ignore_index, tw
                )
            return self._store_and_resp_locked(grad_in_id, out, req, src_sid=in_id, protect=protect, stats=stats)

        if cmd == RpcCommand.FUSED_ADAMW:
            found_inf_val = req.get("found_inf")
            if found_inf_val is not None and float(found_inf_val) != 0.0:
                return {"ok": True}, b""
            entries: list[dict[str, Any]] = req["entries"]
            amsgrad = bool(req["amsgrad"])
            maximize = bool(req["maximize"])
            lr = float(req["lr"])
            beta1 = float(req["beta1"])
            beta2 = float(req["beta2"])
            weight_decay = float(req["weight_decay"])
            eps = float(req["eps"])
            grad_scale_val = req.get("grad_scale")

            all_sids: set[int] = set()
            for ent in entries:
                all_sids.update((int(ent["p_id"]), int(ent["g_id"]), int(ent["m_id"]), int(ent["v_id"])))
                if amsgrad and ent.get("max_v_id") is not None:
                    all_sids.add(int(ent["max_v_id"]))

            total_adamw_bytes = sum(self._nbytes(self.store[sid]) for sid in all_sids if sid in self.store)
            chunked_offload = (
                self.store.host_tier_enabled
                and self.store.vram_budget is not None
                and total_adamw_bytes > self.store.vram_budget
                and len(entries) > 1
            )
            groups = [[ent] for ent in entries] if chunked_offload else [entries]
            stats = TierMoveStats()

            for group in groups:
                group_sids: set[int] = set()
                for ent in group:
                    group_sids.update((int(ent["p_id"]), int(ent["g_id"]), int(ent["m_id"]), int(ent["v_id"])))
                    if amsgrad and ent.get("max_v_id") is not None:
                        group_sids.add(int(ent["max_v_id"]))
                stats = stats + self._ensure_many_locked(sorted(group_sids), group_sids)

                by_device: dict[
                    torch.device,
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                    ],
                ] = {}
                for ent in group:
                    p = self.shards[int(ent["p_id"])]
                    g = self.shards[int(ent["g_id"])]
                    m = self.shards[int(ent["m_id"])]
                    v = self.shards[int(ent["v_id"])]
                    dev = p.device
                    if g.device != dev:
                        g = g.to(dev)
                    if m.device != dev:
                        m = m.to(dev)
                    if v.device != dev:
                        v = v.to(dev)
                    bucket = by_device.setdefault(dev, ([], [], [], [], [], []))
                    bucket[0].append(p)
                    bucket[1].append(g)
                    bucket[2].append(m)
                    bucket[3].append(v)
                    if amsgrad and ent.get("max_v_id") is not None:
                        mv = self.shards[int(ent["max_v_id"])]
                        if mv.device != dev:
                            mv = mv.to(dev)
                        bucket[4].append(mv)
                    step_dt = name_to_dtype(str(ent.get("step_dtype", "float32")))
                    step_t = torch.tensor(float(ent["step"]), dtype=step_dt, device=dev)
                    bucket[5].append(step_t)

                for dev, (ps, gs, ms, vs, mvs, steps) in by_device.items():
                    gs_t = torch.tensor(float(grad_scale_val), dtype=torch.float32, device=dev) if grad_scale_val is not None else None
                    fi_t = torch.tensor(float(found_inf_val), dtype=torch.float32, device=dev) if found_inf_val is not None else None
                    torch.ops.aten._fused_adamw_.default(
                        ps,
                        gs,
                        ms,
                        vs,
                        mvs if amsgrad else [],
                        steps,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=weight_decay,
                        eps=eps,
                        amsgrad=amsgrad,
                        maximize=maximize,
                        grad_scale=gs_t,
                        found_inf=fi_t,
                    )
                    # This kernel does not count its writes, and a host copy must see them. With a scale it writes the gradients too.
                    torch.autograd.graph.increment_version([*ps, *gs, *ms, *vs, *mvs])
            self._sync_device()
            resp = {"ok": True, **stats.to_rpc_fields()}
            return resp, b""

        return None


    def _run_scaled_mm_kernel(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None,
        scale_result: torch.Tensor | None,
        out_dtype: torch.dtype,
        use_fast_accum: bool,
        *,
        cpu_only: bool = False,
    ) -> torch.Tensor:
        """Execute ``_scaled_mm`` natively on CUDA/CPU or via dequantized GEMM on MPS/fallback.

        Args:
            a: Left-hand 2-D tensor shard.
            b: Right-hand 2-D tensor.
            scale_a: Scale tensor for ``a``.
            scale_b: Scale tensor for ``b``.
            bias: Optional 1-D additive bias tensor.
            scale_result: Optional output quantization scale tensor.
            out_dtype: Target output dtype.
            use_fast_accum: Whether fast accumulation is requested for native ``_scaled_mm``.
            cpu_only: Force CPU execution when operating in Tier-1 host RAM mode.

        Returns:
            Resulting 2-D matrix on the appropriate worker device and ``out_dtype``.
        """
        compute_dev = torch.device(Backend.CPU) if cpu_only else self.device
        if not cpu_only and self.backend in (Backend.CUDA, Backend.CPU):
            a_nat = a if a.device == compute_dev else a.to(device=compute_dev)
            b_nat = b if b.device == compute_dev else b.to(device=compute_dev)
            sa_nat = scale_a if scale_a.device == compute_dev else scale_a.to(device=compute_dev)
            sb_nat = scale_b if scale_b.device == compute_dev else scale_b.to(device=compute_dev)
            bias_nat = (bias if bias.device == compute_dev else bias.to(device=compute_dev)) if bias is not None else None
            sr_nat = (
                scale_result if scale_result.device == compute_dev else scale_result.to(device=compute_dev)
            ) if scale_result is not None else None
            try:
                return torch._scaled_mm(
                    a_nat,
                    b_nat,
                    scale_a=sa_nat,
                    scale_b=sb_nat,
                    bias=bias_nat,
                    scale_result=sr_nat,
                    out_dtype=out_dtype,
                    use_fast_accum=use_fast_accum,
                )
            except (RuntimeError, NotImplementedError, TypeError, ValueError):
                pass

        # Dequantize to float32 on compute_dev (CPU -> MPS float32 on Apple Silicon, avoiding MPS FP8 rejection)
        a_f = (
            a.to(dtype=torch.float32).to(device=compute_dev)
            if (a.dtype in FP8_DTYPES and compute_dev.type == Backend.MPS)
            else a.to(device=compute_dev, dtype=torch.float32)
        )
        b_f = (
            b.to(dtype=torch.float32).to(device=compute_dev)
            if (b.dtype in FP8_DTYPES and compute_dev.type == Backend.MPS)
            else b.to(device=compute_dev, dtype=torch.float32)
        )
        sa_f = scale_a.to(device=compute_dev, dtype=torch.float32)
        sb_f = scale_b.to(device=compute_dev, dtype=torch.float32)
        out_f = torch.mm(a_f * sa_f, b_f * sb_f)
        if bias is not None:
            out_f = out_f + bias.to(device=compute_dev, dtype=torch.float32)
        if scale_result is not None:
            out_f = out_f / scale_result.to(device=compute_dev, dtype=torch.float32)
        if out_dtype in FP8_DTYPES:
            fmax = float(torch.finfo(out_dtype).max)
            out_f = out_f.clamp(-fmax, fmax)
        target_dev = torch.device(Backend.CPU) if cpu_only else self._target_device(out_dtype)
        if target_dev.type == Backend.CPU and out_f.device.type != Backend.CPU:
            return out_f.detach().to(device=target_dev).to(dtype=out_dtype)
        return out_f.to(dtype=out_dtype).to(device=target_dev)


    def _handle_conv_fp8_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle ``ARANGE``, ``CUMSUM``, ``SCALED_MM``, ``CONV_FWD``, and ``CONV_BWD`` commands.

        Args:
            cmd: RPC command enum.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.ARANGE:
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            dtype = name_to_dtype(str(req["dtype"]))
            start_val = req["start_val"]
            step = req["step"]
            shard_start = int(req["shard_start"])
            shard_end = int(req["shard_end"])
            n = max(0, shard_end - shard_start)
            op_protect = {out_id} if out_view is not None else set()
            stats = TierMoveStats()

            def _make_arange(target_dev: torch.device) -> torch.Tensor:
                if n == 0:
                    return torch.empty((0,), dtype=dtype, device=target_dev)
                if dtype.is_floating_point or isinstance(start_val, float) or isinstance(step, float):
                    acc_dt = torch.float64 if (target_dev.type != Backend.MPS and dtype == torch.float64) else torch.float32
                    vals = (
                        torch.arange(shard_start, shard_start + n, dtype=acc_dt, device=target_dev) * float(step)
                        + float(start_val)
                    )
                    if dtype in FP8_DTYPES and target_dev.type != Backend.CPU:
                        return vals.detach().to(Backend.CPU).to(dtype=dtype)
                    return vals.to(dtype=dtype)
                vals = (
                    torch.arange(shard_start, shard_start + n, dtype=torch.int64, device=target_dev) * int(step)
                    + int(start_val)
                )
                return vals.to(dtype=dtype)

            est_bytes = n * torch.empty((), dtype=dtype).element_size()
            out_in_tier1 = out_view is not None and self._is_host_tier_locked(out_id)
            if out_in_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_bytes)):
                out = _make_arange(torch.device(Backend.CPU))
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=None,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=True,
                    count_direct_tier1=(out_view is None),
                )

            if out_view is None and est_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_bytes, protect={out_id})
            dev = self._target_device(dtype)
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _make_arange(dev),
                    protect={out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=None,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _make_arange(torch.device(Backend.CPU))
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=None,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                raise

        if cmd == RpcCommand.CUMSUM:
            in_id = int(req["in_id"])
            out_id = int(req["out_id"])
            in_view = req.get("in_view")
            out_view = req.get("out_view")
            dim = int(req["dim"])
            out_dtype = name_to_dtype(str(req["dtype"])) if req.get("dtype") else None
            return_tail = bool(req.get("return_tail", False))
            op_protect = {in_id} | ({out_id} if out_view is not None else set())
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)
            out_elem_sz = torch.empty((), dtype=out_dtype).element_size() if out_dtype is not None else x.element_size()
            est_out_bytes = 0 if out_view is not None else int(x.numel() * out_elem_sz)

            def _extract_tail(t: torch.Tensor) -> tuple[torch.Tensor, bytes]:
                tail = (
                    t[-1:].contiguous()
                    if (t.ndim >= 1 and t.shape[0] > 0)
                    else torch.empty((0, *t.shape[1:]), dtype=t.dtype)
                )
                if tail.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                return tail, pack_tensor(tail)

            if in_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                base_cpu = self.shards[in_id] if self.shards[in_id].device.type == Backend.CPU else self.shards[in_id].detach().to(Backend.CPU)
                x_cpu = self._materialize_view(base_cpu, in_view)
                out = torch.cumsum(x_cpu, dim=dim, dtype=out_dtype)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                resp, _ = self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
                if not return_tail:
                    return resp, b""
                tail, tail_raw = _extract_tail(out)
                resp["tail_shape"] = list(tail.shape)
                resp["tail_dtype"] = dtype_to_name(tail.dtype)
                resp["tail_nbytes"] = len(tail_raw)
                return resp, tail_raw

            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=op_protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: torch.cumsum(self._materialize_view(self.store[in_id], in_view), dim=dim, dtype=out_dtype),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                resp, _ = self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                    out = torch.cumsum(x_cpu, dim=dim, dtype=out_dtype)
                    resp, _ = self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                else:
                    raise
            if not return_tail:
                return resp, b""
            tail, tail_raw = _extract_tail(out)
            resp["tail_shape"] = list(tail.shape)
            resp["tail_dtype"] = dtype_to_name(tail.dtype)
            resp["tail_nbytes"] = len(tail_raw)
            return resp, tail_raw

        if cmd == RpcCommand.SCALED_MM:
            a_id = int(req["a_id"])
            a_view = req.get("a_view")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            out_dtype = name_to_dtype(str(req["out_dtype"]))
            use_fast_accum = bool(req.get("use_fast_accum", False))
            operand_names = ("b", "scale_a", "scale_b", "bias", "scale_result")
            protect: set[int] = {a_id}
            for nm in operand_names:
                if req.get(f"{nm}_id") is not None:
                    protect.add(int(req[f"{nm}_id"]))
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _load_operand(nm: str, offset: int, *, cpu_only: bool) -> tuple[torch.Tensor | None, int]:
                sid_val = req.get(f"{nm}_id")
                if sid_val is not None:
                    raw_t = self.shards[int(sid_val)]
                    if cpu_only and raw_t.device.type != Backend.CPU:
                        raw_t = raw_t.detach().to(Backend.CPU)
                    return self._materialize_view(raw_t, req.get(f"{nm}_view")), offset
                shape = req.get(f"{nm}_shape")
                if shape is None:
                    return None, offset
                nb = int(req.get(f"{nm}_nbytes", 0))
                chunk = payload[offset : offset + nb]
                t_cpu = unpack_tensor(chunk, shape, str(req[f"{nm}_dtype"]))
                return t_cpu, offset + nb

            a_mat = self._materialize_view(self.shards[a_id], a_view)
            b_shape = req["b_shape"] if req.get("b_id") is None else self._materialize_view(self.shards[int(req["b_id"])], req.get("b_view")).shape
            b_cols = int(b_shape[1]) if len(b_shape) >= 2 else 1
            out_elem_sz = torch.empty((), dtype=out_dtype).element_size()
            est_out_bytes = 0 if out_view is not None else int(a_mat.shape[0]) * b_cols * out_elem_sz
            est_need = est_out_bytes + len(payload)

            def _exec_scaled(cpu_only: bool) -> torch.Tensor:
                a_src = self.shards[a_id]
                if cpu_only and a_src.device.type != Backend.CPU:
                    a_src = a_src.detach().to(Backend.CPU)
                a_cur = self._materialize_view(a_src, a_view)
                off = 0
                b_cur, off = _load_operand("b", off, cpu_only=cpu_only)
                sa_cur, off = _load_operand("scale_a", off, cpu_only=cpu_only)
                sb_cur, off = _load_operand("scale_b", off, cpu_only=cpu_only)
                bias_cur, off = _load_operand("bias", off, cpu_only=cpu_only)
                sr_cur, off = _load_operand("scale_result", off, cpu_only=cpu_only)
                assert b_cur is not None and sa_cur is not None and sb_cur is not None
                return self._run_scaled_mm_kernel(
                    a_cur,
                    b_cur,
                    sa_cur,
                    sb_cur,
                    bias_cur,
                    sr_cur,
                    out_dtype,
                    use_fast_accum,
                    cpu_only=cpu_only,
                )

            if any_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                out = _exec_scaled(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=a_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )

            if est_need > 0:
                stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scaled(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=a_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_scaled(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                raise

        if cmd == RpcCommand.CONV_FWD:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            weight_id = req.get("weight_id")
            bias_id = req.get("bias_id")
            out_id = int(req["out_id"])
            stride = [int(v) for v in req["stride"]]
            padding = [int(v) for v in req["padding"]]
            dilation = [int(v) for v in req["dilation"]]
            transposed = bool(req["transposed"])
            output_padding = [int(v) for v in req["output_padding"]]
            groups = int(req["groups"])
            protect = (
                {in_id}
                | ({int(weight_id)} if weight_id is not None else set())
                | ({int(bias_id)} if bias_id is not None else set())
            )
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_conv_fwd(cpu_only: bool) -> torch.Tensor:
                x_raw = self.shards[in_id]
                if cpu_only and x_raw.device.type != Backend.CPU:
                    x_raw = x_raw.detach().to(Backend.CPU)
                x = self._materialize_view(x_raw, in_view)
                w_nbytes = int(req.get("w_nbytes", 0))
                if weight_id is not None:
                    w_raw = self.shards[int(weight_id)]
                    if cpu_only and w_raw.device.type != Backend.CPU:
                        w_raw = w_raw.detach().to(Backend.CPU)
                    w = self._materialize_view(w_raw, req.get("weight_view"))
                    if w.device != x.device:
                        w = w.to(device=x.device)
                else:
                    w = unpack_tensor(payload[:w_nbytes], req["w_shape"], str(req["w_dtype"])).to(device=x.device)
                b: torch.Tensor | None = None
                if bias_id is not None:
                    b_raw = self.shards[int(bias_id)]
                    if cpu_only and b_raw.device.type != Backend.CPU:
                        b_raw = b_raw.detach().to(Backend.CPU)
                    b = self._materialize_view(b_raw, req.get("bias_view"))
                    if b.device != x.device:
                        b = b.to(device=x.device)
                elif req.get("b_shape") is not None:
                    b_chunk = payload[w_nbytes:]
                    b = unpack_tensor(b_chunk, req["b_shape"], str(req["b_dtype"])).to(device=x.device)
                return torch.ops.aten.convolution.default(
                    x, w, b, stride, padding, dilation, transposed, output_padding, groups
                )

            if any_tier1:
                out = _exec_conv_fwd(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                if not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_id,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1,
                )

            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_conv_fwd(cpu_only=False),
                    protect=protect | {out_id},
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(out_id, out, req, src_sid=in_id, protect=protect, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_conv_fwd(cpu_only=True)
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=in_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.CONV_BWD:
            go_id = req.get("go_id")
            in_id = int(req["in_id"])
            weight_id = req.get("weight_id")
            go_view = req.get("go_view")
            in_view = req.get("in_view")
            weight_view = req.get("weight_view")
            bias_sizes = [int(v) for v in req["bias_sizes"]] if req.get("bias_sizes") is not None else None
            stride = [int(v) for v in req["stride"]]
            padding = [int(v) for v in req["padding"]]
            dilation = [int(v) for v in req["dilation"]]
            transposed = bool(req["transposed"])
            output_padding = [int(v) for v in req["output_padding"]]
            groups = int(req["groups"])
            output_mask = [bool(m) for m in req["output_mask"]]
            gi_id = req.get("gi_id")
            gw_id = req.get("gw_id")
            gb_id = req.get("gb_id")
            protect = {in_id} | ({int(go_id)} if go_id is not None else set()) | ({int(weight_id)} if weight_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_conv_bwd(cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                x_raw = self.shards[in_id]
                if cpu_only and x_raw.device.type != Backend.CPU:
                    x_raw = x_raw.detach().to(Backend.CPU)
                x = self._materialize_view(x_raw, in_view)
                go_nbytes = int(req.get("go_nbytes", 0))
                if go_id is not None:
                    go_raw = self.shards[int(go_id)]
                    if cpu_only and go_raw.device.type != Backend.CPU:
                        go_raw = go_raw.detach().to(Backend.CPU)
                    go = self._materialize_view(go_raw, go_view)
                    if go.device != x.device:
                        go = go.to(device=x.device)
                else:
                    go = unpack_tensor(payload[:go_nbytes], req["go_shape"], str(req["go_dtype"])).to(device=x.device)
                if weight_id is not None:
                    w_raw = self.shards[int(weight_id)]
                    if cpu_only and w_raw.device.type != Backend.CPU:
                        w_raw = w_raw.detach().to(Backend.CPU)
                    w = self._materialize_view(w_raw, weight_view)
                    if w.device != x.device:
                        w = w.to(device=x.device)
                else:
                    w = unpack_tensor(payload[go_nbytes:], req["w_shape"], str(req["w_dtype"])).to(device=x.device)
                gi, gw, gb = torch.ops.aten.convolution_backward.default(
                    go, x, w, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask
                )
                return gi, gw, gb

            if any_tier1:
                gi, gw, gb = _exec_conv_bwd(cpu_only=True)
            else:
                try:
                    (gi, gw, gb), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_conv_bwd(cpu_only=False),
                        protect=protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gi, gw, gb = _exec_conv_bwd(cpu_only=True)
                    else:
                        raise

            out_protect = set(protect)
            if gi_id is not None and gi is not None:
                gi_int = int(gi_id)
                out_protect.add(gi_int)
                stats = stats + self._store_shard_locked(gi_int, gi, req, src_sid=in_id, protect=out_protect)
            if gw_id is not None and gw is not None:
                gw_int = int(gw_id)
                out_protect.add(gw_int)
                stats = stats + self._store_shard_locked(gw_int, gw, req, src_sid=in_id, protect=out_protect)
            if gb_id is not None and gb is not None:
                gb_int = int(gb_id)
                out_protect.add(gb_int)
                stats = stats + self._store_shard_locked(gb_int, gb, req, src_sid=in_id, protect=out_protect)

            ret_parts: list[bytes] = []
            resp: dict[str, Any] = {"ok": True}
            need_sync = False
            if gw_id is None and gw is not None and output_mask[1]:
                if gw.device.type in (Backend.CUDA, Backend.MPS):
                    need_sync = True
                gw_raw = pack_tensor(gw)
                resp["gw_shape"] = list(gw.shape)
                resp["gw_dtype"] = dtype_to_name(gw.dtype)
                resp["gw_nbytes"] = len(gw_raw)
                ret_parts.append(gw_raw)
            if gb_id is None and gb is not None and output_mask[2]:
                if gb.device.type in (Backend.CUDA, Backend.MPS):
                    need_sync = True
                gb_raw = pack_tensor(gb)
                resp["gb_shape"] = list(gb.shape)
                resp["gb_dtype"] = dtype_to_name(gb.dtype)
                resp["gb_nbytes"] = len(gb_raw)
                ret_parts.append(gb_raw)
            if need_sync:
                self._sync_device()
            resp.update(stats.to_rpc_fields())
            return resp, b"".join(ret_parts)

        return None

