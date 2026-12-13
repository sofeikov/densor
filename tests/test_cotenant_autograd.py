"""Tests for PrivateUse1 co-tenancy autograd on native ``cuda:0`` and ``mps:0``."""

from __future__ import annotations

import copy
import gc
import json
import subprocess
import sys
import unittest
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.graph import get_gradient_edge
from torch.autograd.variable import Variable
from torch.utils.checkpoint import checkpoint

import densor
from densor import _C
from densor.enums import Backend
from densor.judge.cluster import LocalCluster


def _pick_native_accelerator() -> str | None:
    """Return the active native GPU device string, or ``None`` on CPU-only hosts.

    Returns:
        ``"cuda:0"``, ``"mps:0"``, or ``None`` if no native GPU is available.
    """
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps:0"
    return None


class _RMSNorm(nn.Module):
    """Minimal RMSNorm module exercising ``F.rms_norm`` with learnable scale."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize learnable RMSNorm scale weights.

        Args:
            dim: Hidden dimension size.
            eps: Numerical stability epsilon.
        """
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(torch.ones(dim))
        self.eps: float = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` along its trailing dimension.

        Args:
            x: Input activation tensor.

        Returns:
            Normalized tensor of identical shape.
        """
        return F.rms_norm(x, (int(x.shape[-1]),), self.weight, self.eps)


class _DecoderLayer(nn.Module):
    """Single pre-norm causal self-attention + SwiGLU MLP Transformer layer."""

    def __init__(self, dim: int, n_heads: int, mlp_dim: int) -> None:
        """Initialize attention and MLP projections.

        Args:
            dim: Model hidden dimension.
            n_heads: Attention head count.
            mlp_dim: SwiGLU intermediate dimension.
        """
        super().__init__()
        self.n_heads: int = n_heads
        self.head_dim: int = dim // n_heads
        self.norm1: _RMSNorm = _RMSNorm(dim)
        self.qkv: nn.Linear = nn.Linear(dim, 3 * dim, bias=False)
        self.proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.norm2: _RMSNorm = _RMSNorm(dim)
        self.w_gate: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_up: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_down: nn.Linear = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run pre-norm causal SDPA and SwiGLU residual MLP.

        Args:
            x: Activation tensor ``[B, T, D]``.

        Returns:
            Output tensor ``[B, T, D]``.
        """
        bsz, seq_len, hidden = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
        )
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, hidden))
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class _TinyTransformer(nn.Module):
    """Compact 1-layer Transformer LM matching ``scripts/benchmark_overhead.py``."""

    def __init__(self, vocab_size: int = 64, dim: int = 32, n_heads: int = 4, mlp_dim: int = 64) -> None:
        """Initialize embedding, single decoder layer, norm, and LM head.

        Args:
            vocab_size: Vocabulary size.
            dim: Model hidden dimension.
            n_heads: Number of attention heads.
            mlp_dim: Intermediate MLP width.
        """
        super().__init__()
        self.emb: nn.Embedding = nn.Embedding(vocab_size, dim)
        self.layer: _DecoderLayer = _DecoderLayer(dim, n_heads, mlp_dim)
        self.norm_f: _RMSNorm = _RMSNorm(dim)
        self.head: nn.Linear = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute causal language-model logits for token indices ``idx``.

        Args:
            idx: Token index tensor ``[B, T]``.

        Returns:
            Logits tensor ``[B, T, vocab_size]``.
        """
        return self.head(self.norm_f(self.layer(self.emb(idx))))


class _ScaleMulFunction(torch.autograd.Function):
    """Custom ``torch.autograd.Function`` exercising ``PyNode`` in co-tenant mode."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Multiply ``x`` by ``scale`` and stash ``scale`` on ``ctx``.

        Args:
            ctx: Autograd function context.
            x: Input tensor.
            scale: Constant scalar multiplier.

        Returns:
            Scaled tensor ``x * scale``.
        """
        ctx.scale = scale
        return x * scale

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None]:
        """Scale upstream gradient by ``ctx.scale``.

        Args:
            ctx: Autograd function context.
            *grad_outputs: Upstream gradient tensors.

        Returns:
            Tuple ``(grad_outputs[0] * ctx.scale, None)``.
        """
        grad_output = grad_outputs[0]
        return grad_output * ctx.scale, None


class TestCotenantAutograd(unittest.TestCase):
    """Verify native ``cuda:0`` / ``mps:0`` autograd co-tenancy after ``import densor``."""

    def tearDown(self) -> None:
        """Reset any temporary ``densor.RUNTIME`` cluster state after each test."""
        densor.RUNTIME.shutdown()
        gc.collect()

    def test_fast_path_returns_none_for_cpu_and_densor_graphs(self) -> None:
        """Pure CPU and pure ``densor:0`` graphs must return ``None`` and use native engine."""
        x_cpu = torch.randn(4, 4, requires_grad=True)
        y_cpu = (x_cpu * 2.0 + 1.0).sum()
        res_cpu = _C.cotenant_run_backward((y_cpu,), (torch.ones_like(y_cpu),), False, False, (), False, True)
        self.assertIsNone(res_cpu)
        y_cpu.backward()
        assert x_cpu.grad is not None
        self.assertTrue(torch.allclose(x_cpu.grad, torch.full_like(x_cpu, 2.0)))

        with LocalCluster(num_workers=1, device=Backend.CPU):
            x_d = torch.ones((4, 4), device="densor:0", requires_grad=True)
            y_d = (x_d * 3.0).sum()
            res_d = _C.cotenant_run_backward((y_d,), (torch.ones_like(y_d),), False, False, (), False, True)
            self.assertIsNone(res_d)
            y_d.backward()
            assert x_d.grad is not None
            self.assertTrue(torch.allclose(x_d.grad.cpu(), torch.full((4, 4), 3.0)))
            del x_d, y_d
            gc.collect()
            densor.synchronize()

    def test_issue_45_qkv_unbind_sdpa_backward_native_gpu(self) -> None:
        """Exact issue #45 repro: ``qkv(...).unbind()`` + causal SDPA backward on native GPU."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        torch.manual_seed(0)
        x = torch.randn(2, 8, 64, device=dev, requires_grad=True)
        qkv = nn.Linear(64, 192, bias=False).to(dev)
        q, k, v = qkv(x).view(2, 8, 3, 4, 16).unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
        )
        out.sum().backward()

        assert x.grad is not None
        assert qkv.weight.grad is not None
        self.assertEqual(x.grad.device, x.device)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(torch.isfinite(qkv.weight.grad).all().item())

        # Compare against CPU reference for numerical accuracy
        x_ref = x.detach().cpu().clone().requires_grad_(True)
        qkv_ref = copy.deepcopy(qkv).cpu()
        q_r, k_r, v_r = qkv_ref(x_ref).view(2, 8, 3, 4, 16).unbind(dim=2)
        out_r = F.scaled_dot_product_attention(
            q_r.transpose(1, 2),
            k_r.transpose(1, 2),
            v_r.transpose(1, 2),
            is_causal=True,
        )
        out_r.sum().backward()
        assert x_ref.grad is not None
        assert qkv_ref.weight.grad is not None
        self.assertTrue(torch.allclose(x.grad.cpu(), x_ref.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(qkv.weight.grad.cpu(), qkv_ref.weight.grad, atol=1e-4, rtol=1e-4))

    def test_transformer_step_matches_uncontaminated_subprocess(self) -> None:
        """Full Transformer forward+backward+AdamW on native GPU matches isolated subprocess."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        torch.manual_seed(7)
        model = _TinyTransformer().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        idx = torch.randint(0, 64, (2, 8), device=dev)
        targets = torch.randint(0, 64, (2, 8), device=dev)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(idx).view(-1, 64), targets.view(-1))
        loss.backward()
        opt.step()

        script = f"""
import json, torch, torch.nn as nn, torch.nn.functional as F
class _R(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x): return F.rms_norm(x, (int(x.shape[-1]),), self.weight, 1e-6)
class _L(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.h, self.hd = h, d // h
        self.norm1, self.norm2 = _R(d), _R(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, m, bias=False)
        self.w_up = nn.Linear(d, m, bias=False)
        self.w_down = nn.Linear(m, d, bias=False)
    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, s, 3, self.h, self.hd).unbind(dim=2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(b, s, d))
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
class _M(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(64, 32)
        self.layer = _L(32, 4, 64)
        self.norm_f = _R(32)
        self.head = nn.Linear(32, 64, bias=False)
    def forward(self, idx): return self.head(self.norm_f(self.layer(self.emb(idx))))
torch.manual_seed(7)
dev = torch.device({dev_str!r})
m = _M().to(dev)
o = torch.optim.AdamW(m.parameters(), lr=1e-3)
idx = torch.randint(0, 64, (2, 8), device=dev)
targets = torch.randint(0, 64, (2, 8), device=dev)
o.zero_grad(set_to_none=True)
loss = F.cross_entropy(m(idx).view(-1, 64), targets.view(-1))
loss.backward()
o.step()
print(json.dumps({{"loss": float(loss.item()), "head_sum": float(m.head.weight.detach().sum().item()), "grad_norm": float(sum(p.grad.detach().pow(2).sum().item() for p in m.parameters()))}}))
"""
        out = subprocess.check_output([sys.executable, "-c", script], text=True, timeout=60.0)
        ref = json.loads(out.strip().splitlines()[-1])
        self.assertAlmostEqual(float(loss.item()), ref["loss"], places=5)
        self.assertAlmostEqual(float(model.head.weight.detach().sum().item()), ref["head_sum"], places=4)
        grad_norm = float(sum(p.grad.detach().pow(2).sum().item() for p in model.parameters() if p.grad is not None))
        self.assertAlmostEqual(grad_norm, ref["grad_norm"], places=4)

    def test_interleaved_and_mixed_densor_and_native_gpu_autograd(self) -> None:
        """Interleaved and mixed ``densor:0`` <-> native GPU autograd runs cleanly."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        with LocalCluster(num_workers=1, device=dev_str):
            # 1. Pure densor:0 backward
            x_d = torch.full((4, 4), 2.0, device="densor:0", requires_grad=True)
            (x_d * 3.0).sum().backward()
            assert x_d.grad is not None
            self.assertTrue(torch.allclose(x_d.grad.cpu(), torch.full((4, 4), 3.0)))

            # 2. Pure native GPU backward right after densor:0
            x_g = torch.full((4, 4), 2.0, device=dev, requires_grad=True)
            ((x_g * 2.0) + (x_g * 5.0)).sum().backward()
            assert x_g.grad is not None
            self.assertTrue(torch.allclose(x_g.grad.cpu(), torch.full((4, 4), 7.0)))

            # 3. Mixed graph: native GPU -> densor:0 -> native GPU
            w_g = torch.randn(4, 4, device=dev, requires_grad=True)
            w_d = torch.randn(4, 4, device="densor:0", requires_grad=True)
            h_d = w_g.to("densor:0") * 2.0 + w_d
            out_g = (h_d.to(dev) * 3.0).sum()
            out_g.backward()

            assert w_g.grad is not None
            assert w_d.grad is not None
            self.assertEqual(w_g.grad.device, w_g.device)
            self.assertEqual(w_d.grad.device, w_d.device)
            self.assertTrue(torch.allclose(w_g.grad.cpu(), torch.full((4, 4), 6.0)))
            self.assertTrue(torch.allclose(w_d.grad.cpu(), torch.full((4, 4), 3.0)))

            del x_d, x_g, w_g, w_d, h_d, out_g
            gc.collect()
            densor.synchronize()

    def test_autograd_grad_inputs_allow_unused_materialize_and_gradient_edge(self) -> None:
        """Verify ``autograd.grad``, ``backward(inputs=...)``, ``allow_unused``, and ``GradientEdge``."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        a = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
        b = torch.tensor([4.0, 5.0], device=dev, requires_grad=True)
        unused = torch.tensor([6.0, 7.0], device=dev, requires_grad=True)
        mid = a * b
        loss = (mid + a).sum()

        # Interior + leaf + duplicate inputs via autograd.grad
        g_a, g_mid, g_a_dup = torch.autograd.grad(loss, (a, mid, a), retain_graph=True)
        self.assertTrue(torch.allclose(g_a.cpu(), torch.tensor([5.0, 6.0])))
        self.assertTrue(torch.allclose(g_mid.cpu(), torch.tensor([1.0, 1.0])))
        self.assertTrue(torch.allclose(g_a_dup.cpu(), torch.tensor([5.0, 6.0])))
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)

        # allow_unused=False raises on unused input
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(loss, (a, unused), retain_graph=True, allow_unused=False)

        # allow_unused=True & materialize_grads=True
        g_used, g_unused = torch.autograd.grad(
            loss, (a, unused), retain_graph=True, allow_unused=True, materialize_grads=True
        )
        self.assertTrue(torch.allclose(g_used.cpu(), torch.tensor([5.0, 6.0])))
        self.assertTrue(torch.allclose(g_unused.cpu(), torch.zeros(2)))

        # GradientEdge target
        (g_edge,) = torch.autograd.grad(loss, (get_gradient_edge(mid),), retain_graph=True)
        self.assertTrue(torch.allclose(g_edge.cpu(), torch.tensor([1.0, 1.0])))

        # backward(inputs=[a]) accumulates only into a.grad, leaving b.grad as None
        loss.backward(inputs=[a])
        assert a.grad is not None
        self.assertTrue(torch.allclose(a.grad.cpu(), torch.tensor([5.0, 6.0])))
        self.assertIsNone(b.grad)

    def test_retain_graph_and_create_graph_double_backward(self) -> None:
        """Verify ``retain_graph=True/False`` and ``create_graph=True`` second-order grads."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        x = torch.tensor([3.0], device=dev, requires_grad=True)
        y = (x**3).sum()
        (dy_dx,) = torch.autograd.grad(y, x, create_graph=True, retain_graph=True)
        self.assertTrue(torch.allclose(dy_dx.cpu(), torch.tensor([27.0])))

        (d2y_dx2,) = torch.autograd.grad(dy_dx.sum(), x, retain_graph=False)
        self.assertTrue(torch.allclose(d2y_dx2.cpu(), torch.tensor([18.0])))

        # Calling backward on the freed second-order graph (dy_dx) must fail
        with self.assertRaises(RuntimeError):
            dy_dx.sum().backward()

        # First-order graph y was retained above; running without retain_graph frees it
        y.backward()
        with self.assertRaises(RuntimeError):
            y.backward()

    def test_hooks_retain_grad_pynode_checkpoint_and_queue_callback(self) -> None:
        """Verify tensor/post-acc/module hooks, ``retain_grad``, ``PyNode``, ``checkpoint``, and ``queue_callback``."""
        dev_str = _pick_native_accelerator()
        if dev_str is None:
            self.skipTest("CUDA or MPS native GPU required")
        dev = torch.device(dev_str)

        events: list[str] = []

        def _post_acc(t: torch.Tensor) -> None:
            events.append(f"post_acc:{float(t.grad.sum().item()):.1f}" if t.grad is not None else "post_acc:none")

        x = torch.tensor([2.0, 4.0], device=dev, requires_grad=True)
        x.register_post_accumulate_grad_hook(_post_acc)

        layer = nn.Linear(2, 2, bias=False).to(dev)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(2, device=dev))
        layer.register_full_backward_hook(lambda _mod, _gi, _go: events.append("module_bwd") or None)

        h = _ScaleMulFunction.apply(layer(x), 3.0)
        assert isinstance(h, torch.Tensor)
        h.retain_grad()
        h.register_hook(lambda g: (events.append("tensor_hook"), g * 2.0)[1])

        def _ckpt_block(inp: torch.Tensor) -> torch.Tensor:
            return (inp * inp).sum()

        out = checkpoint(_ckpt_block, h, use_reentrant=True)
        assert isinstance(out, torch.Tensor)

        # Queue a callback on the active engine during backward via a hook
        def _hook_with_cb(g: torch.Tensor) -> torch.Tensor:
            self.assertTrue(Variable._execution_engine.is_checkpoint_valid())
            Variable._execution_engine.queue_callback(lambda: events.append("queued_cb"))
            return g

        h.register_hook(_hook_with_cb)
        out.backward()

        assert h.grad is not None
        assert x.grad is not None
        # tensor_pre_hooks run before retains_grad_hooks:
        # h = 3x, dh = 2h = 6x = [12, 24], tensor_hook doubles -> [24, 48] (captured by retain_grad),
        # PyNode *3 -> x.grad = [72, 144]
        self.assertTrue(torch.allclose(h.grad.cpu(), torch.tensor([24.0, 48.0])))
        self.assertTrue(torch.allclose(x.grad.cpu(), torch.tensor([72.0, 144.0])))
        self.assertIn("tensor_hook", events)
        self.assertIn("module_bwd", events)
        self.assertIn("queued_cb", events)
        self.assertTrue(any(ev.startswith("post_acc:") for ev in events))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA streams required")
    def test_cuda_multistream_backward_synchronization(self) -> None:
        """Multi-stream CUDA forward + backward synchronizes streams cleanly without assertions."""
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        x = torch.randn(64, 64, device="cuda:0", requires_grad=True)
        with torch.cuda.stream(s1):
            a = (x @ x) * 2.0
        with torch.cuda.stream(s2):
            b = (x * 3.0).relu()
        torch.cuda.current_stream().wait_stream(s1)
        torch.cuda.current_stream().wait_stream(s2)
        loss = (a + b).sum()
        loss.backward()
        assert x.grad is not None
        self.assertTrue(torch.isfinite(x.grad).all().item())
