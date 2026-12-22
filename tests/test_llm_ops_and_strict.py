"""Tests for native distributed LLM core ops and ``densor.strict()`` fallback guards."""

from __future__ import annotations

import copy
import logging
import socket
import threading
import unittest
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import densor
from densor.enums import Backend, RpcCommand, StrictMode
from densor.worker import DensorWorker, _serve_client


class _SpyWorker(DensorWorker):
    """In-process CPU worker recording RPC commands for zero-comm assertions."""

    def __init__(self, name: str, device: torch.device) -> None:
        """Initialize the spy worker.

        Args:
            name: Worker display name.
            device: Execution device.
        """
        super().__init__(name=name, device=device)
        self.recorded_cmds: list[RpcCommand] = []

    def clear_recorded(self) -> None:
        """Clear previously recorded RPC command names."""
        self.recorded_cmds.clear()

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Record the incoming command name and delegate to :class:`DensorWorker`.

        Args:
            req: Decoded RPC request dictionary.
            payload: Binary request payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``.
        """
        self.recorded_cmds.append(RpcCommand(req["cmd"]))
        return super().handle(req, payload)


def _start_spy_worker(name: str) -> tuple[_SpyWorker, socket.socket, int]:
    """Start an in-process spy CPU worker bound to an ephemeral loopback port.

    Args:
        name: Worker display name.

    Returns:
        Tuple of ``(worker, listening_socket, port)``.
    """
    worker = _SpyWorker(name=name, device=torch.device(Backend.CPU))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = int(srv.getsockname()[1])
    srv.listen(32)

    def _serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    threading.Thread(target=_serve, daemon=True).start()
    return worker, srv, port


class _TestRMSNorm(nn.Module):
    """Minimal RMSNorm module exercising ``F.rms_norm`` with learnable weight."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm weights.

        Args:
            dim: Hidden dimension size.
            eps: Numerical stability epsilon.
        """
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(torch.ones(dim))
        self.eps: float = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization along the trailing dimension.

        Args:
            x: Input tensor ``[..., dim]``.

        Returns:
            Normalized tensor of matching shape.
        """
        return F.rms_norm(x, (int(x.shape[-1]),), self.weight, self.eps)


class _TestTransformerBlock(nn.Module):
    """Transformer block combining RMSNorm, QKV Linear, SDPA, Proj, and SwiGLU MLP."""

    def __init__(self, dim: int = 32, n_heads: int = 4, mlp_dim: int = 64) -> None:
        """Initialize attention and SwiGLU MLP projections.

        Args:
            dim: Model hidden dimension.
            n_heads: Number of attention heads.
            mlp_dim: Intermediate SwiGLU dimension.
        """
        super().__init__()
        self.n_heads: int = n_heads
        self.head_dim: int = dim // n_heads
        self.norm1: _TestRMSNorm = _TestRMSNorm(dim)
        self.qkv: nn.Linear = nn.Linear(dim, 3 * dim, bias=False)
        self.proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.norm2: _TestRMSNorm = _TestRMSNorm(dim)
        self.w_gate: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_up: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_down: nn.Linear = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one pre-norm causal self-attention + SwiGLU residual block.

        Args:
            x: Input tensor ``[B, S, D]``.

        Returns:
            Output tensor ``[B, S, D]``.
        """
        bsz, seq_len, hidden = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class TestLLMOpsAndStrict(unittest.TestCase):
    """Verify native distributed LLM core ops and ``densor.strict()`` on 2 workers."""

    _workers: list[_SpyWorker] = []
    _servers: list[socket.socket] = []

    @classmethod
    def setUpClass(cls) -> None:
        """Start two in-process spy workers and connect ``densor``."""
        cls._workers = []
        cls._servers = []
        endpoints: list[dict[str, Any]] = []
        for name in ("llm-w0", "llm-w1"):
            w, srv, port = _start_spy_worker(name)
            cls._workers.append(w)
            cls._servers.append(srv)
            endpoints.append({"name": name, "host": "127.0.0.1", "port": port})
        densor.connect(endpoints)

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down test workers and close sockets."""
        if densor.RUNTIME._cluster is not None:
            densor.RUNTIME._cluster.close()
            densor.RUNTIME._cluster = None
        for srv in cls._servers:
            try:
                srv.close()
            except OSError:
                pass
        for w in cls._workers:
            w._stop_event.set()
            w._reaper_wakeup.set()
        cls._servers.clear()
        cls._workers.clear()

    def setUp(self) -> None:
        """Reset strict mode and spy RPC history before each test."""
        densor.strict(StrictMode.OFF)
        for w in self._workers:
            w.clear_recorded()

    def tearDown(self) -> None:
        """Restore ``densor.strict('off')`` after each test."""
        densor.strict(StrictMode.OFF)

    def test_tril_triu_on_split_matrices(self) -> None:
        """The diagonal of a matrix is correct when its rows are on several workers."""
        base = torch.arange(1.0, 57.0).view(8, 7)
        batch = torch.arange(1.0, 121.0).view(5, 4, 6)
        d, d_batch = base.to("densor:0"), batch.to("densor:0")
        self.assertGreater(len(densor.RUNTIME._get_entry(d).shards), 1)
        cases = {
            "matrix": (d, base),
            "rows": (d[2:7], base[2:7]),
            "columns": (d[:, 1:5], base[:, 1:5]),
            "transposed": (d.t(), base.t()),
            "batch": (d_batch, batch),
        }
        for name, (x, expected) in cases.items():
            for fn in (torch.tril, torch.triu):
                for diagonal in (-9, -1, 0, 1, 9):
                    with self.subTest(case=name, fn=fn.__name__, diagonal=diagonal):
                        wanted = fn(expected, diagonal)
                        out = torch.empty(expected.shape).to("densor:0")
                        fn(x, diagonal, out=out)
                        self.assertTrue(torch.equal(fn(x, diagonal).cpu(), wanted))
                        self.assertTrue(torch.equal(out.cpu(), wanted))

    def test_strict_modes_context_manager_and_errors(self) -> None:
        """Verify ``off``, ``warn``, ``error``, nesting, and ``StrictFallbackError``."""
        self.assertEqual(densor.get_strict_mode(), StrictMode.OFF)
        with self.assertRaises(ValueError):
            densor.strict("invalid")

        x = torch.randn(4, 6, device="densor:0")

        # Default "off" allows fallback ops such as torch.cumprod
        vals = torch.cumprod(x, dim=-1)
        self.assertEqual(vals.device.type, "densor")

        # "warn" emits structured warning with exact op_name.overload
        with densor.strict(StrictMode.WARN):
            self.assertEqual(densor.get_strict_mode(), StrictMode.WARN)
            with self.assertLogs("densor", level=logging.WARNING) as cm:
                _ = torch.cumprod(x, dim=-1)
            self.assertTrue(any("aten::cumprod" in msg for msg in cm.output), cm.output)

            # Nested "error" raises StrictFallbackError before any worker GET gather
            for w in self._workers:
                w.clear_recorded()
            with densor.strict():
                self.assertEqual(densor.get_strict_mode(), StrictMode.ERROR)
                with self.assertRaises(densor.StrictFallbackError) as err_ctx:
                    _ = torch.cumprod(x, dim=-1)
                self.assertEqual(err_ctx.exception.op_name, "aten::cumprod")
                self.assertIn("aten::cumprod.", err_ctx.exception.full_op)
                for w in self._workers:
                    self.assertNotIn(RpcCommand.GET, w.recorded_cmds)
            self.assertEqual(densor.get_strict_mode(), StrictMode.WARN)

        self.assertEqual(densor.get_strict_mode(), StrictMode.OFF)

    def test_embedding_forward_backward_sharded_vocab(self) -> None:
        """Verify sharded-vocab ``nn.Embedding`` forward + backward under ``strict('error')``."""
        torch.manual_seed(11)
        for scale_freq in (False, True):
            emb_c = nn.Embedding(64, 16, padding_idx=0, scale_grad_by_freq=scale_freq)
            emb_d = copy.deepcopy(emb_c).to("densor:0")
            idx_c = torch.tensor([[0, 3, 45, 3], [12, 63, 0, 45], [5, 33, 33, 2], [60, 1, 19, 0]])
            idx_d = idx_c.to("densor:0")
            grad_c = torch.randn(4, 4, 16)
            grad_d = grad_c.to("densor:0")

            out_c = emb_c(idx_c)
            out_c.backward(grad_c)

            with densor.strict(StrictMode.ERROR):
                out_d = emb_d(idx_d)
                out_d.backward(grad_d)

            self.assertTrue(torch.allclose(out_d.cpu(), out_c, atol=1e-5, rtol=1e-5))
            assert emb_d.weight.grad is not None and emb_c.weight.grad is not None
            self.assertTrue(torch.allclose(emb_d.weight.grad.cpu(), emb_c.weight.grad, atol=1e-5, rtol=1e-5))

    def test_layer_norm_forward_backward(self) -> None:
        """Verify ``nn.LayerNorm`` forward + backward (with/without affine) under ``strict('error')``."""
        torch.manual_seed(12)
        for affine in (True, False):
            x_c = torch.randn(4, 6, 16, requires_grad=True)
            x_d = x_c.detach().to("densor:0").requires_grad_(True)
            ln_c = nn.LayerNorm(16, elementwise_affine=affine)
            ln_d = copy.deepcopy(ln_c).to("densor:0")
            go_c = torch.randn(4, 6, 16)
            go_d = go_c.to("densor:0")

            y_c = ln_c(x_c)
            y_c.backward(go_c)

            with densor.strict(StrictMode.ERROR):
                y_d = ln_d(x_d)
                y_d.backward(go_d)

            self.assertTrue(torch.allclose(y_d.cpu(), y_c, atol=1e-5, rtol=1e-5))
            assert x_d.grad is not None and x_c.grad is not None
            self.assertTrue(torch.allclose(x_d.grad.cpu(), x_c.grad, atol=1e-5, rtol=1e-5))
            if affine:
                assert ln_d.weight.grad is not None and ln_c.weight.grad is not None
                assert ln_d.bias.grad is not None and ln_c.bias.grad is not None
                self.assertTrue(torch.allclose(ln_d.weight.grad.cpu(), ln_c.weight.grad, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(ln_d.bias.grad.cpu(), ln_c.bias.grad, atol=1e-5, rtol=1e-5))

    def test_rms_norm_forward_backward_and_no_grad_inference(self) -> None:
        """Verify ``F.rms_norm`` grad, ``no_grad()``, and ``inference_mode()`` under ``strict('error')``."""
        torch.manual_seed(13)
        for use_weight in (True, False):
            x_c = torch.randn(4, 6, 16, requires_grad=True)
            x_d = x_c.detach().to("densor:0").requires_grad_(True)
            w_c = torch.randn(16, requires_grad=True) if use_weight else None
            w_d = w_c.detach().to("densor:0").requires_grad_(True) if w_c is not None else None
            go_c = torch.randn(4, 6, 16)
            go_d = go_c.to("densor:0")

            y_c = F.rms_norm(x_c, (16,), w_c, 1e-6)
            y_c.backward(go_c)

            with densor.strict(StrictMode.ERROR):
                y_d = F.rms_norm(x_d, (16,), w_d, 1e-6)
                y_d.backward(go_d)
                with torch.no_grad():
                    y_ng = F.rms_norm(x_d, (16,), w_d, 1e-6)
                with torch.inference_mode():
                    y_inf = F.rms_norm(x_d.detach(), (16,), w_d.detach() if w_d is not None else None, 1e-6)

            self.assertTrue(torch.allclose(y_d.cpu(), y_c, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(y_ng.cpu(), y_c.detach(), atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(y_inf.cpu(), y_c.detach(), atol=1e-5, rtol=1e-5))
            assert x_d.grad is not None and x_c.grad is not None
            self.assertTrue(torch.allclose(x_d.grad.cpu(), x_c.grad, atol=1e-5, rtol=1e-5))
            if w_c is not None and w_d is not None:
                assert w_d.grad is not None and w_c.grad is not None
                self.assertTrue(torch.allclose(w_d.grad.cpu(), w_c.grad, atol=1e-5, rtol=1e-5))

    def test_softmax_and_log_softmax_forward_backward(self) -> None:
        """Verify ``softmax`` and ``log_softmax`` on ``dim=-1`` and ``dim=0`` under ``strict('error')``."""
        torch.manual_seed(14)
        for fn in (F.softmax, F.log_softmax):
            for dim in (-1, 0):
                x_c = torch.randn(4, 6, 12, requires_grad=True)
                x_d = x_c.detach().to("densor:0").requires_grad_(True)
                go_c = torch.randn(4, 6, 12)
                go_d = go_c.to("densor:0")

                y_c = fn(x_c, dim=dim)
                y_c.backward(go_c)

                with densor.strict(StrictMode.ERROR):
                    y_d = fn(x_d, dim=dim)
                    y_d.backward(go_d)

                self.assertTrue(torch.allclose(y_d.cpu(), y_c, atol=1e-5, rtol=1e-5))
                assert x_d.grad is not None and x_c.grad is not None
                self.assertTrue(torch.allclose(x_d.grad.cpu(), x_c.grad, atol=1e-5, rtol=1e-5))

    def test_sdpa_batch_head_and_single_batch_zero_comm(self) -> None:
        """Verify 4-D batch-sharded, 3-D head-sharded, GQA, and ``B=1`` SDPA under ``strict('error')``."""
        torch.manual_seed(15)
        # 1. 4-D batch-sharded (causal, mask, scale, GQA) with zero GET RPCs
        q_c = torch.randn(4, 4, 8, 8, requires_grad=True)
        k_c = torch.randn(4, 2, 8, 8, requires_grad=True)
        v_c = torch.randn(4, 2, 8, 8, requires_grad=True)
        q_d = q_c.detach().to("densor:0").requires_grad_(True)
        k_d = k_c.detach().to("densor:0").requires_grad_(True)
        v_d = v_c.detach().to("densor:0").requires_grad_(True)
        go_c = torch.randn(4, 4, 8, 8)
        go_d = go_c.to("densor:0")

        out_c = F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=True, scale=0.25, enable_gqa=True)
        out_c.backward(go_c)

        for w in self._workers:
            w.clear_recorded()
        with densor.strict(StrictMode.ERROR):
            out_d = F.scaled_dot_product_attention(q_d, k_d, v_d, is_causal=True, scale=0.25, enable_gqa=True)
            out_d.backward(go_d)

        for w in self._workers:
            self.assertNotIn(RpcCommand.GET, w.recorded_cmds)
        self.assertTrue(torch.allclose(out_d.cpu(), out_c, atol=1e-5, rtol=1e-5))
        for gd, gc_t in zip((q_d.grad, k_d.grad, v_d.grad), (q_c.grad, k_c.grad, v_c.grad), strict=True):
            assert gd is not None and gc_t is not None
            self.assertTrue(torch.allclose(gd.cpu(), gc_t, atol=1e-5, rtol=1e-5))

        # 2. 3-D head-sharded [H, S, Dh] with zero GET RPCs + head-aligned & broadcast masks
        q3_c = torch.randn(4, 8, 8, requires_grad=True)
        k3_c = torch.randn(4, 8, 8, requires_grad=True)
        v3_c = torch.randn(4, 8, 8, requires_grad=True)
        mask3_c = torch.triu(torch.full((4, 8, 8), -1e9), diagonal=1)
        q3_d = q3_c.detach().to("densor:0").requires_grad_(True)
        k3_d = k3_c.detach().to("densor:0").requires_grad_(True)
        v3_d = v3_c.detach().to("densor:0").requires_grad_(True)
        mask3_d = mask3_c.to("densor:0")
        go3_c = torch.randn(4, 8, 8)
        go3_d = go3_c.to("densor:0")

        out3_c = F.scaled_dot_product_attention(q3_c, k3_c, v3_c, attn_mask=mask3_c)
        out3_c.backward(go3_c)

        for w in self._workers:
            w.clear_recorded()
        with densor.strict(StrictMode.ERROR):
            out3_d = F.scaled_dot_product_attention(q3_d, k3_d, v3_d, attn_mask=mask3_d)
            out3_d.backward(go3_d)

        for w in self._workers:
            self.assertNotIn(RpcCommand.GET, w.recorded_cmds)
        self.assertTrue(torch.allclose(out3_d.cpu(), out3_c, atol=1e-5, rtol=1e-5))
        assert q3_d.grad is not None and q3_c.grad is not None
        self.assertTrue(torch.allclose(q3_d.grad.cpu(), q3_c.grad, atol=1e-5, rtol=1e-5))

        # Broadcast [S, S] mask also runs natively under strict("error")
        mask2_c = torch.triu(torch.full((8, 8), -1e9), diagonal=1)
        with densor.strict(StrictMode.ERROR):
            out3_bcast_d = F.scaled_dot_product_attention(q3_d, k3_d, v3_d, attn_mask=mask2_c.to("densor:0"))
        out3_bcast_c = F.scaled_dot_product_attention(q3_c, k3_c, v3_c, attn_mask=mask2_c)
        self.assertTrue(torch.allclose(out3_bcast_d.cpu(), out3_bcast_c, atol=1e-5, rtol=1e-5))

        # 3. Single-batch [B=1, H=4, S=8, Dh=8] from sequence-sharded QKV
        q1_c = torch.randn(1, 4, 8, 8, requires_grad=True)
        k1_c = torch.randn(1, 4, 8, 8, requires_grad=True)
        v1_c = torch.randn(1, 4, 8, 8, requires_grad=True)
        q1_d = q1_c.detach().to("densor:0").requires_grad_(True)
        k1_d = k1_c.detach().to("densor:0").requires_grad_(True)
        v1_d = v1_c.detach().to("densor:0").requires_grad_(True)
        with densor.strict(StrictMode.ERROR):
            out1_d = F.scaled_dot_product_attention(q1_d, k1_d, v1_d, is_causal=True)
            out1_d.sum().backward()
        out1_c = F.scaled_dot_product_attention(q1_c, k1_c, v1_c, is_causal=True)
        out1_c.sum().backward()
        self.assertTrue(torch.allclose(out1_d.cpu(), out1_c, atol=1e-5, rtol=1e-5))
        assert q1_d.grad is not None and q1_c.grad is not None
        self.assertTrue(torch.allclose(q1_d.grad.cpu(), q1_c.grad, atol=1e-5, rtol=1e-5))

    def test_bmm_and_view_shape_ops_under_strict_error(self) -> None:
        """Verify ``bmm``, ``slice``, ``select``, ``cat``, ``index_select``, ``permute``, ``transpose``."""
        torch.manual_seed(16)
        a_c = torch.randn(4, 3, 5, requires_grad=True)
        b_c = torch.randn(4, 5, 6, requires_grad=True)
        a_d = a_c.detach().to("densor:0").requires_grad_(True)
        b_d = b_c.detach().to("densor:0").requires_grad_(True)

        c_c = torch.bmm(a_c, b_c)
        c_c.sum().backward()

        with densor.strict(StrictMode.ERROR):
            c_d = torch.bmm(a_d, b_d)
            c_d.sum().backward()
        self.assertTrue(torch.allclose(c_d.cpu(), c_c, atol=1e-5, rtol=1e-5))
        assert a_d.grad is not None and a_c.grad is not None
        assert b_d.grad is not None and b_c.grad is not None
        self.assertTrue(torch.allclose(a_d.grad.cpu(), a_c.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(b_d.grad.cpu(), b_c.grad, atol=1e-5, rtol=1e-5))

        x_c = torch.randn(4, 6, 8)
        y_c = torch.randn(4, 6, 8)
        x_d = x_c.to("densor:0")
        y_d = y_c.to("densor:0")
        idx_last = torch.tensor([1, 5, 2], dtype=torch.int64)
        idx_dim0 = torch.tensor([3, 0, 2], dtype=torch.int64)

        with densor.strict(StrictMode.ERROR):
            sl_d = x_d[:, 1:4, ::2].contiguous()
            sel_d = x_d.select(1, 2).clone()
            perm_d = x_d.permute(0, 2, 1).contiguous()
            tr_d = x_d.transpose(1, 2).contiguous()
            cat_last_d = torch.cat([x_d, y_d], dim=-1)
            cat_dim0_d = torch.cat([x_d, y_d], dim=0)
            isel_last_d = torch.index_select(x_d, 2, idx_last.to("densor:0"))
            isel_dim0_d = torch.index_select(x_d, 0, idx_dim0.to("densor:0"))

        self.assertTrue(torch.allclose(sl_d.cpu(), x_c[:, 1:4, ::2]))
        self.assertTrue(torch.allclose(sel_d.cpu(), x_c.select(1, 2)))
        self.assertTrue(torch.allclose(perm_d.cpu(), x_c.permute(0, 2, 1)))
        self.assertTrue(torch.allclose(tr_d.cpu(), x_c.transpose(1, 2)))
        self.assertTrue(torch.allclose(cat_last_d.cpu(), torch.cat([x_c, y_c], dim=-1)))
        self.assertTrue(torch.allclose(cat_dim0_d.cpu(), torch.cat([x_c, y_c], dim=0)))
        self.assertTrue(torch.allclose(isel_last_d.cpu(), torch.index_select(x_c, 2, idx_last)))
        self.assertTrue(torch.allclose(isel_dim0_d.cpu(), torch.index_select(x_c, 0, idx_dim0)))

    def test_cross_entropy_and_nll_loss_reductions(self) -> None:
        """Verify ``cross_entropy`` / ``nll_loss`` across reductions, weights, and ``ignore_index``."""
        torch.manual_seed(17)
        for reduction in ("mean", "sum", "none"):
            logits_c = torch.randn(8, 12, requires_grad=True)
            logits_d = logits_c.detach().to("densor:0").requires_grad_(True)
            targets_c = torch.tensor([1, -100, 3, 7, -100, 11, 0, 5], dtype=torch.int64)
            targets_d = targets_c.to("densor:0")
            weight_c = torch.linspace(0.5, 1.6, 12)
            weight_d = weight_c.to("densor:0")

            loss_c = F.cross_entropy(logits_c, targets_c, weight=weight_c, ignore_index=-100, reduction=reduction)
            go_c = torch.ones_like(loss_c) if reduction != "none" else torch.randn_like(loss_c)
            loss_c.backward(go_c)

            with densor.strict(StrictMode.ERROR):
                loss_d = F.cross_entropy(logits_d, targets_d, weight=weight_d, ignore_index=-100, reduction=reduction)
                loss_d.backward(go_c.to("densor:0"))

            self.assertTrue(torch.allclose(loss_d.cpu(), loss_c, atol=1e-5, rtol=1e-5))
            assert logits_d.grad is not None and logits_c.grad is not None
            self.assertTrue(torch.allclose(logits_d.grad.cpu(), logits_c.grad, atol=1e-5, rtol=1e-5))

    def test_adamw_default_scalar_and_fused_under_strict_error(self) -> None:
        """Verify ``torch.optim.AdamW`` default, ``foreach=False``, and ``fused=True`` parity."""
        torch.manual_seed(18)
        for foreach_opt, fused_opt in ((None, None), (False, None), (None, True)):
            p1_c = nn.Parameter(torch.randn(8, 16))
            p2_c = nn.Parameter(torch.randn(16))
            p1_d = nn.Parameter(p1_c.detach().to("densor:0"))
            p2_d = nn.Parameter(p2_c.detach().to("densor:0"))

            g1 = torch.randn(8, 16)
            g2 = torch.randn(16)
            p1_c.grad, p2_c.grad = g1.clone(), g2.clone()
            p1_d.grad, p2_d.grad = g1.to("densor:0"), g2.to("densor:0")

            opt_c = torch.optim.AdamW([p1_c, p2_c], lr=1e-2, weight_decay=0.01, foreach=foreach_opt, fused=fused_opt)
            opt_d = torch.optim.AdamW([p1_d, p2_d], lr=1e-2, weight_decay=0.01, foreach=foreach_opt, fused=fused_opt)
            opt_c.step()

            with densor.strict(StrictMode.ERROR):
                opt_d.step()

            self.assertTrue(torch.allclose(p1_d.detach().cpu(), p1_c.detach(), atol=1e-6, rtol=1e-5))
            self.assertTrue(torch.allclose(p2_d.detach().cpu(), p2_c.detach(), atol=1e-6, rtol=1e-5))

    def test_multilayer_transformer_end_to_end_strict_error(self) -> None:
        """Acceptance test: multi-layer Transformer fwd + bwd + AdamW with zero CPU fallbacks."""
        torch.manual_seed(42)
        emb_c = nn.Embedding(64, 32)
        blocks_c = nn.Sequential(_TestTransformerBlock(), _TestTransformerBlock())
        norm_f_c = _TestRMSNorm(32)
        head_c = nn.Linear(32, 64, bias=False)

        emb_d = copy.deepcopy(emb_c).to("densor:0")
        blocks_d = copy.deepcopy(blocks_c).to("densor:0")
        norm_f_d = copy.deepcopy(norm_f_c).to("densor:0")
        head_d = copy.deepcopy(head_c).to("densor:0")

        params_c = (
            list(emb_c.parameters())
            + list(blocks_c.parameters())
            + list(norm_f_c.parameters())
            + list(head_c.parameters())
        )
        params_d = (
            list(emb_d.parameters())
            + list(blocks_d.parameters())
            + list(norm_f_d.parameters())
            + list(head_d.parameters())
        )
        opt_c = torch.optim.AdamW(params_c, lr=1e-3)
        opt_d = torch.optim.AdamW(params_d, lr=1e-3)

        idx_c = torch.randint(0, 64, (4, 8))
        targets_c = torch.randint(0, 64, (4, 8))
        idx_d = idx_c.to("densor:0")
        targets_d = targets_c.to("densor:0")

        logits_c = head_c(norm_f_c(blocks_c(emb_c(idx_c))))
        loss_c = F.cross_entropy(logits_c.view(-1, 64), targets_c.view(-1))
        loss_c.backward()
        grads_c = [p.grad.detach().clone() for p in params_c if p.grad is not None]
        opt_c.step()

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            logits_d = head_d(norm_f_d(blocks_d(emb_d(idx_d))))
            loss_d = F.cross_entropy(logits_d.view(-1, 64), targets_d.view(-1))
            loss_d.backward()
            grads_d = [p.grad.detach().cpu() for p in params_d if p.grad is not None]
            opt_d.step()

        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertGreater(prof.result.native_ops, 0)
        self.assertTrue(torch.allclose(loss_d.cpu(), loss_c, atol=1e-5, rtol=1e-5))
        for gd, gc_t in zip(grads_d, grads_c, strict=True):
            self.assertTrue(torch.allclose(gd, gc_t, atol=1e-5, rtol=1e-5))
        for pd, pc in zip(params_d, params_c, strict=True):
            self.assertTrue(torch.allclose(pd.detach().cpu(), pc.detach(), atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
