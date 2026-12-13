"""Tests for issue #44: FP8 dtypes, PrivateUse1 convolution_overrideable, and native .out overloads."""

from __future__ import annotations

import gc
import socket
import threading
import unittest
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import densor
from densor.enums import Backend, RpcCommand, StrictMode
from densor.judge.tolerances import compare_tensors
from densor.worker import DensorWorker, _serve_client


class _SpyWorker(DensorWorker):
    """In-process worker recording RPC commands for zero-gather assertions."""

    def __init__(self, name: str, device: torch.device) -> None:
        """Initialize the spy worker.

        Args:
            name: Worker display name.
            device: Execution device (``cpu`` or ``mps``).
        """
        super().__init__(name=name, device=device)
        self.recorded_cmds: list[RpcCommand] = []

    def clear_recorded(self) -> None:
        """Clear previously recorded RPC commands."""
        self.recorded_cmds.clear()

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Record incoming RPC command names and delegate to :class:`DensorWorker`.

        Args:
            req: Decoded RPC request dictionary.
            payload: Binary request payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``.
        """
        cmd = RpcCommand(req["cmd"])
        if cmd == RpcCommand.BATCH:
            for sub in req.get("commands", []):
                if isinstance(sub, dict) and "cmd" in sub:
                    self.recorded_cmds.append(RpcCommand(sub["cmd"]))
        else:
            self.recorded_cmds.append(cmd)
        return super().handle(req, payload)


def _start_worker(name: str, device: torch.device) -> tuple[_SpyWorker, socket.socket, int]:
    """Start an in-process spy worker bound to an ephemeral loopback port.

    Args:
        name: Worker display name.
        device: Target PyTorch device for the worker.

    Returns:
        Tuple of ``(worker, listening_socket, port)``.
    """
    worker = _SpyWorker(name=name, device=device)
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


class _ClusterTestBase(unittest.TestCase):
    """Base test case spinning up a 2-worker in-process CPU cluster."""

    workers: list[_SpyWorker]
    sockets: list[socket.socket]
    endpoints: list[dict[str, Any]]

    def setUp(self) -> None:
        """Start two local CPU workers and connect ``densor.RUNTIME``."""
        densor.RUNTIME.shutdown()
        self.workers = []
        self.sockets = []
        self.endpoints = []
        for idx in range(2):
            w, srv, port = _start_worker(f"cpu{idx}", torch.device(Backend.CPU))
            self.workers.append(w)
            self.sockets.append(srv)
            self.endpoints.append({"name": f"cpu{idx}", "host": "127.0.0.1", "port": port})
        densor.connect(self.endpoints)
        torch.manual_seed(42)

    def tearDown(self) -> None:
        """Drain runtime, shut down workers, and close loopback sockets."""
        gc.collect()
        densor.empty_cache()
        densor.RUNTIME.shutdown()
        for w in self.workers:
            w.close()
        for srv in self.sockets:
            srv.close()

    def _clear_recorded(self) -> None:
        """Reset recorded RPC command logs on all workers."""
        for w in self.workers:
            w.clear_recorded()

    def _all_recorded(self) -> list[RpcCommand]:
        """Collect all recorded RPC commands across workers in order per worker.

        Returns:
            Combined list of :class:`RpcCommand` members seen by workers.
        """
        out: list[RpcCommand] = []
        for w in self.workers:
            out.extend(w.recorded_cmds)
        return out


class TestFloat8Support(_ClusterTestBase):
    """Verify Float8_e4m3fn / Float8_e5m2 allocation, roundtrip, casts, and _scaled_mm."""

    def test_fp8_alloc_roundtrip_and_formatting(self) -> None:
        """Allocate FP8 tensors, verify bit-exact CPU roundtrip, and format large corners."""
        for fp8_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
            empty_d = torch.empty((4, 4), dtype=fp8_dt, device="densor:0")
            self.assertEqual(empty_d.dtype, fp8_dt)
            self.assertEqual(tuple(empty_d.shape), (4, 4))

            src = torch.linspace(-4.0, 4.0, 48, dtype=torch.float32).reshape(6, 8).to(fp8_dt)
            src_d = src.to("densor:0")
            densor.synchronize()
            back = src_d.cpu()
            self.assertEqual(back.dtype, fp8_dt)
            self.assertTrue(torch.equal(src.view(torch.uint8), back.view(torch.uint8)))

            # Corner-only repr (> LARGE_TENSOR_NUMEL_THRESHOLD = 1024) must not crash on isfinite
            big = torch.ones((40, 32), dtype=torch.float32).to(fp8_dt).to("densor:0")
            rendered = repr(big)
            self.assertIn("placement=", rendered)
            self.assertIn(str(fp8_dt), rendered)

            # Judge tolerance helper must support FP8 without NotImplementedError
            self.assertIsNone(compare_tensors(src_d, src))

    def test_fp8_casts_and_block_dequant_strict(self) -> None:
        """Run FP8<->BF16/F16/F32 casts and block-FP8 linear dequant under strict error mode."""
        x_bf = torch.randn((4, 8), dtype=torch.bfloat16)
        w_q = torch.randn((8, 8), dtype=torch.float32).to(torch.float8_e4m3fn)
        scale_inv = torch.tensor(
            [[0.25, 0.5], [0.75, 1.25], [1.0, 0.5], [0.5, 1.5]],
            dtype=torch.float32,
        )

        # Reference block-wise dequant (4x2 blocks of size 2x4) on CPU
        w_deq_ref = (w_q.float().view(4, 2, 2, 4) * scale_inv.view(4, 1, 2, 1)).reshape(8, 8).to(torch.bfloat16)
        y_ref = F.linear(x_bf, w_deq_ref)

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            x_d = x_bf.to("densor:0")
            x_fp8 = x_d.to(torch.float8_e4m3fn)
            x_rt = x_fp8.to(torch.bfloat16)
            x_f16 = x_fp8.to(torch.float16)
            x_f32 = x_fp8.to(torch.float32)

            w_d = w_q.to("densor:0")
            s_d = scale_inv.to("densor:0")
            w_deq = (w_d.to(torch.float32).view(4, 2, 2, 4) * s_d.view(4, 1, 2, 1)).reshape(8, 8).to(torch.bfloat16)
            y_d = F.linear(x_d, w_deq)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertEqual(x_f16.dtype, torch.float16)
        self.assertEqual(x_f32.dtype, torch.float32)
        self.assertTrue(torch.equal(x_rt.cpu(), x_bf.to(torch.float8_e4m3fn).to(torch.bfloat16)))
        self.assertTrue(torch.allclose(y_d.cpu(), y_ref, rtol=2e-2, atol=2e-2))

    def test_scaled_mm_variants_strict(self) -> None:
        """Verify torch._scaled_mm and aten::_scaled_mm.out under strict error mode."""
        a_fp8 = torch.randn((4, 16), dtype=torch.float32).to(torch.float8_e4m3fn)
        b_fp8 = torch.randn((8, 16), dtype=torch.float32).to(torch.float8_e4m3fn)
        bias_bf = torch.randn((8,), dtype=torch.bfloat16)
        sa_scalar = torch.tensor(0.5, dtype=torch.float32)
        sa_rows = torch.tensor([[0.25], [0.5], [0.75], [1.0]], dtype=torch.float32)
        sb_cols = torch.linspace(0.25, 1.0, 8, dtype=torch.float32).reshape(1, 8)
        sr_scalar = torch.tensor(2.0, dtype=torch.float32)

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            a_d = a_fp8.to("densor:0")
            b_d = b_fp8.to("densor:0")
            sa_s_d = sa_scalar.to("densor:0")
            sa_r_d = sa_rows.to("densor:0")
            sb_d = sb_cols.to("densor:0")
            bias_d = bias_bf.to("densor:0")
            sr_d = sr_scalar.to("densor:0")

            # 1. Scalar scales -> bfloat16
            r1 = torch._scaled_mm(a_d, b_d.t(), scale_a=sa_s_d, scale_b=sb_d, bias=bias_d, out_dtype=torch.bfloat16)
            # 2. Rowwise scale_a + scale_result -> float8_e4m3fn
            r2 = torch._scaled_mm(
                a_d,
                b_d.t(),
                scale_a=sa_r_d,
                scale_b=sb_d,
                scale_result=sr_d,
                out_dtype=torch.float8_e4m3fn,
            )
            # 3. Default out_dtype=None + scalar scales -> matches native torch._scaled_mm
            sb_s_d = sa_s_d
            r3 = torch._scaled_mm(a_d, b_d.t(), scale_a=sa_s_d, scale_b=sb_s_d)
            # 4. Single-row (1-worker colocated) + explicit .out overload
            out_buf = torch.empty((1, 8), dtype=torch.float16, device="densor:0")
            r4 = torch.ops.aten._scaled_mm.out(
                a_d[:1],
                b_d.t(),
                sa_s_d,
                sb_d,
                None,
                None,
                torch.float16,
                False,
                out=out_buf,
            )
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        # Note: PyTorch CPU _scaled_mm only accepts scalar scales, so compare row/col-scaled
        # variants against exact float32 dequant math and scalar-scaled variants against torch._scaled_mm.
        ref1 = (torch.mm(a_fp8.float() * sa_scalar.float(), b_fp8.t().float() * sb_cols.float()) + bias_bf.float()).to(
            torch.bfloat16
        )
        fmax = float(torch.finfo(torch.float8_e4m3fn).max)
        ref2 = (torch.mm(a_fp8.float() * sa_rows.float(), b_fp8.t().float() * sb_cols.float()) / sr_scalar.float()).clamp(
            -fmax, fmax
        ).to(torch.float8_e4m3fn)
        ref3 = torch._scaled_mm(a_fp8, b_fp8.t(), scale_a=sa_scalar, scale_b=sa_scalar)
        ref4 = torch.mm(a_fp8[:1].float() * sa_scalar.float(), b_fp8.t().float() * sb_cols.float()).to(torch.float16)

        self.assertIsNone(compare_tensors(r1, ref1))
        self.assertIsNone(compare_tensors(r2, ref2))
        self.assertIsNone(compare_tensors(r3, ref3))
        self.assertIs(r4, out_buf)
        self.assertIsNone(compare_tensors(r4, ref4))


class TestAppleMPSFloat8(unittest.TestCase):
    """Conditional tests verifying FP8 works cleanly on Apple Silicon MPS workers."""

    worker: _SpyWorker | None
    srv: socket.socket | None

    def setUp(self) -> None:
        """Initialize local state before conditional MPS worker setup."""
        self.worker = None
        self.srv = None

    def tearDown(self) -> None:
        """Tear down MPS worker if started."""
        gc.collect()
        densor.empty_cache()
        densor.RUNTIME.shutdown()
        if self.worker is not None:
            self.worker.close()
        if self.srv is not None:
            self.srv.close()

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS device required")
    def test_mps_fp8_alloc_cast_and_scaled_mm(self) -> None:
        """Store FP8 shards on CPU transparently, cast to BF16, and execute _scaled_mm on MPS."""
        densor.RUNTIME.shutdown()
        self.worker, self.srv, port = _start_worker("mps0", torch.device(Backend.MPS))
        densor.connect([{"name": "mps0", "host": "127.0.0.1", "port": port}])

        a_bf = torch.randn((4, 16), dtype=torch.bfloat16)
        b_fp8 = torch.randn((8, 16), dtype=torch.float32).to(torch.float8_e4m3fn)
        sa = torch.tensor(0.5, dtype=torch.float32)
        sb = torch.tensor(0.25, dtype=torch.float32)

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            empty_fp8 = torch.empty((2, 4), dtype=torch.float8_e4m3fn, device="densor:0")
            a_d = a_bf.to("densor:0").to(torch.float8_e4m3fn)
            a_back_bf = a_d.to(torch.bfloat16)
            b_d = b_fp8.to("densor:0")
            out_d = torch._scaled_mm(
                a_d,
                b_d.t(),
                scale_a=sa.to("densor:0"),
                scale_b=sb.to("densor:0"),
                out_dtype=torch.bfloat16,
            )
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertEqual(empty_fp8.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(a_back_bf.cpu(), a_bf.to(torch.float8_e4m3fn).to(torch.bfloat16)))
        ref = torch._scaled_mm(a_bf.to(torch.float8_e4m3fn), b_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        self.assertIsNone(compare_tensors(out_d, ref))


class TestConvolutionOverrideable(_ClusterTestBase):
    """Verify PrivateUse1 convolution_overrideable and backward across 1D/2D/3D/transposed."""

    def test_depthwise_causal_conv1d_bfloat16_and_float32_strict(self) -> None:
        """Run Qwen4-style depthwise conv1d forward & backward for B=1 and B=4."""
        for dtype in (torch.float32, torch.bfloat16):
            for batch in (1, 4):
                x_cpu = torch.randn((batch, 16, 10), dtype=dtype, requires_grad=True)
                w_cpu = torch.randn((16, 1, 4), dtype=dtype, requires_grad=True)
                b_cpu = torch.randn((16,), dtype=dtype, requires_grad=True)
                y_cpu = F.conv1d(x_cpu, w_cpu, b_cpu, padding=3, groups=16)
                loss_w = torch.randn_like(y_cpu)
                (y_cpu * loss_w).sum().backward()

                x_d = x_cpu.detach().to("densor:0").requires_grad_(True)
                w_d = w_cpu.detach().to("densor:0").requires_grad_(True)
                b_d = b_cpu.detach().to("densor:0").requires_grad_(True)
                lw_d = loss_w.detach().to("densor:0")

                with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
                    y_d = F.conv1d(x_d, w_d, b_d, padding=3, groups=16)
                    (y_d * lw_d).sum().backward()
                    densor.synchronize()

                self.assertEqual(prof.result.fallback_ops, 0)
                self.assertIsNone(compare_tensors(y_d, y_cpu, scale=2.0))
                assert x_d.grad is not None and x_cpu.grad is not None
                assert w_d.grad is not None and w_cpu.grad is not None
                assert b_d.grad is not None and b_cpu.grad is not None
                self.assertIsNone(compare_tensors(x_d.grad, x_cpu.grad, scale=4.0))
                self.assertIsNone(compare_tensors(w_d.grad, w_cpu.grad, scale=4.0))
                self.assertIsNone(compare_tensors(b_d.grad, b_cpu.grad, scale=4.0))

    def test_conv1d_2d_3d_transposed_unbatched_and_masks_strict(self) -> None:
        """Cover Conv1d/2d/3d, ConvTranspose1d, unbatched 2-D input, and partial output_mask."""
        configs: list[tuple[nn.Module, tuple[int, ...]]] = [
            (nn.Conv1d(4, 6, kernel_size=3, stride=2, padding=1, dilation=2, bias=False), (4, 4, 11)),
            (nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1, bias=True), (3, 4, 7, 7)),
            (nn.Conv3d(2, 4, kernel_size=3, padding=1, bias=True), (2, 2, 4, 4, 4)),
            (nn.ConvTranspose1d(4, 6, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True), (3, 4, 5)),
        ]
        for mod_cpu, in_shape in configs:
            x_cpu = torch.randn(in_shape, dtype=torch.float32, requires_grad=True)
            y_cpu = mod_cpu(x_cpu)
            y_cpu.sum().backward()

            mod_d = nn.utils.skip_init(type(mod_cpu), *()) if False else None
            _ = mod_d
            # Clone module parameters onto densor:0
            import copy

            m_d = copy.deepcopy(mod_cpu).to("densor:0")
            x_d = x_cpu.detach().to("densor:0").requires_grad_(True)
            with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
                y_d = m_d(x_d)
                y_d.sum().backward()
                densor.synchronize()

            self.assertEqual(prof.result.fallback_ops, 0)
            self.assertIsNone(compare_tensors(y_d, y_cpu))
            assert x_d.grad is not None and x_cpu.grad is not None
            self.assertIsNone(compare_tensors(x_d.grad, x_cpu.grad))
            for p_cpu, p_d in zip(mod_cpu.parameters(), m_d.parameters(), strict=True):
                assert p_cpu.grad is not None and p_d.grad is not None
                self.assertIsNone(compare_tensors(p_d.grad, p_cpu.grad, scale=2.0))

        # Unbatched 2-D input [C, L] + partial output_mask ([False, True, False] and [True, False, False])
        x_unb = torch.randn((4, 8), dtype=torch.float32, requires_grad=True)
        w_unb = torch.randn((4, 1, 3), dtype=torch.float32, requires_grad=True)
        y_unb = F.conv1d(x_unb, w_unb, None, padding=1, groups=4)
        y_unb.sum().backward()

        x_unb_d = x_unb.detach().to("densor:0").requires_grad_(True)
        w_unb_d = w_unb.detach().to("densor:0").requires_grad_(True)
        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            y_unb_d = F.conv1d(x_unb_d, w_unb_d, None, padding=1, groups=4)
            y_unb_d.sum().backward()
            densor.synchronize()
        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertIsNone(compare_tensors(y_unb_d, y_unb))
        assert x_unb_d.grad is not None and x_unb.grad is not None
        assert w_unb_d.grad is not None and w_unb.grad is not None
        self.assertIsNone(compare_tensors(x_unb_d.grad, x_unb.grad))
        self.assertIsNone(compare_tensors(w_unb_d.grad, w_unb.grad))

        # Partial output_mask: x requires_grad=False, w requires_grad=True
        x_nograd = torch.randn((2, 4, 8), dtype=torch.float32, device="densor:0", requires_grad=False)
        w_grad = torch.randn((4, 1, 3), dtype=torch.float32, device="densor:0", requires_grad=True)
        with densor.strict(StrictMode.ERROR):
            y_ng = F.conv1d(x_nograd, w_grad, None, padding=1, groups=4)
            y_ng.sum().backward()
            densor.synchronize()
        self.assertIsNone(x_nograd.grad)
        assert w_grad.grad is not None
        self.assertEqual(tuple(w_grad.grad.shape), (4, 1, 3))


class TestOutOverloadsAndMaskOps(_ClusterTestBase):
    """Verify native .out overloads, strided out_views, RoPE, argmax, and mask ops."""

    def test_qwen25_rope_b1_and_b2_strict(self) -> None:
        """Run transposed QKV RoPE for B=1 and B=2 under strict error mode with 0 fallbacks."""
        def _rotate_half(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        for batch in (1, 2):
            qkv_cpu = torch.randn((batch, 6, 14, 64), dtype=torch.bfloat16)
            cos_cpu = torch.randn((batch, 1, 6, 64), dtype=torch.bfloat16)
            sin_cpu = torch.randn((batch, 1, 6, 64), dtype=torch.bfloat16)
            q_cpu = qkv_cpu.transpose(1, 2)
            out_cpu = (q_cpu * cos_cpu) + (_rotate_half(q_cpu) * sin_cpu)

            qkv_d = qkv_cpu.to("densor:0")
            cos_d = cos_cpu.to("densor:0")
            sin_d = sin_cpu.to("densor:0")
            with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
                q_d = qkv_d.transpose(1, 2)
                out_d = (q_d * cos_d) + (_rotate_half(q_d) * sin_d)
                densor.synchronize()

            self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks for B={batch}: {prof.result.fallback_ops_map}")
            self.assertIsNone(compare_tensors(out_d, out_cpu))

    def test_strided_out_views_and_aliasing_strict(self) -> None:
        """Write into transposed, sliced, and aliased strided out= buffers without touching peers."""
        buf_cpu = torch.zeros((4, 6), dtype=torch.float32)
        src_cpu = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2)
        rhs_cpu = torch.full((4, 2), 3.0, dtype=torch.float32)
        torch.mul(src_cpu, rhs_cpu, out=buf_cpu[:, 2:4])

        buf_d = torch.zeros((4, 6), dtype=torch.float32, device="densor:0")
        src_d = src_cpu.to("densor:0")
        rhs_d = rhs_cpu.to("densor:0")

        # Transposed strided out= buffer + aliased torch.mul(x, y, out=x)
        t_base_cpu = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        t_view_cpu = t_base_cpu.transpose(1, 2)  # shape (2, 2, 3), non-contiguous
        torch.mul(t_view_cpu, 2.0, out=t_view_cpu)

        t_base_d = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2).to("densor:0")
        t_view_d = t_base_d.transpose(1, 2)

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            res_slice = torch.mul(src_d, rhs_d, out=buf_d[:, 2:4])
            res_alias = torch.mul(t_view_d, 2.0, out=t_view_d)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertIsNone(compare_tensors(buf_d, buf_cpu))
        self.assertIsNone(compare_tensors(res_slice, buf_cpu[:, 2:4]))
        self.assertIsNone(compare_tensors(res_alias, t_view_cpu))
        self.assertIsNone(compare_tensors(t_base_d, t_base_cpu))

    def test_argmax_argmin_zero_get_and_multishard_tiebreak(self) -> None:
        """Verify dim=-1 argmax uses zero GET RPCs and dim=0/None matches CPU tie-breaking."""
        logits_cpu = torch.randn((4, 256), dtype=torch.bfloat16)
        logits_d = logits_cpu.to("densor:0")
        densor.synchronize()
        self._clear_recorded()

        out_buf = torch.empty((4, 1), dtype=torch.int64, device="densor:0")
        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            idx1 = logits_d[:1].argmax(dim=-1, keepdim=True)
            idx4 = torch.argmax(logits_d, dim=-1, keepdim=True, out=out_buf)
            min4 = logits_d.argmin(dim=-1, keepdim=False)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        cmds = self._all_recorded()
        self.assertNotIn(RpcCommand.GET, cmds)
        self.assertIsNone(compare_tensors(idx1, logits_cpu[:1].argmax(dim=-1, keepdim=True)))
        self.assertIs(idx4, out_buf)
        self.assertIsNone(compare_tensors(idx4, logits_cpu.argmax(dim=-1, keepdim=True)))
        self.assertIsNone(compare_tensors(min4, logits_cpu.argmin(dim=-1, keepdim=False)))

        # Multi-shard dim=0 and dim=None with ties (first index must win)
        ties_cpu = torch.tensor(
            [[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [3.0, 1.0, 4.0], [0.0, 5.0, -1.0]],
            dtype=torch.float32,
        )
        ties_d = ties_cpu.to("densor:0")
        with densor.strict(StrictMode.ERROR):
            a_d0 = ties_d.argmax(dim=0, keepdim=False)
            a_d0_k = ties_d.argmax(dim=0, keepdim=True)
            a_flat = ties_d.argmax(dim=None, keepdim=False)
            a_flat_k = ties_d.argmax(dim=None, keepdim=True)
            i_d0 = ties_d.argmin(dim=0, keepdim=False)
            i_flat = ties_d.argmin(dim=None, keepdim=True)
            densor.synchronize()

        self.assertIsNone(compare_tensors(a_d0, ties_cpu.argmax(dim=0, keepdim=False)))
        self.assertIsNone(compare_tensors(a_d0_k, ties_cpu.argmax(dim=0, keepdim=True)))
        self.assertIsNone(compare_tensors(a_flat, ties_cpu.argmax(dim=None, keepdim=False)))
        self.assertIsNone(compare_tensors(a_flat_k, ties_cpu.argmax(dim=None, keepdim=True)))
        self.assertIsNone(compare_tensors(i_d0, ties_cpu.argmin(dim=0, keepdim=False)))
        self.assertIsNone(compare_tensors(i_flat, ties_cpu.argmin(dim=None, keepdim=True)))

    def test_comparisons_arange_cumsum_any_and_out_helpers_strict(self) -> None:
        """Verify comparisons, arange, cumsum, all/any/sum/mean .out, and .Scalar_out."""
        x_cpu = torch.tensor([[0, 1, 2, 3], [4, 1, 0, 5]], dtype=torch.int64)
        y_cpu = torch.tensor([[1, 1, 0, 3], [4, 2, 0, 1]], dtype=torch.int64)
        x_d = x_cpu.to("densor:0")
        y_d = y_cpu.to("densor:0")
        f_cpu = torch.randn((4, 6), dtype=torch.float32)
        f_d = f_cpu.to("densor:0")

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            # Scalar and tensor comparisons + .out
            ne_s = x_d != 0
            eq_s = x_d == 1
            lt_s = x_d < 3
            le_s = x_d <= 3
            gt_s = x_d > 1
            ge_s = x_d >= 4
            cmp_out = torch.empty((2, 4), dtype=torch.bool, device="densor:0")
            torch.eq(x_d, y_d, out=cmp_out)
            ne_t = x_d != y_d
            lt_t = x_d < y_d
            le_t = x_d <= y_d
            gt_t = x_d > y_d
            ge_t = x_d >= y_d

            # all.all_out / any.all_out / sum.out / mean.dtype_out
            all_out = torch.empty((), dtype=torch.bool, device="densor:0")
            torch.ops.aten.all.all_out(ne_s, out=all_out)
            any_res = ne_s.any()
            any_out = torch.empty((), dtype=torch.bool, device="densor:0")
            torch.ops.aten.any.all_out(eq_s, out=any_out)
            sum_out = torch.empty((), dtype=torch.float32, device="densor:0")
            torch.ops.aten.sum.out(f_d, out=sum_out)
            mean_out = torch.empty((), dtype=torch.float32, device="densor:0")
            torch.ops.aten.mean.dtype_out(f_d, out=mean_out)

            # .Scalar_out
            sc_out = torch.empty((4, 6), dtype=torch.float32, device="densor:0")
            torch.ops.aten.mul.Scalar_out(f_d, 2.5, out=sc_out)
            torch.ops.aten.add.Scalar_out(sc_out, 1.0, out=sc_out)
            torch.ops.aten.sub.Scalar_out(sc_out, 0.5, out=sc_out)
            torch.ops.aten.div.Scalar_out(sc_out, 2.0, out=sc_out)

            # arange.out & arange.start_out
            ar1 = torch.arange(10, device="densor:0")
            ar2 = torch.arange(2, 11, 2, device="densor:0")
            ar3 = torch.arange(5.0, -1.0, -1.5, dtype=torch.float32, device="densor:0")
            ar_empty = torch.arange(5, 5, 1, device="densor:0")
            ar_out = torch.empty((0,), dtype=torch.int64, device="densor:0")
            torch.arange(1, 7, 1, out=ar_out)

            # cumsum & cumsum.out (non-dim-0, dim-0 multi-shard, and bool->int64 promotion)
            cs_last = x_d.cumsum(dim=-1)
            cs_dim0 = x_d.cumsum(dim=0)
            cs_big_cpu = torch.arange(1, 13, dtype=torch.int64).reshape(4, 3)
            cs_big_d = cs_big_cpu.to("densor:0")
            cs_big_out = torch.empty((4, 3), dtype=torch.int64, device="densor:0")
            torch.cumsum(cs_big_d, dim=0, out=cs_big_out)
            cs_bool = ne_s.cumsum(dim=0)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0)
        self.assertIsNone(compare_tensors(ne_s, x_cpu != 0))
        self.assertIsNone(compare_tensors(eq_s, x_cpu == 1))
        self.assertIsNone(compare_tensors(lt_s, x_cpu < 3))
        self.assertIsNone(compare_tensors(le_s, x_cpu <= 3))
        self.assertIsNone(compare_tensors(gt_s, x_cpu > 1))
        self.assertIsNone(compare_tensors(ge_s, x_cpu >= 4))
        self.assertIsNone(compare_tensors(cmp_out, x_cpu == y_cpu))
        self.assertIsNone(compare_tensors(ne_t, x_cpu != y_cpu))
        self.assertIsNone(compare_tensors(lt_t, x_cpu < y_cpu))
        self.assertIsNone(compare_tensors(le_t, x_cpu <= y_cpu))
        self.assertIsNone(compare_tensors(gt_t, x_cpu > y_cpu))
        self.assertIsNone(compare_tensors(ge_t, x_cpu >= y_cpu))
        self.assertIsNone(compare_tensors(all_out, (x_cpu != 0).all()))
        self.assertIsNone(compare_tensors(any_res, (x_cpu != 0).any()))
        self.assertIsNone(compare_tensors(any_out, (x_cpu == 1).any()))
        self.assertIsNone(compare_tensors(sum_out, f_cpu.sum()))
        self.assertIsNone(compare_tensors(mean_out, f_cpu.mean()))
        self.assertIsNone(compare_tensors(sc_out, ((f_cpu * 2.5) + 1.0 - 0.5) / 2.0))
        self.assertIsNone(compare_tensors(ar1, torch.arange(10)))
        self.assertIsNone(compare_tensors(ar2, torch.arange(2, 11, 2)))
        self.assertIsNone(compare_tensors(ar3, torch.arange(5.0, -1.0, -1.5, dtype=torch.float32)))
        self.assertIsNone(compare_tensors(ar_empty, torch.arange(5, 5, 1)))
        self.assertIsNone(compare_tensors(ar_out, torch.arange(1, 7, 1)))
        self.assertIsNone(compare_tensors(cs_last, x_cpu.cumsum(dim=-1)))
        self.assertIsNone(compare_tensors(cs_dim0, x_cpu.cumsum(dim=0)))
        self.assertIsNone(compare_tensors(cs_big_out, cs_big_cpu.cumsum(dim=0)))
        self.assertIsNone(compare_tensors(cs_bool, (x_cpu != 0).cumsum(dim=0)))

    def test_trailing_broadcast_binary_out_zero_fallbacks(self) -> None:
        """Verify trailing-axis expansion (e.g. Qwen2.5 RoPE [B, S, 1] * [D]) runs with 0 fallbacks."""
        a1_cpu = torch.randn((1, 6, 1), dtype=torch.float32)
        b_cpu = torch.randn((32,), dtype=torch.float32)
        a2_cpu = torch.randn((2, 6, 1), dtype=torch.float32)

        a1_d = a1_cpu.to("densor:0")
        b_d = b_cpu.to("densor:0")
        a2_d = a2_cpu.to("densor:0")

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            r1 = a1_d * b_d
            r1_out = torch.empty((1, 6, 32), dtype=torch.float32, device="densor:0")
            torch.mul(a1_d, b_d, out=r1_out)
            r_rev = b_d * a1_d
            r_rev_out = torch.empty((1, 6, 32), dtype=torch.float32, device="densor:0")
            torch.mul(b_d, a1_d, out=r_rev_out)
            r2 = a2_d * b_d
            r2_out = torch.empty((2, 6, 32), dtype=torch.float32, device="densor:0")
            torch.mul(a2_d, b_d, out=r2_out)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertIsNone(compare_tensors(r1, a1_cpu * b_cpu))
        self.assertIsNone(compare_tensors(r1_out, a1_cpu * b_cpu))
        self.assertIsNone(compare_tensors(r_rev, b_cpu * a1_cpu))
        self.assertIsNone(compare_tensors(r_rev_out, b_cpu * a1_cpu))
        self.assertIsNone(compare_tensors(r2, a2_cpu * b_cpu))
        self.assertIsNone(compare_tensors(r2_out, a2_cpu * b_cpu))

    def test_histc_integer_dtypes_match_cuda_semantics(self) -> None:
        """Verify integer torch.histc (default and out=) succeeds without histogram_cpu NotImplementedError."""
        for dt in (torch.int32, torch.int64):
            ids_cpu = torch.tensor([0, 1, 1, 3, 2, 1], dtype=dt)
            ids_d = ids_cpu.to("densor:0")
            with densor.strict(StrictMode.WARN):
                h_d = torch.histc(ids_d, bins=4, min=0, max=3)
                h_out = torch.empty((4,), dtype=dt, device="densor:0")
                torch.histc(ids_d, bins=4, min=0, max=3, out=h_out)
                densor.synchronize()
            expected = torch.tensor([1, 3, 1, 1], dtype=dt)
            self.assertEqual(h_d.dtype, dt)
            self.assertIsNone(compare_tensors(h_d, expected))
            self.assertIsNone(compare_tensors(h_out, expected))

    def test_simulated_qwen25_decode_block_strict_zero_leaks(self) -> None:
        """Simulate Qwen2.5 prefill/decode step (mask + RoPE + SDPA + MLP + argmax) with 0 fallbacks."""
        bsz, seq, n_heads, head_dim, hidden, vocab = 1, 6, 4, 16, 64, 128

        def _run_step(
            ids: torch.Tensor,
            attn_mask: torch.Tensor,
            emb_w: torch.Tensor,
            wqkv: torch.Tensor,
            wo: torch.Tensor,
            wgate: torch.Tensor,
            wup: torch.Tensor,
            wdown: torch.Tensor,
            lm_head: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
        ) -> torch.Tensor:
            h = F.embedding(ids, emb_w)
            pos = torch.arange(0, ids.shape[1], device=ids.device)
            _ = pos.unsqueeze(0)
            _ = (attn_mask != 0).all()
            _ = attn_mask.cumsum(dim=-1)
            qkv = F.linear(h, wqkv).view(bsz, seq, 3, n_heads, head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q1, q2 = q[..., : head_dim // 2], q[..., head_dim // 2 :]
            k1, k2 = k[..., : head_dim // 2], k[..., head_dim // 2 :]
            q = (q * cos) + (torch.cat((-q2, q1), dim=-1) * sin)
            k = (k * cos) + (torch.cat((-k2, k1), dim=-1) * sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + F.linear(attn.transpose(1, 2).reshape(bsz, seq, hidden), wo)
            h = h + F.linear(F.silu(F.linear(h, wgate)) * F.linear(h, wup), wdown)
            logits = F.linear(h, lm_head)[:, -1, :]
            return logits.argmax(dim=-1, keepdim=True)

        ids_cpu = torch.randint(0, vocab, (bsz, seq), dtype=torch.long)
        mask_cpu = torch.ones((bsz, seq), dtype=torch.long)
        emb_cpu = torch.randn((vocab, hidden), dtype=torch.bfloat16)
        wqkv_cpu = torch.randn((3 * hidden, hidden), dtype=torch.bfloat16) * 0.05
        wo_cpu = torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.05
        wgate_cpu = torch.randn((hidden * 2, hidden), dtype=torch.bfloat16) * 0.05
        wup_cpu = torch.randn((hidden * 2, hidden), dtype=torch.bfloat16) * 0.05
        wdown_cpu = torch.randn((hidden, hidden * 2), dtype=torch.bfloat16) * 0.05
        lm_cpu = torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.05
        cos_cpu = torch.randn((bsz, 1, seq, head_dim), dtype=torch.bfloat16)
        sin_cpu = torch.randn((bsz, 1, seq, head_dim), dtype=torch.bfloat16)

        nxt_cpu = _run_step(
            ids_cpu, mask_cpu, emb_cpu, wqkv_cpu, wo_cpu, wgate_cpu, wup_cpu, wdown_cpu, lm_cpu, cos_cpu, sin_cpu
        )

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            nxt_d = _run_step(
                ids_cpu.to("densor:0"),
                mask_cpu.to("densor:0"),
                emb_cpu.to("densor:0"),
                wqkv_cpu.to("densor:0"),
                wo_cpu.to("densor:0"),
                wgate_cpu.to("densor:0"),
                wup_cpu.to("densor:0"),
                wdown_cpu.to("densor:0"),
                lm_cpu.to("densor:0"),
                cos_cpu.to("densor:0"),
                sin_cpu.to("densor:0"),
            )
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertIsNone(compare_tensors(nxt_d, nxt_cpu))
        del nxt_d
        gc.collect()
        densor.empty_cache()
        densor.synchronize()
        self.assertEqual(sum(int(w.get("num_shards", 0)) for w in densor.cluster_info()), 0)


if __name__ == "__main__":
    unittest.main()
