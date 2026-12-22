"""Tests for issue #48: native Qwen4 MoE, GatedDeltaNet, and PLE dispatch ops."""

from __future__ import annotations

import gc
import socket
import threading
import unittest
from typing import Any

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend, RpcCommand, StrictMode
from densor.judge.tolerances import compare_tensors
from densor.worker import DensorWorker, _serve_client


class _SpyWorker(DensorWorker):
    """In-process worker recording RPC commands and payload sizes for locality assertions."""

    def __init__(self, name: str, device: torch.device) -> None:
        """Initialize the spy worker.

        Args:
            name: Worker display name.
            device: Execution device (``cpu`` or ``mps``).
        """
        super().__init__(name=name, device=device)
        self.recorded_cmds: list[RpcCommand] = []
        self.grouped_mm_payload_bytes: list[int] = []
        self.get_shard_ids: list[int] = []

    def clear_recorded(self) -> None:
        """Clear previously recorded RPC commands and byte counters."""
        self.recorded_cmds.clear()
        self.grouped_mm_payload_bytes.clear()
        self.get_shard_ids.clear()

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
                    sub_cmd = RpcCommand(sub["cmd"])
                    self.recorded_cmds.append(sub_cmd)
                    if sub_cmd == RpcCommand.GROUPED_MM:
                        self.grouped_mm_payload_bytes.append(0)
                    elif sub_cmd == RpcCommand.GET and "shard_id" in sub:
                        self.get_shard_ids.append(int(sub["shard_id"]))
        else:
            self.recorded_cmds.append(cmd)
            if cmd == RpcCommand.GROUPED_MM:
                self.grouped_mm_payload_bytes.append(len(payload))
            elif cmd == RpcCommand.GET and "shard_id" in req:
                self.get_shard_ids.append(int(req["shard_id"]))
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


class TestQwen4NativeOps(unittest.TestCase):
    """Verify every Qwen4 MoE, GatedDeltaNet, and PLE op runs natively under ``strict('error')``."""

    workers: list[_SpyWorker]
    sockets: list[socket.socket]
    endpoints: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        """Start two local CPU workers and connect ``densor.RUNTIME``."""
        densor.RUNTIME.shutdown()
        cls.workers = []
        cls.sockets = []
        cls.endpoints = []
        for idx in range(2):
            w, srv, port = _start_worker(f"cpu{idx}", torch.device(Backend.CPU))
            cls.workers.append(w)
            cls.sockets.append(srv)
            cls.endpoints.append({"name": f"cpu{idx}", "host": "127.0.0.1", "port": port})
        densor.connect(cls.endpoints)

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down workers and close loopback sockets."""
        gc.collect()
        densor.empty_cache()
        densor.RUNTIME.shutdown()
        for w in cls.workers:
            w.close()
        for srv in cls.sockets:
            srv.close()

    def setUp(self) -> None:
        """Seed RNG and clear recorded worker commands."""
        torch.manual_seed(42)
        for w in self.workers:
            w.clear_recorded()

    def tearDown(self) -> None:
        """Restore strict mode and clean up ephemeral test shards."""
        densor.strict(StrictMode.OFF)
        gc.collect()
        densor.empty_cache()

    def test_grouped_mm_expert_parallel_and_sliced_mm_out_strict(self) -> None:
        """Verify ``_grouped_mm`` expert-parallel co-location, sentinel tails, and sliced ``mm.out``."""
        if not hasattr(torch, "_grouped_mm"):
            self.skipTest("torch._grouped_mm unavailable in this PyTorch build")

        a_c = torch.randn(8, 16, dtype=torch.bfloat16)
        w1_c = torch.randn(4, 32, 16, dtype=torch.bfloat16)
        w2_c = torch.randn(4, 16, 16, dtype=torch.bfloat16)
        # Leave last 2 rows as sentinel tail (offsets[-1] == 6 < 8) and expert 1 empty
        offs_c = torch.tensor([2, 2, 4, 6], dtype=torch.int32)

        def _ref_grouped(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((x.shape[0], w.shape[2]), dtype=x.dtype)
            st = 0
            for i, en in enumerate(offs.tolist()):
                if en > st:
                    torch.mm(x[st:en], w[i], out=out[st:en])
                st = en
            return out

        h1_c = _ref_grouped(a_c, w1_c.transpose(-2, -1), offs_c)
        gate_c, up_c = h1_c.chunk(2, dim=-1)
        act_c = F.silu(gate_c) * up_c
        h2_c = _ref_grouped(act_c, w2_c.transpose(-2, -1), offs_c)

        a_d = a_c.to("densor:0")
        w1_d = w1_c.to("densor:0")
        w2_d = w2_c.to("densor:0")
        offs_d = offs_c.to("densor:0")
        for w in self.workers:
            w.clear_recorded()

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            h1_d = torch._grouped_mm(a_d, w1_d.transpose(-2, -1), offs=offs_d)
            gate_d, up_d = h1_d.chunk(2, dim=-1)
            act_d = F.silu(gate_d) * up_d
            densor.synchronize()
            for w in self.workers:
                w.grouped_mm_payload_bytes.clear()
            h2_d = torch._grouped_mm(act_d, w2_d.transpose(-2, -1), offs=offs_d)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        # Second grouped_mm reuses h1_d's expert-offset shard split with zero payload bytes;
        # expert weights w1_d / w2_d and intermediate act_d are never gathered via GET.
        w1_sids = {sh.shard_id for sh in densor.RUNTIME._get_entry(w1_d).shards}
        w2_sids = {sh.shard_id for sh in densor.RUNTIME._get_entry(w2_d).shards}
        act_sids = {sh.shard_id for sh in densor.RUNTIME._get_entry(act_d).shards}
        protected_sids = w1_sids | w2_sids | act_sids
        for w in self.workers:
            self.assertEqual(w.grouped_mm_payload_bytes, [0], f"Expected zero-payload co-located 2nd grouped_mm on {w.name}")
            self.assertTrue(protected_sids.isdisjoint(set(w.get_shard_ids)), f"Unexpected GET on {w.name}: {w.get_shard_ids}")
        self.assertIsNone(compare_tensors(h1_d[:6], h1_c[:6]))
        self.assertIsNone(compare_tensors(h2_d[:6], h2_c[:6]))

        # Also verify sliced mm.out including a 0-row slice and single-shard transposed expert weights
        out_slice_d = torch.zeros((8, 32), dtype=torch.bfloat16, device="densor:0")
        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof_mm:
            st = 0
            for i, en in enumerate(offs_c.tolist()):
                torch.mm(a_d[st:en], w1_d.transpose(-2, -1)[i], out=out_slice_d[st:en])
                st = en
            densor.synchronize()
        self.assertEqual(prof_mm.result.fallback_ops, 0, f"Fallbacks: {prof_mm.result.fallback_ops_map}")
        self.assertIsNone(compare_tensors(out_slice_d[:6], h1_c[:6]))

    def _to_worker(self, t: torch.Tensor, worker: int | None) -> torch.Tensor:
        """Copy a CPU tensor to densor.

        Args:
            t: CPU tensor.
            worker: Worker for the whole tensor, or ``None`` to split it over all workers.

        Returns:
            Densor tensor.
        """
        if worker is None:
            return t.to("densor:0")
        with densor.RUNTIME.whole_tensors(worker):
            return t.to("densor:0")

    def _reads(self) -> int:
        """Count the shard reads since the last call.

        Returns:
            Number of ``GET`` commands on all workers.
        """
        densor.synchronize()
        count = sum(w.recorded_cmds.count(RpcCommand.GET) for w in self.workers)
        for w in self.workers:
            w.clear_recorded()
        return count

    def test_index_on_the_worker_of_the_source_is_not_read(self) -> None:
        """An index stays on the worker of a whole source, and all other cases give the same rows as before."""
        x = torch.randn(10, 4)
        indexes = {
            "plain": torch.tensor([7, 1, 7]),
            "int32": torch.tensor([4, 9], dtype=torch.int32),
            "empty": torch.tensor([], dtype=torch.int64),
            "strided": torch.arange(10),
        }
        for source in (0, None):
            x_d = self._to_worker(x, source)
            for name, idx in indexes.items():
                want = idx[1::3] if name == "strided" else idx
                for home in (0, 1, None):
                    with self.subTest(source=source, index=name, home=home):
                        idx_d = self._to_worker(idx, home)
                        if name == "strided":
                            idx_d = idx_d[1::3]
                        self._reads()
                        rows, columns = x_d[idx_d], x_d.index_select(1, idx_d % 4)
                        selected = x_d.index_select(0, idx_d)
                        reads = self._reads()
                        torch.testing.assert_close(rows.cpu(), x[want])
                        torch.testing.assert_close(selected.cpu(), x[want])
                        torch.testing.assert_close(columns.cpu(), x[:, want % 4])
                        if source == home == 0:
                            self.assertEqual(reads, 0)
                        elif name != "empty":
                            self.assertGreater(reads, 0)

    def test_negative_or_large_index_on_the_worker_raises(self) -> None:
        """The worker reports an index that ``index_select`` does not accept."""
        x_d = self._to_worker(torch.randn(10, 4), 0)
        for value in (-1, 10):
            idx_d = self._to_worker(torch.tensor([value]), 0)
            with self.subTest(value=value), self.assertRaisesRegex(densor.WorkerError, "out of range"):
                x_d.index_select(0, idx_d).cpu()

    def test_grouped_mm_offsets_stay_on_the_worker(self) -> None:
        """The worker reads the offsets itself when it has all expert weights and the offsets."""
        if not hasattr(torch, "_grouped_mm"):
            self.skipTest("torch._grouped_mm unavailable in this PyTorch build")
        a, w = torch.randn(8, 6), torch.randn(4, 6, 5)
        # Expert 1 has no tokens, and rows 6 and 7 belong to no expert.
        offs = torch.tensor([2, 2, 5, 6], dtype=torch.int32)
        expected = torch.cat([a[0:2] @ w[0], a[2:5] @ w[2], a[5:6] @ w[3]])
        spread = torch.stack([offs, offs + 9], dim=1).flatten()
        for weights, home, form in ((0, 0, "int32"), (0, 0, "int64"), (0, 0, "strided"), (0, 1, "int32"), (0, None, "int32"), (None, 0, "int32")):
            with self.subTest(weights=weights, home=home, form=form):
                a_d, w_d = self._to_worker(a, 0), self._to_worker(w, weights)
                offs_d = self._to_worker(spread, home)[::2] if form == "strided" else self._to_worker(offs, home)
                if form == "int64":
                    offs_d = self._to_worker(offs.long(), home)
                self._reads()
                out = torch.ops.aten._grouped_mm.default(a_d, w_d, offs_d, None, None)
                densor.synchronize()
                payloads = self.workers[0].grouped_mm_payload_bytes[:]
                reads = self._reads()
                result = out.cpu()
                self.assertEqual(tuple(result.shape), (8, 5))
                torch.testing.assert_close(result[:6], expected)
                if weights == home == 0:
                    self.assertEqual((reads, set(payloads)), (0, {0}))
                    self.assertEqual(int(result[6:].count_nonzero()), 0)
                else:
                    self.assertGreater(reads, 0)

    def test_grouped_mm_with_a_worker_without_rows(self) -> None:
        """With split expert weights, all tokens can use the experts of one worker."""
        if not hasattr(torch, "_grouped_mm"):
            self.skipTest("torch._grouped_mm unavailable in this PyTorch build")
        a, w = torch.randn(5, 6), torch.randn(4, 6, 5)
        for used, ends in ((0, [2, 5, 5, 5]), (2, [0, 0, 2, 5])):
            with self.subTest(used=used):
                a_d, w_d = self._to_worker(a, 0), self._to_worker(w, None)
                offs_d = self._to_worker(torch.tensor(ends, dtype=torch.int32), 0)
                out = torch.ops.aten._grouped_mm.default(a_d, w_d, offs_d, None, None)
                torch.testing.assert_close(out.cpu(), torch.cat([a[:2] @ w[used], a[2:] @ w[used + 1]]))

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_histc_of_integers_on_metal(self) -> None:
        """Count experts on Metal, which has no ``float64``, so the data must reach the CPU first."""
        worker = DensorWorker("w", torch.device(Backend.MPS))
        try:
            counts = worker._exec_histc_kernel(torch.tensor([0, 2, 2, 3], device=Backend.MPS), 4, 0, 3)
        finally:
            worker.close()
        self.assertEqual((counts.tolist(), counts.dtype), ([1, 0, 2, 1], torch.int64))

    def test_topk_sort_histc_and_indexing_strict(self) -> None:
        """Verify ``topk``, ``sort`` (``values_stable``), ``histc``, ``index``, and ``_index_put_impl_``."""
        logits_c = torch.randn(6, 4, dtype=torch.float32)
        logits_d = logits_c.to("densor:0")
        top_v_out = torch.empty((6, 2), dtype=torch.float32, device="densor:0")
        top_i_out = torch.empty((6, 2), dtype=torch.int64, device="densor:0")

        expert_ids_c = torch.tensor([2, 0, 3, 1, 2, 0, 1, 3], dtype=torch.int64)
        expert_ids_d = expert_ids_c.to("densor:0")
        sort_v_out = torch.empty_like(expert_ids_d)
        sort_i_out = torch.empty_like(expert_ids_d)

        hidden_c = torch.randn(4, 16, dtype=torch.bfloat16)
        hidden_d = hidden_c.to("densor:0")
        idx_out_d = torch.empty((8, 16), dtype=torch.bfloat16, device="densor:0")

        src_2d_c = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
        src_2d_d = src_2d_c.to("densor:0")
        idx_a_c = torch.tensor([0], dtype=torch.int64)
        idx_b_c = torch.tensor([1], dtype=torch.int64)
        idx_2d_out = torch.empty((1, 4, 8), dtype=torch.bfloat16, device="densor:0")

        inv_perm_d = torch.empty((8,), dtype=torch.int64, device="densor:0")
        arange_8 = torch.arange(8, dtype=torch.int64, device="densor:0")

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            tv, ti = torch.topk(logits_d, 2, dim=-1, out=(top_v_out, top_i_out))
            tv0, ti0 = torch.topk(logits_d, 3, dim=0)
            sv, si = torch.sort(expert_ids_d, dim=-1, stable=True, out=(sort_v_out, sort_i_out))
            sv0, si0 = torch.sort(logits_d, dim=0, descending=True)
            hist_i32 = torch.histc(sv.int(), bins=4, min=0, max=3)
            hist_auto = torch.histc(logits_d.reshape(-1), bins=4)
            gathered = torch.ops.aten.index.Tensor_out(hidden_d, [si // 2], out=idx_out_d)
            gathered_2d = torch.ops.aten.index.Tensor_out(
                src_2d_d, [idx_a_c.to("densor:0"), idx_b_c.to("densor:0")], out=idx_2d_out
            )
            inv_perm_d[si] = arange_8
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertIs(tv, top_v_out)
        self.assertIs(ti, top_i_out)
        self.assertIs(sv, sort_v_out)
        self.assertIs(si, sort_i_out)
        self.assertIs(gathered, idx_out_d)
        self.assertIs(gathered_2d, idx_2d_out)

        tv_c, ti_c = torch.topk(logits_c, 2, dim=-1)
        self.assertTrue(torch.allclose(tv.cpu(), tv_c))
        self.assertTrue(torch.equal(ti.cpu(), ti_c))
        tv0_c, ti0_c = torch.topk(logits_c, 3, dim=0)
        self.assertTrue(torch.allclose(tv0.cpu(), tv0_c))
        self.assertTrue(torch.equal(ti0.cpu(), ti0_c))

        sv_c, si_c = torch.sort(expert_ids_c, dim=-1, stable=True)
        self.assertTrue(torch.equal(sv.cpu(), sv_c))
        self.assertTrue(torch.equal(si.cpu(), si_c))
        sv0_c, si0_c = torch.sort(logits_c, dim=0, descending=True)
        self.assertTrue(torch.allclose(sv0.cpu(), sv0_c))
        self.assertTrue(torch.equal(si0.cpu(), si0_c))

        self.assertEqual(hist_i32.dtype, torch.int32)
        self.assertTrue(torch.equal(hist_i32.cpu(), torch.tensor([2, 2, 2, 2], dtype=torch.int32)))
        self.assertTrue(torch.allclose(hist_auto.cpu(), torch.histc(logits_c.reshape(-1), bins=4)))

        self.assertTrue(torch.equal(gathered.cpu(), hidden_c[si_c // 2]))
        self.assertTrue(torch.equal(gathered_2d.cpu(), src_2d_c[idx_a_c, idx_b_c]))

        inv_c = torch.empty((8,), dtype=torch.int64)
        inv_c[si_c] = torch.arange(8, dtype=torch.int64)
        self.assertTrue(torch.equal(inv_perm_d.cpu(), inv_c))

    def test_gated_deltanet_ops_strict(self) -> None:
        """Verify ``linalg_solve_triangular``, ``masked_fill_``, ``clamp_min``, ``softplus``, ``sign``, and mixed ``mul.out``."""
        eye = torch.eye(8, dtype=torch.float32).view(1, 1, 1, 8, 8).expand(2, 4, 1, 8, 8).clone()
        a_c = eye + torch.tril(torch.randn(2, 4, 1, 8, 8) * 0.05, diagonal=-1)
        b_c = torch.randn(2, 4, 1, 8, 8, dtype=torch.float32)
        mask_c = torch.triu(torch.ones((8, 8), dtype=torch.bool), diagonal=1)
        gate_c = torch.randn(2, 4, 4, 1, dtype=torch.bfloat16)
        beta_c = torch.randn(2, 4, 4, dtype=torch.float32)
        mul_a_c = torch.randn(16, 16, dtype=torch.bfloat16)
        mul_b_c = torch.randn(16, 16, dtype=torch.float32)

        a_d = a_c.to("densor:0")
        b_d = b_c.to("densor:0")
        mask_d = mask_c.to("densor:0")
        gate_d = gate_c.to("densor:0")
        beta_d = beta_c.to("densor:0")
        mul_a_d = mul_a_c.to("densor:0")
        mul_b_d = mul_b_c.to("densor:0")
        mul_out_d = torch.empty((16, 16), dtype=torch.float32, device="densor:0")
        clamp_out_d = torch.empty_like(gate_d)
        soft_out_d = torch.empty_like(beta_d)
        sign_out_d = torch.empty_like(gate_d)

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            solved_d = torch.linalg.solve_triangular(a_d, b_d, upper=False, left=True, unitriangular=True)
            masked_d = b_d.clone()
            masked_d.masked_fill_(mask_d, float("-inf"))
            clamped_d = torch.clamp_min(gate_d, 1e-6, out=clamp_out_d)
            soft_d = torch.ops.aten.softplus.out(beta_d, out=soft_out_d)
            signed_d = torch.sign(gate_d, out=sign_out_d)
            mixed_d = torch.mul(mul_a_d, mul_b_d, out=mul_out_d)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertIsNone(
            compare_tensors(solved_d, torch.linalg.solve_triangular(a_c, b_c, upper=False, left=True, unitriangular=True))
        )
        self.assertTrue(torch.equal(masked_d.cpu(), b_c.masked_fill(mask_c, float("-inf"))))
        self.assertTrue(torch.equal(clamped_d.cpu(), torch.clamp_min(gate_c, 1e-6)))
        self.assertIsNone(compare_tensors(soft_d, F.softplus(beta_c)))
        self.assertTrue(torch.equal(signed_d.cpu(), torch.sign(gate_c)))
        self.assertIsNone(compare_tensors(mixed_d, mul_a_c * mul_b_c))

    def test_ple_unfold_bitwise_modulo_cummax_scatter_searchsorted_strict(self) -> None:
        """Verify ``unfold``, bitwise ops, ``remainder``, ``floor_divide``, ``cummax``, ``gather``, ``scatter*``, and ``searchsorted``."""
        x_c = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        x_d = x_c.to("densor:0")

        ids_base_c = torch.tensor([0, 3, 5, 2, 4], dtype=torch.int64)
        ids_base_d = ids_base_c.to("densor:0")
        sub_out_d = torch.empty((1, 4), dtype=torch.int64, device="densor:0")

        # Mismatched split add.out: [4, 16] (2 shards) + [4, 16] (1 shard from [1, 4, 16])
        add_a_d = torch.randn(4, 16, dtype=torch.bfloat16, device="densor:0")
        add_b_base = torch.randn(1, 4, 16, dtype=torch.bfloat16, device="densor:0")
        add_b_d = add_b_base.squeeze(0)
        add_out_d = torch.empty((4, 16), dtype=torch.bfloat16, device="densor:0")

        seq_c = torch.tensor([[0, 2, 5, 9, 12]], dtype=torch.int64)
        q_c = torch.tensor([[1, 2, 6, 15]], dtype=torch.int64)
        seq_d = seq_c.to("densor:0")
        q_d = q_c.to("densor:0")

        sc_dst_c = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
        sc_idx_c = torch.tensor([[0, 2, 1, 5]], dtype=torch.int64)
        sc_src_c = torch.randn(1, 4, 16, dtype=torch.bfloat16)
        sc_dst_d = sc_dst_c.to("densor:0")
        sc_idx_d = sc_idx_c.to("densor:0").unsqueeze(-1).expand(1, 4, 16)
        sc_src_d = sc_src_c.to("densor:0")

        bool_a_c = torch.tensor([[True, False, True, False]])
        bool_b_c = torch.tensor([[True, True, False, False]])
        bool_a_d = bool_a_c.to("densor:0")
        bool_b_d = bool_b_c.to("densor:0")

        int_a_c = torch.tensor([[7, 13, 21, 5]], dtype=torch.int64)
        int_b_c = torch.tensor([[3, 5, 4, 2]], dtype=torch.int64)
        int_a_d = int_a_c.to("densor:0")
        int_b_d = int_b_c.to("densor:0")

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            unf_d = x_d.unfold(0, 1, 1).unfold(1, 2, 2).unfold(2, 8, 8)
            sub_res = torch.sub(ids_base_d[1:].unsqueeze(0), ids_base_d[:-1].unsqueeze(0), out=sub_out_d)
            ge_res = torch.ge(ids_base_d.unsqueeze(0), 2)
            add_res = torch.add(add_a_d, add_b_d, out=add_out_d)

            band = torch.bitwise_and(bool_a_d, bool_b_d)
            bor = torch.bitwise_or(bool_a_d, bool_b_d)
            bxor = torch.bitwise_xor(int_a_d, int_b_d)
            bnot = torch.bitwise_not(bool_a_d)
            rem = torch.remainder(int_a_d, int_b_d)
            fdiv = torch.ops.aten.floor_divide.default(int_a_d, 2)

            cm_v, cm_i = torch.cummax(int_a_d, dim=1)
            gat = torch.gather(int_a_d, 1, torch.tensor([[3, 1, 0, 2]], dtype=torch.int64, device="densor:0"))
            sc_val = torch.zeros((1, 4, 5), dtype=torch.bool, device="densor:0").scatter(
                -1, torch.tensor([[[0], [2], [4], [1]]], dtype=torch.int64, device="densor:0"), True
            )
            sc_add = torch.scatter_add(sc_dst_d, 1, sc_idx_d, sc_src_d)
            ss = torch.searchsorted(seq_d, q_d, out_int32=True, right=True)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertTrue(torch.equal(unf_d.cpu(), x_c.unfold(0, 1, 1).unfold(1, 2, 2).unfold(2, 8, 8)))
        self.assertTrue(torch.equal(sub_res.cpu(), (ids_base_c[1:] - ids_base_c[:-1]).unsqueeze(0)))
        self.assertTrue(torch.equal(ge_res.cpu(), (ids_base_c >= 2).unsqueeze(0)))
        self.assertTrue(torch.allclose(add_res.cpu(), add_a_d.cpu() + add_b_base.cpu().squeeze(0)))
        self.assertTrue(torch.equal(band.cpu(), bool_a_c & bool_b_c))
        self.assertTrue(torch.equal(bor.cpu(), bool_a_c | bool_b_c))
        self.assertTrue(torch.equal(bxor.cpu(), int_a_c ^ int_b_c))
        self.assertTrue(torch.equal(bnot.cpu(), ~bool_a_c))
        self.assertTrue(torch.equal(rem.cpu(), torch.remainder(int_a_c, int_b_c)))
        self.assertTrue(torch.equal(fdiv.cpu(), torch.ops.aten.floor_divide.default(int_a_c, 2)))
        cm_vc, cm_ic = torch.cummax(int_a_c, dim=1)
        self.assertTrue(torch.equal(cm_v.cpu(), cm_vc))
        self.assertTrue(torch.equal(cm_i.cpu(), cm_ic))
        # Verify 0-D cummax still delegates safely via fallback without skipping writes
        scalar_d = torch.tensor(5.0, device="densor:0")
        sv_0d, si_0d = torch.cummax(scalar_d, dim=0)
        self.assertEqual(sv_0d.cpu().item(), 5.0)
        self.assertEqual(si_0d.cpu().item(), 0)
        self.assertTrue(torch.equal(gat.cpu(), torch.gather(int_a_c, 1, torch.tensor([[3, 1, 0, 2]]))))
        self.assertTrue(
            torch.equal(
                sc_val.cpu(),
                torch.zeros((1, 4, 5), dtype=torch.bool).scatter(-1, torch.tensor([[[0], [2], [4], [1]]]), True),
            )
        )
        self.assertTrue(
            torch.allclose(sc_add.cpu(), torch.scatter_add(sc_dst_c, 1, sc_idx_c.unsqueeze(-1).expand(1, 4, 16), sc_src_c))
        )
        self.assertTrue(torch.equal(ss.cpu(), torch.searchsorted(seq_c, q_c, out_int32=True, right=True)))

    def test_synthetic_qwen4_moe_gdn_ple_block_strict_zero_leaks(self) -> None:
        """Verify a combined Qwen4 PLE + GatedDeltaNet + MoE block under ``strict('error')``."""
        hidden_c = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        router_w_c = torch.randn(4, 32, dtype=torch.bfloat16)
        gate_up_c = torch.randn(4, 32, 32, dtype=torch.bfloat16)
        down_c = torch.randn(4, 32, 16, dtype=torch.bfloat16)
        tri_a_c = (
            torch.eye(4, dtype=torch.float32).view(1, 1, 1, 4, 4)
            + torch.tril(torch.randn(1, 2, 1, 4, 4) * 0.05, diagonal=-1)
        )
        tri_b_c = torch.randn(1, 2, 1, 4, 8, dtype=torch.float32)

        def _run_block(
            hidden: torch.Tensor,
            router_w: torch.Tensor,
            gate_up: torch.Tensor,
            down: torch.Tensor,
            tri_a: torch.Tensor,
            tri_b: torch.Tensor,
            *,
            use_densor: bool,
        ) -> torch.Tensor:
            # 1. PLE-style unfold + remainder + cummax + searchsorted
            ple_view = hidden.unfold(1, 2, 2).reshape(1, 4, 32)
            ids = torch.arange(4, dtype=torch.int64, device=hidden.device).unsqueeze(0)
            valid = torch.ge(ids, 0) & ~torch.eq(ids, 99)
            _, _ = torch.cummax(ids, dim=1)
            _ = torch.searchsorted(ids, torch.tensor([[1, 3]], dtype=torch.int64, device=hidden.device), out_int32=True, right=True)
            _ = ple_view + valid.unsqueeze(-1).to(hidden.dtype)

            # 2. GatedDeltaNet-style solve_triangular + softplus + clamp_min + sign
            gdn_solved = torch.linalg.solve_triangular(tri_a, tri_b, upper=False, left=True, unitriangular=True)
            gdn_gate = torch.clamp_min(torch.sign(hidden), 0.0) * F.softplus(gdn_solved.reshape(1, 4, 16).to(torch.float32)).repeat(1, 1, 2)
            flat_x = (hidden + gdn_gate.to(hidden.dtype)).reshape(4, 32)

            # 3. MoE routing + grouped_mm + scatter_add writeback
            logits = F.linear(flat_x, router_w).float()
            top_w, top_idx = torch.topk(logits, 2, dim=-1)
            probs = F.softmax(top_w, dim=-1).reshape(-1).to(flat_x.dtype)
            exp_ids = top_idx.reshape(-1)
            exp_sorted, perm = torch.sort(exp_ids, stable=True)
            sel_x = flat_x[perm // 2]
            hist_in = exp_sorted.int() if use_densor else exp_sorted.float()
            counts = torch.histc(hist_in, bins=4, min=0, max=3)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            if use_densor and hasattr(torch, "_grouped_mm"):
                h1 = torch._grouped_mm(sel_x, gate_up.transpose(-2, -1), offs=offs)
            else:
                h1 = torch.zeros((sel_x.shape[0], gate_up.shape[1]), dtype=flat_x.dtype)
                st = 0
                for ei, en in enumerate(offs.tolist()):
                    if en > st:
                        torch.mm(sel_x[st:en], gate_up[ei].t(), out=h1[st:en])
                    st = en
            g, u = h1.chunk(2, dim=-1)
            act = F.silu(g) * u
            if use_densor and hasattr(torch, "_grouped_mm"):
                h2 = torch._grouped_mm(act, down.transpose(-2, -1), offs=offs)
            else:
                h2 = torch.zeros((act.shape[0], down.shape[1]), dtype=flat_x.dtype)
                st = 0
                for ei, en in enumerate(offs.tolist()):
                    if en > st:
                        torch.mm(act[st:en], down[ei].t(), out=h2[st:en])
                    st = en
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
            unperm = h2[inv_perm] * probs.unsqueeze(-1)
            return unperm.view(4, 2, 32).sum(dim=1)

        ref_out = _run_block(hidden_c, router_w_c, gate_up_c, down_c, tri_a_c, tri_b_c, use_densor=False)
        hidden_d = hidden_c.to("densor:0")
        router_w_d = router_w_c.to("densor:0")
        gate_up_d = gate_up_c.to("densor:0")
        down_d = down_c.to("densor:0")
        tri_a_d = tri_a_c.to("densor:0")
        tri_b_d = tri_b_c.to("densor:0")

        with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
            out_d = _run_block(hidden_d, router_w_d, gate_up_d, down_d, tri_a_d, tri_b_d, use_densor=True)
            densor.synchronize()

        self.assertEqual(prof.result.fallback_ops, 0, f"Fallbacks: {prof.result.fallback_ops_map}")
        self.assertIsNone(compare_tensors(out_d, ref_out))

        del hidden_d, router_w_d, gate_up_d, down_d, tri_a_d, tri_b_d, out_d
        gc.collect()
        densor.empty_cache()
        densor.synchronize()
        for info in densor.cluster_info():
            self.assertEqual(int(info.get("num_shards", 0)), 0, info)


if __name__ == "__main__":
    unittest.main()
