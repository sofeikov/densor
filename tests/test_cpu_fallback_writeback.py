"""Tests for list[Tensor] in-place writeback in DensorRuntime._cpu_fallback."""

from __future__ import annotations

import socket
import threading
import unittest
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from unittest.mock import patch

import torch

import densor
import densor.runtime as runtime_mod
from densor.enums import Backend
from densor.worker import DensorWorker, _serve_client


def _start_cpu_worker(name: str) -> tuple[DensorWorker, socket.socket, int]:
    """Start an in-process CPU worker listening on an ephemeral localhost port."""
    worker = DensorWorker(name=name, device=torch.device(Backend.CPU))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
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


class CpuFallbackWritebackTests(unittest.TestCase):
    """Tests verifying list/tuple in-place writeback and optimizer parity in CPU fallback."""

    _servers: list[socket.socket] = []
    _workers: list[DensorWorker] = []

    @classmethod
    def setUpClass(cls) -> None:
        """Start two local CPU workers and connect the Densor cluster."""
        w0, srv0, p0 = _start_cpu_worker("test-cpu-0")
        w1, srv1, p1 = _start_cpu_worker("test-cpu-1")
        cls._servers = [srv0, srv1]
        cls._workers = [w0, w1]
        densor.connect([
            {"name": "test-cpu-0", "host": "127.0.0.1", "port": p0},
            {"name": "test-cpu-1", "host": "127.0.0.1", "port": p1},
        ])

    @classmethod
    def tearDownClass(cls) -> None:
        """Close the Densor cluster and worker sockets."""
        if densor.RUNTIME._cluster is not None:
            densor.RUNTIME._cluster.close()
            densor.RUNTIME._cluster = None
        for srv in cls._servers:
            srv.close()
        for worker in cls._workers:
            worker.close()
        cls._servers.clear()
        cls._workers.clear()

    def test_direct_cpu_fallback_foreach_ops_write_back_lists_and_tuples(self) -> None:
        """Verify direct ``_cpu_fallback`` foreach ops write back modified tensor lists/tuples."""
        torch.manual_seed(11)
        c1 = torch.randn(10, 4)
        c2 = torch.randn(7)
        d1 = c1.to("densor:0")
        d2 = c2.to("densor:0")

        # aten::_foreach_add_.Scalar on list
        torch.ops.aten._foreach_add_.Scalar([c1, c2], 2.5)
        densor.RUNTIME._cpu_fallback("aten::_foreach_add_", "Scalar", ([d1, d2], 2.5))
        self.assertTrue(torch.allclose(d1.cpu(), c1))
        self.assertTrue(torch.allclose(d2.cpu(), c2))

        # aten::_foreach_mul_.List (only first list is writable)
        m1_c = torch.randn(10, 4)
        m2_c = torch.randn(7)
        m1_d = m1_c.to("densor:0")
        m2_d = m2_c.to("densor:0")
        m1_d_before = m1_d.cpu().clone()

        torch.ops.aten._foreach_mul_.List([c1, c2], [m1_c, m2_c])
        densor.RUNTIME._cpu_fallback("aten::_foreach_mul_", "List", ([d1, d2], [m1_d, m2_d]))
        self.assertTrue(torch.allclose(d1.cpu(), c1))
        self.assertTrue(torch.allclose(d2.cpu(), c2))
        self.assertTrue(torch.equal(m1_d.cpu(), m1_d_before))

        # aten::_foreach_addcdiv_.Scalar (three lists, only first writable)
        n1_c = torch.ones(10, 4) * 2.0
        n2_c = torch.ones(7) * 3.0
        n1_d = n1_c.to("densor:0")
        n2_d = n2_c.to("densor:0")
        torch.ops.aten._foreach_addcdiv_.Scalar([c1, c2], [m1_c, m2_c], [n1_c, n2_c], 0.5)
        densor.RUNTIME._cpu_fallback(
            "aten::_foreach_addcdiv_",
            "Scalar",
            ([d1, d2], [m1_d, m2_d], [n1_d, n2_d], 0.5),
        )
        self.assertTrue(torch.allclose(d1.cpu(), c1))
        self.assertTrue(torch.allclose(d2.cpu(), c2))

        # aten::_foreach_zero_ on a tuple argument
        torch.ops.aten._foreach_zero_([c1, c2])
        densor.RUNTIME._cpu_fallback("aten::_foreach_zero_", "default", ((d1, d2),))
        self.assertTrue(torch.equal(d1.cpu(), c1))
        self.assertTrue(torch.equal(d2.cpu(), c2))

    def test_direct_cpu_fallback_duplicate_and_overlapping_views(self) -> None:
        """Verify duplicate tensors, overlapping slices, and transposed views write back properly."""
        # Duplicate tensor in writable list accumulates both updates
        a_c = torch.tensor([1.0, 2.0, 3.0, 4.0])
        a_d = a_c.to("densor:0")
        torch.ops.aten._foreach_add_.Scalar([a_c, a_c], 1.0)
        densor.RUNTIME._cpu_fallback("aten::_foreach_add_", "Scalar", ([a_d, a_d], 1.0))
        self.assertTrue(torch.allclose(a_d.cpu(), a_c))

        # Overlapping strided slices share underlying storage in CPU fallback
        v_c = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        v_d = v_c.to("densor:0")
        torch.ops.aten._foreach_add_.Scalar([v_c[:4], v_c[1:]], 10.0)
        densor.RUNTIME._cpu_fallback("aten::_foreach_add_", "Scalar", ([v_d[:4], v_d[1:]], 10.0))
        self.assertTrue(torch.allclose(v_d.cpu(), v_c))

        # Non-contiguous transpose view
        t_c = torch.arange(12.0).reshape(3, 4)
        t_d = t_c.to("densor:0")
        torch.ops.aten._foreach_mul_.Scalar([t_c.t()], 3.0)
        densor.RUNTIME._cpu_fallback("aten::_foreach_mul_", "Scalar", ([t_d.t()], 3.0))
        self.assertTrue(torch.allclose(t_d.cpu(), t_c))

    def test_aliased_multi_output_and_list_return_identity(self) -> None:
        """Verify multi-output ``*_out`` and aliased ``list[Tensor]`` returns preserve identity."""
        # Multi-output *_out returns tuple aliasing the original densor out tensors
        x_c = torch.tensor([[3.0, 1.0, 2.0], [9.0, 4.0, 7.0], [5.0, 8.0, 6.0]])
        x_d = x_c.to("densor:0")
        out_v_c = torch.empty_like(x_c)
        out_i_c = torch.empty(x_c.shape, dtype=torch.long)
        out_v_d = torch.empty_like(x_d)
        out_i_d = torch.empty(x_d.shape, dtype=torch.long)

        res_c = torch.sort(x_c, dim=-1, out=(out_v_c, out_i_c))
        res_d = torch.sort(x_d, dim=-1, out=(out_v_d, out_i_d))
        self.assertIs(res_d.values, out_v_d)
        self.assertIs(res_d.indices, out_i_d)
        self.assertTrue(torch.equal(out_v_d.cpu(), res_c.values))
        self.assertTrue(torch.equal(out_i_d.cpu(), res_c.indices))

        # Simulated op with writable Tensor(a!)[] returning an aliased list[Tensor]
        t0 = torch.tensor([1.0, 2.0], device="densor:0")
        t1 = torch.tensor([3.0, 4.0, 5.0], device="densor:0")

        class _FakeAliasedListOp:
            _schema = SimpleNamespace(
                arguments=[
                    SimpleNamespace(
                        name="self",
                        type="Tensor[]",
                        kwarg_only=False,
                        is_out=False,
                        alias_info=SimpleNamespace(is_write=True),
                    ),
                    SimpleNamespace(
                        name="scalar",
                        type="Scalar",
                        kwarg_only=False,
                        is_out=False,
                        alias_info=None,
                    ),
                ]
            )

            def __call__(self, tensors: list[torch.Tensor], scalar: float) -> list[torch.Tensor]:
                for t in tensors:
                    t.add_(scalar)
                return tensors

        with patch.object(runtime_mod, "_resolve_cpu_op", return_value=_FakeAliasedListOp()):
            ret = densor.RUNTIME._cpu_fallback("aten::_fake_foreach_ret_", "Scalar", ([t0, t1], 5.0))

        self.assertIsInstance(ret, list)
        self.assertEqual(len(ret), 2)
        self.assertIs(ret[0], t0)
        self.assertIs(ret[1], t1)
        self.assertTrue(torch.allclose(t0.cpu(), torch.tensor([6.0, 7.0])))
        self.assertTrue(torch.allclose(t1.cpu(), torch.tensor([8.0, 9.0, 10.0])))

    def _run_optimizer_parity(
        self,
        opt_factory: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer],
        steps: int = 3,
    ) -> None:
        """Run ``steps`` training iterations comparing CPU reference and Densor optimizer parity."""
        torch.manual_seed(42)
        model_cpu = torch.nn.Sequential(
            torch.nn.Linear(8, 12),
            torch.nn.ReLU(),
            torch.nn.Linear(12, 4),
        )
        model_d = torch.nn.Sequential(
            torch.nn.Linear(8, 12),
            torch.nn.ReLU(),
            torch.nn.Linear(12, 4),
        )
        model_d.load_state_dict(model_cpu.state_dict())
        model_d = model_d.to("densor:0")

        init_weights = [p.detach().cpu().clone() for p in model_d.parameters()]
        opt_cpu = opt_factory(model_cpu.parameters())
        opt_d = opt_factory(model_d.parameters())

        for _ in range(steps):
            x = torch.randn(10, 8)
            opt_cpu.zero_grad()
            (model_cpu(x) ** 2).sum().backward()
            opt_cpu.step()

            opt_d.zero_grad()
            (model_d(x.to("densor:0")) ** 2).sum().backward()
            opt_d.step()

        for p_init, p_cpu, p_d in zip(init_weights, model_cpu.parameters(), model_d.parameters(), strict=True):
            self.assertFalse(torch.equal(p_d.cpu(), p_init))
            self.assertTrue(torch.allclose(p_d.cpu(), p_cpu, atol=1e-5, rtol=1e-4))

    def test_adamw_default_foreach_and_fused_parity(self) -> None:
        """Verify AdamW parity across default, ``foreach=True``, and ``fused=True`` modes."""
        self._run_optimizer_parity(lambda params: torch.optim.AdamW(params, lr=1e-3))
        self._run_optimizer_parity(lambda params: torch.optim.AdamW(params, lr=1e-3, foreach=True))
        self._run_optimizer_parity(lambda params: torch.optim.AdamW(params, lr=1e-3, fused=True))

    def test_sgd_default_foreach_and_fused_parity(self) -> None:
        """Verify SGD parity across default, ``foreach=True``, and ``fused=True`` modes."""
        self._run_optimizer_parity(lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9))
        self._run_optimizer_parity(lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9, foreach=True))
        self._run_optimizer_parity(lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9, fused=True))

    def test_clip_grad_norm_parity(self) -> None:
        """Verify ``clip_grad_norm_`` matches CPU behavior for L2 and infinity norms."""
        for foreach_opt, norm_type in [(None, 2.0), (True, 2.0), (True, float("inf"))]:
            with self.subTest(foreach=foreach_opt, norm_type=norm_type):
                torch.manual_seed(7)
                m_cpu = torch.nn.Sequential(
                    torch.nn.Linear(8, 12),
                    torch.nn.ReLU(),
                    torch.nn.Linear(12, 4),
                )
                m_d = torch.nn.Sequential(
                    torch.nn.Linear(8, 12),
                    torch.nn.ReLU(),
                    torch.nn.Linear(12, 4),
                )
                m_d.load_state_dict(m_cpu.state_dict())
                m_d = m_d.to("densor:0")

                x = torch.randn(10, 8)
                (m_cpu(x) ** 2).sum().backward()
                (m_d(x.to("densor:0")) ** 2).sum().backward()

                grads_before: list[torch.Tensor] = []
                for p in m_d.parameters():
                    assert p.grad is not None
                    grads_before.append(p.grad.detach().cpu().clone())
                norm_cpu = torch.nn.utils.clip_grad_norm_(
                    m_cpu.parameters(), 1.0, norm_type=norm_type, foreach=foreach_opt
                )
                norm_d = torch.nn.utils.clip_grad_norm_(
                    m_d.parameters(), 1.0, norm_type=norm_type, foreach=foreach_opt
                )

                self.assertTrue(torch.allclose(norm_d.cpu(), norm_cpu, atol=1e-5, rtol=1e-4))
                for g_before, p_cpu, p_d in zip(grads_before, m_cpu.parameters(), m_d.parameters(), strict=True):
                    assert p_d.grad is not None and p_cpu.grad is not None
                    self.assertFalse(torch.equal(p_d.grad.cpu(), g_before))
                    self.assertTrue(torch.allclose(p_d.grad.cpu(), p_cpu.grad, atol=1e-5, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
