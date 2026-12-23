"""Tests for running operations on the worker that holds their pinned weights."""

from __future__ import annotations

import copy
import gc
import inspect
import itertools
import threading
import time
import unittest
import weakref
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.client import WorkerError
from densor.enums import Backend, NodeEventKind, RpcCommand
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.p2p import is_link_failure

_CONTROL_COMMANDS = {RpcCommand.ALLOC_EMPTY, RpcCommand.FREE, RpcCommand.SEND_SHARD, RpcCommand.RECV_SHARD}


class _Block(torch.nn.Module):
    """Small transformer layer with attention, RMS norm, and a gated MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
            heads: Number of attention heads.
        """
        super().__init__()
        self.heads: int = heads
        self.norm: torch.nn.RMSNorm = torch.nn.RMSNorm(dim)
        self.qkv: torch.nn.Linear = torch.nn.Linear(dim, 3 * dim)
        self.out: torch.nn.Linear = torch.nn.Linear(dim, dim, bias=False)
        self.up: torch.nn.Linear = torch.nn.Linear(dim, 2 * dim, bias=False)
        self.gate: torch.nn.Linear = torch.nn.Linear(dim, 2 * dim, bias=False)
        self.down: torch.nn.Linear = torch.nn.Linear(2 * dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            scale: Table that every layer uses, like rotary ``cos`` and ``sin``.
            past: Cached keys and values.

        Returns:
            New hidden state and the updated cache.
        """
        b, s, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = q * scale, k * scale
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.out(att.transpose(1, 2).reshape(b, s, d))
        return x + self.down(F.silu(self.gate(x)) * self.up(x)), (k, v)


class _TinyLM(torch.nn.Module):
    """Language model with four layers and a head tied to the embedding."""

    def __init__(self) -> None:
        """Create the model with fixed weights."""
        super().__init__()
        torch.manual_seed(0)
        self.embed: torch.nn.Embedding = torch.nn.Embedding(50, 32)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(_Block(32, 4) for _ in range(4))
        self.head: torch.nn.Linear = torch.nn.Linear(32, 50, bias=False)

    def forward(self, ids: torch.Tensor, past: list[Any] | None = None) -> tuple[torch.Tensor, list[Any]]:
        """Compute logits.

        Args:
            ids: Token ids ``[B, S]``.
            past: Cached keys and values for each layer.

        Returns:
            Logits and the updated cache.
        """
        x = self.embed(ids)
        scale = torch.ones((1, 1, ids.shape[1], 1), device=ids.device) * 0.5
        cache: list[Any] = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, scale, None if past is None else past[i])
            cache.append(kv)
        return self.head(x), cache


class _PythonRMSNorm(torch.nn.Module):
    """RMS norm of single operations that uses its weight last, as in many ``transformers`` models."""

    def __init__(self, dim: int) -> None:
        """Create the norm.

        Args:
            dim: Hidden size.
        """
        super().__init__()
        self.weight: torch.nn.Parameter = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension.

        Args:
            x: Hidden state.

        Returns:
            Normalized hidden state.
        """
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))


def _pipeline(model: _TinyLM) -> _TinyLM:
    """Place the first two layers on worker 0 and the rest on worker 1.

    Args:
        model: CPU model.

    Returns:
        Placed copy of ``model``.
    """
    device_map = {"embed": "densor:worker:0", "head": "densor:worker:1"}
    device_map |= {f"layers.{i}": f"densor:worker:{i // 2}" for i in range(4)}
    placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
    assert isinstance(placed, _TinyLM)
    return placed


class _RpcLog:
    """Record the requests that the controller sends."""

    def __init__(self) -> None:
        """Create an empty log."""
        self.items: list[tuple[int, str, int]] = []
        self._orig: Any = None

    def __enter__(self) -> _RpcLog:
        """Start recording.

        Returns:
            This log.
        """
        self._orig = densor.RUNTIME._dispatch_rpc

        def _spy(items: list[Any], *args: Any, **kwargs: Any) -> Any:
            """Record ``items`` and forward them."""
            self.items.extend((w, req["cmd"], len(raw)) for w, req, raw in items)
            return self._orig(items, *args, **kwargs)

        densor.RUNTIME.__dict__["_dispatch_rpc"] = _spy
        return self

    def __exit__(self, *_exc: object) -> None:
        """Stop recording."""
        densor.RUNTIME.__dict__.pop("_dispatch_rpc", None)

    def count(self, cmd: RpcCommand) -> int:
        """Return the number of requests with one command.

        Args:
            cmd: Command to count.

        Returns:
            Number of requests.
        """
        return sum(1 for _, c, _ in self.items if c == cmd)

    def compute_workers(self) -> list[int]:
        """Return the worker of each compute request, without repeats in a row.

        Returns:
            Worker indices in execution order.
        """
        order: list[int] = []
        for worker, cmd, _ in self.items:
            if cmd not in _CONTROL_COMMANDS and (not order or order[-1] != worker):
                order.append(worker)
        return order


def _pin(t: torch.Tensor, worker: int) -> torch.Tensor:
    """Put a CPU tensor on one worker.

    Args:
        t: CPU tensor.
        worker: Worker index.

    Returns:
        Pinned densor tensor.
    """
    rt = densor.RUNTIME
    shape = tuple(t.shape)
    out = rt._wrap_shards(shape, t.dtype, rt._plan_shards(shape, worker_idx=worker), placement=f"Worker(w{worker})")
    rt._scatter_base_cpu(rt._get_entry(out), t)
    return out


def _worker_of(t: torch.Tensor) -> int:
    """Return the single worker that holds ``t``.

    Args:
        t: Densor tensor.

    Returns:
        Worker index.
    """
    (shard,) = densor.RUNTIME._get_entry(t).shards
    return shard.worker_idx


class ComputeFollowsWeightsTests(unittest.TestCase):
    """Check placement, results, and replicas on two CPU workers."""

    def setUp(self) -> None:
        """Start two in-process workers."""
        self.cluster: LocalCluster = LocalCluster(num_workers=2, device="cpu")
        self.cluster.__enter__()
        self.addCleanup(self.cluster.__exit__, None, None, None)

    def test_cached_decode_runs_each_layer_on_its_worker(self) -> None:
        """Check the command order, the payload size, and the logits of a cached step."""
        ref = _TinyLM().eval()
        model = _pipeline(ref)
        ids, step = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5]])
        with torch.no_grad(), densor.strict("error"):
            want, want_past = ref(ids)
            got, past = model(ids.to("densor:0"))
            torch.testing.assert_close(got.cpu(), want)
            self.assertEqual([_worker_of(k) for k, _ in past], [0, 0, 1, 1])
            want, _ = ref(step, want_past)
            step_d = step.to("densor:0")
            with _RpcLog() as log:
                got, _ = model(step_d, past)
            torch.testing.assert_close(got.cpu(), want)
        self.assertEqual(log.compute_workers(), [0, 1])
        self.assertLess(sum(n for _, _, n in log.items), 1024)

    def test_batch_that_is_split_over_the_workers(self) -> None:
        """Check a two-row input, which starts with one row on each worker."""
        ref = _TinyLM().eval()
        model = _pipeline(ref)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        ids_d = ids.to("densor:0")
        self.assertEqual(len(densor.RUNTIME._get_entry(ids_d).shards), 2)
        with torch.no_grad():
            torch.testing.assert_close(model(ids_d)[0].cpu(), ref(ids)[0])

    def test_hidden_state_crosses_a_stage_boundary_once(self) -> None:
        """The input of the next stage moves one time, also when the weight is not in the first operation."""
        model = _TinyLM()
        for module in model.layers:
            assert isinstance(module, _Block)
            setattr(module, "norm", _PythonRMSNorm(32))  # noqa: B010
        ids = torch.randint(0, 50, (1, 9))
        want, past = model(ids)
        placed = _pipeline(model)
        runtime = densor.RUNTIME
        moved: list[tuple[int, ...]] = []
        original = runtime._copy_to_worker

        def _copy(src: torch.Tensor, worker_idx: int) -> torch.Tensor:
            """Record the shape and copy.

            Args:
                src: Source tensor.
                worker_idx: Destination worker.

            Returns:
                Copy on the destination worker.
            """
            moved.append(tuple(src.shape))
            return original(src, worker_idx)

        with (
            torch.no_grad(),
            runtime.whole_tensors(0),
            mock.patch.object(type(runtime), "_copy_to_worker", lambda _self, src, worker_idx: _copy(src, worker_idx)),
        ):
            got, cache = placed(ids.to("densor:0"))
            self.assertEqual(moved.count((1, 9, 32)), 1, moved)
            got = got.cpu()
            moved.clear()
            token = torch.tensor([[7]])
            step = placed(token.to("densor:0"), cache)[0].cpu()
            self.assertEqual(moved.count((1, 1, 32)), 1, moved)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(step, model(token, past)[0], rtol=1e-4, atol=1e-4)
        # The backward pass needs the original input, so training does not use the moved copy.
        placed(ids.to("densor:0"))[0].sum().backward()
        model(ids)[0].sum().backward()
        assert placed.embed.weight.grad is not None and model.embed.weight.grad is not None
        torch.testing.assert_close(placed.embed.weight.grad.cpu(), model.embed.weight.grad, rtol=1e-3, atol=1e-3)

    def test_module_that_writes_to_its_input(self) -> None:
        """A write inside the next stage gives the CPU result, and a second dispatch adds no second hook."""

        class _AddOne(torch.nn.Module):
            """Module that changes its input in place."""

            def __init__(self) -> None:
                """Create the module."""
                super().__init__()
                self.weight: torch.nn.Parameter = torch.nn.Parameter(torch.full((4,), 2.0))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Add one to the input and scale it.

                Args:
                    x: Input that changes.

                Returns:
                    Scaled input.
                """
                x += 1
                return x * self.weight

        model = torch.nn.Sequential(_AddOne(), _AddOne(), _AddOne())
        device_map = {"0": "densor:worker:0", "1": "densor:worker:1", "2": "densor:worker:0"}
        placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
        hooks = [len(m._forward_pre_hooks) for m in placed.children()]
        placed = apply_heterogeneous_dispatch(placed, device_map)
        self.assertEqual([len(m._forward_pre_hooks) for m in placed.children()], hooks)
        with torch.no_grad():
            x = torch.arange(4.0)
            want_x, got_x = x.clone(), x.to("densor:0")
            want, got = model(want_x), placed(got_x)
            torch.testing.assert_close(got.cpu(), want)
            # The caller can see the write, as without the hook.
            torch.testing.assert_close(got_x.cpu(), want_x)

    def test_input_that_is_not_read_does_not_move(self) -> None:
        """A module that uses only a part of its input moves only this part."""

        class _First(torch.nn.Linear):
            """Layer that uses only the first row."""

            def forward(self, input: torch.Tensor) -> torch.Tensor:
                """Calculate the result of the first row.

                Args:
                    input: Rows.

                Returns:
                    One row.
                """
                return super().forward(input[:1])

        model = torch.nn.Sequential(torch.nn.Linear(4, 4), _First(4, 2))
        placed = apply_heterogeneous_dispatch(copy.deepcopy(model), {"0": "densor:worker:0", "1": "densor:worker:1"})
        runtime = densor.RUNTIME
        x = torch.randn(6, 4)
        with torch.no_grad(), mock.patch.object(runtime, "_copy_to_worker", wraps=runtime._copy_to_worker) as moves:
            torch.testing.assert_close(placed(x.to("densor:0")).cpu(), model(x))
        self.assertEqual([tuple(call.args[0].shape) for call in moves.call_args_list if call.args[1] == 1], [(1, 4)])

    def test_training_step_matches_cpu(self) -> None:
        """Check gradients and one optimizer step across the stage boundary."""
        ref = _TinyLM()
        model = _pipeline(ref)
        ids, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([2, 3, 4, 5])
        for net, dev in ((ref, "cpu"), (model, "densor:0")):
            opt = torch.optim.SGD(net.parameters(), lr=0.1)
            F.cross_entropy(net(ids.to(dev))[0].view(-1, 50), labels.to(dev)).backward()
            opt.step()
        for (name, p), q in zip(ref.named_parameters(), model.parameters(), strict=True):
            assert p.grad is not None and q.grad is not None
            torch.testing.assert_close(q.grad.cpu(), p.grad, msg=lambda m, n=name: f"{n}: {m}")
            torch.testing.assert_close(q.detach().cpu(), p.detach(), msg=lambda m, n=name: f"{n}: {m}")

    def test_replica_moves_once_and_follows_writes(self) -> None:
        """Check that a moved operand is reused, and is dropped when its source changes."""
        x, w = torch.randn(3, 4), torch.randn(4, 4)
        xd, wd = _pin(x, 0), _pin(w, 1)
        densor.RUNTIME._get_entry(xd).placement = "Single"
        with _RpcLog() as log:
            first, second = torch.mm(xd, wd), torch.mm(xd, wd)
        self.assertEqual((_worker_of(first), _worker_of(second)), (1, 1))
        self.assertEqual(len(densor.RUNTIME._get_entry(xd).replicas), 1)
        self.assertLessEqual(log.count(RpcCommand.GET), 1)
        xd[1].fill_(7.0)
        x[1].fill_(7.0)
        self.assertEqual(densor.RUNTIME._get_entry(xd).replicas, {})
        torch.testing.assert_close(torch.mm(xd, wd).cpu(), x @ w)
        xd.copy_(x + 1)
        torch.testing.assert_close(torch.mm(xd, wd).cpu(), (x + 1) @ w)

    def test_out_argument_that_is_also_an_operand(self) -> None:
        """Check that writing the result over a moved operand leaves no old copy."""
        a, w = torch.randn(4, 4), torch.randn(4, 4)
        ad, wd = a.to("densor:0")[:1].clone(), _pin(w[:1], 1)
        torch.add(ad, wd, out=ad)
        torch.testing.assert_close(torch.mul(ad, wd).cpu(), (a[:1] + w[:1]) * w[:1])

    def test_views_and_slices_move_correctly(self) -> None:
        """Check transposed, expanded, and sliced operands, and the limit on cached slices."""
        x, w = torch.randn(1, 24), torch.randn(4, 4)
        xd, wd = x.to("densor:0"), _pin(w, 1)
        torch.testing.assert_close(torch.mm(xd.view(4, 6).t()[:, :], wd).cpu(), x.view(4, 6).t() @ w)
        torch.testing.assert_close((xd[:, :1].expand(4, 4) * wd).cpu(), x[:, :1].expand(4, 4) * w)
        yd = x.to("densor:0")
        for i in range(12):
            torch.testing.assert_close((yd[:, i : i + 4] * wd).cpu(), x[:, i : i + 4] * w)
        self.assertLessEqual(len(densor.RUNTIME._get_entry(yd).replicas), 8)

    def test_in_place_write_stays_on_the_target(self) -> None:
        """Check that a write goes to the original tensor, not to a copy."""
        t, w = torch.randn(1, 4), torch.randn(1, 4)
        td, wd = t.to("densor:0"), _pin(w, 1)
        self.assertEqual(_worker_of(td), 0)
        td.add_(wd)
        self.assertEqual(_worker_of(td), 0)
        torch.testing.assert_close(td.cpu(), t + w)

    def test_in_place_update_does_not_move_a_pinned_weight(self) -> None:
        """Check an update of a pinned tensor from a larger pinned tensor on another worker."""
        t, u = torch.randn(1, 4), torch.randn(4, 4)
        td, ud = _pin(t, 0), _pin(u, 1)
        td.add_(ud[2:3])
        self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(td), 0)
        torch.testing.assert_close(td.cpu(), t + u[2:3])

    def test_large_split_tensor_is_not_collected(self) -> None:
        """Check that a lookup in a split table leaves the table split during a stage."""
        table, w = torch.randn(64, 4), torch.randn(4, 4)
        td, wd = table.to("densor:0"), _pin(w, 1)
        torch.mm(torch.randn(1, 4).to("densor:0"), wd)
        idx = torch.tensor([[3, 40]]).to("densor:0")
        self.assertEqual(_worker_of(idx), 1)
        got = F.embedding(idx, td)
        self.assertEqual(densor.RUNTIME._get_entry(td).replicas, {})
        torch.testing.assert_close(got.cpu(), table[[3, 40]][None])

    def test_lookup_in_a_pinned_table_stays_on_its_worker(self) -> None:
        """Check that the rows of a table on one worker, and an index on this worker, do not pass through the controller."""
        cluster = densor.RUNTIME._get_cluster()
        moved: list[int] = []
        cluster.set_rpc_observer(lambda _name, _cmd, sent, received, _resp: moved.append(sent + received))
        for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn):
            table = torch.randn(50, 256).to(dtype)
            td = _pin(table, 1)
            for idx in (torch.tensor([[3, 40, 0], [7, 7, 49]]), torch.tensor([5]), torch.tensor(11), torch.zeros(2, 0, dtype=torch.long)):
                with self.subTest(dtype=dtype, shape=tuple(idx.shape)):
                    placed = idx.to("densor:0")
                    densor.synchronize()
                    moved.clear()
                    got = F.embedding(placed, td)
                    densor.synchronize()
                    self.assertLessEqual(sum(moved), 4 * 8 * max(1, idx.numel()))
                    self.assertEqual(_worker_of(got), 1)
                    self.assertEqual(got.dtype, dtype)
                    self.assertTrue(torch.equal(got.cpu().float(), table.float()[idx]))
        with densor.RUNTIME.whole_tensors(1):
            placed = torch.tensor([[3, 40], [7, 49]]).to("densor:0")
            densor.synchronize()
            moved.clear()
            got = F.embedding(placed.t(), td)
            densor.synchronize()
            self.assertEqual(sum(moved), 0)
            self.assertTrue(torch.equal(got.cpu().float(), table.float()[torch.tensor([[3, 7], [40, 49]])]))
        for bad in (50, -1):
            with self.assertRaisesRegex(WorkerError, "out of range"):
                F.embedding(torch.tensor([bad]).to("densor:0"), td).cpu()

    def test_replicas_are_freed(self) -> None:
        """Check that copies go away with the source, and at the end of a stage."""
        xd, wd = torch.randn(1, 4).to("densor:0"), _pin(torch.randn(4, 4), 1)
        out = torch.mm(xd, wd)
        self.assertEqual(len(densor.RUNTIME._get_entry(xd).replicas), 1)
        out.cpu()
        self.assertEqual(densor.RUNTIME._get_entry(xd).replicas, {})
        out = torch.mm(xd, wd)
        del xd, wd, out
        densor.RUNTIME.sweep_freed()
        densor.synchronize()
        self.assertEqual(len(densor.RUNTIME._storages), 0)
        self.assertEqual([w.info()["num_shards"] for w in densor.RUNTIME._get_cluster().workers], [0, 0])

    def test_stage_ends_with_a_new_connection(self) -> None:
        """Check that a stage of an earlier cluster does not place tensors on the next one."""
        torch.mm(torch.randn(1, 4).to("densor:0"), _pin(torch.randn(4, 4), 1))
        self.assertEqual(densor.RUNTIME._stage_worker(), 1)
        densor.connect(self.cluster.endpoints)
        self.assertIsNone(densor.RUNTIME._stage_worker())
        self.assertFalse(densor.RUNTIME._has_pinned)

    def test_large_new_tensors_stay_split_during_a_stage(self) -> None:
        """Check that a second model and the optimizer state do not fill the stage worker."""
        torch.mm(torch.randn(1, 4).to("densor:0"), _pin(torch.randn(4, 4), 1))
        other = torch.nn.Linear(8, 8).to("densor:0")
        for t in (other.weight, torch.zeros_like(other.weight), torch.randn(8, 4, device="densor:0")):
            self.assertEqual(len(densor.RUNTIME._get_entry(t).shards), 2)

    def test_backward_thread_does_not_keep_a_stage_or_replicas(self) -> None:
        """Check that reading a gradient also ends the stage of the autograd thread."""
        model = _pipeline(_TinyLM())
        ids = torch.tensor([[1, 2, 3, 4]]).to("densor:0")
        loss = model(ids)[0].sum()
        loss.item()
        loss.backward()
        del loss
        assert model.head.weight.grad is not None
        model.head.weight.grad.cpu()
        densor.RUNTIME.sweep_freed()
        self.assertEqual([e for e in densor.RUNTIME._storages.values() if e.replicas], [])

    def test_failed_move_does_not_stay_cached(self) -> None:
        """Check that an operation works again after one failed upload, wherever the error appears."""
        x, w = torch.randn(1, 4), torch.randn(4, 4)
        wd = _pin(w, 1)
        worker = self.cluster.workers[1]
        handle = worker._handle_command
        failed: list[bool] = []

        def _fail_once(req: dict[str, Any], payload: Any) -> Any:
            """Raise an out-of-memory error for the first upload."""
            if not failed and req["cmd"] == RpcCommand.PUT:
                failed.append(True)
                raise RuntimeError("injected out of memory")
            return handle(req, payload)

        for surface in (torch.Tensor.cpu, lambda _: densor.empty_cache(), lambda _: densor.cluster_info()):
            xd = x.to("densor:0")
            densor.synchronize()
            failed.clear()
            with mock.patch.object(densor.RUNTIME, "_p2p_reshard_copy", return_value=False):
                with mock.patch.object(worker, "_handle_command", _fail_once), self.assertRaises(WorkerError):
                    surface(torch.mm(xd, wd))
                self.assertTrue(failed)
                torch.testing.assert_close(torch.mm(xd, wd).cpu(), x @ w)

    def test_failed_direct_transfer_pauses_p2p(self) -> None:
        """Check that workers that cannot reach each other cost one failed attempt, not one per move."""
        controller = densor.RUNTIME._p2p_ready()
        assert controller is not None
        for worker in densor.RUNTIME._get_cluster().workers:
            worker.same_machine = False  # Otherwise the controller relays the tensors.
        w, wd = (t := torch.randn(4, 4)), _pin(t, 1)
        with mock.patch.object(controller, "dispatch_jobs", side_effect=TimeoutError("no route")) as jobs:
            for _ in range(3):
                x = torch.randn(1, 4)
                torch.testing.assert_close(torch.mm(x.to("densor:0"), wd).cpu(), x @ w)
        self.assertEqual(jobs.call_count, 1)
        group = frozenset({0, 1})
        self.assertFalse(controller.group_usable(group))
        controller.resume_group(group)
        self.assertTrue(controller.group_usable(group))

    def test_large_cache_on_another_worker_does_not_move(self) -> None:
        """Check that attention runs next to a large cache that the user created elsewhere."""
        q, kv, w = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 4096, 8), torch.randn(8, 8)
        kvd = kv.to("densor:0")
        qd = (q.to("densor:0").view(2, 8) @ _pin(w, 1)).view(1, 2, 1, 8)
        self.assertEqual((_worker_of(kvd), _worker_of(qd)), (0, 1))
        out = F.scaled_dot_product_attention(qd, kvd, kvd)
        self.assertEqual(_worker_of(out), 0)
        torch.testing.assert_close(out.cpu(), F.scaled_dot_product_attention(q @ w, kv, kv))

    def test_small_operands_of_a_large_result_move_to_the_stage(self) -> None:
        """Check that a broadcast runs on the stage worker, so the large result does not cross the link."""
        weight, x = torch.randn(256, 256), torch.randn(1, 300, 256)
        scale, mask, zero = torch.randn(1, 1, 256), torch.rand(1, 300, 1) > 0.5, torch.zeros(1, 1, 256)
        pinned, scaled, maskd, zerod = _pin(weight, 1), *(t.to("densor:0") for t in (scale, mask, zero))
        xd = x.to("densor:0")
        for held in (scaled, maskd, zerod, xd):
            self.assertEqual(_worker_of(held), 0)
        hidden = xd @ pinned
        rows = torch.where(maskd, scaled, zerod)
        tiled = scaled + maskd
        small = scaled + zerod
        wide = torch.where(maskd, scaled.expand(1, 300, 256), zerod.expand(1, 300, 256))
        self.assertEqual([_worker_of(t) for t in (hidden, rows, tiled, wide, small)], [1, 1, 1, 1, 0])
        torch.testing.assert_close(wide.cpu(), torch.where(mask, scale, zero))
        kept = xd + 0
        self.assertEqual(_worker_of(xd), 0)
        held = _worker_of(kept)
        densor.RUNTIME._set_stage(1 - held)
        torch.add(scaled, maskd, out=kept)
        self.assertEqual(_worker_of(kept), held)
        torch.testing.assert_close(kept.cpu(), scale + mask)
        got = (hidden * (1 + rows)).cpu()
        torch.testing.assert_close(got, (x @ weight) * (1 + torch.where(mask, scale, zero)), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(tiled.cpu(), scale + mask)

    def test_attention_backward_with_split_inputs_before_a_pinned_layer(self) -> None:
        """Check gradients when split queries and longer keys feed a pinned weight."""
        q, k, v = torch.randn(2, 2, 3, 4), torch.randn(2, 2, 9, 4), torch.randn(2, 2, 9, 4)
        w = torch.randn(4, 4)
        grads: list[list[torch.Tensor]] = []
        for dev, weight in (("cpu", w), ("densor:0", _pin(w, 1))):
            leaves = [t.detach().to(dev).requires_grad_() for t in (q, k, v)]
            query, key, value = leaves
            (F.scaled_dot_product_attention(query, key, value) @ weight).sum().backward()
            grads.append([t.grad.cpu() for t in leaves if t.grad is not None])
        torch.testing.assert_close(grads[1], grads[0])

    def test_addmm_with_a_matrix_bias(self) -> None:
        """Check a two-dimensional bias for each combination of split and pinned operands."""
        m, a, b = torch.randn(4, 4), torch.randn(4, 4), torch.randn(4, 4)
        for pins in itertools.product((None, 0, 1), repeat=3):
            args = [t.to("densor:0") if p is None else _pin(t, p) for t, p in zip((m, a, b), pins, strict=True)]
            torch.testing.assert_close(torch.addmm(*args).cpu(), torch.addmm(m, a, b), msg=str(pins))

    def test_topk_into_a_view(self) -> None:
        """Check ``out=`` tensors that the worker cannot write directly."""
        x = torch.randn(4, 6)
        want_v, want_i = torch.topk(x, 2, dim=1)
        for xd in (x.to("densor:0"), _pin(x, 1)):
            v = torch.empty(4, 2, device="densor:0")
            i = torch.zeros(5, 4, dtype=torch.int64, device="densor:0")
            torch.topk(xd, 2, dim=1, out=(v, i[:4, :2]))
            torch.testing.assert_close((v.cpu(), i[:4, :2].cpu()), (want_v, want_i))
            self.assertEqual(int(i.cpu()[4].abs().sum()), 0)

    def test_batched_model_runs_without_fallbacks(self) -> None:
        """Check prefill, decode, and training in strict mode when the batch is split by default."""
        ref = _TinyLM()
        model = _pipeline(ref)
        for batch in (2, 3):
            ids = torch.randint(0, 50, (batch, 5))
            with densor.strict("error"):
                logits, past = model(ids[:, :4].to("densor:0"))
                step, _ = model(ids[:, 4:].to("densor:0"), past)
                loss = F.cross_entropy(model(ids.to("densor:0"))[0].reshape(-1, 50), ids.reshape(-1).to("densor:0"))
                loss.backward()
            want, want_past = ref(ids[:, :4])
            torch.testing.assert_close(logits.cpu(), want)
            torch.testing.assert_close(step.cpu(), ref(ids[:, 4:], want_past)[0])
            F.cross_entropy(ref(ids)[0].reshape(-1, 50), ids.reshape(-1)).backward()
            for got, exp in zip(model.parameters(), ref.parameters(), strict=True):
                assert got.grad is not None and exp.grad is not None
                torch.testing.assert_close(got.grad.cpu(), exp.grad, atol=1e-4, rtol=1e-4)

    def test_large_result_of_small_operands_stays_split(self) -> None:
        """Check joined rows and outer products of unpinned tensors while another tensor is pinned."""
        _pin(torch.randn(4, 4), 1)
        row, col = torch.randn(1, 64), torch.randn(16, 1)
        rowd, cold = row.to("densor:0"), col.to("densor:0")
        for got, want in (
            (torch.cat([rowd] * 16), torch.cat([row] * 16)),
            (cold @ rowd, col @ row),
            (cold + rowd, col + row),
        ):
            self.assertEqual(len(densor.RUNTIME._get_entry(got).shards), 2)
            torch.testing.assert_close(got.cpu(), want)

    def test_out_with_another_layout_stays_in_place(self) -> None:
        """Check ``out=`` views that cover a whole buffer which already has values."""
        x, w = torch.randn(2, 4), torch.randn(4, 4)
        xd, wd = x.to("densor:0"), _pin(w, 1)
        flat = torch.zeros(1, 8).to("densor:0")
        with densor.strict("error"):
            torch.mm(xd, wd, out=flat.view(4, 2).t())
        self.assertEqual(_worker_of(flat), 0)
        torch.testing.assert_close(flat.cpu().view(4, 2).t(), x @ w)

    def test_large_split_tensor_is_reduced_where_it_is(self) -> None:
        """Check that a reduction into a small pinned tensor does not collect its input."""
        x, cov = torch.randn(64, 4), torch.randn(4, 4)
        xd, covd, total = x.to("densor:0"), _pin(cov, 1), _pin(torch.zeros(4), 1)
        with densor.strict("error"):
            covd.addmm_(xd.t(), xd)
            torch.sum(xd, 0, out=total)
        self.assertEqual(densor.RUNTIME._get_entry(xd).replicas, {})
        torch.testing.assert_close(covd.cpu(), cov.addmm(x.t(), x))
        torch.testing.assert_close(total.cpu(), x.sum(0))

    def test_write_during_a_copy_is_not_lost(self) -> None:
        """Check that a copy that another thread makes out of date is not used again."""
        rt = densor.RUNTIME
        x, w = torch.randn(8, 4), torch.randn(4, 4)
        wd, xd = _pin(w, 0), _pin(x, 1)
        orig = rt._copy_to_worker

        def _copy_then_write(src: torch.Tensor, worker_idx: int) -> torch.Tensor:
            """Copy ``src`` and change the weight in another thread before the copy is cached."""
            copied = orig(src, worker_idx)
            thread = threading.Thread(target=lambda: wd.add_(1.0))
            thread.start()
            thread.join()
            return copied

        with mock.patch.object(rt, "_copy_to_worker", side_effect=_copy_then_write):
            rt._tensor_on_worker(wd, 1)
        self.assertEqual(rt._get_entry(wd).replicas, {})
        torch.testing.assert_close(torch.mm(xd, wd).cpu(), x @ (w + 1.0))

    def test_worker_transition_drops_replicas(self) -> None:
        """Check that replicas on a worker that restarted are not used."""
        x = torch.randn(1, 4)
        for kind in (NodeEventKind.DEGRADED, NodeEventKind.REJOINED):
            xd = x.to("densor:0")
            torch.mm(xd, _pin(torch.randn(4, 4), 1))
            self.assertEqual(len(densor.RUNTIME._get_entry(xd).replicas), 1)
            with mock.patch.object(densor.RUNTIME, "_schedule_p2p_reconfigure"):
                densor.RUNTIME._on_node_event(mock.Mock(kind=kind))
            self.assertEqual(densor.RUNTIME._get_entry(xd).replicas, {})

    def test_deferred_error_is_not_a_failed_transfer(self) -> None:
        """Check that a direct transfer keeps an earlier deferred error for the next flush."""
        rt = densor.RUNTIME
        controller = rt._p2p_ready()
        assert controller is not None
        src, dst = _pin(torch.randn(4, 4), 0), _pin(torch.zeros(4, 4), 1)
        rt._flush_cluster()
        fallbacks = rt._p2p_fallback_count
        rt._dispatch_rpc([(0, {"cmd": RpcCommand.COPY_SHARD, "src_id": -1, "dst_id": -2}, b"")], fire_and_forget=True)
        with mock.patch.object(rt, "_flush_cluster"):
            dst.copy_(src)
        self.assertEqual(rt._p2p_fallback_count, fallbacks)
        self.assertTrue(controller.group_usable(frozenset({0, 1})))
        with self.assertRaises(WorkerError):
            densor.synchronize()
        torch.testing.assert_close(dst.cpu(), src.cpu())

    def test_only_link_failures_pause_p2p(self) -> None:
        """Check the error types, and that failures at the same time count once."""
        controller = densor.RUNTIME._p2p_ready()
        assert controller is not None
        for text, link in (
            ("TimeoutError: P2P job x: timed out waiting for chunk from peer 1", True),
            ("RuntimeError: Peer 1 aborted job: ConnectionRefusedError: [Errno 61] refused", True),
            ("RuntimeError: Peer 1 aborted job: OutOfMemoryError: CUDA out of memory", False),
            ("KeyError: 17", False),
        ):
            self.assertEqual(is_link_failure(WorkerError("w", text)), link, text)
        group = frozenset({0, 1})
        started_at = time.monotonic()
        for _ in range(4):
            controller.pause_group(group, started_at)
        self.assertEqual(controller._paused[group][1], 30.0)
        controller.pause_group(group, started_at + 60.0)
        self.assertEqual(controller._paused[group][1], 60.0)

    def test_stage_is_local_to_a_thread_and_ends_with_a_read(self) -> None:
        """Check where new tensors go during a stage and after it."""
        wd = _pin(torch.randn(4, 4), 1)
        out = torch.mm(torch.randn(1, 4).to("densor:0"), wd)
        self.assertEqual(_worker_of(torch.empty(1, 4, device="densor:0")), 1)
        other: list[int] = []
        thread = threading.Thread(target=lambda: other.append(_worker_of(torch.empty(1, 4, device="densor:0"))))
        thread.start()
        thread.join()
        self.assertEqual(other, [0])
        out.cpu()
        self.assertEqual(_worker_of(torch.empty(1, 4, device="densor:0")), 0)

    def test_new_tensors_of_a_pinned_model_stay_whole(self) -> None:
        """A model on one worker keeps its own tables there, and the rule ends with the call."""

        class _Positions(torch.nn.Module):
            """Layer that makes a table in each call."""

            def __init__(self) -> None:
                """Create the layer."""
                super().__init__()
                self.up: torch.nn.Linear = torch.nn.Linear(4, 4)
                self.down: torch.nn.Linear = torch.nn.Linear(4, 4)
                self.places: list[list[int]] = []

            def forward(self, x: torch.Tensor, fail: bool = False) -> torch.Tensor:
                """Add a table to the input, before and after a value is read."""
                for layer in (self.up, self.down):
                    table = torch.arange(64, device=x.device, dtype=x.dtype).view(16, 4)
                    if table.device.type == Backend.DENSOR:
                        self.places.append([s.worker_idx for s in densor.RUNTIME._get_entry(table).shards])
                    x = layer(x) + table
                    if x.sum().item() == 0 or fail:
                        raise ValueError("stop")
                return x

        x = torch.randn(16, 4)
        for device_map, wanted in (
            ({"": "densor:worker:1"}, [[1], [1]]),
            ({"up": "densor:worker:1", "down": "densor:worker:0"}, [[1], [1]]),
        ):
            model = _Positions()
            want = model.to("cpu")(x)
            placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
            torch.testing.assert_close(placed(x.to("densor:0")).cpu(), want)
            self.assertEqual(placed.places, wanted)
            with self.assertRaisesRegex(ValueError, "stop"):
                placed(x.to("densor:0"), fail=True)
            self.assertIsNone(densor.RUNTIME._whole_worker())
            self.assertEqual(len(densor.RUNTIME._get_entry(torch.zeros(16, 4, device="densor:0")).shards), 2)

    def test_layers_that_write_into_a_list(self) -> None:
        """A cache and a counter that the layers change in place work with layers on two workers."""

        class _Layer(torch.nn.Module):
            """Layer that adds its input from the last call."""

            def forward(self, x: torch.Tensor, cache: list[Any], place: list[int]) -> torch.Tensor:
                """Read and replace one entry of the cache."""
                before, cache[place[0]] = cache[place[0]], x
                place[0] += 1
                return x * 2 if before is None else x * 2 + before.to(x.device)

        class _Net(torch.nn.Module):
            """Model with a cache."""

            _skip_keys: tuple[str, ...] = ("cache",)

            def __init__(self) -> None:
                """Create the layers."""
                super().__init__()
                self.first: torch.nn.Module = _Layer()
                self.second: torch.nn.Module = _Layer()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Run two steps."""
                cache: list[Any] = [None, None]
                for _ in range(2):
                    place = [0]
                    x = self.second(self.first(x, cache=cache, place=place), cache=cache, place=place)
                return x

        x = torch.randn(4, 4)
        model = apply_heterogeneous_dispatch(_Net(), {"first": "densor:worker:0", "second": "densor:worker:1"})
        torch.testing.assert_close(model(x.to("densor:0")).cpu(), _Net()(x))
        mixed = apply_heterogeneous_dispatch(_Net(), {"first": "densor:worker:0", "second": "cpu"})
        torch.testing.assert_close(mixed(x.to("densor:0")).cpu(), _Net()(x))

    def test_forward_function_of_a_pinned_model(self) -> None:
        """The rule for new tensors ends after Ctrl-C, starts at the first layers, and keeps no model alive."""

        class _Table(torch.nn.Module):
            """Model that makes a table before its first layer."""

            def __init__(self) -> None:
                """Create the model."""
                super().__init__()
                self.up: torch.nn.Linear = torch.nn.Linear(4, 4)
                self.down: torch.nn.Linear = torch.nn.Linear(4, 4)
                self.places: list[int] = []
                self.stop: bool = False

            def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
                """Add a table to the input."""
                if self.stop:
                    raise KeyboardInterrupt
                table = torch.zeros(16, 4, device=x.device)
                self.places.append(_worker_of(table))
                return self.down(self.up(x + table)) * scale

        model: Any = apply_heterogeneous_dispatch(_Table(), {"up": "densor:worker:0", "down": "densor:worker:1"})
        self.assertEqual(list(inspect.signature(model.forward).parameters), ["x", "scale"])
        x = torch.randn(16, 4).to("densor:0")
        for _ in range(3):
            model(x)
        self.assertEqual(model.places, [0, 0, 0])
        other = copy.deepcopy(model)
        other(x)
        self.assertEqual((len(model.places), len(other.places)), (3, 4))
        model.stop = True
        with self.assertRaises(KeyboardInterrupt):
            model(x)
        self.assertIsNone(densor.RUNTIME._whole_worker())
        gone = weakref.ref(model)
        gc.disable()
        try:
            del model
            self.assertIsNone(gone())
        finally:
            gc.enable()
        apply_heterogeneous_dispatch(other, {"": "densor:worker:1"})
        other(x)
        self.assertEqual(other.places[-1], 1)

    def test_unpinned_tensors_keep_the_even_split(self) -> None:
        """Check that a cluster without pinned tensors does not use the alignment step."""
        a, b = torch.randn(4, 4), torch.randn(4, 4)
        out = a.to("densor:0") + b.to("densor:0")
        self.assertFalse(densor.RUNTIME._has_pinned)
        self.assertEqual(len(densor.RUNTIME._get_entry(out).shards), 2)
        torch.testing.assert_close(out.cpu(), a + b)


if __name__ == "__main__":
    unittest.main()
