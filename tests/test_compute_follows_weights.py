"""Tests for running operations on the worker that holds their pinned weights."""

from __future__ import annotations

import copy
import threading
import unittest
from typing import Any

import torch
import torch.nn.functional as F

import densor
from densor.enums import RpcCommand
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster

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
        densor.RUNTIME._end_stage()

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

    def test_unpinned_tensors_keep_the_even_split(self) -> None:
        """Check that a cluster without pinned tensors does not use the alignment step."""
        a, b = torch.randn(4, 4), torch.randn(4, 4)
        out = a.to("densor:0") + b.to("densor:0")
        self.assertFalse(densor.RUNTIME._has_pinned)
        self.assertEqual(len(densor.RUNTIME._get_entry(out).shards), 2)
        torch.testing.assert_close(out.cpu(), a + b)


if __name__ == "__main__":
    unittest.main()
