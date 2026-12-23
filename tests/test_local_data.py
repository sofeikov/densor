"""Tests for operands that stay on the worker that holds them."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterator
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

import densor
from densor.client import ClusterClient, WorkerError
from densor.enums import Backend
from densor.judge.cluster import LocalCluster


@pytest.fixture(name="cluster", scope="module")
def _cluster() -> Iterator[LocalCluster]:
    """Run two CPU workers for all tests of this file.

    Yields:
        Running cluster.
    """
    with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
        yield cluster


@contextlib.contextmanager
def _payload_bytes() -> Generator[list[int]]:
    """Collect the tensor bytes that the controller sends and reads.

    Yields:
        Bytes of each command. The list is complete after the block.
    """
    densor.synchronize()
    moved: list[int] = []
    cluster = densor.RUNTIME._get_cluster()
    cluster.set_rpc_observer(lambda _name, _cmd, sent, received, _resp: moved.append(sent + received))
    try:
        yield moved
        densor.synchronize()
    finally:
        cluster.set_rpc_observer(None)


@contextlib.contextmanager
def _no_waits() -> Generator[None]:
    """Fail when an operation waits for a worker.

    Yields:
        ``None`` while the check is active.
    """
    error = AssertionError("The controller waited for a worker")
    with mock.patch.object(ClusterClient, "call_rpc", side_effect=error), mock.patch.object(ClusterClient, "flush", side_effect=error):
        yield


def _on(worker: int, t: torch.Tensor) -> torch.Tensor:
    """Put a tensor on one worker, without pinning it.

    Args:
        worker: Worker index.
        t: CPU tensor.

    Returns:
        Densor tensor with one shard.
    """
    with densor.RUNTIME.whole_tensors(worker):
        return t.to("densor:0")


def _pin(t: torch.Tensor, worker: int) -> torch.Tensor:
    """Put a CPU tensor on one worker, like a weight in a ``device_map``.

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


def _slice_copy(x: torch.Tensor) -> torch.Tensor:
    """Copy one half of the last dimension into a new tensor."""
    y = torch.zeros_like(x)
    y[..., :3].copy_(x[..., 3:])
    return y


def _scalar(x: torch.Tensor) -> torch.Tensor:
    """Set some columns to a number."""
    y = x.clone()
    y[:, 1:3] = 0.5
    return y


def _fill(x: torch.Tensor) -> torch.Tensor:
    """Fill one slice and clear another slice."""
    y = x.clone()
    y[:, 0].fill_(3)
    y[..., 1::2].zero_()
    return y


def _broadcast(x: torch.Tensor) -> torch.Tensor:
    """Write one row into each row, and into a complete tensor."""
    y, z = torch.zeros_like(x), torch.zeros_like(x)
    y[:, 1:].copy_(x[:1, :1])
    z.copy_(x[0, 0])
    return y + z


def _two_views(x: torch.Tensor) -> torch.Tensor:
    """Copy between two views of one storage that have elements in common."""
    y = x.clone()
    y[..., 1:] = y[..., :-1].clone() if y.device.type == "cpu" else y[..., :-1]
    y[:, :, 0].copy_(y[:, :, 4])
    return y


def _transposed_shard(x: torch.Tensor) -> torch.Tensor:
    """Write into the result of a kernel that keeps a transposed layout."""
    y = torch.relu(x.transpose(1, 2))
    y[:, 1] = 7
    # A write through a view changes the layout of a shard, so this needs a new result.
    z = torch.relu(x.transpose(1, 2))
    z[:, 2].zero_()
    z = z + torch.relu(x.transpose(1, 2))[:, :1].fill_(2)
    return y + z


_WRITES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "transposed cast": lambda x: x.transpose(1, 2).double(),
    "pad": lambda x: F.pad(x, (0, 0, 2, 1)),
    "slice copy": _slice_copy,
    "scalar": _scalar,
    "fill": _fill,
    "broadcast": _broadcast,
    "two views": _two_views,
    "transposed shard": _transposed_shard,
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", list(_WRITES))
def test_write_into_a_view_stays_on_the_worker(cluster: LocalCluster, name: str, dtype: torch.dtype) -> None:
    """The result equals the CPU result, and no data passes through the controller.

    Args:
        cluster: Running cluster.
        name: Name of the write.
        dtype: Type of the data.
    """
    del cluster
    x = torch.randn(4, 5, 6).to(dtype)
    write = _WRITES[name]
    xd = _on(1, x)
    with densor.RUNTIME.whole_tensors(1), _payload_bytes() as moved, _no_waits():
        got = write(xd)
    # A number that Python writes has one element.
    assert sum(moved) <= 8
    assert got.dtype == write(x).dtype
    assert torch.equal(got.cpu(), write(x))
    assert torch.equal(xd.cpu(), x)


@pytest.mark.parametrize("name", list(_WRITES))
def test_write_into_a_split_tensor(cluster: LocalCluster, name: str) -> None:
    """A tensor on two workers gives the CPU result.

    Args:
        cluster: Running cluster.
        name: Name of the write.
    """
    del cluster
    x = torch.randn(4, 5, 6)
    assert torch.equal(_WRITES[name](x.to("densor:0")).cpu(), _WRITES[name](x))


def test_only_the_source_moves(cluster: LocalCluster) -> None:
    """A source on another worker or on the controller moves, and the destination does not.

    Args:
        cluster: Running cluster.
    """
    del cluster
    y = torch.randn(64, 8)
    rows = torch.randn(64, 2)
    expected = y.clone()
    expected[:, 3:5] = rows
    for target in (_on(0, y), y.to("densor:0")):
        for source in (_on(1, rows), rows):
            with _payload_bytes() as moved:
                target[:, 3:5] = 0
                target[:, 3:5] = source
            assert sum(moved) <= 2 * rows.numel() * 4 + 16
            assert torch.equal(target.cpu(), expected)
    # The rows of this view are on both workers, and the rows of the source too.
    split = y.to("densor:0")
    split[1:63, :2] = torch.cat([rows, rows]).to("densor:0")[33:95]
    expected = y.clone()
    expected[1:63, :2] = torch.cat([rows, rows])[33:95]
    assert torch.equal(split.cpu(), expected)


def test_fallback_and_random_values_on_a_slice(cluster: LocalCluster) -> None:
    """The CPU fallback writes only the slice, and a seed on the controller gives the CPU values.

    Args:
        cluster: Running cluster.
    """
    del cluster
    x = torch.rand(6, 40) + 1
    results = []
    for y in (x.clone(), _on(1, x)):
        torch.manual_seed(5)
        y[:, 1].normal_()
        with _payload_bytes() if y.device.type != "cpu" else contextlib.nullcontext([]) as moved:
            y[:, 2].digamma_()
        assert sum(moved) <= x.numel() * 4 + 6 * 4
        results.append(y.cpu())
    assert torch.equal(results[0], results[1])


def test_overlapping_destination_fails_as_on_the_cpu(cluster: LocalCluster) -> None:
    """A write into repeated elements raises the error of PyTorch.

    Args:
        cluster: Running cluster.
    """
    del cluster
    y = _on(0, torch.ones(4, 1)).expand(4, 3)
    with pytest.raises(RuntimeError, match="single memory location"):
        y.copy_(torch.zeros(4, 3))


def test_a_slice_write_drops_the_copies_on_other_workers(cluster: LocalCluster) -> None:
    """An operation after the write uses the new values.

    Args:
        cluster: Running cluster.
    """
    del cluster
    x, weight = torch.randn(1, 4), torch.randn(4, 4)
    xd = _on(0, x)
    wd = _pin(weight, 1)
    torch.mm(xd, wd)
    xd[:, 1:3] = 5
    xd[:, 0].zero_()
    x[:, 1:3], x[:, 0] = 5, 0
    assert torch.allclose(torch.mm(xd, wd).cpu(), torch.mm(x, weight))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("norm", [torch.nn.LayerNorm, torch.nn.RMSNorm])
def test_norm_uses_the_weight_on_its_worker(
    cluster: LocalCluster, norm: type[torch.nn.Module], split: bool, dtype: torch.dtype
) -> None:
    """Results and gradients equal the CPU ones, and the forward pass sends no weight.

    Args:
        cluster: Running cluster.
        norm: Class of the norm layer.
        split: Whether the input is on two workers.
        dtype: Type of the input and the weights.
    """
    del cluster
    torch.manual_seed(7)
    layer = norm(8).to(dtype)
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn(8))
    x = torch.randn(4, 3, 8).to(dtype)
    params = [torch.nn.Parameter(_on(1, p.detach())) for p in layer.parameters()]
    placed = norm(8)
    for (name, _), p in zip(layer.named_parameters(), params, strict=True):
        setattr(placed, name, p)
    xd = x.to("densor:0") if split else _on(1, x)
    if not split:
        with _payload_bytes() as moved, _no_waits(), torch.no_grad():
            placed(xd)
        assert sum(moved) == 0
    x.requires_grad_()
    xd.requires_grad_()
    out, got = layer(x), placed(xd)
    grad = torch.randn(4, 3, 8).to(dtype)
    out.backward(grad)
    got.backward(grad.to("densor:0") if split else _on(1, grad))
    assert x.grad is not None and xd.grad is not None
    pairs = [(got, out), (xd.grad, x.grad), *((a.grad, b.grad) for a, b in zip(params, layer.parameters(), strict=True))]
    for a, b in pairs:
        assert a is not None and b is not None and a.dtype == b.dtype
        # The CPU itself has an error of 1% of the largest value in 16 bits, and two workers add their parts.
        limit = float(b.detach().abs().max()) * (0.025 if dtype == torch.bfloat16 else 1e-5)
        torch.testing.assert_close(a.detach().cpu(), b.detach(), rtol=0, atol=limit)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm", [F.layer_norm, F.rms_norm])
def test_norm_over_all_dimensions_with_a_gradient_on_another_worker(
    cluster: LocalCluster, norm: Callable[..., torch.Tensor], dtype: torch.dtype
) -> None:
    """The statistics have one row and the input has four, and the backward pass accepts both.

    Args:
        cluster: Running cluster.
        norm: Function of the norm.
        dtype: Type of the input and the weight.
    """
    del cluster
    torch.manual_seed(7)
    x, weight, grad = (torch.randn(4, 8).to(dtype) for _ in range(3))
    xd = _pin(x, 0).requires_grad_()
    x.requires_grad_()
    norm(x, (4, 8), weight).backward(grad)
    norm(xd, (4, 8), _on(0, weight)).backward(_pin(grad, 1))
    assert x.grad is not None and xd.grad is not None and xd.grad.dtype == dtype
    limit = float(x.grad.abs().max()) * (0.025 if dtype == torch.bfloat16 else 1e-5)
    torch.testing.assert_close(xd.grad.cpu(), x.grad, rtol=0, atol=limit)


def test_layer_norm_with_mixed_types(cluster: LocalCluster) -> None:
    """A 16-bit input with 32-bit weights has the CPU results and gradients.

    Args:
        cluster: Running cluster.
    """
    del cluster
    weight = torch.randn(8)
    for w in (weight, None):
        x = torch.randn(2, 8).to(torch.bfloat16).requires_grad_()
        xd = _on(0, x.detach()).requires_grad_()
        F.layer_norm(x, (8,), w).float().pow(2).sum().backward()
        F.layer_norm(xd, (8,), None if w is None else _on(0, w)).float().pow(2).sum().backward()
        assert x.grad is not None and xd.grad is not None
        torch.testing.assert_close(xd.grad.cpu(), x.grad)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_layer_norm_with_mixed_types_on_mps() -> None:
    """The kernel of MPS stops the process for mixed types, so the worker calculates in 32 bits."""
    weight, bias, x = torch.randn(8), torch.randn(8), torch.randn(2, 8).to(torch.bfloat16)
    with LocalCluster(num_workers=1, device=Backend.MPS):
        leaves = [[t.clone().requires_grad_() for t in (x, weight, bias)]]
        leaves.append([t.to("densor:0").requires_grad_() for t in (x, weight, bias)])
        for a, w, b in leaves:
            out = F.layer_norm(a, (8,), w, b)
            assert out.dtype == torch.bfloat16
            out.float().pow(2).sum().backward()
        for expected, found in zip(*leaves, strict=True):
            assert expected.grad is not None and found.grad is not None and found.grad.dtype == expected.dtype
            torch.testing.assert_close(found.grad.cpu(), expected.grad, rtol=0.02, atol=0.02)


def test_rms_norm_gradient_of_small_16_bit_values(cluster: LocalCluster) -> None:
    """The backward pass uses the default epsilon of the forward pass.

    Args:
        cluster: Running cluster.
    """
    del cluster
    torch.manual_seed(7)
    x = (torch.randn(4, 8) * 0.1).to(torch.bfloat16).requires_grad_()
    grad = torch.randn(4, 8).to(torch.bfloat16)
    xd = _on(1, x.detach()).requires_grad_()
    F.rms_norm(x, (8,)).backward(grad)
    F.rms_norm(xd, (8,)).backward(_on(1, grad))
    assert x.grad is not None and xd.grad is not None
    torch.testing.assert_close(xd.grad.cpu(), x.grad, rtol=0, atol=0.02 * float(x.grad.abs().max()))


def _masks(rows: int) -> dict[str, torch.Tensor]:
    """Make masks for sequences with six tokens.

    Args:
        rows: Number of sequences.

    Returns:
        Masks by name.
    """
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    padded = causal.repeat(rows, 1, 1, 1)
    for row in range(rows):
        padded[row, :, row + 1 :, 1 : row + 1] = False
    return {
        "two dimensions": causal,
        "one row": causal[None, None],
        "expanded": causal[None, None].expand(rows, 1, 6, 6),
        "each row": padded,
        "values": torch.zeros(rows, 1, 6, 6).masked_fill(~padded, -1e9),
    }


@pytest.mark.parametrize("name", list(_masks(3)))
def test_attention_mask_of_a_split_batch(cluster: LocalCluster, name: str) -> None:
    """Each worker uses the mask rows of its sequences, forward and backward.

    Args:
        cluster: Running cluster.
        name: Name of the mask.
    """
    del cluster
    mask = _masks(3)[name]
    x = torch.randn(3, 2, 6, 4)
    places: list[Callable[[torch.Tensor], torch.Tensor]] = [lambda t: t.to("densor:0"), lambda t: _on(0, t), lambda t: _on(1, t), lambda t: t]
    cpu = x.clone().requires_grad_()
    out = F.scaled_dot_product_attention(cpu, cpu, cpu, attn_mask=mask)
    out.pow(2).sum().backward()
    assert cpu.grad is not None
    for place in places:
        # A view of a placed tensor keeps the expanded layout of the mask.
        placed_mask = place(mask[:1]).expand(3, 1, 6, 6) if name == "expanded" else place(mask)
        q = x.to("densor:0").requires_grad_()
        got = F.scaled_dot_product_attention(q, q, q, attn_mask=placed_mask)
        torch.testing.assert_close(got.detach().cpu(), out.detach())
        got.pow(2).sum().backward()
        assert q.grad is not None
        torch.testing.assert_close(q.grad.cpu(), cpu.grad)


def test_attention_mask_stays_on_its_worker(cluster: LocalCluster) -> None:
    """A mask with one row is not read for a batch on the same worker.

    Args:
        cluster: Running cluster.
    """
    del cluster
    q, mask = _on(1, torch.randn(3, 2, 6, 4)), _on(1, _masks(3)["one row"])
    with _payload_bytes() as moved, _no_waits():
        F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    assert sum(moved) == 0


def test_embedding_checks_an_index_on_the_worker(cluster: LocalCluster) -> None:
    """A wrong index on the worker of the table gives an error, and the next lookup works.

    Args:
        cluster: Running cluster.
    """
    del cluster
    table = torch.randn(10, 4)
    td = _on(1, table)
    index: Any = torch.tensor([[1, 9], [0, 3]])
    for placed in (_on(1, index), _on(1, index.int())):
        with _payload_bytes() as moved, _no_waits():
            got = F.embedding(placed, td, padding_idx=0)
        assert sum(moved) == 0
        assert torch.equal(got.cpu(), table[index])
    for wrong in (10, -1):
        with pytest.raises(WorkerError, match="out of range"):
            F.embedding(_on(1, torch.tensor([wrong])), td).cpu()
    assert torch.equal(F.embedding(_on(1, index), td).cpu(), table[index])


def test_views_of_an_empty_tensor(cluster: LocalCluster) -> None:
    """An operation on a view of an empty tensor gives an empty result.

    Args:
        cluster: Running cluster.
    """
    del cluster
    table, index = torch.randn(5, 3), torch.zeros(1, 0, dtype=torch.long)
    td = _on(0, table)
    assert F.embedding(_on(0, index).t(), td).cpu().shape == (0, 1, 3)
    assert F.embedding(_on(0, index)[0], td).cpu().shape == (0, 3)
    assert torch.index_select(td, 0, _on(0, index)[0]).cpu().shape == (0, 3)
    assert torch.relu(_on(0, index).t()).cpu().shape == (0, 1)


def test_copy_into_a_new_tensor_stays_with_the_source(cluster: LocalCluster) -> None:
    """The result of a cast is not split when the source is whole and a tensor is pinned.

    Args:
        cluster: Running cluster.
    """
    del cluster
    x = torch.randint(0, 5, (12,))
    pinned = _pin(torch.ones(1), 0)
    xd = _on(1, x)
    with _payload_bytes() as moved, _no_waits():
        counts = torch.cumsum(torch.histc(xd.float(), bins=5, min=0, max=4), dim=0)
    assert sum(moved) == 0
    assert counts.cpu().tolist() == torch.cumsum(torch.histc(x.float(), bins=5, min=0, max=4), dim=0).tolist()
    # A tensor with values, and a tensor of the user that is used later, keep their place.
    y = torch.zeros(12).to("densor:0")
    y.copy_(xd)
    assert len(densor.RUNTIME._get_entry(y).shards) == 2
    assert torch.equal(y.cpu(), x.float())
    del pinned


def test_a_copy_that_repeats_rows_is_split(cluster: LocalCluster) -> None:
    """One row that gives many rows does not fill one worker, and a repetition in each row stays with the source.

    Args:
        cluster: Running cluster.
    """
    del cluster
    pinned = _pin(torch.ones(1), 0)
    row, heads = torch.randn(1, 4), torch.randn(4, 2, 1, 3)
    rd, hd = _on(1, row), _on(1, heads)
    repeats: list[Callable[[torch.Tensor], torch.Tensor]] = [torch.clone, torch.Tensor.contiguous, torch.Tensor.double]
    for repeat in repeats:
        with _payload_bytes() as moved, _no_waits():
            got = repeat(rd.expand(100, 4))
        assert [(sh.worker_idx, sh.start, sh.end) for sh in densor.RUNTIME._get_entry(got).shards] == [(0, 0, 50), (1, 50, 100)]
        assert sum(moved) <= 2 * row.numel() * 4
        assert torch.equal(got.cpu(), repeat(row.expand(100, 4)))
    with _payload_bytes() as moved, _no_waits():
        got = hd.expand(4, 2, 5, 3).reshape(4, 10, 3)
    assert sum(moved) == 0
    assert torch.equal(got.cpu(), heads.expand(4, 2, 5, 3).reshape(4, 10, 3))
    del pinned
