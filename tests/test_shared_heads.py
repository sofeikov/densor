"""Tests for attention that reads shared key heads without a copy."""

from __future__ import annotations

import unittest
from typing import Any

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend, RpcCommand
from densor.judge.cluster import LocalCluster
from densor.replay import RecordedCommand, fold_step

_HEADS: int = 6
_GROUPS: int = 2
_DIM: int = 8


def _repeat(x: torch.Tensor) -> torch.Tensor:
    """Repeat each key head for its query heads, as ``transformers`` does.

    Args:
        x: Tensor ``[B, G, S, D]``.

    Returns:
        Tensor ``[B, H, S, D]``.
    """
    batch, groups, count, dim = x.shape
    times = _HEADS // groups
    return x[:, :, None].expand(batch, groups, times, count, dim).reshape(batch, groups * times, count, dim)


def _step_commands() -> list[RecordedCommand]:
    """Build the commands of one step that copies key heads for attention.

    Returns:
        Join of the cache, copy, and ``FREE`` for keys and values, with one attention command.
    """
    wide = {"shape": [1, 2, 3, 5, 8], "stride": [80, 40, 0, 8, 1], "offset": 0}
    joined = {"shape": [1, 6, 5, 8], "stride": [240, 40, 8, 1], "offset": 0}
    out: list[dict[str, Any]] = []
    for new, copied in ((10, 20), (11, 21)):
        cat = {"cmd": RpcCommand.CAT, "in_ids": [1, 2], "out_id": new, "dim": 2}
        out.append({**cat, "alloc_shape": [1, 2, 5, 8], "alloc_dtype": "bfloat16"})
        copy = {"cmd": RpcCommand.COPY_VIEW, "src_id": new, "dst_id": copied, "in_view": wide, "dtype": "bfloat16"}
        out.append({**copy, "alloc_shape": wide["shape"], "alloc_dtype": "bfloat16"})
    query = {"shape": [1, 6, 4, 8], "stride": [192, 32, 8, 1], "offset": 0}
    views = {"q_view": query, "k_view": joined, "v_view": joined, "dropout_p": 0.0, "enable_gqa": False}
    out.append({"cmd": RpcCommand.SDPA_FWD, "q_id": 3, "k_id": 20, "v_id": 21, "out_id": 30, **views})
    out.append({"cmd": RpcCommand.FREE, "shard_ids": [20, 21, 3]})
    return [RecordedCommand(0, req) for req in out]


class SharedHeadsTests(unittest.TestCase):
    """The shortened command list and a replayed step."""

    def test_attention_reads_the_source_of_the_copy(self) -> None:
        """Both copies disappear, also from ``FREE``, and attention gets the shared heads."""
        out = fold_step(_step_commands())
        self.assertEqual([c.req["cmd"] for c in out], [RpcCommand.CAT, RpcCommand.CAT, RpcCommand.SDPA_FWD, RpcCommand.FREE])
        attention = out[2].req
        self.assertEqual((attention["k_id"], attention["v_id"], attention["enable_gqa"]), (10, 11, True))
        self.assertEqual(attention["k_view"], {"shape": [1, 2, 5, 8], "stride": [80, 40, 8, 1], "offset": 0})
        self.assertEqual(out[3].req["shard_ids"], [3])

    def test_other_copies_stay(self) -> None:
        """A copy stays if something else reads it, and attention uses it if it is not a plain repetition of heads."""

        def _reader(commands: list[RecordedCommand]) -> None:
            """Let another command read the copy."""
            commands.insert(5, RecordedCommand(0, {"cmd": RpcCommand.UNARY, "in_id": 20, "out_id": 40}))

        def _kept(commands: list[RecordedCommand]) -> None:
            """Keep the copy after the step."""
            commands[5].req["shard_ids"] = [21, 3]

        def _written(commands: list[RecordedCommand]) -> None:
            """Write to the source between the copy and the attention."""
            commands.insert(4, RecordedCommand(0, {"cmd": RpcCommand.UNARY, "in_id": 3, "out_id": 10, "inplace": True}))

        def _cast(commands: list[RecordedCommand]) -> None:
            """Change the type with the copy."""
            commands[1].req.update(dtype="float32", alloc_dtype="float32")

        def _unknown_type(commands: list[RecordedCommand]) -> None:
            """Take the source from an earlier step, so its type is not known."""
            del commands[2]

        def _dropout(commands: list[RecordedCommand]) -> None:
            """Use dropout, whose mask has one value for each query head."""
            commands[4].req["dropout_p"] = 0.1

        def _other_order(commands: list[RecordedCommand]) -> None:
            """Read the copied heads in another order: 1, 2, 1, 2 instead of 1, 1, 2, 2."""
            for at in (1, 3):
                view = {"shape": [1, 3, 2, 5, 8], "stride": [80, 0, 40, 8, 1], "offset": 0}
                commands[at].req.update(in_view=view, alloc_shape=view["shape"])

        def _changed_copy(commands: list[RecordedCommand]) -> None:
            """Write to the copy before the attention."""
            commands.insert(4, RecordedCommand(0, {"cmd": RpcCommand.UNARY, "in_id": 3, "out_id": 20, "inplace": True}))

        shares, copies = (_reader, _kept), (_written, _cast, _unknown_type, _dropout, _other_order, _changed_copy)
        for change in (*shares, *copies):
            with self.subTest(change=change.__name__):
                commands = _step_commands()
                change(commands)
                out = fold_step(commands)
                kinds = [c.req["cmd"] for c in out]
                self.assertEqual(kinds.count(RpcCommand.COPY_VIEW), 1 if change in shares else 2)
                attention = next(c.req for c in out if c.req["cmd"] == RpcCommand.SDPA_FWD)
                self.assertEqual(attention["enable_gqa"], change in shares)

    def test_replayed_steps_share_the_heads(self) -> None:
        """Steps with a cache that is cut by a changing number give the attention of plain torch."""
        gen = torch.Generator().manual_seed(3)
        rows = [torch.randn(1, 3, _HEADS * _DIM, generator=gen) for _ in range(12)]
        accepted = [3, 1, 2, 3, 2, 1, 1, 3, 2, 1, 3, 2]

        def _run(cache: list[torch.Tensor], x: torch.Tensor, length: int, device: str) -> torch.Tensor:
            """Add three tokens to the cut cache and run attention with a mask."""
            q = x.view(1, 3, _HEADS, _DIM).transpose(1, 2)
            new = x[..., : _GROUPS * _DIM].reshape(1, 3, _GROUPS, _DIM).transpose(1, 2)
            past = cache[0][:, :, :length] if length < cache[0].shape[2] else cache[0]
            cache[0] = torch.cat([past, new], dim=2)
            values = torch.cat([past, new * 2.0], dim=2)
            total = length + 3
            mask = torch.arange(total, device=device)[None] <= torch.arange(length, total, device=device)[:, None]
            return F.scaled_dot_product_attention(q, _repeat(cache[0]), _repeat(values), attn_mask=mask[None, None])

        plain, length, wanted = [torch.zeros(1, _GROUPS, 0, _DIM)], 0, []
        for x, count in zip(rows, accepted, strict=True):
            wanted.append(_run(plain, x, length, "cpu"))
            length += count
        with LocalCluster(num_workers=1, device=Backend.CPU):
            cache = [torch.zeros(1, _GROUPS, 0, _DIM, device="densor:0")]

            def _step(x: torch.Tensor, length: int, physical: int) -> torch.Tensor:
                """Run one step on the worker."""
                self.assertEqual(cache[0].shape[2], physical)
                return _run(cache, x.to("densor:0"), length, "densor:0").cpu()

            length = physical = 0
            with densor.StepReplay(_step) as step:
                for x, count, want in zip(rows, accepted, wanted, strict=True):
                    found = step(x, counters=(length, physical))
                    torch.testing.assert_close(found, want, rtol=1e-5, atol=1e-5)
                    physical, length = length + 3, length + count
                self.assertTrue(step.replaying, step.reason)
                assert step._trace is not None
                kinds = [c.req["cmd"] for c in step._trace.commands]
                shares = [c.req["enable_gqa"] for c in step._trace.commands if c.req["cmd"] == RpcCommand.SDPA_FWD]
        self.assertNotIn(RpcCommand.COPY_VIEW, kinds)
        self.assertEqual(shares, [True])


if __name__ == "__main__":
    unittest.main()
