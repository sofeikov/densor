"""Use history and host copies, which tell the shard store what leaves the GPU. See docs/design/oversized-models.md."""

from __future__ import annotations

import weakref
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .store import Tier2Entry

_KEPT_USES: int = 5
_MAX_PERIOD: int = 3


def next_gap(uses: tuple[int, ...]) -> int:
    """Predict the time from the last use of a shard to its next use.

    Args:
        uses: Times of the last uses, the oldest first.

    Returns:
        Next gap of the pattern, the smallest gap if there is no pattern, or ``0`` for one use.
    """
    # The newest gap comes first.
    gaps = [after - before for before, after in zip(uses, uses[1:], strict=False)][::-1]
    for period in range(1, min(_MAX_PERIOD, len(gaps) - 1) + 1):
        # All gaps of the last period must agree. Otherwise a pause between equal steps looks like a period of two.
        pairs = zip(gaps[:period], gaps[period:], strict=False)
        if all(abs(after - before) * 8 <= max(after, before) for after, before in pairs):
            return gaps[period - 1]
    return min(gaps, default=0)


@dataclass
class UseHistory:
    """Times of the last uses of each shard, counted in worker commands."""

    clock: int = 0
    due: dict[int, int] = field(default_factory=dict)
    _uses: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def note(self, sid: int) -> None:
        """Record a use of a shard now. Several uses in one command count once.

        Args:
            sid: Shard identifier.
        """
        now = self.clock
        uses = self._uses.get(sid, ())
        if uses and uses[-1] == now:
            return
        uses = (*uses[1 - _KEPT_USES :], now)
        self._uses[sid] = uses
        self.due[sid] = now + next_gap(uses)

    def seed(self, sids: Iterable[int]) -> None:
        """Give shards from the time before the history an order.

        Args:
            sids: Shard identifiers, the oldest first.
        """
        for sid in sids:
            self.clock += 1
            self.note(sid)

    def forget(self, sid: int) -> None:
        """Remove a freed shard.

        Args:
            sid: Shard identifier.
        """
        self._uses.pop(sid, None)
        self.due.pop(sid, None)

    def distance(self, sid: int) -> int:
        """Return how far the expected use of a shard is from now, in the future or in the past.

        Args:
            sid: Shard identifier.

        Returns:
            Distance in worker commands.
        """
        return abs(self.due.get(sid, 0) - self.clock)

    def farthest(
        self, sizes: Mapping[int, int], order: Iterable[int], protect: Collection[int], *, size: int = 0
    ) -> int | None:
        """Select the shard that is expected to be idle for the longest time.

        A shard with the size of the new one is preferred if its distance is almost as large. The new
        shard then gets exactly its memory block, so the free memory does not split into small parts.

        Args:
            sizes: Byte size of each shard.
            order: Candidates, the least recently used first. The first one wins if several are equal.
            protect: Shards that must stay.
            size: Byte size of the shard that needs the room.

        Returns:
            Shard identifier, or ``None`` if there is no candidate with data.
        """
        now, due = self.clock, self.due
        best: int | None = None
        same: int | None = None
        best_distance = same_distance = -1
        for sid in order:
            distance = abs(due.get(sid, 0) - now)
            if distance > best_distance and sid not in protect and sizes[sid] > 0:
                best, best_distance = sid, distance
            if distance > same_distance and sizes[sid] == size and sid not in protect:
                same, same_distance = sid, distance
        return same if size > 0 and same_distance * 8 >= best_distance * 7 else best


@dataclass
class HostCopy:
    """Bytes outside of the GPU that are equal to a shard in Tier-0, until an operation writes to the shard."""

    nbytes: int
    source: weakref.ref[torch.Tensor]
    version: int
    tensor: torch.Tensor | None = None
    entry: Tier2Entry | None = None

    @classmethod
    def of(
        cls, shard: torch.Tensor, nbytes: int, *, tensor: torch.Tensor | None = None, entry: Tier2Entry | None = None
    ) -> HostCopy:
        """Keep the bytes that a shard was just copied from.

        Args:
            shard: Tensor in Tier-0.
            nbytes: Size of the shard in bytes.
            tensor: Source in host RAM.
            entry: Source in a Tier-2 file.

        Returns:
            Host copy for the current state of ``shard``.
        """
        return cls(nbytes, weakref.ref(shard), shard._version, tensor, entry)

    def matches(self, shard: torch.Tensor) -> bool:
        """Return whether the bytes are still equal to a shard.

        Args:
            shard: Tensor in Tier-0.

        Returns:
            ``True`` if ``shard`` is the same tensor and nothing wrote to it.
        """
        return self.source() is shard and shard._version == self.version

    def close(self) -> None:
        """Give the memory or the file back."""
        self.tensor = None
        if self.entry is not None:
            self.entry.close(unlink=True)
            self.entry = None


__all__ = ["HostCopy", "UseHistory", "next_gap"]
