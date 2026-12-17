"""Co-tenant autograd execution engine hook for PrivateUse1 + native CUDA/MPS."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch.autograd.variable as _autograd_variable


@dataclass
class _CoTenantFrame:
    """Thread-local state for one active co-tenant backward execution.

    Attributes:
        can_checkpoint: Whether ``torch.utils.checkpoint`` reentrant validation passes.
        callbacks: Post-backward callbacks queued via ``queue_callback``.
    """

    can_checkpoint: bool
    callbacks: list[Callable[[], Any]] = field(default_factory=list)


_TLS: threading.local = threading.local()


def _frame_stack() -> list[_CoTenantFrame]:
    """Return the per-thread stack of active co-tenant backward frames.

    Returns:
        Mutable list acting as the LIFO frame stack for the current thread.
    """
    stack: list[_CoTenantFrame] | None = getattr(_TLS, "frames", None)
    if stack is None:
        stack = []
        _TLS.frames = stack
    return stack


class _CoTenantExecutionEngine:
    """Wrapper around PyTorch's ``ImperativeEngine`` supporting GPU co-tenancy.

    PyTorch 2.8/2.9's ``at::accelerator::getAccelerator()`` returns
    ``PrivateUse1`` globally once ``rename_privateuse1_backend`` is called,
    causing native ``cuda:0`` / ``mps:0`` autograd nodes to return ``std::nullopt``
    from ``Node::stream()`` and trigger ``TORCH_INTERNAL_ASSERT(opt_ready_stream
    && opt_parent_stream)``. When a backward graph touches any non-``PrivateUse1``
    accelerator, this wrapper executes it through ``densor._C.cotenant_run_backward``;
    pure ``densor:0`` and ``cpu`` graphs delegate straight to the wrapped engine.
    """

    def __init__(self, inner: Any, c_module: Any) -> None:
        """Initialize the co-tenant execution engine wrapper.

        Args:
            inner: Original PyTorch ``ImperativeEngine`` instance.
            c_module: Compiled ``densor._C`` extension module.
        """
        self._inner: Any = inner
        self._c_module: Any = c_module

    def run_backward(
        self,
        tensors: Sequence[Any],
        grad_tensors: Sequence[Any],
        keep_graph: bool,
        create_graph: bool,
        inputs: Sequence[Any] = (),
        allow_unreachable: bool = False,
        accumulate_grad: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        """Execute backward via C++ co-tenant engine or delegate to PyTorch.

        Args:
            tensors: Differentiated output tensors or ``GradientEdge`` objects.
            grad_tensors: Upstream gradient tensors matching ``tensors``.
            keep_graph: Whether to retain autograd graph state after backward.
            create_graph: Whether to record higher-order derivative graphs.
            inputs: Optional target tensors or ``GradientEdge`` objects.
            allow_unreachable: Whether unused/unreachable ``inputs`` are permitted.
            accumulate_grad: Whether to accumulate gradients into leaf ``.grad``.
            **kwargs: Additional PyTorch version-specific backward flags forwarded to
                the wrapped engine (e.g. ``disallow_implicit_grad_accumulation``).

        Returns:
            Tuple of captured gradients (empty when ``accumulate_grad`` is ``True``).
        """
        stack = _frame_stack()
        frame = _CoTenantFrame(can_checkpoint=(len(inputs) == 0))
        stack.append(frame)
        try:
            result = self._c_module.cotenant_run_backward(
                tensors,
                grad_tensors,
                bool(keep_graph),
                bool(create_graph),
                inputs,
                bool(allow_unreachable),
                bool(accumulate_grad),
            )
            if result is not None:
                for cb in frame.callbacks:
                    cb()
                return result
        finally:
            stack.pop()

        return self._inner.run_backward(
            tensors,
            grad_tensors,
            keep_graph,
            create_graph,
            inputs,
            allow_unreachable,
            accumulate_grad,
            **kwargs,
        )

    def queue_callback(self, callback: Callable[[], Any]) -> None:
        """Queue a callback to run once the current backward pass completes.

        Args:
            callback: Zero-argument callable executed at end of backward.
        """
        stack = _frame_stack()
        if stack:
            stack[-1].callbacks.append(callback)
            return
        self._inner.queue_callback(callback)

    def is_checkpoint_valid(self) -> bool:
        """Return whether activation-checkpoint backward validation is satisfied.

        Returns:
            ``True`` when the active backward pass satisfies checkpoint invariants.
        """
        stack = _frame_stack()
        if stack:
            return stack[-1].can_checkpoint
        return bool(self._inner.is_checkpoint_valid())

    def __getattr__(self, name: str) -> Any:
        """Forward any other attributes to PyTorch's underlying engine.

        Args:
            name: Attribute name requested on the execution engine.

        Returns:
            Attribute value resolved from ``self._inner``.
        """
        return getattr(self._inner, name)


def install_cotenant_autograd_hook(c_module: Any) -> None:
    """Idempotently install :class:`_CoTenantExecutionEngine` on ``Variable``.

    Args:
        c_module: Compiled ``densor._C`` extension module exposing ``cotenant_run_backward``.
    """
    current = _autograd_variable.Variable._execution_engine
    if isinstance(current, _CoTenantExecutionEngine):
        return
    var_cls: Any = _autograd_variable.Variable
    var_cls._execution_engine = _CoTenantExecutionEngine(current, c_module)
