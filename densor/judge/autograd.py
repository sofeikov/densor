"""Suite 2: Autograd gradient verification vs CPU PyTorch for densor.judge."""

from __future__ import annotations

import fnmatch
import time
from collections.abc import Callable
from typing import Any

import torch

from .leaks import assert_no_leaks
from .tolerances import EXCEPTION, WRONG_GRAD, CaseResult, Failure, compare_tensors


def _run_isolated(
    name: str,
    fn: Callable[[], Failure | None],
    baseline: dict[str, dict[str, int]],
) -> CaseResult:
    """Execute one autograd check case and enforce zero shard leaks afterward.

    Args:
        name: Case identifier string.
        fn: Zero-argument check function returning ``Failure`` or ``None``.
        baseline: Pre-suite baseline allocation dictionary.

    Returns:
        Recorded :class:`CaseResult`.
    """
    t0 = time.perf_counter()
    failure: Failure | None = None
    try:
        failure = fn()
    except Exception as exc:
        failure = Failure(EXCEPTION, f"{type(exc).__name__}: {exc}", case=name)
    leak = assert_no_leaks(baseline)
    if failure is None and leak is not None:
        failure = leak
    if failure is not None and failure.case is None:
        failure.case = name
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CaseResult(
        name=name,
        suite="autograd",
        ok=failure is None,
        elapsed_ms=elapsed_ms,
        failure=failure,
    )


def _clone_params_to_densor(
    cpu_model: torch.nn.Module,
    dtype: torch.dtype,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Copy parameters of a CPU module onto ``densor:0`` with target ``dtype``.

    Args:
        cpu_model: Source CPU PyTorch module.
        dtype: Target parameter dtype on ``densor:0``.

    Returns:
        Tuple of ``(cpu_params, densor_params)``.
    """
    cpu_params = list(cpu_model.parameters())
    d_params: list[torch.nn.Parameter] = []
    for p in cpu_params:
        dp = torch.nn.Parameter(p.detach().to(device="densor:0", dtype=dtype))
        d_params.append(dp)
    return cpu_params, d_params


def _case_mlp_odd_batch(dtype: torch.dtype) -> Callable[[], Failure | None]:
    """Build an odd-batch multi-layer MLP forward/backward parity test for ``dtype``.

    Args:
        dtype: Floating-point dtype under test.

    Returns:
        Zero-argument callable running the parity check.
    """
    def _run() -> Failure | None:
        """Execute odd-batch MLP forward/backward comparison against CPU.

        Returns:
            :class:`Failure` on mismatch, else ``None``.
        """
        torch.manual_seed(101)
        x_cpu = (torch.randn(13, 16, dtype=torch.float32) * 0.5).to(dtype=dtype).requires_grad_(True)
        w1_cpu = (torch.randn(16, 12, dtype=torch.float32) * 0.25).to(dtype=dtype).requires_grad_(True)
        b1_cpu = (torch.randn(12, dtype=torch.float32) * 0.1).to(dtype=dtype).requires_grad_(True)
        w2_cpu = (torch.randn(12, 10, dtype=torch.float32) * 0.25).to(dtype=dtype).requires_grad_(True)
        b2_cpu = (torch.randn(10, dtype=torch.float32) * 0.1).to(dtype=dtype).requires_grad_(True)
        w3_cpu = (torch.randn(10, 6, dtype=torch.float32) * 0.25).to(dtype=dtype).requires_grad_(True)

        def _forward(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
            """Compute 3-layer MLP scalar loss.

            Args:
                x: Input batch tensor.
                w1: Layer-1 weight matrix.
                b1: Layer-1 bias vector.
                w2: Layer-2 weight matrix.
                b2: Layer-2 bias vector.
                w3: Layer-3 projection matrix.

            Returns:
                Scalar loss tensor.
            """
            h1 = torch.relu(torch.addmm(b1, x, w1))
            h2 = torch.nn.functional.gelu(torch.addmm(b2, h1, w2))
            return torch.mm(h2, w3).sum()

        out_cpu = _forward(x_cpu, w1_cpu, b1_cpu, w2_cpu, b2_cpu, w3_cpu)
        out_cpu.backward()

        x_d = x_cpu.detach().to("densor:0").requires_grad_(True)
        w1_d = w1_cpu.detach().to("densor:0").requires_grad_(True)
        b1_d = b1_cpu.detach().to("densor:0").requires_grad_(True)
        w2_d = w2_cpu.detach().to("densor:0").requires_grad_(True)
        b2_d = b2_cpu.detach().to("densor:0").requires_grad_(True)
        w3_d = w3_cpu.detach().to("densor:0").requires_grad_(True)

        out_d = _forward(x_d, w1_d, b1_d, w2_d, b2_d, w3_d)
        out_d.backward()

        scale = 4.0 if dtype in (torch.float16, torch.bfloat16) else 1.0
        err = compare_tensors(out_d, out_cpu, scale=scale, label="mlp_forward")
        if err:
            return err

        grad_pairs = [
            ("x.grad", x_d.grad, x_cpu.grad),
            ("w1.grad", w1_d.grad, w1_cpu.grad),
            ("b1.grad", b1_d.grad, b1_cpu.grad),
            ("w2.grad", w2_d.grad, w2_cpu.grad),
            ("b2.grad", b2_d.grad, b2_cpu.grad),
            ("w3.grad", w3_d.grad, w3_cpu.grad),
        ]
        for label, dg, cg in grad_pairs:
            if dg is None:
                return Failure(WRONG_GRAD, f"{label} is None on densor")
            assert cg is not None
            err = compare_tensors(dg, cg, scale=scale, category=WRONG_GRAD, label=label)
            if err:
                return err
        return None

    return _run


def _case_elementwise_and_reduce() -> Failure | None:
    """Verify backward gradients across composed elementwise and reduction ops.

    Returns:
        :class:`Failure` on mismatch, else ``None``.
    """
    torch.manual_seed(202)
    a_c = (torch.rand(7, 5, dtype=torch.float32) * 1.2 + 0.4).requires_grad_(True)
    b_c = (torch.rand(7, 5, dtype=torch.float32) * 1.2 + 0.4).requires_grad_(True)

    def _expr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Evaluate composite differentiable expression on ``a`` and ``b``.

        Args:
            a: Positive input tensor.
            b: Positive input tensor.

        Returns:
            Scalar loss tensor.
        """
        u = torch.relu(a - 0.5) + torch.sigmoid(a) - torch.tanh(b)
        v = torch.nn.functional.silu(u) + torch.nn.functional.gelu(b)
        w = torch.exp(torch.clamp(v * 0.25, min=-1.0, max=1.0)) + torch.log(a)
        z = torch.sin(w) + torch.cos(b) + torch.sqrt(a) + torch.pow(b, 2)
        q = (z * a - b) / (a + 1.0)
        return q.sum() + q.mean() * 2.0 + q.amax(dim=0).sum() - q.amin(dim=1).sum()

    out_c = _expr(a_c, b_c)
    out_c.backward()

    a_d = a_c.detach().to("densor:0").requires_grad_(True)
    b_d = b_c.detach().to("densor:0").requires_grad_(True)
    out_d = _expr(a_d, b_d)
    out_d.backward()

    err = compare_tensors(out_d, out_c, scale=2.0, label="elem_reduce_out")
    if err:
        return err
    assert a_c.grad is not None and b_c.grad is not None
    if a_d.grad is None or b_d.grad is None:
        return Failure(WRONG_GRAD, "Missing gradient in elementwise_and_reduce")
    return (
        compare_tensors(a_d.grad, a_c.grad, scale=4.0, category=WRONG_GRAD, label="a.grad")
        or compare_tensors(b_d.grad, b_c.grad, scale=4.0, category=WRONG_GRAD, label="b.grad")
    )


def _case_views_and_shared_weights() -> Failure | None:
    """Verify gradient accumulation through strided views and reused weights.

    Returns:
        :class:`Failure` on mismatch, else ``None``.
    """
    torch.manual_seed(303)
    x_c = torch.randn(8, 6, dtype=torch.float32, requires_grad=True)
    w_c = torch.randn(6, 6, dtype=torch.float32, requires_grad=True)

    def _expr(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Evaluate strided view and shared-weight matmul expression.

        Args:
            x: Input activation matrix.
            w: Shared weight matrix.

        Returns:
            Scalar loss tensor.
        """
        xs = x[::2, 1::2]  # (4, 3)
        ws = w[:3, :3]     # (3, 3)
        h1 = torch.mm(xs, ws.t())
        h2 = torch.mm(xs.reshape(3, 4), x[1::2, :4].t())
        # Reuse w via full matmul for shared weight gradient accumulation
        h3 = torch.mm(x, w) + torch.mm(x, w.t())
        return h1.sum() + h2.sum() + (h3 ** 2).mean()

    out_c = _expr(x_c, w_c)
    out_c.backward()

    x_d = x_c.detach().to("densor:0").requires_grad_(True)
    w_d = w_c.detach().to("densor:0").requires_grad_(True)
    out_d = _expr(x_d, w_d)
    out_d.backward()

    err = compare_tensors(out_d, out_c, scale=2.0, label="views_shared_out")
    if err:
        return err
    assert x_c.grad is not None and w_c.grad is not None
    if x_d.grad is None or w_d.grad is None:
        return Failure(WRONG_GRAD, "Missing gradient in views_and_shared_weights")
    return (
        compare_tensors(x_d.grad, x_c.grad, scale=2.0, category=WRONG_GRAD, label="x.grad")
        or compare_tensors(w_d.grad, w_c.grad, scale=2.0, category=WRONG_GRAD, label="w.grad")
    )


def _case_native_fallback_bridge() -> Failure | None:
    """Verify autograd across mixed native GPU ops and ``_cpu_fallback`` layers.

    Returns:
        :class:`Failure` on mismatch, else ``None``.
    """
    torch.manual_seed(404)
    x_c = torch.randn(7, 8, dtype=torch.float32, requires_grad=True)
    lin1_c = torch.nn.Linear(8, 12)
    ln_c = torch.nn.LayerNorm(12)
    lin2_c = torch.nn.Linear(12, 5)
    target_c = torch.tensor([0, 2, 4, 1, 3, 2, 0], dtype=torch.long)

    def _forward(x: torch.Tensor, l1: torch.nn.Linear, ln: torch.nn.LayerNorm, l2: torch.nn.Linear, tgt: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy plus softmax regularization loss.

        Args:
            x: Input batch tensor.
            l1: First linear layer.
            ln: LayerNorm layer routed through CPU fallback.
            l2: Output linear projection layer.
            tgt: Ground-truth class indices.

        Returns:
            Scalar loss tensor.
        """
        h = torch.nn.functional.gelu(l1(x))
        h = ln(h)  # CPU fallback
        logits = l2(h)
        probs = torch.softmax(logits, dim=-1)  # CPU fallback
        ce = torch.nn.functional.cross_entropy(logits, tgt)
        return ce + 0.1 * (probs ** 2).sum()

    lin1_d = torch.nn.Linear(8, 12)
    lin1_d.load_state_dict(lin1_c.state_dict())
    lin1_d = lin1_d.to("densor:0")

    ln_d = torch.nn.LayerNorm(12)
    ln_d.load_state_dict(ln_c.state_dict())
    ln_d = ln_d.to("densor:0")

    lin2_d = torch.nn.Linear(12, 5)
    lin2_d.load_state_dict(lin2_c.state_dict())
    lin2_d = lin2_d.to("densor:0")

    x_d = x_c.detach().to("densor:0").requires_grad_(True)
    target_d = target_c.to("densor:0")

    loss_c = _forward(x_c, lin1_c, ln_c, lin2_c, target_c)
    loss_c.backward()

    loss_d = _forward(x_d, lin1_d, ln_d, lin2_d, target_d)
    loss_d.backward()

    err = compare_tensors(loss_d, loss_c, scale=2.0, label="bridge_loss")
    if err:
        return err
    assert x_c.grad is not None
    if x_d.grad is None:
        return Failure(WRONG_GRAD, "x.grad is None in native_fallback_bridge")
    err = compare_tensors(x_d.grad, x_c.grad, scale=2.0, category=WRONG_GRAD, label="x.grad")
    if err:
        return err
    for name, mod_c, mod_d in (("lin1", lin1_c, lin1_d), ("ln", ln_c, ln_d), ("lin2", lin2_c, lin2_d)):
        for pname, pc in mod_c.named_parameters():
            pd = dict(mod_d.named_parameters())[pname]
            assert pc.grad is not None
            if pd.grad is None:
                return Failure(WRONG_GRAD, f"{name}.{pname}.grad is None")
            err = compare_tensors(pd.grad, pc.grad, scale=2.0, category=WRONG_GRAD, label=f"{name}.{pname}.grad")
            if err:
                return err
    return None


def _case_optimizer_parity(*, quick: bool = False) -> Failure | None:
    """Verify multi-step AdamW and SGD training parity with gradient clipping.

    Args:
        quick: Run fewer optimizer configurations and steps when ``True``.

    Returns:
        :class:`Failure` on mismatch, else ``None``.
    """
    configs: list[tuple[str, Callable[[Any], torch.optim.Optimizer]]] = [
        ("adamw_default", lambda params: torch.optim.AdamW(params, lr=1e-3)),
        ("sgd_momentum", lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9)),
    ]
    if not quick:
        configs.extend(
            [
                ("adamw_foreach", lambda params: torch.optim.AdamW(params, lr=1e-3, foreach=True)),
                ("adamw_fused", lambda params: torch.optim.AdamW(params, lr=1e-3, fused=True)),
            ]
        )
    steps = 2 if quick else 3
    for opt_name, factory in configs:
        torch.manual_seed(505)
        m_c = torch.nn.Sequential(
            torch.nn.Linear(12, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 6),
        )
        m_d = torch.nn.Sequential(
            torch.nn.Linear(12, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 6),
        )
        m_d.load_state_dict(m_c.state_dict())
        m_d = m_d.to("densor:0")

        opt_c = factory(m_c.parameters())
        opt_d = factory(m_d.parameters())
        for step in range(steps):
            x = torch.randn(9, 12)
            opt_c.zero_grad()
            loss_c = (m_c(x) ** 2).mean()
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(m_c.parameters(), 1.0)
            opt_c.step()

            opt_d.zero_grad()
            loss_d = (m_d(x.to("densor:0")) ** 2).mean()
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(m_d.parameters(), 1.0)
            opt_d.step()

            err = compare_tensors(loss_d, loss_c, label=f"{opt_name}_step{step}_loss")
            if err:
                return err

        for idx, (pc, pd) in enumerate(zip(m_c.parameters(), m_d.parameters(), strict=True)):
            err = compare_tensors(pd, pc, scale=2.0, label=f"{opt_name}_param_{idx}")
            if err:
                return err
    return None


def run_autograd_suite(
    *,
    quick: bool = False,
    case_filter: str | None = None,
    fail_fast: bool = False,
    baseline: dict[str, dict[str, int]] | None = None,
    on_case_done: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run autograd forward and backward gradient checks against CPU PyTorch.

    Args:
        quick: Run a fast subset of dtypes and optimizer variants when ``True``.
        case_filter: Optional case substring or glob pattern.
        fail_fast: Stop immediately on the first failed case when ``True``.
        baseline: Baseline allocation metrics for leak detection.
        on_case_done: Optional callback invoked after each case completes.

    Returns:
        List of :class:`CaseResult` outcomes for executed autograd cases.
    """
    dtypes = (torch.float32, torch.float16) if quick else (torch.float32, torch.float64, torch.float16, torch.bfloat16)
    all_cases: list[tuple[str, Callable[[], Failure | None]]] = [
        (f"autograd/mlp_odd_batch_{str(dt).replace('torch.', '')}", _case_mlp_odd_batch(dt))
        for dt in dtypes
    ]
    all_cases.extend(
        [
            ("autograd/elementwise_and_reduce", _case_elementwise_and_reduce),
            ("autograd/views_and_shared_weights", _case_views_and_shared_weights),
            ("autograd/native_fallback_bridge", _case_native_fallback_bridge),
            ("autograd/optimizer_parity", lambda: _case_optimizer_parity(quick=quick)),
        ]
    )

    base = baseline if baseline is not None else {}
    results: list[CaseResult] = []
    for name, fn in all_cases:
        if case_filter and case_filter not in name and not fnmatch.fnmatch(name, case_filter):
            continue
        res = _run_isolated(name, fn, base)
        results.append(res)
        if on_case_done is not None:
            on_case_done(res)
        if fail_fast and not res.ok:
            break
    return results
