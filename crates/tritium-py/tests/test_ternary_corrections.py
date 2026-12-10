"""CPU tests of the post-training ternary corrections (``tritium.torch.ternary_corrections``):
(A) frozen-trit scale tuning lowers the layer-output error of a GPTQ fit; (B) the
activation-weighted low-rank correction lowers it monotonically with the rank.

Tiny synthetic layers only (no real weights, no GPU)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1] / "python" / "tritium"


def _pure_python_tritium() -> bool:
    """Import ``tritium.torch.*`` from the source tree without the compiled extension; return
    whether that took the namespace shim."""

    try:
        import tritium.torch  # noqa: F401

        return False
    except ImportError:
        pass
    for name, path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    return True


_SHIMMED = _pure_python_tritium()

from tritium.torch.gpu_ternary_fit import (  # noqa: E402
    dequantize_planes,
    fit_planes_diagonal,
    gptq_refine_planes,
)
from tritium.torch.ternary_corrections import (  # noqa: E402
    ScaleTuneOptions,
    adam_scale_tune,
    exact_linear_scales,
    fit_lowrank_correction,
    lowrank_bytes,
    lowrank_rank_sweep,
    normalized_gram,
    planes_dense,
    relative_gram_error,
    relative_output_error,
    split_held_out,
    swiglu_block_loss,
    swiglu_reference,
    tune_and_correct_linear,
    tune_linear_scales,
)


def _swap_tritium_modules(modules: dict) -> dict:
    """Replace every ``tritium`` / ``tritium.*`` entry of ``sys.modules``; return the old ones."""

    previous = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] == "tritium"}
    sys.modules.update(modules)
    return previous


# The shim must not outlive this module: a later module's ``import tritium`` would find it
# and run instead of skipping (``conftest.py`` skips modules that need the extension).
_SHIM_MODULES = _swap_tritium_modules({}) if _SHIMMED else None


@pytest.fixture(autouse=True, scope="module")
def _shimmed_tritium():
    global _SHIM_MODULES
    if _SHIM_MODULES is None:
        yield
        return
    previous = _swap_tritium_modules(_SHIM_MODULES)
    try:
        yield
    finally:
        _SHIM_MODULES = _swap_tritium_modules(previous)

GROUP = 128


def _activations(rows: int, columns: int, seed: int, factors: int = 4, strength: float = 3.0) -> torch.Tensor:
    """Correlated inputs with a few outlier channels and a few strong shared directions,
    like LLM hidden states (the shared directions couple the G128 groups)."""

    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn(columns, columns, generator=generator) / columns**0.5
    mixing += torch.eye(columns)
    scale = torch.ones(columns)
    scale[torch.randperm(columns, generator=generator)[: max(1, columns // 32)]] = 8.0
    z = torch.randn(rows, columns, generator=generator)
    shared = torch.randn(rows, factors, generator=generator) @ torch.randn(factors, columns, generator=generator)
    return (z @ mixing) * scale + strength * shared


def _weight(rows: int, columns: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, columns, generator=generator) * 0.02
    w[:, :: columns // 8] *= 4.0
    return w


def _gptq_fit(weight: torch.Tensor, inputs: torch.Tensor, planes: int = 2):
    """The checkpoint's fit: diagonal multi-plane fit refined by G128 block GPTQ."""

    batch = weight[None]
    x = inputs.double()
    diagonal = (x * x).mean(dim=0)
    gram = normalized_gram(inputs)
    groups = weight.shape[-1] // GROUP
    blocks = torch.stack(
        [gram[g * GROUP : (g + 1) * GROUP, g * GROUP : (g + 1) * GROUP] for g in range(groups)]
    )[None]
    fit = fit_planes_diagonal(batch, diagonal[None], planes=planes, zero_metric="identity")
    fit, _ = gptq_refine_planes(batch, blocks, fit)
    return fit.trits[:, 0], fit.scales[:, 0]


def test_planes_dense_is_the_checkpoint_dequantization():
    generator = torch.Generator().manual_seed(3)
    trits = torch.randint(-1, 2, (2, 5, 256), generator=generator, dtype=torch.int8)
    scales = (torch.rand(2, 5, 2, generator=generator) * 0.1).to(torch.float16)
    assert torch.equal(planes_dense(trits, scales), dequantize_planes(trits, scales))


def test_scale_tuning_lowers_linear_output_error_below_the_gptq_fit():
    weight = _weight(48, 512, seed=1)
    rows = _activations(6144, 512, seed=2)
    calibration, held_out = rows[:4096], rows[4096:]
    trits, scales = _gptq_fit(weight, calibration)
    gram = normalized_gram(calibration)
    before_held = relative_output_error(weight, dequantize_planes(trits, scales), held_out)

    result = tune_linear_scales(weight, trits, scales, gram, options=ScaleTuneOptions(steps=300))
    tuned = dequantize_planes(trits, result.scales)
    after_held = relative_output_error(weight, tuned, held_out)

    assert result.scales.dtype == torch.float16 and result.scales.shape == scales.shape
    # Trits are untouched: the tuned weight is the same trits under new scales.
    assert torch.equal(planes_dense(trits, result.scales), tuned)
    assert result.after < result.before * 0.98, (result.before, result.after)
    assert after_held < before_held * 0.99, (before_held, after_held)
    # Every row is accepted only if its own objective fell; none got worse.
    assert result.rows_accepted > 0.5
    # Adam lands near the exact least-squares optimum over all of a row's scales.
    exact = exact_linear_scales(weight, trits, gram)
    optimum = relative_gram_error(weight, planes_dense(trits, exact), gram)
    assert optimum <= result.after <= optimum + 0.25 * (result.before - optimum), (
        result.before,
        result.after,
        optimum,
    )


def test_scale_tuning_never_accepts_a_worse_row():
    weight = _weight(16, 256, seed=11)
    calibration = _activations(1024, 256, seed=12)
    trits, scales = _gptq_fit(weight, calibration)
    gram = normalized_gram(calibration)
    # A single step with a huge learning rate overshoots: rows must fall back.
    options = ScaleTuneOptions(steps=1, lr=5.0, final_lr=1.0)
    result = tune_linear_scales(weight, trits, scales, gram, options=options)
    per_row_before = ((weight.double() - dequantize_planes(trits, scales).double()) @ gram * (
        weight.double() - dequantize_planes(trits, scales).double()
    )).sum(-1)
    approx = dequantize_planes(trits, result.scales).double()
    per_row_after = ((weight.double() - approx) @ gram * (weight.double() - approx)).sum(-1)
    assert bool((per_row_after <= per_row_before * (1 + 1e-6)).all())
    assert result.after <= result.before


def _expert_fit(weights: torch.Tensor, inputs, planes=2):
    """Per-expert GPTQ fits of ``weights [E, R, C]`` on each expert's own rows."""

    trits, scales = [], []
    for weight, x in zip(weights, inputs):
        t, s = _gptq_fit(weight, x, planes)
        trits.append(t)
        scales.append(s)
    return torch.stack(trits, dim=1), torch.stack(scales, dim=1)


@pytest.mark.parametrize("tie_groups", [False, True])
def test_block_scale_tuning_lowers_swiglu_expert_output_error(tie_groups):
    # ~8 tokens per input dimension: with far fewer, tuned scales overfit the sample.
    experts, hidden, inter, tokens = 3, 256, 128, 2048
    generator = torch.Generator().manual_seed(21)
    gate_up = torch.randn(experts, 2 * inter, hidden, generator=generator) * 0.05
    down = torch.randn(experts, hidden, inter, generator=generator) * 0.05
    x = torch.stack([_activations(tokens, hidden, seed=30 + e) for e in range(experts)])
    with torch.no_grad():
        gate, up = torch.matmul(x, gate_up.transpose(1, 2)).chunk(2, dim=-1)
        intermediate = torch.nn.functional.silu(gate) * up
    gu_trits, gu_scales = _expert_fit(gate_up, x)
    dn_trits, dn_scales = _expert_fit(down, intermediate)

    mask = torch.ones(experts, tokens, dtype=torch.bool)
    mask[1, 1800:] = False  # ragged expert
    fit_mask, held_mask = split_held_out(mask, 0.25)
    assert not bool((fit_mask & held_mask).any()) and torch.equal(fit_mask | held_mask, mask)
    targets = swiglu_reference(x, [gate_up, down], fused_gate_up=True)
    loss = swiglu_block_loss(x, fit_mask, targets, fused_gate_up=True)
    accept = swiglu_block_loss(x, held_mask, targets, fused_gate_up=True)
    result = adam_scale_tune(
        [gu_trits, dn_trits],
        [gu_scales, dn_scales],
        loss,
        options=ScaleTuneOptions(steps=200, tie_groups=tie_groups),
        accept_fn=accept,
    )
    # Accepted on the held-out rows, so the gain is not just a fit to the sample.
    assert bool(result.accepted.all()), result
    assert bool((result.after <= result.before).all())
    assert float(result.after.mean()) < 0.995 * float(result.before.mean()), (result.before, result.after)
    # Trits frozen, scales f16 of the input shapes.
    assert result.scales[0].shape == gu_scales.shape and result.scales[0].dtype == torch.float16
    assert result.scales[1].shape == dn_scales.shape


def test_lowrank_error_falls_monotonically_with_rank():
    weight = _weight(96, 512, seed=41)
    rows = _activations(6144, 512, seed=42)
    calibration, held_out = rows[:4096], rows[4096:]
    trits, scales = _gptq_fit(weight, calibration)
    approx = dequantize_planes(trits, scales)
    gram = normalized_gram(calibration)
    ranks = [0, 1, 2, 4, 8, 16, 32, 64]

    sweep = lowrank_rank_sweep(weight, approx, ranks, gram=gram)
    errors = [error for _, error in sweep]
    assert all(b < a for a, b in zip(errors, errors[1:])), sweep
    assert errors[-1] < 0.5 * errors[0]
    held = lowrank_rank_sweep(
        weight,
        approx,
        ranks,
        gram=gram,
        evaluate=lambda corrected: relative_output_error(weight, corrected, held_out),
    )
    held_errors = [error for _, error in held]
    assert all(b < a for a, b in zip(held_errors, held_errors[1:])), held
    # LQER (diagonal weighting) is monotone too, and EoRA beats it at equal rank on
    # correlated inputs.
    diagonal = torch.diagonal(gram)
    lqer = [
        error
        for _, error in lowrank_rank_sweep(
            weight,
            approx,
            ranks,
            diagonal=diagonal,
            evaluate=lambda corrected: relative_gram_error(weight, corrected, gram),
        )
    ]
    assert all(b < a for a, b in zip(lqer, lqer[1:])), lqer
    assert errors[4] < lqer[4]


def test_alternating_tune_and_correct_is_never_worse_than_the_correction_alone():
    weight = _weight(64, 512, seed=51)
    rows = _activations(6144, 512, seed=52)
    calibration, held_out = rows[:4096], rows[4096:]
    trits, scales = _gptq_fit(weight, calibration)
    gram = normalized_gram(calibration)
    options = ScaleTuneOptions(steps=300)
    for rank in (4, 16):
        joint = tune_and_correct_linear(weight, trits, scales, gram, rank, options=options)
        # Each step of the alternation lowers the calibration objective.
        assert joint.lowrank_only < joint.gptq
        assert joint.tuned_with_first < joint.lowrank_only, joint
        assert joint.after <= joint.tuned_with_first * (1 + 1e-9), joint
        corrected = dequantize_planes(trits, joint.scales) + joint.correction.dense()
        assert abs(relative_gram_error(weight, corrected, gram) - joint.after) < 1e-9
        # Tuning first and correcting the rest, for comparison.
        tuned = tune_linear_scales(weight, trits, scales, gram, options=options)
        approx = dequantize_planes(trits, tuned.scales)
        sequential = approx + fit_lowrank_correction(weight - approx, rank, gram=gram).dense()
        assert joint.after <= relative_gram_error(weight, sequential, gram) * (1 + 1e-6)
        # Held out: below the correction alone.
        alone = dequantize_planes(trits, scales) + fit_lowrank_correction(
            weight - dequantize_planes(trits, scales), rank, gram=gram
        ).dense()
        assert relative_output_error(weight, corrected, held_out) < relative_output_error(weight, alone, held_out)


def test_lowrank_correction_is_exact_at_full_rank_and_applies_as_two_gemvs():
    weight = _weight(32, 256, seed=51)
    calibration = _activations(2048, 256, seed=52)
    trits, scales = _gptq_fit(weight, calibration)
    approx = dequantize_planes(trits, scales)
    gram = normalized_gram(calibration)
    full = fit_lowrank_correction(weight - approx, 32, gram=gram, damp=1e-9, dtype=torch.float64)
    assert relative_gram_error(weight, approx + full.dense(), gram) < 1e-12

    correction = fit_lowrank_correction(weight - approx, 8, gram=gram)
    assert correction.u.dtype == torch.bfloat16 and correction.u.shape == (32, 8)
    assert correction.v.shape == (8, 256)
    x = calibration[:16]
    two_gemvs = x @ approx.T + correction.apply(x)
    folded = x @ (approx + correction.dense()).T
    assert torch.allclose(two_gemvs, folded, rtol=1e-4, atol=1e-5)
    assert correction.bytes() == lowrank_bytes(32, 256, 8)


def test_batched_expert_corrections_match_one_at_a_time():
    generator = torch.Generator().manual_seed(61)
    errors = torch.randn(4, 64, 256, generator=generator)
    diagonal = torch.rand(4, 256, generator=generator) + 0.1
    batched = fit_lowrank_correction(errors, 4, diagonal=diagonal, dtype=torch.float64)
    for expert in range(4):
        single = fit_lowrank_correction(errors[expert], 4, diagonal=diagonal[expert], dtype=torch.float64)
        # Compare the f64 products (dense() is f32, whose blocking varies with threads).
        assert torch.allclose(batched.u[expert] @ batched.v[expert], single.u @ single.v, atol=1e-9)
    randomized = fit_lowrank_correction(
        errors, 4, diagonal=diagonal, dtype=torch.float64, method="randomized", niter=8
    )
    exact = [relative_gram_error(errors[e], batched.dense()[e], diagonal[e]) for e in range(4)]
    approx = [relative_gram_error(errors[e], randomized.dense()[e], diagonal[e]) for e in range(4)]
    assert all(a <= e * 1.05 for a, e in zip(approx, exact)), (approx, exact)
