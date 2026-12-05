"""Batched GPU port of the single-plane SALT V2 joint ternary fit.

This is ``tritium_quantize::salt_v2::fit_joint_ternary`` for ``planes = 1``
with a ``DiagonalF64`` metric, configured exactly as the live-module PTQ path
(``ptq._joint_additive_fit``, algorithm
``tritium.salt-v2-joint-diagonal-catq-relays-1@1``) calls it: 16 alternating
iterations, ridge ``1e-8``, four output-aware restarts, f16 deployment scales,
and both CAT-Q relay basins. Every (row, G128 group) is an independent problem;
this module solves millions of them at once, e.g. all 256 experts of a layer.

Per group of ``L`` weights ``w`` with diagonal curvature ``d``:

* starts (in Rust order): weighted |w| mean; weighted |w| quantiles
  ``0.5 + 0.45 r / 4`` for ``r = 1..3`` with modulation
  ``1 + 0.125 ((r mod 3) - 1)``; softened relay; modulated relay. Each start
  scale is rounded ``f64 -> f32 -> f16``.
* assignment: ``t = sign(w) [|w| > s / 2]`` (midpoint ties go to 0), with the
  exhaustive ill-conditioned fallback of ``exact_ternary_assignment``.
* objective: ``sum_l (w_l - s t_l)^2 d_l`` in f64.
* scale step: ``s = sum t w d / (sum t^2 d + ridge)``, sign folded into ``t``,
  accepted only on strict objective decrease; reassignment after each accepted
  scale step, accepted only on strict decrease; stop when neither improves.
* the start with the smallest objective wins (first on ties).

Floating reductions run in a different order than the sequential Rust loops,
so objectives differ at ``~1e-16`` relative and a strict comparison or an f16
rounding boundary can very rarely flip; see the tests for the measured
agreement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

GROUP_SIZE = 128
_ILL_CONDITIONED = 67_108_864.0  # 2^26, as in exact_ternary_assignment

# CAT-Q relay basin constants (salt_v2.rs `mod relay`).
_RELAY_STEPS = 12
_RELAY_STEP_SIZE = 0.05
_RELAY_SHARPNESS = 30.0
_RELAY_SCALE_BOUNDS = (1e-3, 8.0)
_RELAY_THRESHOLD_BOUNDS = (0.05, 0.95)
_RELAY_SHIFT_BOUNDS = (-2.0, 2.0)
_RELAY_TANH_SATURATION = 20.0


@dataclass(frozen=True)
class SinglePlaneFit:
    """Batched single-plane fit: ``weight ~= scales (expanded per group) * trits``."""

    trits: torch.Tensor  # int8 [..., rows, columns]
    scales: torch.Tensor  # float16 [..., rows, groups]
    objective: torch.Tensor  # float64 [...], sum over rows and groups
    group_objective: torch.Tensor  # float64 [..., rows, groups]

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        groups = self.scales.shape[-1]
        trits = self.trits.reshape(*self.trits.shape[:-1], groups, -1)
        dense = trits.to(dtype) * self.scales.to(dtype)[..., None]
        return dense.reshape(self.trits.shape)


class FitError(ValueError):
    """The Rust fitter would reject this input (zero metric or unrepresentable scale)."""


def _deploy(scale: torch.Tensor) -> torch.Tensor:
    """``deployment_scale(scale as f32, F16)``: f64 -> f32 -> f16, kept in f32."""

    stored = scale.to(torch.float32).to(torch.float16).to(torch.float32)
    return stored


def _assign(weights: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact nearest-code single-plane assignment, ties to zero (lowest state)."""

    w = weights
    s = scales[..., None]
    half = s * 0.5
    fast = torch.where(w > half, 1, torch.where(w < -half, -1, 0)).to(torch.int8)
    fast = torch.where(s > 0, fast, torch.zeros_like(fast))
    magnitude = w.abs().double()
    s64 = s.double()
    ill = (magnitude > torch.clamp(s64, min=1.0) * _ILL_CONDITIONED) | (
        (s64 > 0) & (s64 <= (magnitude + s64) * (1.0 / _ILL_CONDITIONED))
    )
    if bool(ill.any()):
        w64 = w.double()
        zero = w64 * w64
        minus = (w64 + s64) ** 2
        plus = (w64 - s64) ** 2
        best = torch.zeros_like(fast)
        best_error = zero
        take_minus = minus < best_error
        best = torch.where(take_minus, torch.full_like(best, -1), best)
        best_error = torch.where(take_minus, minus, best_error)
        best = torch.where(plus < best_error, torch.ones_like(best), best)
        fast = torch.where(ill, best, fast)
    return fast


def _objective(
    weights: torch.Tensor, diagonal: torch.Tensor, scales: torch.Tensor, trits: torch.Tensor
) -> torch.Tensor:
    reconstruction = (scales[..., None] * trits.to(torch.float32)).double()
    error = weights.double() - reconstruction
    return (error * error * diagonal).sum(dim=-1)


def _solve_raw(
    weights: torch.Tensor, diagonal: torch.Tensor, trits: torch.Tensor, ridge: float
) -> torch.Tensor:
    t = trits.to(torch.float64)
    normal = (t * t * diagonal).sum(dim=-1)
    rhs = (t * weights.double() * diagonal).sum(dim=-1)
    return rhs / (normal + ridge)


def _solve_scale(
    weights: torch.Tensor, diagonal: torch.Tensor, trits: torch.Tensor, ridge: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    scale = _solve_raw(weights, diagonal, trits, ridge)
    sign = torch.where(scale < 0, -1, 1).to(torch.int8)
    return _deploy(scale.abs()), sign


def _weighted_quantile_starts(weights: torch.Tensor, diagonal: torch.Tensor, restarts: int) -> list:
    magnitude = weights.abs()
    values, order = torch.sort(magnitude, dim=-1, stable=True)
    cumulative = torch.cumsum(diagonal.gather(-1, order), dim=-1)
    total = cumulative[..., -1:]
    starts = []
    last = values[..., -1].double()
    for restart in range(1, restarts):
        quantile = min(max(0.5 + 0.45 * (restart / restarts), 0.0), 1.0)
        reached = cumulative >= total * quantile
        position = reached.to(torch.int8).argmax(dim=-1, keepdim=True)
        anchor = values.gather(-1, position)[..., 0].double()
        anchor = torch.where(reached.any(dim=-1), anchor, last)
        modulation = 1.0 + 0.125 * ((restart % 3) - 1.0)
        starts.append(_deploy(anchor * modulation))
    return starts


def _relay_tanh(value: torch.Tensor) -> torch.Tensor:
    return torch.where(
        value >= _RELAY_TANH_SATURATION,
        torch.ones_like(value),
        torch.where(value <= -_RELAY_TANH_SATURATION, -torch.ones_like(value), torch.tanh(value)),
    )


def _relay_start(weights: torch.Tensor, modulated: bool) -> torch.Tensor:
    raw, positive = _relay_raw(weights, modulated)
    fitted = _deploy(raw)
    return torch.where(positive, fitted, torch.zeros_like(fitted))


def _relay_raw(weights: torch.Tensor, modulated: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Soft relay descent; returns the unrounded scale and whether ``absmean > 0``."""

    w = weights.double()
    count = w.shape[-1]
    absmean = w.abs().sum(dim=-1) / count
    positive = absmean > 0
    safe = torch.where(positive, absmean, torch.ones_like(absmean))
    normalized = w / safe[..., None]
    scale = torch.ones_like(absmean)
    threshold = torch.full_like(absmean, 0.5)
    if modulated:
        shift = (normalized.sum(dim=-1) / count).clamp(*_RELAY_SHIFT_BOUNDS)
    else:
        shift = torch.zeros_like(absmean)
    step_factor = 2.0 * _RELAY_STEP_SIZE / count
    for step in range(_RELAY_STEPS):
        sharpness = _RELAY_SHARPNESS * float(1 << (step // 4))
        centered = normalized - shift[..., None]
        u = centered / scale[..., None]
        tanh_lower = _relay_tanh((u - threshold[..., None]) * sharpness)
        tanh_upper = _relay_tanh((u + threshold[..., None]) * sharpness)
        soft = (tanh_lower + tanh_upper) / 2.0
        lower_slope = 1.0 - tanh_lower * tanh_lower
        upper_slope = 1.0 - tanh_upper * tanh_upper
        soft_du = sharpness * (lower_slope + upper_slope) / 2.0
        soft_dthreshold = sharpness * (upper_slope - lower_slope) / 2.0
        error = centered - scale[..., None] * soft
        grad_scale = (error * (u * soft_du - soft)).sum(dim=-1)
        new_scale = (scale - step_factor * grad_scale).clamp(*_RELAY_SCALE_BOUNDS)
        if modulated:
            grad_threshold = -(error * scale[..., None] * soft_dthreshold).sum(dim=-1)
            grad_shift = (error * (soft_du - 1.0)).sum(dim=-1)
            threshold = (threshold - step_factor * grad_threshold).clamp(*_RELAY_THRESHOLD_BOUNDS)
            shift = (shift - step_factor * grad_shift).clamp(*_RELAY_SHIFT_BOUNDS)
        scale = new_scale
    return scale * absmean, positive


def _fit_groups(
    weights: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    max_iterations: int,
    ridge: float,
    em_restarts: int,
    relay_softened: bool,
    relay_modulated: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit ``[M, L]`` f32 weights with ``[M, L]`` f64 diagonals; return trits, scales, objective."""

    metric_sum = diagonal.sum(dim=-1)
    if bool((metric_sum <= 0).any()) or bool(((diagonal > 0).sum(dim=-1) == 0).any()):
        raise FitError("a fitted group has an all-zero curvature metric")
    weighted_abs = (weights.abs().double() * diagonal).sum(dim=-1)
    starts = [_deploy(weighted_abs / metric_sum)]
    if em_restarts > 1:
        starts.extend(_weighted_quantile_starts(weights, diagonal, em_restarts))
    if relay_softened:
        starts.append(_relay_start(weights, modulated=False))
    if relay_modulated:
        starts.append(_relay_start(weights, modulated=True))
    scales = torch.stack(starts)  # [S, M]
    if not bool(torch.isfinite(scales).all()):
        raise FitError("an initial scale is not representable in f16")

    count, groups = scales.shape
    # Flatten (start, group) problems and keep only the still-improving ones
    # resident: most problems converge in a few iterations, so compacting the
    # active set does ~4x less work than iterating every problem 16 times.
    final_scales = scales.reshape(-1)
    final_trits = _assign(weights.unsqueeze(0), scales).reshape(count * groups, -1)
    final_objective = _objective(
        weights.unsqueeze(0), diagonal.unsqueeze(0), scales, final_trits.view(count, groups, -1)
    ).reshape(-1)
    ids = torch.arange(count * groups, device=weights.device)
    rows = ids % groups
    w = weights[rows]
    d = diagonal[rows]
    s = final_scales.clone()
    t = final_trits.clone()
    objective = final_objective.clone()
    for _ in range(max_iterations):
        s, t, objective, improved, finite = _iteration(w, d, s, t, objective, ridge)
        if not bool(finite.all()):
            raise FitError("a fitted scale is not representable in f16")
        done = ~improved
        if bool(done.any()):
            finished = ids[done]
            final_scales[finished] = s[done]
            final_trits[finished] = t[done]
            final_objective[finished] = objective[done]
        if not bool(improved.any()):
            break
        ids, w, d, s, t, objective = (
            ids[improved],
            w[improved],
            d[improved],
            s[improved],
            t[improved],
            objective[improved],
        )
    else:
        final_scales[ids] = s
        final_trits[ids] = t
        final_objective[ids] = objective
    objective = final_objective.view(count, groups)
    best = torch.argmin(objective, dim=0)
    index = torch.arange(groups, device=best.device)
    return (
        final_trits.view(count, groups, -1)[best, index],
        final_scales.view(count, groups)[best, index],
        objective[best, index],
    )


def _iteration(
    w: torch.Tensor,
    d: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    objective: torch.Tensor,
    ridge: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One alternating step for active problems whose current assignment is checked.

    Every active problem enters with its assignment already checked for its
    scales (true initially and after every iteration), so reassignment runs
    exactly when the scale step was accepted.
    """

    candidate, sign = _solve_scale(w, d, t, ridge)
    finite = torch.isfinite(candidate)
    candidate_trits = t * sign[:, None]
    candidate_objective = _objective(w, d, candidate, candidate_trits)
    accepted = candidate_objective < objective
    s = torch.where(accepted, candidate, s)
    t = torch.where(accepted[:, None], candidate_trits, t)
    objective = torch.where(accepted, candidate_objective, objective)
    reassigned = _assign(w, s)
    differs = (reassigned != t).any(dim=-1)
    reassigned_objective = _objective(w, d, s, reassigned)
    better = accepted & differs & (reassigned_objective < objective)
    t = torch.where(better[:, None], reassigned, t)
    objective = torch.where(better, reassigned_objective, objective)
    return s, t, objective, accepted | better, finite


def fit_single_plane_diagonal(
    weights: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    group_size: int = GROUP_SIZE,
    max_iterations: int = 16,
    ridge: float = 1e-8,
    em_restarts: int = 4,
    relay_softened: bool = True,
    relay_modulated: bool = True,
    zero_metric: str = "error",
    max_chunk_groups: int = 1 << 15,
) -> SinglePlaneFit:
    """Fit one ternary plane per G128 group for a batch of same-shape matrices.

    ``weights`` is ``[..., rows, columns]`` (any float dtype, fitted in f32,
    any device; CUDA is the point). ``diagonal`` is the per-input-column
    curvature ``[..., columns]`` (e.g. ``E[x^2]`` per expert), broadcast over
    rows. ``zero_metric="identity"`` replaces all-zero curvature groups (an
    expert that received no tokens, dead channels) by unit curvature instead of
    failing as the Rust fitter would.
    """

    if weights.ndim < 2:
        raise ValueError("weights must be at least two-dimensional")
    if em_restarts < 1 or max_iterations < 1 or not ridge > 0:
        raise ValueError("invalid fit configuration")
    *lead, rows, columns = weights.shape
    if columns % group_size:
        raise ValueError("columns must be divisible by group_size")
    if tuple(diagonal.shape[-1:]) != (columns,):
        raise ValueError("diagonal must end with the column dimension")
    groups = columns // group_size
    device = weights.device
    batch = int(torch.tensor(lead).prod()) if lead else 1
    w = weights.detach().to(torch.float32).reshape(batch, rows, groups, group_size)
    d = diagonal.detach().to(device=device, dtype=torch.float64)
    d = torch.broadcast_to(d, (*lead, columns)).reshape(batch, groups, group_size)
    if not bool(torch.isfinite(w).all()):
        raise FitError("weights must be finite")
    if not bool(torch.isfinite(d).all()) or bool((d < 0).any()):
        raise FitError("curvature must be finite and nonnegative")
    dead = (d > 0).sum(dim=-1) == 0
    if bool(dead.any()):
        if zero_metric == "identity":
            d = torch.where(dead[..., None], torch.ones_like(d), d)
        elif zero_metric == "error":
            raise FitError("a fitted group has an all-zero curvature metric")
        else:
            raise ValueError("zero_metric must be 'error' or 'identity'")

    trits = torch.empty(batch, rows, groups, group_size, dtype=torch.int8, device=device)
    scales = torch.empty(batch, rows, groups, dtype=torch.float16, device=device)
    group_objective = torch.empty(batch, rows, groups, dtype=torch.float64, device=device)
    flat_w = w.reshape(-1, group_size)
    flat_trits = trits.view(-1, group_size)
    flat_scales = scales.view(-1)
    flat_objective = group_objective.view(-1)
    total = flat_w.shape[0]
    per_matrix = rows * groups
    for start in range(0, total, max_chunk_groups):
        stop = min(total, start + max_chunk_groups)
        index = torch.arange(start, stop, device=device)
        matrix = torch.div(index, per_matrix, rounding_mode="floor")
        group = index % groups
        chunk_d = d[matrix, group]
        chunk_trits, chunk_scales, chunk_objective = _fit_groups(
            flat_w[start:stop],
            chunk_d,
            max_iterations=max_iterations,
            ridge=ridge,
            em_restarts=em_restarts,
            relay_softened=relay_softened,
            relay_modulated=relay_modulated,
        )
        flat_trits[start:stop] = chunk_trits
        flat_scales[start:stop] = chunk_scales.to(torch.float16)
        flat_objective[start:stop] = chunk_objective
    shape = (*lead, rows)
    return SinglePlaneFit(
        trits=trits.reshape(*shape, columns),
        scales=scales.reshape(*shape, groups),
        objective=group_objective.reshape(batch, -1).sum(dim=-1).reshape(lead),
        group_objective=group_objective.reshape(*shape, groups),
    )


def rust_reference_fit(
    weight: torch.Tensor, diagonal: torch.Tensor, *, group_size: int = GROUP_SIZE
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Run the native Rust fitter with the same configuration (for validation/benchmarks).

    Returns ``(trits int8 [rows, columns], scales float16 [rows, groups], objective)``.
    """

    from .. import _tritium

    rows, columns = weight.shape
    groups = columns // group_size
    grouped = (
        weight.detach().to(device="cpu", dtype=torch.float32).reshape(rows, groups, group_size)
    )
    payload = grouped.permute(1, 0, 2).contiguous().numpy().astype("<f4", copy=False).tobytes()
    diagonal_values = diagonal.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
    scales_by_group, plane_trits, objective = (
        _tritium._fit_joint_ternary_diagonal_groups_with_objective(
            payload,
            rows,
            groups,
            group_size,
            diagonal_values,
            1,
            16,
            1e-8,
            4,
            1e6,
            "f16",
            True,
            True,
        )
    )
    scales = torch.tensor(scales_by_group, dtype=torch.float32)[..., 0].T.to(torch.float16)
    trits = (
        torch.frombuffer(bytearray(plane_trits[0]), dtype=torch.int8)
        .reshape(groups, rows, group_size)
        .permute(1, 0, 2)
        .reshape(rows, columns)
    )
    return trits, scales, float(objective)


# ---------------------------------------------------------------------------
# Multi-plane (P = 1..3) port of ``fit_joint_ternary`` with a ``DiagonalF64`` metric
#
# Same configuration as above (16 iterations, ridge 1e-8, four output-aware
# restarts, condition limit 1e6, f16 scales, both relay basins) plus the parts
# that only exist for P > 1: the P-plane deterministic starts (residual means,
# halving quantile anchors, the P2 max-minus-min basin), sequential relay scale
# prefixes, the P x P ridge-conditioned scale solve with pivoted elimination and
# sign/permutation canonicalization, the 3^P-state exact assignment, and the
# recursive lower-plane fallback basin (P-1 fit plus a zero plane).

_CODES = (0, -1, 1)
_CONDITION_LIMIT = 1e6
_EPS64 = 2.220446049250313e-16


@dataclass(frozen=True)
class MultiPlaneFit:
    """``weight ~= sum_p scales[p] (expanded per group) * trits[p]``, planes leading."""

    trits: torch.Tensor  # int8 [planes, ..., rows, columns]
    scales: torch.Tensor  # float16 [planes, ..., rows, groups]
    objective: torch.Tensor  # float64 [...]
    group_objective: torch.Tensor  # float64 [..., rows, groups]

    @property
    def planes(self) -> int:
        return self.trits.shape[0]

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_planes(self.trits, self.scales).to(dtype)


def dequantize_planes(trits: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """f32 reconstruction accumulated in plane order, as ``reconstruct_planes`` does."""

    groups = scales.shape[-1]
    shape = trits.shape[1:]
    out = torch.zeros(shape, dtype=torch.float32, device=trits.device)
    for plane in range(trits.shape[0]):
        t = trits[plane].reshape(*shape[:-1], groups, -1).to(torch.float32)
        out = out + (scales[plane].to(torch.float32)[..., None] * t).reshape(shape)
    return out


def _state_table(planes: int, device) -> torch.Tensor:
    """``[3^P, P]`` int8: state ``s`` has trit ``CODES[(s // 3^p) % 3]`` on plane ``p``."""

    states = 3**planes
    table = torch.empty(states, planes, dtype=torch.int8)
    for state in range(states):
        encoded = state
        for plane in range(planes):
            table[state, plane] = _CODES[encoded % 3]
            encoded //= 3
    return table.to(device)


def _codebook(scales: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``[N, S]`` f32 reconstructions, summed from 0 in plane order."""

    values = torch.zeros(scales.shape[0], table.shape[0], dtype=torch.float32, device=scales.device)
    for plane in range(table.shape[1]):
        values = values + scales[:, plane : plane + 1] * table[None, :, plane].to(torch.float32)
    return values


@dataclass(frozen=True)
class _PreparedCodebook:
    codebook: torch.Tensor  # [N, S] f32, state order
    representative: torch.Tensor  # [N, S] lowest state of each sorted slot's value
    midpoints: torch.Tensor  # [N, S-1] f64
    min_gap: torch.Tensor  # [N] f64
    max_reconstruction: torch.Tensor  # [N] f64


def _prepare_codebook(scales: torch.Tensor, table: torch.Tensor) -> _PreparedCodebook:
    codebook = _codebook(scales, table)  # [N, S]
    states = codebook.shape[1]
    sorted_values, order = torch.sort(codebook, dim=-1, stable=True)
    # Lowest state per distinct value: the stable sort keeps states ascending
    # within equal values, so propagate each run's first state.
    first = torch.ones_like(sorted_values, dtype=torch.bool)
    first[:, 1:] = sorted_values[:, 1:] != sorted_values[:, :-1]
    run_start = torch.where(first, torch.arange(states, device=scales.device), 0)
    run_start = torch.cummax(run_start, dim=-1).values
    value64 = sorted_values.double()
    gaps = value64[:, 1:] - value64[:, :-1]
    return _PreparedCodebook(
        codebook=codebook,
        representative=order.gather(-1, run_start),
        midpoints=((value64[:, 1:] + value64[:, :-1]) * 0.5).contiguous(),
        min_gap=torch.where(gaps > 0, gaps, torch.full_like(gaps, float("inf"))).amin(dim=-1),
        max_reconstruction=codebook.abs().amax(dim=-1).double(),
    )


def _assign_states(weights: torch.Tensor, prepared: _PreparedCodebook) -> torch.Tensor:
    """Exact nearest-code state ``[N, L]`` (``exact_ternary_assignment``).

    Codes are sorted by (value, state); every duplicate value maps to its lowest
    state; a weight takes the code whose nearest-code region (f64 midpoints)
    contains it, and an exact midpoint takes the lower state. Ill-conditioned
    weights use the exhaustive squared-error oracle with lowest-state ties.
    """

    count, length = weights.shape
    states = prepared.codebook.shape[1]
    representative = prepared.representative
    w64 = weights.double()
    if states > 1:
        midpoints = prepared.midpoints
        upper = torch.searchsorted(midpoints, w64.contiguous(), side="left")
        clamped = upper.clamp_max(states - 2)
        at_midpoint = (upper < states - 1) & (midpoints.gather(-1, clamped) == w64)
        lower_state = representative.gather(-1, upper.clamp_max(states - 1))
        upper_state = representative.gather(-1, (upper + 1).clamp_max(states - 1))
        state = torch.where(at_midpoint, torch.minimum(lower_state, upper_state), lower_state)
    else:
        state = representative[:, :1].expand(count, length).clone()
    magnitude = w64.abs()
    max_reconstruction = prepared.max_reconstruction[:, None]
    ill = (magnitude > torch.clamp(max_reconstruction, min=1.0) * _ILL_CONDITIONED) | (
        prepared.min_gap[:, None] <= (magnitude + max_reconstruction) * (1.0 / _ILL_CONDITIONED)
    )
    if bool(ill.any()):
        problem, position = ill.nonzero(as_tuple=True)
        error = w64[problem, position][:, None] - prepared.codebook[problem].double()
        state[problem, position] = (error * error).argmin(dim=-1)
    return state


def _assign_planes(weights: torch.Tensor, scales: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Exact nearest-code trits ``[N, P, L]``; see :func:`_assign_states`."""

    state = _assign_states(weights, _prepare_codebook(scales, table))
    return table[state].permute(0, 2, 1).contiguous()


def _reconstruct(scales: torch.Tensor, trits: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(trits.shape[0], trits.shape[2], dtype=torch.float32, device=trits.device)
    for plane in range(trits.shape[1]):
        out = out + scales[:, plane : plane + 1] * trits[:, plane].to(torch.float32)
    return out


def _objective_planes(w, d, scales, trits) -> torch.Tensor:
    error = w.double() - _reconstruct(scales, trits).double()
    return (error * error * d).sum(dim=-1)


def _jacobi_extrema(normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``symmetric_eigen_extrema``: 32 cyclic-max Jacobi sweeps, frozen once converged."""

    planes = normal.shape[-1]
    m = normal.clone()
    if planes == 1:
        return m[:, 0, 0], m[:, 0, 0]
    pairs = [(r, c) for r in range(planes) for c in range(r + 1, planes)]
    active = torch.ones(m.shape[0], dtype=torch.bool, device=m.device)
    for _ in range(32):
        offs = torch.stack([m[:, r, c].abs() for r, c in pairs], dim=-1)
        choice = offs.argmax(dim=-1)  # first strict maximum, as the Rust scan
        updated = m.clone()
        for index, (row, col) in enumerate(pairs):
            off = m[:, row, col]
            scale = torch.maximum(torch.maximum(m[:, row, row].abs(), m[:, col, col].abs()), torch.ones_like(off))
            rotate = active & (choice == index) & ~(off.abs() <= scale * _EPS64 * 16.0)
            converged = active & (choice == index) & (off.abs() <= scale * _EPS64 * 16.0)
            active = active & ~converged
            if not bool(rotate.any()):
                continue
            safe_off = torch.where(rotate, off, torch.ones_like(off))
            tau = (m[:, col, col] - m[:, row, row]) / (2.0 * safe_off)
            root = torch.sqrt(1.0 + tau * tau)
            tangent = torch.where(tau >= 0, 1.0 / (tau + root), -1.0 / (-tau + root))
            cosine = 1.0 / torch.sqrt(1.0 + tangent * tangent)
            sine = tangent * cosine
            rd = m[:, row, row]
            cd = m[:, col, col]
            new = m.clone()
            new[:, row, row] = cosine * cosine * rd - 2.0 * sine * cosine * off + sine * sine * cd
            new[:, col, col] = sine * sine * rd + 2.0 * sine * cosine * off + cosine * cosine * cd
            new[:, row, col] = 0.0
            new[:, col, row] = 0.0
            for other in range(planes):
                if other in (row, col):
                    continue
                other_row = m[:, other, row]
                other_col = m[:, other, col]
                new[:, other, row] = cosine * other_row - sine * other_col
                new[:, row, other] = new[:, other, row]
                new[:, other, col] = sine * other_row + cosine * other_col
                new[:, col, other] = new[:, other, col]
            updated = torch.where(rotate[:, None, None], new, updated)
        m = updated
        if not bool(active.any()):
            break
    diagonal = torch.diagonal(m, dim1=-2, dim2=-1)
    minimum = diagonal[:, 0]
    maximum = diagonal[:, 0]
    for index in range(1, planes):
        minimum = torch.minimum(minimum, diagonal[:, index])
        maximum = torch.maximum(maximum, diagonal[:, index])
    return minimum, maximum


def _closed_form_extrema(normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form symmetric 2x2 / 3x3 eigenvalue extrema (an estimate; see ``_solve_planes``)."""

    if normal.shape[-1] == 2:
        a, b, c = normal[:, 0, 0], normal[:, 0, 1], normal[:, 1, 1]
        mean = 0.5 * (a + c)
        radius = torch.sqrt((0.5 * (a - c)) ** 2 + b * b)
        return mean - radius, mean + radius
    a = normal
    off = a[:, 0, 1] ** 2 + a[:, 0, 2] ** 2 + a[:, 1, 2] ** 2
    q = (a[:, 0, 0] + a[:, 1, 1] + a[:, 2, 2]) / 3.0
    p2 = (a[:, 0, 0] - q) ** 2 + (a[:, 1, 1] - q) ** 2 + (a[:, 2, 2] - q) ** 2 + 2.0 * off
    p = torch.sqrt(p2 / 6.0)
    safe = torch.where(p > 0, p, torch.ones_like(p))
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    b = (a - q[:, None, None] * eye) / safe[:, None, None]
    r = (torch.linalg.det(b) / 2.0).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3.0
    largest = q + 2.0 * p * torch.cos(phi)
    smallest = q + 2.0 * p * torch.cos(phi + 2.0943951023931957)
    flat = p == 0
    return torch.where(flat, q, smallest), torch.where(flat, q, largest)


def _solve_planes(w, d, trits, ridge):
    """``solve_scales``: returns deployed scales ``[N, P]``, the transformed trits, finite mask."""

    planes = trits.shape[1]
    t = trits.to(torch.float64)
    normal = (t[:, :, None, :] * t[:, None, :, :] * d[:, None, None, :]).sum(dim=-1)
    rhs = (t * w.double()[:, None, :] * d[:, None, :]).sum(dim=-1)
    normal = 0.5 * (normal + normal.transpose(-1, -2))
    # The extrema only matter through the failure check and the condition
    # ridge. Well-conditioned systems (condition < 1e5 by a LAPACK estimate,
    # far inside the 1e6 limit) get ridge = config ridge either way; only the
    # rest replay the Rust Jacobi sweeps, whose exact values set the ridge.
    if planes == 1:
        minimum, maximum = normal[:, 0, 0], normal[:, 0, 0]
    else:
        minimum, maximum = _closed_form_extrema(normal)
        exact = ~(minimum > maximum * 1e-5) | ~(maximum > 0)
        if bool(exact.any()):
            exact_min, exact_max = _jacobi_extrema(normal[exact])
            minimum = minimum.clone()
            maximum = maximum.clone()
            minimum[exact] = exact_min
            maximum[exact] = exact_max
    tolerance = torch.clamp(maximum.abs(), min=1.0) * _EPS64 * 64.0
    if bool(((minimum < -tolerance) | ~torch.isfinite(maximum)).any()):
        raise FitError("scale normal equations are not positive semidefinite")
    minimum = torch.clamp(minimum, min=0.0)
    condition = torch.where(
        (maximum == 0) | (minimum <= 0), torch.full_like(maximum, float("inf")), maximum / minimum
    )
    condition_ridge = torch.where(
        (condition <= _CONDITION_LIMIT) | (maximum == 0),
        torch.zeros_like(maximum),
        torch.clamp((maximum - _CONDITION_LIMIT * minimum) / (_CONDITION_LIMIT - 1.0), min=0.0),
    )
    ridge_used = torch.clamp(condition_ridge, min=ridge)
    eye = torch.eye(planes, dtype=torch.float64, device=w.device)
    normal = normal + eye * ridge_used[:, None, None]
    # Gauss-Jordan elimination with partial pivoting; ties take the last row (Rust max_by).
    rows = torch.arange(normal.shape[0], device=w.device)
    for pivot in range(planes):
        column = normal[:, pivot:, pivot].abs()
        flipped = column.flip(-1).argmax(dim=-1)
        selected = pivot + (planes - pivot - 1) - flipped
        swap = selected != pivot
        if bool(swap.any()):
            pivot_row = normal[:, pivot].clone()
            selected_row = normal[rows, selected].clone()
            normal[:, pivot] = torch.where(swap[:, None], selected_row, pivot_row)
            normal[rows, selected] = torch.where(swap[:, None], pivot_row, selected_row)
            pivot_rhs = rhs[:, pivot].clone()
            selected_rhs = rhs[rows, selected].clone()
            rhs[:, pivot] = torch.where(swap, selected_rhs, pivot_rhs)
            rhs[rows, selected] = torch.where(swap, pivot_rhs, selected_rhs)
        divisor = normal[:, pivot, pivot].clone()
        if bool((~torch.isfinite(divisor) | (divisor.abs() <= _EPS64)).any()):
            raise FitError("scale solve hit a singular pivot")
        normal[:, pivot, pivot:] = normal[:, pivot, pivot:] / divisor[:, None]
        rhs[:, pivot] = rhs[:, pivot] / divisor
        normalized = normal[:, pivot, pivot:].clone()
        for row in range(planes):
            if row == pivot:
                continue
            factor = normal[:, row, pivot].clone()
            normal[:, row, pivot:] = normal[:, row, pivot:] - factor[:, None] * normalized
            rhs[:, row] = rhs[:, row] - factor * rhs[:, pivot]
    if not bool(torch.isfinite(rhs).all()):
        raise FitError("scale solve produced a non-finite scale")
    sign = torch.where(rhs < 0, -1, 1).to(torch.int8)
    magnitude = torch.where(rhs < 0, -rhs, rhs)
    _, order = torch.sort(magnitude, dim=-1, descending=True, stable=True)
    scales = _deploy(magnitude.gather(-1, order))
    signs = sign.gather(-1, order)
    transformed = trits.gather(1, order[:, :, None].expand_as(trits)) * signs[:, :, None]
    return scales, transformed, torch.isfinite(scales).all(dim=-1)


def _round_half_away(value: torch.Tensor) -> torch.Tensor:
    truncated = torch.trunc(value)
    fraction = value - truncated
    return torch.where(
        fraction.abs() == 0.5, truncated + torch.sign(value), torch.round(value)
    )


def _sort_descending(scales: torch.Tensor) -> torch.Tensor:
    return torch.sort(scales, dim=-1, descending=True, stable=True).values


def _deterministic_starts(w, d, metric_sum, planes, restarts, quantile_anchors) -> list:
    starts = []
    for restart in range(restarts):
        if planes == 2 and restart + 1 == restarts:
            magnitude = w.abs()
            weighted = d > 0
            maximum = torch.where(weighted, magnitude, torch.zeros_like(magnitude)).amax(dim=-1)
            positive = weighted & (magnitude > 0)
            minimum = torch.where(positive, magnitude, torch.full_like(magnitude, float("inf"))).amin(dim=-1)
            difference = torch.where(torch.isfinite(minimum), maximum - minimum, torch.zeros_like(maximum))
            scales = torch.stack([_deploy(maximum.double()), _deploy(difference.double())], dim=-1)
        elif restart == 0:
            residual = w.clone()
            columns = []
            for _ in range(planes):
                weighted_abs = (residual.abs().double() * d).sum(dim=-1)
                scale = _deploy(weighted_abs / metric_sum)
                columns.append(scale)
                positive = scale > 0
                safe = torch.where(positive, scale, torch.ones_like(scale))
                trit = _round_half_away(residual / safe[:, None]).clamp(-1.0, 1.0)
                residual = torch.where(positive[:, None], residual - safe[:, None] * trit, residual)
            scales = torch.stack(columns, dim=-1)
        else:
            anchor = quantile_anchors[restart - 1]
            columns = []
            for plane in range(planes):
                divisor = 2.0**plane
                modulation = 1.0 + 0.125 * (((restart + plane) % 3) - 1.0)
                columns.append(_deploy(anchor * modulation / divisor))
            scales = torch.stack(columns, dim=-1)
        starts.append(_sort_descending(scales))
    return starts


def _weighted_quantile_anchors(weights: torch.Tensor, diagonal: torch.Tensor, restarts: int) -> list:
    magnitude = weights.abs()
    values, order = torch.sort(magnitude, dim=-1, stable=True)
    cumulative = torch.cumsum(diagonal.gather(-1, order), dim=-1)
    total = cumulative[..., -1:]
    anchors = []
    last = values[..., -1].double()
    for restart in range(1, restarts):
        quantile = min(max(0.5 + 0.45 * (restart / restarts), 0.0), 1.0)
        reached = cumulative >= total * quantile
        position = reached.to(torch.int8).argmax(dim=-1, keepdim=True)
        anchor = values.gather(-1, position)[..., 0].double()
        anchors.append(torch.where(reached.any(dim=-1), anchor, last))
    return anchors


def _relay_descend(normalized: torch.Tensor, modulated: bool):
    count = normalized.shape[-1]
    scale = torch.ones(normalized.shape[0], dtype=torch.float64, device=normalized.device)
    threshold = torch.full_like(scale, 0.5)
    if modulated:
        shift = (normalized.sum(dim=-1) / count).clamp(*_RELAY_SHIFT_BOUNDS)
    else:
        shift = torch.zeros_like(scale)
    step_factor = 2.0 * _RELAY_STEP_SIZE / count
    for step in range(_RELAY_STEPS):
        sharpness = _RELAY_SHARPNESS * float(1 << (step // 4))
        centered = normalized - shift[..., None]
        u = centered / scale[..., None]
        tanh_lower = _relay_tanh((u - threshold[..., None]) * sharpness)
        tanh_upper = _relay_tanh((u + threshold[..., None]) * sharpness)
        soft = (tanh_lower + tanh_upper) / 2.0
        lower_slope = 1.0 - tanh_lower * tanh_lower
        upper_slope = 1.0 - tanh_upper * tanh_upper
        soft_du = sharpness * (lower_slope + upper_slope) / 2.0
        soft_dthreshold = sharpness * (upper_slope - lower_slope) / 2.0
        error = centered - scale[..., None] * soft
        grad_scale = (error * (u * soft_du - soft)).sum(dim=-1)
        new_scale = (scale - step_factor * grad_scale).clamp(*_RELAY_SCALE_BOUNDS)
        if modulated:
            grad_threshold = -(error * scale[..., None] * soft_dthreshold).sum(dim=-1)
            grad_shift = (error * (soft_du - 1.0)).sum(dim=-1)
            threshold = (threshold - step_factor * grad_threshold).clamp(*_RELAY_THRESHOLD_BOUNDS)
            shift = (shift - step_factor * grad_shift).clamp(*_RELAY_SHIFT_BOUNDS)
        scale = new_scale
    return scale, threshold, shift


def _relay_prefixes(weights: torch.Tensor, planes: int, modulated: bool) -> list:
    """``relay::basin_scale_prefixes``: sorted scale prefixes ``[N, p]`` for p = 1..planes."""

    residual = weights.clone()
    length = residual.shape[-1]
    columns = []
    prefixes = []
    for _ in range(planes):
        absmean = residual.abs().double().sum(dim=-1) / length
        positive = absmean > 0
        safe = torch.where(positive, absmean, torch.ones_like(absmean))
        fit_scale, fit_threshold, fit_shift = _relay_descend(residual.double() / safe[:, None], modulated)
        scale = torch.where(positive, _deploy(fit_scale * safe), torch.zeros_like(absmean, dtype=torch.float32))
        columns.append(scale)
        apply = positive & (scale > 0)
        shift = (fit_shift * safe).to(torch.float32)
        threshold = scale * fit_threshold.to(torch.float32)
        centered = residual - shift[:, None]
        trit = torch.where(
            centered > threshold[:, None],
            torch.ones_like(centered),
            torch.where(centered < -threshold[:, None], -torch.ones_like(centered), torch.zeros_like(centered)),
        )
        residual = torch.where(apply[:, None], residual - scale[:, None] * trit, residual)
        prefixes.append(_sort_descending(torch.stack(columns, dim=-1)))
    return prefixes


def _optimize(w, d, scales, table, *, max_iterations, ridge):
    """``optimize_start`` for every problem: returns (scales, trits, objective)."""

    trits = _assign_planes(w, scales, table)
    objective = _objective_planes(w, d, scales, trits)
    final_scales, final_trits, final_objective = scales.clone(), trits.clone(), objective.clone()
    ids = torch.arange(w.shape[0], device=w.device)
    s, t = scales, trits
    for _ in range(max_iterations):
        candidate, candidate_trits, finite = _solve_planes(w, d, t, ridge)
        if not bool(finite.all()):
            raise FitError("a fitted scale is not representable in f16")
        candidate_objective = _objective_planes(w, d, candidate, candidate_trits)
        accepted = candidate_objective < objective
        s = torch.where(accepted[:, None], candidate, s)
        t = torch.where(accepted[:, None, None], candidate_trits, t)
        objective = torch.where(accepted, candidate_objective, objective)
        reassigned = _assign_planes(w, s, table)
        differs = (reassigned != t).flatten(1).any(dim=-1)
        reassigned_objective = _objective_planes(w, d, s, reassigned)
        better = accepted & differs & (reassigned_objective < objective)
        t = torch.where(better[:, None, None], reassigned, t)
        objective = torch.where(better, reassigned_objective, objective)
        improved = accepted | better
        done = ~improved
        if bool(done.any()):
            finished = ids[done]
            final_scales[finished] = s[done]
            final_trits[finished] = t[done]
            final_objective[finished] = objective[done]
        if not bool(improved.any()):
            return final_scales, final_trits, final_objective
        ids, w, d, s, t, objective = ids[improved], w[improved], d[improved], s[improved], t[improved], objective[improved]
    final_scales[ids] = s
    final_trits[ids] = t
    final_objective[ids] = objective
    return final_scales, final_trits, final_objective


def _fit_groups_planes(weights, diagonal, *, planes, max_iterations, ridge, em_restarts, relay_softened, relay_modulated):
    metric_sum = diagonal.sum(dim=-1)
    if bool((metric_sum <= 0).any()) or bool(((diagonal > 0).sum(dim=-1) == 0).any()):
        raise FitError("a fitted group has an all-zero curvature metric")
    anchors = _weighted_quantile_anchors(weights, diagonal, em_restarts) if em_restarts > 1 else []
    relays = []
    if relay_softened:
        relays.append(_relay_prefixes(weights, planes, modulated=False))
    if relay_modulated:
        relays.append(_relay_prefixes(weights, planes, modulated=True))
    for prefixes in relays:
        if not bool(torch.isfinite(prefixes[-1]).all()):
            raise FitError("a relay scale is not representable in f16")
    def run(planes_now):
        table = _state_table(planes_now, weights.device)
        starts = _deterministic_starts(weights, diagonal, metric_sum, planes_now, em_restarts, anchors)
        for start in starts:
            if not bool(torch.isfinite(start).all()):
                raise FitError("an initial scale is not representable in f16")
        candidates = [
            _optimize(weights, diagonal, start, table, max_iterations=max_iterations, ridge=ridge)
            for start in starts
        ]
        for prefixes in relays:
            candidates.append(
                _optimize(weights, diagonal, prefixes[planes_now - 1], table, max_iterations=max_iterations, ridge=ridge)
            )
        if planes_now > 1:
            lower_scales, lower_trits, lower_objective = run(planes_now - 1)
            candidates.append(
                (
                    torch.cat([lower_scales, torch.zeros_like(lower_scales[:, :1])], dim=1),
                    torch.cat([lower_trits, torch.zeros_like(lower_trits[:, :1])], dim=1),
                    lower_objective,
                )
            )
        objectives = torch.stack([candidate[2] for candidate in candidates])
        best = objectives.argmin(dim=0)
        index = torch.arange(weights.shape[0], device=weights.device)
        return (
            torch.stack([candidate[0] for candidate in candidates])[best, index],
            torch.stack([candidate[1] for candidate in candidates])[best, index],
            objectives[best, index],
        )

    return run(planes)


def fit_planes_diagonal(
    weights: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    planes: int,
    group_size: int = GROUP_SIZE,
    max_iterations: int = 16,
    ridge: float = 1e-8,
    em_restarts: int = 4,
    relay_softened: bool = True,
    relay_modulated: bool = True,
    zero_metric: str = "error",
    max_chunk_groups: Optional[int] = None,
) -> MultiPlaneFit:
    """Fit ``planes`` (1..3) additive ternary planes per G128 group; see :func:`fit_single_plane_diagonal`."""

    if not 1 <= planes <= 3:
        raise ValueError("planes must be 1, 2, or 3")
    if weights.ndim < 2:
        raise ValueError("weights must be at least two-dimensional")
    if em_restarts < 1 or max_iterations < 1 or not ridge > 0:
        raise ValueError("invalid fit configuration")
    if max_chunk_groups is None:
        max_chunk_groups = {1: 1 << 16, 2: 1 << 17, 3: 1 << 17}[planes]
    *lead, rows, columns = weights.shape
    if columns % group_size:
        raise ValueError("columns must be divisible by group_size")
    if tuple(diagonal.shape[-1:]) != (columns,):
        raise ValueError("diagonal must end with the column dimension")
    groups = columns // group_size
    device = weights.device
    batch = int(torch.tensor(lead).prod()) if lead else 1
    w = weights.detach().to(torch.float32).reshape(batch, rows, groups, group_size)
    d = diagonal.detach().to(device=device, dtype=torch.float64)
    d = torch.broadcast_to(d, (*lead, columns)).reshape(batch, groups, group_size)
    if not bool(torch.isfinite(w).all()):
        raise FitError("weights must be finite")
    if not bool(torch.isfinite(d).all()) or bool((d < 0).any()):
        raise FitError("curvature must be finite and nonnegative")
    dead = (d > 0).sum(dim=-1) == 0
    if bool(dead.any()):
        if zero_metric == "identity":
            d = torch.where(dead[..., None], torch.ones_like(d), d)
        elif zero_metric == "error":
            raise FitError("a fitted group has an all-zero curvature metric")
        else:
            raise ValueError("zero_metric must be 'error' or 'identity'")

    trits = torch.empty(planes, batch * rows * groups, group_size, dtype=torch.int8, device=device)
    scales = torch.empty(planes, batch * rows * groups, dtype=torch.float16, device=device)
    group_objective = torch.empty(batch * rows * groups, dtype=torch.float64, device=device)
    flat_w = w.reshape(-1, group_size)
    total = flat_w.shape[0]
    per_matrix = rows * groups
    for start in range(0, total, max_chunk_groups):
        stop = min(total, start + max_chunk_groups)
        index = torch.arange(start, stop, device=device)
        matrix = torch.div(index, per_matrix, rounding_mode="floor")
        group = index % groups
        chunk_scales, chunk_trits, chunk_objective = _fit_groups_planes(
            flat_w[start:stop],
            d[matrix, group],
            planes=planes,
            max_iterations=max_iterations,
            ridge=ridge,
            em_restarts=em_restarts,
            relay_softened=relay_softened,
            relay_modulated=relay_modulated,
        )
        trits[:, start:stop] = chunk_trits.permute(1, 0, 2)
        scales[:, start:stop] = chunk_scales.T.to(torch.float16)
        group_objective[start:stop] = chunk_objective
    shape = (*lead, rows)
    return MultiPlaneFit(
        trits=trits.reshape(planes, *shape, columns),
        scales=scales.reshape(planes, *shape, groups),
        objective=group_objective.reshape(batch, -1).sum(dim=-1).reshape(lead),
        group_objective=group_objective.reshape(*shape, groups),
    )


def rust_reference_fit_planes(
    weight: torch.Tensor, diagonal: torch.Tensor, *, planes: int, group_size: int = GROUP_SIZE
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Native Rust ``fit_joint_ternary`` with ``planes``; ``(trits [P, rows, cols], scales [P, rows, groups], objective)``."""

    from .. import _tritium

    rows, columns = weight.shape
    groups = columns // group_size
    grouped = weight.detach().to(device="cpu", dtype=torch.float32).reshape(rows, groups, group_size)
    payload = grouped.permute(1, 0, 2).contiguous().numpy().astype("<f4", copy=False).tobytes()
    diagonal_values = diagonal.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
    scales_by_group, plane_trits, objective = _tritium._fit_joint_ternary_diagonal_groups_with_objective(
        payload, rows, groups, group_size, diagonal_values, planes, 16, 1e-8, 4, 1e6, "f16", True, True
    )
    scales = torch.tensor(scales_by_group, dtype=torch.float32).permute(2, 1, 0).to(torch.float16)
    trits = torch.stack(
        [
            torch.frombuffer(bytearray(plane), dtype=torch.int8)
            .reshape(groups, rows, group_size)
            .permute(1, 0, 2)
            .reshape(rows, columns)
            for plane in plane_trits
        ]
    )
    return trits, scales, float(objective)


# ---------------------------------------------------------------------------
# GPTQ-style error feedback inside each G128 block
#
# The diagonal fit above ignores input correlations. With the G128 block
# second moments ``H_g`` (one 128x128 block per input group) the block
# objective ``(w - q)^T H_g (w - q)`` is what the layer output actually feels.
# ``gptq_refine_planes`` keeps the diagonal fit's per-(row, group) scales,
# quantizes the group's columns one at a time to the nearest representable code
# while feeding each column's error forward through the upper Cholesky factor of
# ``H_g^-1`` (GPTQ, restricted to the block the statistics describe), refits the
# P scales by least squares under ``H_g`` with the trits fixed, and repeats.
# Per (row, group) it keeps whichever of the diagonal fit and the refined fit
# has the lower damped block objective, so it never loses on that objective.


def _block_objective(error: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
    """``e^T H e`` per ``[B, G, R]`` for ``error [B, G, R, L]`` and ``blocks [B, G, L, L]``."""

    e = error.double()
    return (torch.matmul(e, blocks) * e).sum(dim=-1)


_GPTQ_CELLS = 1 << 18  # (matrix, group, row) cells refined at once: bounds the f64 temporaries


def gptq_refine_planes(
    weights: torch.Tensor,
    blocks: torch.Tensor,
    fit: "MultiPlaneFit",
    *,
    damp: float = 0.01,
    rounds: int = 2,
    act_order: bool = True,
) -> Tuple["MultiPlaneFit", torch.Tensor]:
    """Refine ``fit`` of ``weights [B, R, C]`` with block statistics ``blocks [B, C/128, 128, 128]``.

    Returns the refined fit (``group_objective`` is the damped block objective)
    and the fraction of (row, group) cells where the refined fit won. Rows are
    independent given the blocks, so they are refined in bounded chunks.
    """

    batch, rows, columns = weights.shape
    step = max(1, _GPTQ_CELLS // (batch * (columns // GROUP_SIZE) * fit.planes))
    if step >= rows:
        return _gptq_refine_rows(weights, blocks, fit, damp=damp, rounds=rounds, act_order=act_order)
    parts = []
    wins = []
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        part = MultiPlaneFit(
            trits=fit.trits[:, :, start:stop],
            scales=fit.scales[:, :, start:stop],
            objective=fit.objective,
            group_objective=fit.group_objective[:, start:stop],
        )
        refined, won = _gptq_refine_rows(
            weights[:, start:stop], blocks, part, damp=damp, rounds=rounds, act_order=act_order
        )
        parts.append(refined)
        wins.append(float(won) * (stop - start))
    return (
        MultiPlaneFit(
            trits=torch.cat([p.trits for p in parts], dim=2),
            scales=torch.cat([p.scales for p in parts], dim=2),
            objective=sum(p.objective for p in parts),
            group_objective=torch.cat([p.group_objective for p in parts], dim=1),
        ),
        torch.tensor(sum(wins) / rows),
    )


def _canonical_scales(scales: torch.Tensor, trits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nonnegative, descending f16-deployed scales; trit planes permuted and signed to match.

    ``scales [..., P]`` (f64), ``trits [..., L, P]`` int8.
    """

    sign = torch.where(scales < 0, -1, 1).to(torch.int8)
    magnitude = scales.abs()
    _, order = torch.sort(magnitude, dim=-1, descending=True, stable=True)
    deployed = _deploy(magnitude.gather(-1, order))
    signed = trits * sign[..., None, :]
    permuted = signed.gather(-1, order[..., None, :].expand_as(signed))
    return deployed, permuted


def _gptq_refine_rows(
    weights: torch.Tensor,
    blocks: torch.Tensor,
    fit: MultiPlaneFit,
    *,
    damp: float = 0.01,
    rounds: int = 2,
    act_order: bool = True,
) -> Tuple[MultiPlaneFit, torch.Tensor]:
    """Refine ``fit`` of ``weights [B, R, C]`` with block statistics ``blocks [B, C/128, 128, 128]``.

    Returns the refined fit (``group_objective`` is the damped block objective)
    and the fraction of (row, group) cells where the refined fit won.
    """

    planes = fit.planes
    batch, rows, columns = weights.shape
    groups = columns // GROUP_SIZE
    device = weights.device
    table = _state_table(planes, device)
    eye = torch.eye(GROUP_SIZE, dtype=torch.float64, device=device)
    h = blocks.to(device=device, dtype=torch.float64)
    diagonal = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = ~(diagonal.amax(dim=-1) > 0)
    h = torch.where(dead[..., None, None], eye, h)
    diagonal = torch.diagonal(h, dim1=-2, dim2=-1)
    damped = h + eye * (damp * diagonal.mean(dim=-1))[..., None, None]

    w = weights.detach().to(torch.float32).reshape(batch, rows, groups, GROUP_SIZE).permute(0, 2, 1, 3)
    base_scales = fit.scales.to(torch.float32).permute(1, 3, 2, 0)  # [B, G, R, P]
    base_trits = (
        fit.trits.reshape(planes, batch, rows, groups, GROUP_SIZE).permute(1, 3, 2, 4, 0).contiguous()
    )  # [B, G, R, L, P]

    def reconstruct(scales, trits):
        out = torch.zeros(trits.shape[:-1], dtype=torch.float32, device=device)
        for plane in range(planes):
            out = out + scales[..., plane : plane + 1] * trits[..., plane].to(torch.float32)
        return out

    best_scales = base_scales.clone()
    best_trits = base_trits.clone()
    best_objective = _block_objective(w - reconstruct(base_scales, base_trits), damped)
    base_objective = best_objective.clone()

    if act_order:
        order = torch.sort(torch.diagonal(damped, dim1=-2, dim2=-1), dim=-1, descending=True, stable=True)[1]
    else:
        order = torch.arange(GROUP_SIZE, device=device).expand(batch, groups, GROUP_SIZE)
    inverse_order = torch.argsort(order, dim=-1)
    permuted_h = damped.gather(-2, order[..., :, None].expand_as(damped)).gather(
        -1, order[..., None, :].expand_as(damped)
    )
    factor, info = torch.linalg.cholesky_ex(permuted_h)
    if bool((info != 0).any()):
        raise FitError("damped block statistics are not positive definite")
    upper = torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True).to(torch.float32)
    permuted_w = w.gather(-1, order[:, :, None, :].expand_as(w))

    scales = base_scales
    for _ in range(rounds):
        codebook = _codebook(scales.reshape(-1, planes), table).reshape(batch, groups, rows, -1)
        work = permuted_w.clone()
        states = torch.empty(batch, groups, rows, GROUP_SIZE, dtype=torch.int64, device=device)
        for column in range(GROUP_SIZE):
            value = work[..., column]
            state = (value[..., None] - codebook).abs().argmin(dim=-1)
            states[..., column] = state
            quantized = codebook.gather(-1, state[..., None])[..., 0]
            error = (value - quantized) / upper[:, :, column, column][:, :, None]
            if column + 1 < GROUP_SIZE:
                work[..., column + 1 :] -= error[..., None] * upper[:, :, None, column, column + 1 :]
        del work
        states = states.gather(-1, inverse_order[:, :, None, :].expand_as(states))
        trits = table[states]  # [B, G, R, L, P]
        t = trits.to(torch.float64)
        ht = torch.matmul(damped, t.permute(0, 1, 3, 2, 4).reshape(batch, groups, GROUP_SIZE, -1))
        ht = ht.reshape(batch, groups, GROUP_SIZE, rows, planes).permute(0, 1, 3, 2, 4)  # [B, G, R, L, P]
        normal = torch.matmul(t.transpose(-1, -2), ht)
        rhs = torch.matmul(ht.transpose(-1, -2), w.double()[..., None])[..., 0]
        trace = torch.diagonal(normal, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-300)
        ridge = (trace * 1e-10)[..., None, None] * torch.eye(planes, dtype=torch.float64, device=device)
        solved = torch.linalg.solve(normal + ridge, rhs)
        del t, ht, normal, rhs
        refit, trits = _canonical_scales(solved, trits)
        usable = torch.isfinite(refit).all(dim=-1)
        refit = torch.where(usable[..., None], refit, scales)
        objective = _block_objective(w - reconstruct(refit, trits), damped)
        better = usable & (objective < best_objective)
        best_scales = torch.where(better[..., None], refit, best_scales)
        best_trits = torch.where(better[..., None, None], trits, best_trits)
        best_objective = torch.where(better, objective, best_objective)
        scales = refit
    won = float((best_objective < base_objective).double().mean())
    refined = MultiPlaneFit(
        trits=best_trits.permute(4, 0, 2, 1, 3).reshape(planes, batch, rows, columns).contiguous(),
        scales=best_scales.permute(3, 0, 2, 1).to(torch.float16).contiguous(),
        objective=best_objective.sum(dim=(1, 2)),
        group_objective=best_objective.permute(0, 2, 1).contiguous(),
    )
    return refined, torch.tensor(won)


def shrink_expert_statistics(
    sums: torch.Tensor, counts: torch.Tensor, *, prior_tokens: float = 128.0
) -> torch.Tensor:
    """Per-expert normalized statistics shrunk toward the layer's pooled routed tokens.

    ``sums [E, ...]`` are per-expert unnormalized sums (diagonal or block),
    ``counts [E]`` the routed-token counts. Expert ``e`` gets
    ``(sums_e + tau * pooled) / (n_e + tau)`` with ``pooled = sum_e sums_e / sum_e n_e``,
    so an expert with no routed calibration tokens uses the pooled statistics and
    a well-covered expert is essentially unchanged.
    """

    counts = counts.to(device=sums.device, dtype=torch.float64)
    total = float(counts.sum())
    if total <= 0:
        raise FitError("no routed calibration tokens in this layer")
    pooled = sums.double().sum(dim=0) / total
    shape = (-1,) + (1,) * (sums.ndim - 1)
    return (sums.double() + prior_tokens * pooled) / (counts + prior_tokens).reshape(shape)
