"""Cheap post-training corrections for multi-plane G128 ternary fits.

Two corrections that need no training run, applied after the diagonal / GPTQ fit
(:mod:`.gpu_ternary_fit`):

**(A) Scale tuning.** The trits stay frozen; only the f16 group scales move. An
f32 master copy ``s = s0 + rho * delta`` (``rho`` = the mean ``|s0|`` of the
(plane, row), so ``delta`` is dimensionless) is optimised by Adam with a cosine
learning rate against an *output* objective, then rounded to f16. With
``tie_groups`` one ``delta`` per (plane, row) rescales all of the row's group
scales together (``s = s0 (1 + delta)``): G times fewer parameters, for
objectives estimated from few samples. Objectives:

* one linear under its input second moment ``H``: ``tr(E H E^T) / tr(W H W^T)``
  with ``E = W - W_hat``; rows are independent items. With frozen trits a row's
  objective is a quadratic form in its ``P x G`` scales, ``s^T A s - 2 b^T s + c``
  (:func:`linear_normal_equations`, computed once in ``O(P R C^2)``), so Adam runs
  on that form in scale space (:func:`tune_linear_scales`) instead of re-forming
  ``E H E^T`` every step (:func:`linear_gram_loss` is the dense-space form);
* a SwiGLU MLP block (``down(silu(gate x) * up x)``, the shared and the routed
  experts) on sampled inputs against the bf16 block's outputs
  (:func:`swiglu_block_loss`); experts are independent items.

Every item (row or expert) keeps its tuned scales only if the f16-rounded
scales lower its objective (on held-out samples when given), so tuning never
makes an item worse on the measure it is accepted by. The dequantization of the
result is the checkpoint's own (``sum_p f32(scale_p) * trit_p`` in plane order),
so there is no format change.

**(B) Low-rank error compensation** (LQER / EoRA). For a weight ``W`` and its
quantization ``W_hat`` the rank-``r`` correction ``U V`` minimising
``||(W - W_hat - U V) X^T||`` over calibration inputs ``X`` is the truncated
SVD of ``(W - W_hat) S`` mapped back by ``S^-1``, where ``S S^T = H`` (damped):
EoRA with the full ``H``, LQER with its diagonal. The ranks are nested, so the
(damped) objective falls monotonically with ``r``. ``U [rows, r]`` and
``V [r, cols]`` are stored in bf16; the forward is ``y = W_hat x + U (V x)``.

**Both.** (A) then (B) can end worse than (B) alone: the scale moves take out error
the correction would have taken out anyway. :func:`tune_and_correct_linear` (and the
calibration stage) therefore alternates: (B), (A) against ``W - U V``, (B) refitted.
See ``docs/research/qwen4-scale-tune-lowrank-2026-12-09.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch import nn

GROUP_SIZE = 128

# ---------------------------------------------------------------------------
# Shared helpers


def planes_dense(trits: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """``sum_p scales[p] * trits[p]`` per G128 group, f32, accumulated in plane order.

    ``trits [P, ..., R, C]`` (any real dtype holding -1/0/1), ``scales [P, ..., R, C/128]``.
    Differentiable in ``scales``; equal to :func:`.gpu_ternary_fit.dequantize_planes`
    for f16 scales.
    """

    planes = trits.shape[0]
    shape = trits.shape[1:]
    groups = scales.shape[-1]
    out = None
    for plane in range(planes):
        t = trits[plane].reshape(*shape[:-1], groups, -1).to(torch.float32)
        term = (scales[plane].to(torch.float32)[..., None] * t).reshape(shape)
        out = term if out is None else out + term
    return out


def relative_gram_error(weight: torch.Tensor, approx: torch.Tensor, gram: torch.Tensor) -> float:
    """``tr(E H E^T) / tr(W H W^T)`` with ``E = W - approx`` (fp64); ``gram`` is ``[C, C]``
    or a diagonal ``[C]``."""

    w = weight.double()
    e = w - approx.double()
    h = gram.double().to(e.device)
    if h.ndim == w.ndim - 1:
        return float((e * e * h[..., None, :]).sum() / (w * w * h[..., None, :]).sum().clamp_min(1e-300))
    return float(((e @ h) * e).sum() / ((w @ h) * w).sum().clamp_min(1e-300))


def relative_output_error(weight: torch.Tensor, approx: torch.Tensor, inputs: torch.Tensor) -> float:
    """``||X (W - approx)^T||^2 / ||X W^T||^2`` on sample rows ``X [N, C]`` (fp64)."""

    x = inputs.double().to(weight.device)
    reference = x @ weight.double().T
    error = reference - x @ approx.double().T
    return float((error * error).sum() / (reference * reference).sum().clamp_min(1e-300))


def normalized_gram(inputs: torch.Tensor) -> torch.Tensor:
    """``X^T X / N`` in fp64 for sample rows ``X [N, C]``."""

    x = inputs.reshape(-1, inputs.shape[-1]).double()
    return (x.T @ x) / max(1, x.shape[0])


# ---------------------------------------------------------------------------
# (A) Scale tuning


@dataclass(frozen=True)
class ScaleTuneOptions:
    """Adam on ``delta`` (``s = s0 + rho * delta``), cosine learning rate ``lr -> lr * final_lr``."""

    steps: int = 300
    lr: float = 2e-3
    final_lr: float = 0.05
    betas: Tuple[float, float] = (0.9, 0.99)
    eps: float = 1e-12
    #: Routed experts with fewer sampled tokens than this keep their fit untouched.
    min_tokens: int = 16
    #: Fraction of an expert's sampled tokens held out for the acceptance test.
    held_out: float = 0.25
    #: One ``delta`` per (plane, row) shared by all its groups (every group scale of the
    #: row moves by the same fraction of ``rho``): G times fewer free parameters, for
    #: objectives estimated from few samples (the routed experts).
    tie_groups: bool = False


@dataclass
class ScaleTuneResult:
    """Tuned f16 scales (one tensor per input fit) and the per-item objectives."""

    scales: List[torch.Tensor]
    before: torch.Tensor  # fp64 [B], acceptance objective with the input scales
    after: torch.Tensor  # fp64 [B], with the returned scales (== before where rejected)
    accepted: torch.Tensor  # bool [B]
    steps: int


def _row_magnitude(scales: torch.Tensor) -> torch.Tensor:
    """``rho``: mean |scale| over groups per (plane, ..., row), never zero."""

    magnitude = scales.float().abs().mean(dim=-1, keepdim=True)
    floor = magnitude.amax().clamp_min(1e-12) * 1e-3
    return magnitude.clamp_min(float(floor))


def adam_scale_tune(
    trits: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    loss_fn: Callable[[List[torch.Tensor]], torch.Tensor],
    *,
    options: ScaleTuneOptions = ScaleTuneOptions(),
    accept_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
    on: str = "dense",
) -> ScaleTuneResult:
    """Tune the scales of one or more fits jointly with frozen trits.

    ``trits[i] [P, B, R, C]`` and ``scales[i] [P, B, R, C/128]`` share the item
    dimension ``B`` (dim 1). ``loss_fn(dense)`` gets the f32 weights
    ``dense[i] [B, R, C]`` (with ``on="scales"``: the f32 scales ``[P, B, R, G]``
    themselves) and returns the per-item objective ``[B]`` that Adam minimises
    (its sum). ``accept_fn`` (default ``loss_fn``, same argument kind) is the
    per-item measure an item's f16-rounded scales must lower to be kept.
    """

    if len(trits) != len(scales) or not trits:
        raise ValueError("one scale tensor per trit tensor, at least one")
    if on not in ("dense", "scales"):
        raise ValueError("on must be 'dense' or 'scales'")
    accept_fn = accept_fn or loss_fn
    t = [plane.to(torch.float32) for plane in trits]

    def argument(values: List[torch.Tensor]) -> List[torch.Tensor]:
        if on == "scales":
            return values
        return [planes_dense(x, v) for x, v in zip(t, values)]

    base = [s.detach().to(torch.float16) for s in scales]
    master = [s.to(torch.float32) for s in base]
    rho = [_row_magnitude(s) for s in master]
    if options.tie_groups:
        # One delta per (plane, row) and rho = s0: s = s0 (1 + delta), a multiplicative
        # rescale of the row's plane (zero scales stay zero).
        rho = master
        delta = [torch.zeros(*s.shape[:-1], 1, device=s.device, requires_grad=True) for s in master]
    else:
        delta = [torch.zeros_like(s, requires_grad=True) for s in master]
    optimizer = torch.optim.Adam(delta, lr=options.lr, betas=options.betas, eps=options.eps)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, options.steps), eta_min=options.lr * options.final_lr
    )
    with torch.no_grad():
        before = accept_fn(argument(master)).double()
    # Callers run inside the calibrator's no_grad; the tuning loop needs autograd.
    with torch.enable_grad():
        for _ in range(options.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(argument([s + r * d for s, r, d in zip(master, rho, delta)])).sum()
            loss.backward()
            optimizer.step()
            schedule.step()
    with torch.no_grad():
        tuned = [(s + r * d).to(torch.float16) for s, r, d in zip(master, rho, delta)]
        finite = torch.stack([torch.isfinite(s.float()).flatten(2).all(dim=-1).all(dim=0) for s in tuned]).all(0)
        tuned = [torch.where(torch.isfinite(s), s, b) for s, b in zip(tuned, base)]
        after = accept_fn(argument([s.float() for s in tuned])).double()
        accepted = finite & (after < before)
        shape = lambda s: (1, -1) + (1,) * (s.ndim - 2)  # noqa: E731
        out = [torch.where(accepted.reshape(shape(s)), s, b) for s, b in zip(tuned, base)]
        after = torch.where(accepted, after, before)
    return ScaleTuneResult(scales=out, before=before, after=after, accepted=accepted, steps=options.steps)


def linear_gram_loss(weight: torch.Tensor, gram: torch.Tensor) -> Callable[[List[torch.Tensor]], torch.Tensor]:
    """Per-row ``e_r H e_r^T / w_r H w_r^T`` for a fit laid out with rows as items
    (``dense[0] [R, 1, C]``); ``weight [R, C]``, ``gram [C, C]``."""

    w = weight.detach().to(torch.float32)
    h = gram.detach().to(device=w.device, dtype=torch.float32)
    h = h / torch.diagonal(h).mean().clamp_min(1e-30)
    denominator = ((w @ h) * w).sum(dim=-1).clamp_min(1e-30)

    def loss(dense: List[torch.Tensor]) -> torch.Tensor:
        e = w - dense[0][:, 0, :]
        return ((e @ h) * e).sum(dim=-1) / denominator

    return loss


@dataclass
class LinearTuneResult:
    """A tuned linear: f16 scales ``[P, R, G]`` and its relative ``H``-weighted errors."""

    scales: torch.Tensor
    before: float
    after: float
    rows_accepted: float


def linear_normal_equations(
    weight: torch.Tensor, trits: torch.Tensor, gram: torch.Tensor, *, chunk: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each row's objective as a quadratic form in its scales (fp64).

    With frozen ``trits [P, R, C]`` row ``r``'s error is ``w_r - sum_q s_q a_q`` where
    ``a_q`` (``q = p * G + g``) is plane ``p``'s trits restricted to group ``g``, so
    ``e_r H e_r^T = s^T A_r s - 2 b_r^T s + c_r`` with ``A_r [PG, PG] = a^T H a``,
    ``b_r [PG] = a^T H w_r`` and ``c_r = w_r H w_r^T``. Returns ``(A [R, PG, PG],
    b [R, PG], c [R])``; ``H a`` is formed group by group, ``O(P R C^2)`` in all.
    """

    planes, rows, columns = trits.shape
    groups = columns // GROUP_SIZE
    width = planes * groups
    device = weight.device
    h = gram.double().to(device).reshape(columns, groups, GROUP_SIZE)
    normal, rhs, constant = [], [], []
    for start in range(0, rows, chunk):
        t = trits[:, start : start + chunk].to(device=device, dtype=torch.float64)
        t = t.reshape(planes, -1, groups, GROUP_SIZE)
        w = weight[start : start + chunk].double()
        # ha[r, c, p, g] = sum_k H[c, g*128 + k] t[p, r, g*128 + k]
        ha = torch.einsum("cgk,prgk->rcpg", h, t).reshape(-1, columns, width)
        normal.append(
            torch.einsum("prgk,rgkq->rpgq", t, ha.reshape(-1, groups, GROUP_SIZE, width)).reshape(-1, width, width)
        )
        rhs.append(torch.einsum("rcq,rc->rq", ha, w))
        constant.append(((w @ h.reshape(columns, columns)) * w).sum(dim=-1))
    return torch.cat(normal), torch.cat(rhs), torch.cat(constant)


def _row_major(scales: torch.Tensor) -> torch.Tensor:
    """``[P, R, G] -> [R, P * G]`` (``q = p * G + g``)."""

    return scales.permute(1, 0, 2).reshape(scales.shape[1], -1)


def tune_linear_scales(
    weight: torch.Tensor,
    trits: torch.Tensor,
    scales: torch.Tensor,
    gram: torch.Tensor,
    *,
    options: ScaleTuneOptions = ScaleTuneOptions(),
) -> LinearTuneResult:
    """Tune one linear's scales against ``tr(E H E^T)`` with frozen ``trits [P, R, C]``.

    ``gram [C, C]`` is the input second moment (from the calibrator's full statistics
    or :func:`normalized_gram` of sampled inputs). Rows are independent; each keeps its
    tuned scales only if its own rounded objective fell. Adam runs on the per-row
    quadratic form of :func:`linear_normal_equations` (the same objective as
    :func:`linear_gram_loss`, without an ``O(R C^2)`` product per step).
    """

    rows, columns = weight.shape
    if trits.shape[1:] != (rows, columns) or scales.shape[1:] != (rows, columns // GROUP_SIZE):
        raise ValueError("trits / scales do not match the weight")
    a, b, c = linear_normal_equations(weight, trits, gram)

    def quadratic(matrix, vector, constant):
        denominator = constant.clamp_min(1e-300)

        def objective(values: List[torch.Tensor]) -> torch.Tensor:
            x = _row_major(values[0][:, :, 0, :]).to(matrix.dtype)
            return (torch.einsum("rq,rqk,rk->r", x, matrix, x) - 2 * (vector * x).sum(-1) + constant) / denominator

        return objective

    # Adam on the f32 form; acceptance on the exact f64 one.
    loss = quadratic(a.float(), b.float(), c.float())
    accept = quadratic(a, b, c)
    result = adam_scale_tune(
        [trits[:, :, None, :]], [scales[:, :, None, :]], loss, options=options, accept_fn=accept, on="scales"
    )
    tuned = result.scales[0][:, :, 0, :]
    before = relative_gram_error(weight, planes_dense(trits, scales.to(torch.float16)), gram)
    after = relative_gram_error(weight, planes_dense(trits, tuned), gram)
    return LinearTuneResult(
        scales=tuned, before=before, after=after, rows_accepted=float(result.accepted.double().mean())
    )


def exact_linear_scales(weight: torch.Tensor, trits: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """The unrounded least-squares optimum of ``tr(E H E^T)`` over all of a row's
    ``P x G`` scales at once (frozen trits), f64 ``[P, R, G]``: what scale tuning
    converges to. GPTQ's refit solves only the per-group G128 blocks."""

    planes, rows, columns = trits.shape
    groups = columns // GROUP_SIZE
    a, b, _ = linear_normal_equations(weight, trits, gram)
    ridge = torch.diagonal(a, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-300) * 1e-10
    eye = torch.eye(planes * groups, dtype=torch.float64, device=a.device)
    solved = torch.linalg.solve(a + ridge[:, None, None] * eye, b)
    return solved.reshape(rows, planes, groups).permute(1, 0, 2).contiguous()


def swiglu_block_loss(
    inputs: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    fused_gate_up: bool,
    act: Callable[[torch.Tensor], torch.Tensor] = nn.functional.silu,
) -> Callable[[List[torch.Tensor]], torch.Tensor]:
    """Per-item ``||mlp(x) - y_ref||^2 / ||y_ref||^2`` over the masked sample rows.

    ``inputs [B, N, H]``, ``mask [B, N]`` (bool), ``targets [B, N, H]`` (the bf16
    block's outputs). ``dense`` is ``[gate_up [B, 2I, H], down [B, H, I]]`` when
    ``fused_gate_up`` (the routed experts, gate rows first), else
    ``[gate [B, I, H], up [B, I, H], down [B, H, I]]`` (the shared expert).
    """

    x = inputs.to(torch.float32)
    m = mask.to(torch.float32)[..., None]
    y = targets.to(torch.float32) * m
    denominator = (y * y).sum(dim=(1, 2)).clamp_min(1e-30)

    def loss(dense: List[torch.Tensor]) -> torch.Tensor:
        if fused_gate_up:
            gate, up = torch.matmul(x, dense[0].transpose(1, 2)).chunk(2, dim=-1)
            down = dense[1]
        else:
            gate = torch.matmul(x, dense[0].transpose(1, 2))
            up = torch.matmul(x, dense[1].transpose(1, 2))
            down = dense[2]
        out = torch.matmul(act(gate) * up, down.transpose(1, 2)) * m
        e = out - y
        return (e * e).sum(dim=(1, 2)) / denominator

    return loss


def swiglu_reference(
    inputs: torch.Tensor, weights: Sequence[torch.Tensor], *, fused_gate_up: bool, act=nn.functional.silu
) -> torch.Tensor:
    """The block's outputs ``[B, N, H]`` with the (bf16) reference weights, in f32."""

    x = inputs.to(torch.float32)
    w = [weight.to(torch.float32) for weight in weights]
    if fused_gate_up:
        gate, up = torch.matmul(x, w[0].transpose(1, 2)).chunk(2, dim=-1)
        down = w[1]
    else:
        gate = torch.matmul(x, w[0].transpose(1, 2))
        up = torch.matmul(x, w[1].transpose(1, 2))
        down = w[2]
    return torch.matmul(act(gate) * up, down.transpose(1, 2))


def split_held_out(mask: torch.Tensor, fraction: float, *, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split each item's valid rows ``mask [B, N]`` into (fit, held-out) masks: every
    ``round(1 / fraction)``-th valid row (by position) is held out. ``fraction == 0``
    holds nothing out and accepts on the fit rows."""

    if fraction <= 0:
        return mask, mask
    period = max(2, round(1.0 / fraction))
    rank = torch.cumsum(mask.to(torch.int64), dim=1) - 1
    held = mask & ((rank + seed) % period == period - 1)
    fit = mask & ~held
    # An item with a single valid row keeps it for both.
    lonely = held.sum(dim=1) == 0
    held = torch.where(lonely[:, None], fit, held)
    return fit, held


# ---------------------------------------------------------------------------
# (B) Low-rank error compensation


@dataclass
class LowRankCorrection:
    """``U [..., R, r]`` and ``V [..., r, C]`` (bf16 by default): ``W_hat + U V``."""

    u: torch.Tensor
    v: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.u.shape[-1])

    def dense(self) -> torch.Tensor:
        """``U V`` in f32."""

        return torch.matmul(self.u.to(torch.float32), self.v.to(torch.float32))

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """``U (V x)`` for rows ``x [..., C]`` the executor's way: f32, ``V`` first."""

        t = torch.matmul(x.to(torch.float32), self.v.to(torch.float32).transpose(-1, -2))
        return torch.matmul(t, self.u.to(torch.float32).transpose(-1, -2))

    def bytes(self) -> int:
        return int(self.u.numel() * self.u.element_size() + self.v.numel() * self.v.element_size())


def _whitening(gram: Optional[torch.Tensor], diagonal: Optional[torch.Tensor], columns: int, damp: float, device):
    """``(S, S^-1)`` with ``S S^T = H + damp * mean(diag H) * I`` (fp64; leading batch dims kept)."""

    if (gram is None) == (diagonal is None):
        raise ValueError("give exactly one of gram and diagonal")
    if diagonal is not None:
        d = diagonal.double().to(device)
        d = d + damp * d.mean(dim=-1, keepdim=True).clamp_min(1e-300)
        root = d.clamp_min(1e-300).sqrt()
        return ("diagonal", root, 1.0 / root)
    h = gram.double().to(device)
    h = 0.5 * (h + h.transpose(-1, -2))
    mean = torch.diagonal(h, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-300)
    eye = torch.eye(columns, dtype=torch.float64, device=device)
    h = h + (damp * mean)[..., None, None] * eye
    values, vectors = torch.linalg.eigh(h)
    floor = values.amax(dim=-1, keepdim=True) * 1e-12
    root = values.clamp_min(1e-300).maximum(floor).sqrt()
    # S = Q diag(root): E S = (E Q) diag(root); S^-1 = diag(1/root) Q^T.
    return ("full", vectors, root)


def fit_lowrank_correction(
    error: torch.Tensor,
    rank: int,
    *,
    gram: Optional[torch.Tensor] = None,
    diagonal: Optional[torch.Tensor] = None,
    damp: float = 1e-4,
    dtype: torch.dtype = torch.bfloat16,
    method: str = "exact",
    niter: int = 6,
    compute_dtype: torch.dtype = torch.float64,
) -> LowRankCorrection:
    """Rank-``rank`` ``U V`` minimising ``tr((E - U V) H (E - U V)^T)`` for ``error = W - W_hat``.

    ``error [..., R, C]``; ``gram [..., C, C]`` (EoRA: full second moment) or
    ``diagonal [..., C]`` (LQER: per-column ``E[x^2]``), damped by ``damp`` times
    the mean diagonal. ``Sigma`` is split evenly between ``U`` and ``V`` before the
    cast to ``dtype``. ``method="randomized"`` uses :func:`torch.svd_lowrank`
    (faster for small ranks of many experts; not exactly nested across ranks).
    ``compute_dtype`` float32 trades exactness for GPU speed (the 4090's f64 rate
    is 1/64 of f32).
    """

    if rank <= 0:
        raise ValueError("rank must be positive")
    rows, columns = error.shape[-2:]
    if rank > min(rows, columns):
        raise ValueError(f"rank {rank} exceeds min({rows}, {columns})")
    e = error.to(compute_dtype)
    kind, a, b = _whitening(gram, diagonal, columns, damp, e.device)
    a, b = a.to(compute_dtype), b.to(compute_dtype)
    if kind == "diagonal":
        scaled = e * a[..., None, :]
    else:
        scaled = torch.matmul(e, a) * b[..., None, :]
    if method == "exact":
        left, sigma, right_h = torch.linalg.svd(scaled, full_matrices=False)
        left, sigma, right_h = left[..., :rank], sigma[..., :rank], right_h[..., :rank, :]
    elif method == "randomized":
        left, sigma, right = torch.svd_lowrank(scaled, q=min(rank + 8, rows, columns), niter=niter)
        left, sigma, right_h = left[..., :rank], sigma[..., :rank], right[..., :rank].transpose(-1, -2)
    else:
        raise ValueError("method must be 'exact' or 'randomized'")
    half = sigma.sqrt()
    u = left * half[..., None, :]
    v = half[..., :, None] * right_h  # [.., r, C] in whitened coordinates
    if kind == "diagonal":
        v = v * b[..., None, :]
    else:
        v = torch.matmul(v / b[..., None, :], a.transpose(-1, -2))
    return LowRankCorrection(u=u.to(dtype).contiguous(), v=v.to(dtype).contiguous())


def lowrank_rank_sweep(
    weight: torch.Tensor,
    approx: torch.Tensor,
    ranks: Sequence[int],
    *,
    gram: Optional[torch.Tensor] = None,
    diagonal: Optional[torch.Tensor] = None,
    evaluate: Optional[Callable[[torch.Tensor], float]] = None,
    damp: float = 1e-4,
    dtype: torch.dtype = torch.bfloat16,
) -> List[Tuple[int, float]]:
    """``[(rank, error)]`` for each rank (0 = no correction), one SVD for all ranks.

    ``evaluate(corrected_weight)`` defaults to :func:`relative_gram_error` under the
    fitting statistics."""

    if evaluate is None:
        stat = gram if gram is not None else diagonal
        evaluate = lambda corrected: relative_gram_error(weight, corrected, stat)  # noqa: E731
    top = max(ranks)
    full = fit_lowrank_correction(
        weight.double() - approx.double(), top, gram=gram, diagonal=diagonal, damp=damp, dtype=torch.float64
    )
    out = []
    for rank in ranks:
        if rank == 0:
            out.append((0, evaluate(approx.double())))
            continue
        # Nested truncation: the first `rank` components are the rank-`rank` fit.
        u = full.u[..., :rank].to(dtype)
        v = full.v[..., :rank, :].to(dtype)
        corrected = approx.double() + torch.matmul(u.double(), v.double())
        out.append((rank, evaluate(corrected)))
    return out


# ---------------------------------------------------------------------------
# (A) and (B) together


@dataclass
class JointLinearResult:
    """:func:`tune_and_correct_linear`: tuned f16 scales, the final correction, and the
    relative ``H``-weighted errors of each step (all against the bf16 ``W``)."""

    scales: torch.Tensor
    correction: LowRankCorrection
    gptq: float  # the input fit, no correction
    lowrank_only: float  # the input fit + the first correction
    tuned_with_first: float  # tuned scales + the first correction
    after: float  # tuned scales + the final correction
    rows_accepted: float


def tune_and_correct_linear(
    weight: torch.Tensor,
    trits: torch.Tensor,
    scales: torch.Tensor,
    gram: torch.Tensor,
    rank: int,
    *,
    options: ScaleTuneOptions = ScaleTuneOptions(),
    damp: float = 1e-4,
    compute_dtype: torch.dtype = torch.float64,
) -> JointLinearResult:
    """(B), then (A) with that correction applied, then (B) refitted: alternating
    minimisation of ``tr(E H E^T)`` over the scales and the rank-``rank`` correction.

    Tuning the scales first and correcting what is left is *not* better than the
    correction alone once ``rank`` is moderate: the scale moves remove error the
    correction would have removed anyway and leave a residual that is less
    low-rank (measured on real Qwen4 layers, see the research note). Alternating
    starts from the correction alone, tunes the scales against ``W - U0 V0`` (each
    row accepted only if that objective falls), then refits ``U V`` to the new
    residual and keeps whichever correction is better, so the result is never worse
    than the correction alone on the calibration objective.
    """

    w = weight.to(torch.float32)
    base = planes_dense(trits, scales.to(torch.float16))
    rank = min(rank, *w.shape)

    def fit(approx: torch.Tensor) -> LowRankCorrection:
        return fit_lowrank_correction(w - approx, rank, gram=gram, damp=damp, compute_dtype=compute_dtype)

    first = fit(base)
    first_dense = first.dense()
    tuned = tune_linear_scales(w - first_dense, trits, scales, gram, options=options)
    approx = planes_dense(trits, tuned.scales)
    second = fit(approx)
    with_first = relative_gram_error(w, approx + first_dense, gram)
    with_second = relative_gram_error(w, approx + second.dense(), gram)
    correction, after = (second, with_second) if with_second <= with_first else (first, with_first)
    return JointLinearResult(
        scales=tuned.scales,
        correction=correction,
        gptq=relative_gram_error(w, base, gram),
        lowrank_only=relative_gram_error(w, base + first_dense, gram),
        tuned_with_first=with_first,
        after=after,
        rows_accepted=tuned.rows_accepted,
    )


def lowrank_bytes(rows: int, columns: int, rank: int, *, items: int = 1, element_bytes: int = 2) -> int:
    """Stored (and device) bytes of a correction: ``items * rank * (rows + columns)`` bf16."""

    return items * rank * (rows + columns) * element_bytes


__all__ = [
    "GROUP_SIZE",
    "JointLinearResult",
    "LinearTuneResult",
    "LowRankCorrection",
    "ScaleTuneOptions",
    "ScaleTuneResult",
    "adam_scale_tune",
    "exact_linear_scales",
    "fit_lowrank_correction",
    "linear_gram_loss",
    "lowrank_bytes",
    "lowrank_rank_sweep",
    "normalized_gram",
    "planes_dense",
    "relative_gram_error",
    "relative_output_error",
    "split_held_out",
    "swiglu_block_loss",
    "swiglu_reference",
    "tune_and_correct_linear",
    "tune_linear_scales",
]
