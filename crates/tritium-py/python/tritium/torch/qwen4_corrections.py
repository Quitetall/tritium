"""Scale tuning and low-rank corrections as an optional stage of the Qwen4 layer-streamed PTQ.

:class:`~.layer_streamed_calibration.LayerStreamedCalibrator` calls ``on_layer``
once per stage while the layer is resident. With corrections enabled the Qwen4
calibration (``scripts/qwen4-ptq.py calibrate --scale-tune --lowrank-rank R``)
does, per stage, after the GPTQ fit (:func:`.qwen4_ptq.fit_layer`):

1. :func:`snapshot_references` -- before the fit, copy the bf16 weights the
   stage will replace (the fit overwrites them in place);
2. :func:`correct_stage` -- (A) tune the f16 scales against the bf16 outputs on
   the stage's calibration inputs: each mixer linear under its full input second
   moment (the calibrator's ``full`` statistics), the shared expert and every
   routed expert as a SwiGLU block on sampled inputs (:class:`InputSampler`);
   then (B) fit rank-``r`` corrections to what is left (EoRA with the full second
   moment for the mixers and the shared expert, LQER with the shrunk diagonal for
   the routed experts) and add them to the resident weights, so later stages and
   layers calibrate on the corrected model.

The trits never change and the scales stay f16 G128, so (A) needs no format
change. (B) adds the ``lowrank-correction`` checkpoint extension
(:data:`LOWRANK_EXTENSION`): ``<name>.lowrank_u`` (bf16 ``[..., rows, r]``) and
``<name>.lowrank_v`` (bf16 ``[..., r, cols]``) beside the corrected tensor's
planes, ``y = W_hat x + U (V x)``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from .gpu_ternary_fit import MultiPlaneFit, shrink_expert_statistics
from .layer_streamed_calibration import LayerStatistics
from .ternary_corrections import (
    ScaleTuneOptions,
    adam_scale_tune,
    fit_lowrank_correction,
    normalized_gram,
    planes_dense,
    relative_gram_error,
    split_held_out,
    swiglu_block_loss,
    swiglu_reference,
    tune_linear_scales,
)

#: Manifest extension name of the low-rank corrections.
LOWRANK_EXTENSION = "lowrank-correction"
LOWRANK_U_SUFFIX = ".lowrank_u"
LOWRANK_V_SUFFIX = ".lowrank_v"
LOWRANK_SCHEME = (
    "y = W_hat x + U (V x): <name>.lowrank_u BF16 [..., rows, r], <name>.lowrank_v BF16 "
    "[..., r, cols] beside <name>.trits_d2 / .scales (or .q8_0); t = V x and U t accumulate in f32; "
    "fitted as the activation-weighted truncated SVD of W - W_hat (EoRA: full input second moment, "
    "damped; LQER: diagonal E[x^2] for the routed experts)"
)
SCALE_TUNE_ALGORITHM = "tritium.frozen-trit-adam-scale-tune-1"

EXPERTS = "mlp.experts"
SHARED = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")


@dataclass(frozen=True)
class CorrectionOptions:
    """Which corrections run. ``lowrank_rank`` covers the mixers and the shared expert,
    ``lowrank_expert_rank`` the routed experts (0 = none)."""

    scale_tune: bool = False
    tune: ScaleTuneOptions = ScaleTuneOptions()
    lowrank_rank: int = 0
    lowrank_expert_rank: int = 0
    lowrank_damp: float = 1e-4
    #: Routed experts per batch (block tuning and the expert SVDs).
    expert_batch: int = 16
    #: Sampled routed tokens used per expert at most.
    expert_tokens: int = 512
    #: Prior pseudo-tokens of the routed experts' shrunk diagonal (as in the fit).
    expert_prior_tokens: float = 128.0
    #: Tune one factor per (plane, row) of each routed expert instead of every group
    #: scale (:attr:`ScaleTuneOptions.tie_groups`): routed experts see few tokens.
    expert_tie_groups: bool = True

    @property
    def enabled(self) -> bool:
        return self.scale_tune or self.lowrank_rank > 0 or self.lowrank_expert_rank > 0


# ---------------------------------------------------------------------------
# Input samples


@dataclass
class LayerSamples:
    """Sampled input rows of one stage pass: per linear ``[N, C]``; routed experts'
    hidden rows ``[T, H]`` with their top-k expert ids ``[T, k]``."""

    linears: Dict[str, torch.Tensor] = field(default_factory=dict)
    expert_hidden: Optional[torch.Tensor] = None
    expert_ids: Optional[torch.Tensor] = None


class InputSampler:
    """Forward pre-hooks that keep an evenly spread, bounded sample of a layer's inputs.

    Each call (one streamed chunk) contributes ``rows_per_call`` rows per linear
    (evenly spaced over the chunk's tokens) until ``max_rows`` are held;
    the experts module keeps ``expert_rows_per_call`` hidden rows and their
    top-k ids up to ``max_expert_rows``. :meth:`take` returns what one stage's
    pass recorded and clears it.
    """

    def __init__(
        self,
        layer: nn.Module,
        *,
        linears: Sequence[str],
        experts: Optional[str] = EXPERTS,
        rows_per_call: int,
        max_rows: int,
        expert_rows_per_call: int = 0,
        max_expert_rows: int = 0,
        storage: Optional[torch.device] = None,
    ) -> None:
        self.rows_per_call = int(rows_per_call)
        self.max_rows = int(max_rows)
        self.expert_rows_per_call = int(expert_rows_per_call)
        self.max_expert_rows = int(max_expert_rows)
        self.storage = storage
        self._linears: Dict[str, List[torch.Tensor]] = {}
        self._hidden: List[torch.Tensor] = []
        self._ids: List[torch.Tensor] = []
        self._handles = []
        modules = dict(layer.named_modules())
        for name in linears:
            if name in modules:
                self._handles.append(modules[name].register_forward_pre_hook(self._linear_hook(name)))
        if experts is not None and experts in modules and self.expert_rows_per_call > 0:
            self._handles.append(modules[experts].register_forward_pre_hook(self._expert_hook))

    @staticmethod
    def _pick(rows: int, count: int, device) -> torch.Tensor:
        count = min(count, rows)
        if count <= 0:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.linspace(0, rows - 1, count, device=device).round().long()

    def _keep(self, value: torch.Tensor) -> torch.Tensor:
        value = value.detach()
        return value.to(self.storage) if self.storage is not None else value.clone()

    def _linear_hook(self, name: str):
        def hook(_module, args):
            held = sum(chunk.shape[0] for chunk in self._linears.get(name, []))
            room = self.max_rows - held
            if room <= 0 or not args:
                return
            x = args[0].reshape(-1, args[0].shape[-1])
            index = self._pick(x.shape[0], min(self.rows_per_call, room), x.device)
            self._linears.setdefault(name, []).append(self._keep(x[index]))

        return hook

    def _expert_hook(self, _module, args):
        held = sum(chunk.shape[0] for chunk in self._hidden)
        room = self.max_expert_rows - held
        if room <= 0 or len(args) < 2:
            return
        hidden = args[0].reshape(-1, args[0].shape[-1])
        ids = args[1].reshape(hidden.shape[0], -1)
        index = self._pick(hidden.shape[0], min(self.expert_rows_per_call, room), hidden.device)
        self._hidden.append(self._keep(hidden[index]))
        self._ids.append(self._keep(ids[index]))

    def take(self) -> LayerSamples:
        samples = LayerSamples(
            linears={name: torch.cat(chunks) for name, chunks in self._linears.items() if chunks},
            expert_hidden=torch.cat(self._hidden) if self._hidden else None,
            expert_ids=torch.cat(self._ids) if self._ids else None,
        )
        self._linears = {}
        self._hidden = []
        self._ids = []
        return samples

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def stage_modules(statistics: LayerStatistics) -> Tuple[List[str], List[str]]:
    """``(linear module names, expert module paths)`` captured in this stage."""

    linears = [name for site in statistics.sites for name in site.modules]
    return linears, list(statistics.experts)


def snapshot_references(layer: nn.Module, statistics: LayerStatistics, *, device=None) -> Dict[str, torch.Tensor]:
    """Copies (on ``device``, default the weights' own) of the weights this stage's fit
    will overwrite, keyed like the fits (``<linear>.weight``, ``<experts>.gate_up_proj`` /
    ``.down_proj``)."""

    modules = dict(layer.named_modules())
    linears, experts = stage_modules(statistics)
    weights = {name + ".weight": modules[name].weight for name in linears}
    for path in experts:
        for parameter in ("gate_up_proj", "down_proj"):
            weights[f"{path}.{parameter}"] = getattr(modules[path], parameter)
    return {
        name: weight.detach().to(weight.device if device is None else device, copy=True)
        for name, weight in weights.items()
    }


# ---------------------------------------------------------------------------
# The stage


@dataclass
class StageCorrections:
    """What :func:`correct_stage` changed: the fits (tuned scales), the manifest
    records per tensor, and the correction tensors to write (layer-relative names)."""

    fits: list
    records: Dict[str, dict]
    tensors: Dict[str, torch.Tensor]


def _site_gram(statistics: LayerStatistics, module: str) -> Optional[torch.Tensor]:
    for site in statistics.sites:
        if module in site.modules and site.statistics.full_sum is not None:
            return site.statistics.full_gram()
    return None


def _gram_for(statistics: LayerStatistics, samples: LayerSamples, module: str) -> Optional[torch.Tensor]:
    gram = _site_gram(statistics, module)
    if gram is not None:
        return gram
    rows = samples.linears.get(module)
    if rows is None:
        for site in statistics.sites:
            if module in site.modules:
                rows = next((samples.linears[m] for m in site.modules if m in samples.linears), None)
    return None if rows is None else normalized_gram(rows)


def _replace_fit(item, scales: torch.Tensor):
    fit = item.fit
    return type(item)(
        item.name,
        MultiPlaneFit(trits=fit.trits, scales=scales, objective=fit.objective, group_objective=fit.group_objective),
        item.relative_error,
        item.block_relative_error,
        item.gptq_win,
    )


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(f"{value:.6g}")


def _expert_batch(
    hidden: torch.Tensor, ids: torch.Tensor, experts: Sequence[int], cap: int
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Padded routed rows ``[B, N, H]`` and mask ``[B, N]`` for ``experts``."""

    rows = []
    for expert in experts:
        index = (ids == expert).any(dim=-1).nonzero().flatten()
        if index.numel() > cap:
            index = index[torch.linspace(0, index.numel() - 1, cap, device=index.device).round().long()]
        rows.append(index)
    longest = max(1, max(index.numel() for index in rows))
    x = hidden.new_zeros(len(experts), longest, hidden.shape[-1])
    mask = torch.zeros(len(experts), longest, dtype=torch.bool, device=hidden.device)
    for slot, index in enumerate(rows):
        x[slot, : index.numel()] = hidden[index]
        mask[slot, : index.numel()] = True
    return x, mask, [index.numel() for index in rows]


def _tune_linear(item, reference, gram, options):
    trits, scales = item.fit.trits, item.fit.scales
    reference = reference.to(trits.device)
    result = tune_linear_scales(reference, trits, scales, gram, options=options.tune)
    record = dict(
        algorithm=SCALE_TUNE_ALGORITHM,
        objective="tr(E H E^T) / tr(W H W^T), H = full input second moment",
        before=_round(result.before),
        after=_round(result.after),
        rows_accepted=_round(result.rows_accepted),
        steps=options.tune.steps,
    )
    return _replace_fit(item, result.scales), record


def _tune_block(
    items: Sequence,
    references: Sequence[torch.Tensor],
    x: torch.Tensor,
    mask: torch.Tensor,
    fused: bool,
    tune: ScaleTuneOptions,
):
    """Tune the fits ``items`` (item dim 1 = experts) of SwiGLU blocks on rows ``x``,
    accepted per expert on held-out rows."""

    fit_mask, held_mask = split_held_out(mask, tune.held_out)
    references = [reference.to(device=x.device, dtype=torch.float32) for reference in references]
    x = x.float()
    with torch.no_grad():
        targets = swiglu_reference(x, references, fused_gate_up=fused)
    loss = swiglu_block_loss(x, fit_mask, targets, fused_gate_up=fused)
    accept = swiglu_block_loss(x, held_mask, targets, fused_gate_up=fused)
    return adam_scale_tune(
        [item[0] for item in items], [item[1] for item in items], loss, options=tune, accept_fn=accept
    )


@torch.no_grad()
def correct_stage(
    layer: nn.Module,
    statistics: LayerStatistics,
    fits: Sequence,
    references: Mapping[str, torch.Tensor],
    samples: LayerSamples,
    options: CorrectionOptions,
) -> StageCorrections:
    """Apply (A) then (B) to this stage's fits and resident weights; see the module doc."""

    modules = dict(layer.named_modules())
    fits = list(fits)
    index_of = {item.name: position for position, item in enumerate(fits)}
    records: Dict[str, dict] = {}
    tensors: Dict[str, torch.Tensor] = {}

    def resident(name: str) -> torch.Tensor:
        if name.endswith(".weight"):
            return modules[name[: -len(".weight")]].weight
        path, _, parameter = name.rpartition(".")
        return getattr(modules[path], parameter)

    linear_names = [item.name for item in fits if item.name.endswith(".weight")]
    shared = [name + ".weight" for name in SHARED]
    shared_block = all(name in index_of for name in shared)
    gate_up, down = f"{EXPERTS}.gate_up_proj", f"{EXPERTS}.down_proj"
    routed = gate_up in index_of and down in index_of

    # (A) scale tuning.
    if options.scale_tune:
        for name in linear_names:
            if shared_block and name in shared:
                continue
            module = name[: -len(".weight")]
            gram = _gram_for(statistics, samples, module)
            if gram is None:
                records.setdefault(name, {})["scale_tune"] = dict(skipped="no input statistics or samples")
                continue
            item, record = _tune_linear(fits[index_of[name]], references[name], gram, options)
            fits[index_of[name]] = item
            records.setdefault(name, {})["scale_tune"] = record
            resident(name).copy_(item.fit.dequantize(torch.float32).to(resident(name).dtype))
        if shared_block:
            rows = samples.linears.get(SHARED[0])
            if rows is None or rows.shape[0] < 2:
                for name in shared:
                    records.setdefault(name, {})["scale_tune"] = dict(skipped="no sampled inputs")
            else:
                items = [fits[index_of[name]] for name in shared]
                result = _tune_block(
                    [(item.fit.trits[:, None], item.fit.scales[:, None]) for item in items],
                    [references[name][None] for name in shared],
                    rows[None],
                    torch.ones(1, rows.shape[0], dtype=torch.bool, device=rows.device),
                    False,
                    options.tune,
                )
                for name, item, scales in zip(shared, items, result.scales):
                    tuned = _replace_fit(item, scales[:, 0])
                    fits[index_of[name]] = tuned
                    resident(name).copy_(tuned.fit.dequantize(torch.float32).to(resident(name).dtype))
                    records.setdefault(name, {})["scale_tune"] = dict(
                        algorithm=SCALE_TUNE_ALGORITHM,
                        objective="shared-expert SwiGLU block output, relative squared error on held-out samples",
                        before=_round(float(result.before[0])),
                        after=_round(float(result.after[0])),
                        accepted=bool(result.accepted[0]),
                        tokens=int(rows.shape[0]),
                        steps=options.tune.steps,
                    )
        if routed:
            records.update(_tune_routed(fits, index_of, references, samples, options, resident))

    # (B) low-rank corrections.
    if options.lowrank_rank > 0:
        for name in linear_names:
            module = name[: -len(".weight")]
            gram = _gram_for(statistics, samples, module)
            if gram is None:
                records.setdefault(name, {})["lowrank"] = dict(skipped="no input statistics or samples")
                continue
            item = fits[index_of[name]]
            approx = item.fit.dequantize(torch.float32)
            reference = references[name].to(device=approx.device, dtype=torch.float32)
            rank = min(options.lowrank_rank, *reference.shape)
            correction = fit_lowrank_correction(
                reference - approx,
                rank,
                gram=gram,
                damp=options.lowrank_damp,
                compute_dtype=torch.float32 if reference.is_cuda else torch.float64,
            )
            corrected = approx + correction.dense()
            tensors[name + LOWRANK_U_SUFFIX] = correction.u.cpu()
            tensors[name + LOWRANK_V_SUFFIX] = correction.v.cpu()
            records.setdefault(name, {})["lowrank"] = dict(
                rank=rank,
                objective="tr(E H E^T) / tr(W H W^T), H = full input second moment",
                before=_round(relative_gram_error(reference, approx, gram)),
                after=_round(relative_gram_error(reference, corrected, gram)),
                u_bytes=correction.u.numel() * 2,
                v_bytes=correction.v.numel() * 2,
            )
            resident(name).copy_(corrected.to(resident(name).dtype))
    if options.lowrank_expert_rank > 0 and routed:
        records_routed, tensors_routed = _lowrank_routed(fits, index_of, references, statistics, options, resident)
        for name, record in records_routed.items():
            records.setdefault(name, {}).update(record)
        tensors.update(tensors_routed)
    return StageCorrections(fits=fits, records=records, tensors=tensors)


def _tune_routed(fits, index_of, references, samples, options, resident) -> Dict[str, dict]:
    gate_up, down = f"{EXPERTS}.gate_up_proj", f"{EXPERTS}.down_proj"
    if samples.expert_hidden is None:
        skipped = dict(skipped="no sampled routed tokens")
        return {gate_up: dict(scale_tune=skipped), down: dict(scale_tune=skipped)}
    gu, dn = fits[index_of[gate_up]], fits[index_of[down]]
    experts = gu.fit.trits.shape[1]
    hidden, ids = samples.expert_hidden, samples.expert_ids
    gu_scales, dn_scales = gu.fit.scales.clone(), dn.fit.scales.clone()
    before_sum = after_sum = 0.0
    tuned = accepted = skipped = 0
    tokens = []
    for start in range(0, experts, options.expert_batch):
        batch = list(range(start, min(experts, start + options.expert_batch)))
        x, mask, counts = _expert_batch(hidden, ids, batch, options.expert_tokens)
        live = [slot for slot, count in enumerate(counts) if count >= options.tune.min_tokens]
        skipped += len(batch) - len(live)
        if not live:
            continue
        chosen = torch.tensor([batch[slot] for slot in live], device=gu.fit.trits.device)
        slots = torch.tensor(live, device=x.device)
        result = _tune_block(
            [
                (gu.fit.trits.index_select(1, chosen), gu.fit.scales.index_select(1, chosen)),
                (dn.fit.trits.index_select(1, chosen), dn.fit.scales.index_select(1, chosen)),
            ],
            [
                references[gate_up].index_select(0, chosen.to(references[gate_up].device)),
                references[down].index_select(0, chosen.to(references[down].device)),
            ],
            x.index_select(0, slots),
            mask.index_select(0, slots),
            True,
            dataclasses.replace(options.tune, tie_groups=options.expert_tie_groups),
        )
        gu_scales[:, chosen] = result.scales[0]
        dn_scales[:, chosen] = result.scales[1]
        weight_gu, weight_dn = resident(gate_up), resident(down)
        weight_gu[chosen] = planes_dense(gu.fit.trits.index_select(1, chosen), result.scales[0]).to(weight_gu.dtype)
        weight_dn[chosen] = planes_dense(dn.fit.trits.index_select(1, chosen), result.scales[1]).to(weight_dn.dtype)
        before_sum += float(result.before.sum())
        after_sum += float(result.after.sum())
        tuned += len(live)
        accepted += int(result.accepted.sum())
        tokens.extend(counts[slot] for slot in live)
    fits[index_of[gate_up]] = _replace_fit(gu, gu_scales)
    fits[index_of[down]] = _replace_fit(dn, dn_scales)
    record = dict(
        algorithm=SCALE_TUNE_ALGORITHM,
        objective="routed-expert SwiGLU block output, relative squared error on held-out sampled routed "
        "tokens, mean over tuned experts",
        tie_groups=options.expert_tie_groups,
        before=_round(before_sum / tuned) if tuned else None,
        after=_round(after_sum / tuned) if tuned else None,
        experts_tuned=tuned,
        experts_accepted=accepted,
        experts_skipped_few_tokens=skipped,
        tokens_per_expert_median=int(sorted(tokens)[len(tokens) // 2]) if tokens else 0,
        steps=options.tune.steps,
    )
    return {gate_up: dict(scale_tune=record), down: dict(scale_tune=dict(record, joint_with=gate_up))}


def _lowrank_routed(fits, index_of, references, statistics, options, resident):
    records: Dict[str, dict] = {}
    tensors: Dict[str, torch.Tensor] = {}
    stats = statistics.experts.get(EXPERTS)
    if stats is None:
        return records, tensors
    for parameter, expert_stats in (("gate_up_proj", stats.gate_up), ("down_proj", stats.down)):
        name = f"{EXPERTS}.{parameter}"
        item = fits[index_of[name]]
        diagonal = shrink_expert_statistics(
            expert_stats.diagonal_sum, expert_stats.counts, prior_tokens=options.expert_prior_tokens
        )
        weight = resident(name)
        experts, rows, columns = weight.shape
        rank = min(options.lowrank_expert_rank, rows, columns)
        us, vs = [], []
        terms = [0.0, 0.0, 0.0]
        for start in range(0, experts, options.expert_batch):
            stop = min(experts, start + options.expert_batch)
            approx = planes_dense(item.fit.trits[:, start:stop], item.fit.scales[:, start:stop])
            reference = references[name][start:stop].to(device=approx.device, dtype=torch.float32)
            d = diagonal[start:stop].to(approx.device)
            correction = fit_lowrank_correction(
                reference - approx,
                rank,
                diagonal=d,
                damp=options.lowrank_damp,
                compute_dtype=torch.float32 if weight.is_cuda else torch.float64,
            )
            corrected = approx + correction.dense()
            dd = d.double()[:, None, :]
            r = reference.double()
            terms[0] += float(((r - approx.double()) ** 2 * dd).sum())
            terms[1] += float(((r - corrected.double()) ** 2 * dd).sum())
            terms[2] += float((r**2 * dd).sum())
            weight[start:stop] = corrected.to(weight.dtype)
            us.append(correction.u.cpu())
            vs.append(correction.v.cpu())
        tensors[name + LOWRANK_U_SUFFIX] = torch.cat(us)
        tensors[name + LOWRANK_V_SUFFIX] = torch.cat(vs)
        records[name] = dict(
            lowrank=dict(
                rank=rank,
                objective="sum_e tr(E_e D_e E_e^T) / sum_e tr(W_e D_e W_e^T), D_e = shrunk routed E[x^2] (LQER)",
                before=_round(terms[0] / max(terms[2], 1e-300)),
                after=_round(terms[1] / max(terms[2], 1e-300)),
                u_bytes=int(tensors[name + LOWRANK_U_SUFFIX].numel() * 2),
                v_bytes=int(tensors[name + LOWRANK_V_SUFFIX].numel() * 2),
            )
        )
    return records, tensors


def rows_per_call(max_rows: int, calls: int) -> int:
    """Rows each streamed chunk contributes so ``calls`` chunks fill ``max_rows``."""

    return max(1, math.ceil(max_rows / max(1, calls)))


__all__ = [
    "CorrectionOptions",
    "EXPERTS",
    "InputSampler",
    "LOWRANK_EXTENSION",
    "LOWRANK_SCHEME",
    "LOWRANK_U_SUFFIX",
    "LOWRANK_V_SUFFIX",
    "LayerSamples",
    "SCALE_TUNE_ALGORITHM",
    "SHARED",
    "StageCorrections",
    "correct_stage",
    "rows_per_call",
    "snapshot_references",
    "stage_modules",
]
