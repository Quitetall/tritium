#!/usr/bin/env python3
"""CPU proxy of the post-fit corrections on real Qwen4-35B-A3B layers (no GPU).

Runs the first decoder layers of the bf16 model on CPU over a few calibration and
held-out evaluation sequences, captures every ternary tensor's inputs, and measures
on the **held-out** tokens, against the bf16 layer, what the existing ternary
checkpoint's tensors (2-plane GPTQ, ``--ternary``) gain from:

* (A) frozen-trit scale tuning (:mod:`tritium.torch.ternary_corrections`): each
  mixer / shared-expert linear under its calibration input second moment, the
  shared expert and every routed expert as a SwiGLU block;
* (B) activation-weighted low-rank compensation: EoRA (full second moment) at
  ``--ranks`` for the mixer and shared-expert linears, LQER (diagonal, shrunk
  per-expert statistics) at ``--expert-ranks`` for the routed experts;
* both: (A) then (B) on the residual ("tuned + ..."), and the alternation the
  calibration stage uses, (B), (A) against ``W - U V``, (B) refitted ("joint");
* Q8_0 mixers + shared expert for comparison;

per tensor (output relative error), per block (shared / routed SwiGLU) and per
layer (the layer's local update error, as ``qwen4-ptq.py evaluate`` reports it).
It is a proxy: layer inputs are the bf16 model's (no quantized propagation), and
there are far fewer calibration tokens than the real run. Results go to
``--report`` (JSON, rewritten after every layer). See
``docs/research/qwen4-scale-tune-lowrank-2026-12-09.md``.

Example (CPU only; bounded threads)::

    CUDA_VISIBLE_DEVICES= python scripts/qwen4-corrections-proxy.py \\
        --model /mnt/2tb/models/qwen4-35b-a3b \\
        --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \\
        --calibration data/calibration.pt --evaluation data/evaluation.pt \\
        --ngram-rows data/ngram-rows.pt --layers 4 --report proxy.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_bench import use_pure_python_tritium  # noqa: E402

use_pure_python_tritium()

from tritium.torch.gpu_ternary_fit import dequantize_planes, shrink_expert_statistics  # noqa: E402
from tritium.torch.qwen4_int8 import q8_0_dequantize, q8_0_quantize  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX,
    CompactRowEmbedding,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    load_text_config,
    read_ternary_layer,
    ternary_linear_filter,
)
from tritium.torch.ternary_corrections import (  # noqa: E402
    ScaleTuneOptions,
    adam_scale_tune,
    exact_linear_scales,
    fit_lowrank_correction,
    lowrank_bytes,
    normalized_gram,
    planes_dense,
    relative_output_error,
    split_held_out,
    swiglu_block_loss,
    swiglu_reference,
    tune_and_correct_linear,
    tune_linear_scales,
)

STARTED = time.time()
SHARED = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")
EXPERTS = "mlp.experts"


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:8.1f}s] {message}", flush=True)


def r6(value) -> float:
    return float(f"{float(value):.6g}")


class Capture:
    """Forward pre-hooks keeping every input row of the given linears and the experts."""

    def __init__(self, layer: nn.Module, linears) -> None:
        self.rows = {name: [] for name in linears}
        self.hidden, self.ids = [], []
        modules = dict(layer.named_modules())
        self.handles = [modules[name].register_forward_pre_hook(self._linear(name)) for name in linears]
        self.handles.append(modules[EXPERTS].register_forward_pre_hook(self._experts))

    def _linear(self, name):
        def hook(_module, args):
            self.rows[name].append(args[0].reshape(-1, args[0].shape[-1]).detach().clone())

        return hook

    def _experts(self, _module, args):
        self.hidden.append(args[0].reshape(-1, args[0].shape[-1]).detach().clone())
        self.ids.append(args[1].reshape(self.hidden[-1].shape[0], -1).detach().clone())

    def close(self):
        for handle in self.handles:
            handle.remove()
        return (
            {name: torch.cat(chunks) for name, chunks in self.rows.items()},
            torch.cat(self.hidden),
            torch.cat(self.ids),
        )


def swiglu(x, gate, up, down):
    return (nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T


def block_error(x, weights, reference):
    got = swiglu(x, *weights)
    return float((got - reference).double().pow(2).sum()), float(reference.double().pow(2).sum())


def eora(weight, approx, gram, rank):
    if rank == 0:
        return approx
    correction = fit_lowrank_correction(weight - approx, min(rank, *weight.shape), gram=gram)
    return approx + correction.dense()


def sweep(weight, approx, ranks, keep, error, **statistics):
    """Held-out errors of the nested rank truncations of one (f64) fit, bf16 ``U``/``V``
    like the checkpoint, and the corrected weight at rank ``keep``."""

    top = fit_lowrank_correction(weight.double() - approx.double(), max(ranks), dtype=torch.float64, **statistics)
    errors, kept = {0: error(approx)}, None
    for rank in ranks:
        u = top.u[..., :rank].to(torch.bfloat16).float()
        v = top.v[..., :rank, :].to(torch.bfloat16).float()
        corrected = approx.float() + u @ v
        errors[rank] = error(corrected)
        if rank == keep:
            kept = corrected
    return errors, kept


def analyze_linear(name, weight, trits, scales, calib, held, args):
    """Per-linear held-out output errors: GPTQ, tuned, exact scales, Q8_0, EoRA/LQER sweeps.
    Returns the record and the layer-level weights (tuned, GPTQ + EoRA, tuned + EoRA)."""

    gram = normalized_gram(calib)
    base = dequantize_planes(trits, scales)
    error = lambda approx: r6(relative_output_error(weight, approx, held))  # noqa: E731
    tuned = tune_linear_scales(weight, trits, scales, gram, options=ScaleTuneOptions(steps=args.steps))
    tuned_w = dequantize_planes(trits, tuned.scales)
    exact = planes_dense(trits, exact_linear_scales(weight, trits, gram).float())
    q, d = q8_0_quantize(weight.to(torch.bfloat16))
    ranks, keep = list(args.ranks), args.layer_rank
    eora_base, base_kept = sweep(weight, base, ranks, keep, error, gram=gram)
    eora_tuned, tuned_kept = sweep(weight, tuned_w, ranks, keep, error, gram=gram)
    lqer_base, _ = sweep(weight, base, ranks, keep, error, diagonal=torch.diagonal(gram))
    # The held-out gain against the calibration sample size (the real calibrator
    # tunes on ~295k tokens; this proxy has far fewer).
    by_tokens = {}
    for fraction in (4, 2):
        sub = calib[torch.linspace(0, calib.shape[0] - 1, calib.shape[0] // fraction).round().long()]
        options = ScaleTuneOptions(steps=args.steps)
        part = tune_linear_scales(weight, trits, scales, normalized_gram(sub), options=options)
        by_tokens[int(sub.shape[0])] = error(dequantize_planes(trits, part.scales))
    by_tokens[int(calib.shape[0])] = error(tuned_w)
    joint, joint_kept = {}, None
    for rank in args.joint_ranks:
        result = tune_and_correct_linear(weight, trits, scales, gram, rank, options=ScaleTuneOptions(steps=args.steps))
        corrected = dequantize_planes(trits, result.scales) + result.correction.dense()
        joint[rank] = error(corrected)
        if rank == keep:
            joint_kept = corrected
    record = dict(
        shape=list(weight.shape),
        calibration_tokens=int(calib.shape[0]),
        scale_tuned_by_calibration_tokens=by_tokens,
        gptq=error(base),
        scale_tuned=error(tuned_w),
        scale_tune_rows_accepted=r6(tuned.rows_accepted),
        scale_tune_calibration=[r6(tuned.before), r6(tuned.after)],
        exact_scales_unrounded=error(exact),
        q8_0=error(q8_0_dequantize(q, d)),
        eora=eora_base,
        eora_on_tuned=eora_tuned,
        lqer=lqer_base,
        joint=joint,
        lowrank_bytes={r: lowrank_bytes(*weight.shape, r) for r in args.ranks},
    )
    return record, dict(tuned=tuned_w, base_eora=base_kept, tuned_eora=tuned_kept, joint=joint_kept), gram


def analyze_shared(weights, tuned_linear, stored, calib_x, held_x, args):
    """The shared expert as a SwiGLU block: GPTQ, per-linear tuned, block-tuned, EoRA."""

    bases = [dequantize_planes(*stored[name + ".weight"]) for name in SHARED]
    gate, up, _ = weights
    calib_act = nn.functional.silu(calib_x @ gate.T) * (calib_x @ up.T)
    grams = [normalized_gram(calib_x), normalized_gram(calib_x), normalized_gram(calib_act)]
    reference = swiglu(held_x, *weights)

    def err(ws):
        numerator, denominator = block_error(held_x, ws, reference)
        return r6(numerator / denominator)

    tune_x = calib_x[torch.linspace(0, calib_x.shape[0] - 1, min(args.block_tokens, calib_x.shape[0])).round().long()]
    mask = torch.ones(1, tune_x.shape[0], dtype=torch.bool)
    fit_mask, held_mask = split_held_out(mask, 0.25)
    targets = swiglu_reference(tune_x[None], [w[None] for w in weights], fused_gate_up=False)
    tune = adam_scale_tune(
        [stored[name + ".weight"][0][:, None] for name in SHARED],
        [stored[name + ".weight"][1][:, None] for name in SHARED],
        swiglu_block_loss(tune_x[None], fit_mask, targets, fused_gate_up=False),
        options=ScaleTuneOptions(steps=args.steps),
        accept_fn=swiglu_block_loss(tune_x[None], held_mask, targets, fused_gate_up=False),
    )
    block_tuned = [planes_dense(stored[name + ".weight"][0], s[:, 0]) for name, s in zip(SHARED, tune.scales)]
    # The calibration stage's alternation: EoRA, block tuning with it applied, EoRA refitted.
    rank = args.layer_rank
    first = [eora(w, b, g, rank) - b for w, b, g in zip(weights, bases, grams)]
    shifted = lambda objective: lambda dense: objective([d + o[None] for d, o in zip(dense, first)])  # noqa: E731
    joint_tune = adam_scale_tune(
        [stored[name + ".weight"][0][:, None] for name in SHARED],
        [stored[name + ".weight"][1][:, None] for name in SHARED],
        shifted(swiglu_block_loss(tune_x[None], fit_mask, targets, fused_gate_up=False)),
        options=ScaleTuneOptions(steps=args.steps),
        accept_fn=shifted(swiglu_block_loss(tune_x[None], held_mask, targets, fused_gate_up=False)),
    )
    joint_planes = [planes_dense(stored[name + ".weight"][0], s[:, 0]) for name, s in zip(SHARED, joint_tune.scales)]
    joint = [eora(w, b, g, rank) for w, b, g in zip(weights, joint_planes, grams)]
    record = dict(
        gptq=err(bases),
        per_linear_tuned=err(tuned_linear),
        block_tuned=err(block_tuned),
        block_tune_accepted=bool(tune.accepted[0]),
        **{f"joint_eora_{rank}": err(joint)},
        q8_0=err([q8_0_dequantize(*q8_0_quantize(w.to(torch.bfloat16))) for w in weights]),
    )
    for rank in args.ranks:
        record[f"eora_{rank}"] = err([eora(w, b, g, rank) for w, b, g in zip(weights, bases, grams)])
        record[f"block_tuned+eora_{rank}"] = err([eora(w, b, g, rank) for w, b, g in zip(weights, block_tuned, grams)])
    return record, block_tuned, grams, joint


def routed_statistics(hidden, ids, gate_up, experts, inter):
    """Per-expert diagonal sums of the gate_up input and of the down input (bf16 path)."""

    width = hidden.shape[-1]
    gu_sum = torch.zeros(experts, width, dtype=torch.float64)
    dn_sum = torch.zeros(experts, inter, dtype=torch.float64)
    counts = torch.zeros(experts, dtype=torch.long)
    for expert in range(experts):
        rows = (ids == expert).any(dim=-1).nonzero().flatten()
        if rows.numel() == 0:
            continue
        x = hidden[rows]
        g, u = (x @ gate_up[expert].float().T).chunk(2, dim=-1)
        act = nn.functional.silu(g) * u
        gu_sum[expert] = x.double().pow(2).sum(0)
        dn_sum[expert] = act.double().pow(2).sum(0)
        counts[expert] = rows.numel()
    return gu_sum, dn_sum, counts


def routed_rows(hidden, ids, experts, cap):
    rows = []
    for expert in experts:
        index = (ids == expert).any(dim=-1).nonzero().flatten()
        if index.numel() > cap:
            index = index[torch.linspace(0, index.numel() - 1, cap).round().long()]
        rows.append(index)
    longest = max(1, max(index.numel() for index in rows))
    x = hidden.new_zeros(len(experts), longest, hidden.shape[-1])
    mask = torch.zeros(len(experts), longest, dtype=torch.bool)
    for slot, index in enumerate(rows):
        x[slot, : index.numel()] = hidden[index]
        mask[slot, : index.numel()] = True
    return x, mask


def _expert_weights(t_gu, s_gu, t_dn, s_dn):
    return [planes_dense(t_gu, s_gu), planes_dense(t_dn, s_dn)]


def _lqer(weights, approx, diagonals, rank):
    """Rank-``rank`` LQER corrections of a batch of experts (nested truncations of one fit)."""

    out = []
    for w, a, d in zip(weights, approx, diagonals):
        correction = fit_lowrank_correction(w - a, rank, diagonal=d, method="randomized", niter=6)
        out.append(correction)
    return out


def _accumulate(totals, label, held_h, held_ids, chosen, reference_weights, weights):
    for slot, expert in enumerate(chosen):
        rows = (held_ids == expert).any(dim=-1).nonzero().flatten()
        if rows.numel() == 0:
            continue
        h = held_h[rows]
        reference = swiglu(h, *reference_weights[0][slot].chunk(2, dim=0), reference_weights[1][slot])
        numerator, denominator = block_error(h, (*weights[0][slot].chunk(2, dim=0), weights[1][slot]), reference)
        totals.setdefault(label, [0.0, 0.0])
        totals[label][0] += numerator
        totals[label][1] += denominator


def analyze_routed(layer, stored, calib_h, calib_ids, held_h, held_ids, args):
    """Routed experts, block errors on held-out routed tokens. Every expert: GPTQ and LQER at
    each ``--expert-ranks`` (one fit, nested truncations). The ``--tune-experts`` most-routed
    experts also: block-tuned scales (tied and untied) and tuned + LQER."""

    module = dict(layer.named_modules())[EXPERTS]
    gate_up_w, down_w = module.gate_up_proj.detach(), module.down_proj.detach()
    experts, inter = gate_up_w.shape[0], down_w.shape[-1]
    gu_trits, gu_scales = stored[f"{EXPERTS}.gate_up_proj"]
    dn_trits, dn_scales = stored[f"{EXPERTS}.down_proj"]
    gu_sum, dn_sum, counts = routed_statistics(calib_h, calib_ids, gate_up_w, experts, inter)
    gu_diag = shrink_expert_statistics(gu_sum, counts, prior_tokens=128.0)
    dn_diag = shrink_expert_statistics(dn_sum, counts, prior_tokens=128.0)
    top_rank = max(args.expert_ranks)
    every, top = {}, {}
    layer_rank = args.layer_expert_rank
    out = {"gptq": (gate_up_w.clone(), down_w.clone()), f"lqer_{layer_rank}": (gate_up_w.clone(), down_w.clone())}
    for start in range(0, experts, args.expert_batch):
        chosen = list(range(start, min(experts, start + args.expert_batch)))
        index = torch.tensor(chosen)
        w = [gate_up_w[index].float(), down_w[index].float()]
        base = _expert_weights(gu_trits[:, index], gu_scales[:, index], dn_trits[:, index], dn_scales[:, index])
        corrections = _lqer(w, base, (gu_diag[index], dn_diag[index]), top_rank)
        _accumulate(every, "gptq", held_h, held_ids, chosen, w, base)
        for rank in args.expert_ranks:
            corrected = [a + (c.u[..., :rank].float() @ c.v[..., :rank, :].float()) for a, c in zip(base, corrections)]
            _accumulate(every, f"lqer_{rank}", held_h, held_ids, chosen, w, corrected)
            if rank == layer_rank:
                out[f"lqer_{rank}"][0][index] = corrected[0].to(gate_up_w.dtype)
                out[f"lqer_{rank}"][1][index] = corrected[1].to(down_w.dtype)
        out["gptq"][0][index] = base[0].to(gate_up_w.dtype)
        out["gptq"][1][index] = base[1].to(down_w.dtype)
        del w, base, corrections
    # Scale tuning on the most-routed experts (the CPU budget allows a subset).
    chosen = torch.argsort(counts, descending=True)[: args.tune_experts].tolist()
    index = torch.tensor(chosen)
    w = [gate_up_w[index].float(), down_w[index].float()]
    t_gu, s_gu, t_dn, s_dn = gu_trits[:, index], gu_scales[:, index], dn_trits[:, index], dn_scales[:, index]
    base = _expert_weights(t_gu, s_gu, t_dn, s_dn)
    x, mask = routed_rows(calib_h, calib_ids, chosen, args.expert_tokens)
    fit_mask, held_mask = split_held_out(mask, 0.25)
    targets = swiglu_reference(x, w, fused_gate_up=True)
    weights = {"gptq": base}
    accepted = {}
    for tie in (True, False):
        result = adam_scale_tune(
            [t_gu, t_dn],
            [s_gu, s_dn],
            swiglu_block_loss(x, fit_mask, targets, fused_gate_up=True),
            options=ScaleTuneOptions(steps=args.expert_steps, tie_groups=tie),
            accept_fn=swiglu_block_loss(x, held_mask, targets, fused_gate_up=True),
        )
        label = "tuned_tied" if tie else "tuned_untied"
        weights[label] = _expert_weights(t_gu, result.scales[0], t_dn, result.scales[1])
        accepted[label] = int(result.accepted.sum())
    corrections = _lqer(w, base, (gu_diag[index], dn_diag[index]), top_rank)
    tuned_corrections = _lqer(w, weights["tuned_tied"], (gu_diag[index], dn_diag[index]), top_rank)
    for rank in args.expert_ranks:
        weights[f"lqer_{rank}"] = [
            a + (c.u[..., :rank].float() @ c.v[..., :rank, :].float()) for a, c in zip(base, corrections)
        ]
        weights[f"tuned_tied+lqer_{rank}"] = [
            a + (c.u[..., :rank].float() @ c.v[..., :rank, :].float())
            for a, c in zip(weights["tuned_tied"], tuned_corrections)
        ]
    # The alternation at the layer-level expert rank: LQER, tuning with it applied, LQER refitted.
    rank = args.layer_expert_rank
    first = [c.u[..., :rank].float() @ c.v[..., :rank, :].float() for c in corrections]
    shifted = lambda objective: lambda dense: objective([d + o for d, o in zip(dense, first)])  # noqa: E731
    joint_tune = adam_scale_tune(
        [t_gu, t_dn],
        [s_gu, s_dn],
        shifted(swiglu_block_loss(x, fit_mask, targets, fused_gate_up=True)),
        options=ScaleTuneOptions(steps=args.expert_steps, tie_groups=True),
        accept_fn=shifted(swiglu_block_loss(x, held_mask, targets, fused_gate_up=True)),
    )
    joint_planes = _expert_weights(t_gu, joint_tune.scales[0], t_dn, joint_tune.scales[1])
    refit = _lqer(w, joint_planes, (gu_diag[index], dn_diag[index]), rank)
    weights[f"joint_lqer_{rank}"] = [a + c.dense() for a, c in zip(joint_planes, refit)]
    for label, value in weights.items():
        _accumulate(top, label, held_h, held_ids, chosen, w, value)
    ratio = lambda totals: {k: r6(n / max(d, 1e-300)) for k, (n, d) in totals.items()}  # noqa: E731
    record = dict(
        all_experts=ratio(every),
        most_routed=dict(
            experts=len(chosen),
            calibration_tokens=[int(counts[e]) for e in chosen],
            accepted=accepted,
            steps=args.expert_steps,
            errors=ratio(top),
        ),
        calibration_tokens_per_expert=dict(median=int(counts.median()), min=int(counts.min()), max=int(counts.max())),
        lqer_bytes_per_layer={
            r: lowrank_bytes(2 * inter, gate_up_w.shape[-1], r, items=experts)
            + lowrank_bytes(down_w.shape[1], inter, r, items=experts)
            for r in args.expert_ranks
        },
    )
    return record, out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ternary", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--ngram-rows", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--layers", type=int, default=4, help="run layers 0..N-1")
    parser.add_argument(
        "--analyze-layers", type=int, nargs="+", default=None, help="analyze only these (default: all run)"
    )
    parser.add_argument("--calibration-sequences", type=int, default=8)
    parser.add_argument("--evaluation-sequences", type=int, default=4)
    parser.add_argument("--length", type=int, default=512, help="tokens per sequence (prefix)")
    parser.add_argument("--chunk", type=int, default=2)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--expert-ranks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--layer-rank", type=int, default=32, help="mixer/shared rank of the layer-level configs")
    parser.add_argument("--joint-ranks", type=int, nargs="+", default=[8, 32, 128], help="ranks of the alternation")
    parser.add_argument("--layer-expert-rank", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--expert-batch", type=int, default=16)
    parser.add_argument("--expert-tokens", type=int, default=256, help="sampled tokens per tuned expert at most")
    parser.add_argument("--tune-experts", type=int, default=16, help="block-tune this many most-routed experts")
    parser.add_argument("--expert-steps", type=int, default=150)
    parser.add_argument("--block-tokens", type=int, default=2048, help="shared-expert block tuning tokens")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if (
        args.layer_rank not in args.ranks
        or args.layer_rank not in args.joint_ranks
        or args.layer_expert_rank not in args.expert_ranks
    ):
        raise SystemExit("--layer-rank must be in --ranks and --joint-ranks, --layer-expert-rank in --expert-ranks")
    manifest_path = Path(args.ternary) / "tritium-ternary.json"
    if manifest_path.exists():
        extensions = set(json.loads(manifest_path.read_text()).get("extensions") or ())
        if extensions - {"q8_0-linears"}:
            # The proxy compares plain stored planes with the bf16 weights.
            raise SystemExit(f"--ternary must be a plain GPTQ checkpoint; it declares {sorted(extensions)}")
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    calib_ids = torch.load(args.calibration, weights_only=True)["input_ids"]
    calib_ids = calib_ids[: args.calibration_sequences, : args.length]
    eval_ids = torch.load(args.evaluation, weights_only=True)["input_ids"]
    eval_ids = eval_ids[: args.evaluation_sequences, : args.length]
    saved = torch.load(args.ngram_rows, weights_only=True)
    ngram_rows = {index: CompactRowEmbedding(value["row_ids"], value["rows"]) for index, value in saved.items()}
    del saved
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=ngram_rows)
    calib_runner = Qwen4ChunkRunner(config, calib_ids.long(), args.chunk, device)
    eval_runner = Qwen4ChunkRunner(config, eval_ids.long(), args.chunk, device)
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    calib = [calib_runner.embed(embed, c) for c in range(calib_runner.chunks)]
    held = [eval_runner.embed(embed, c) for c in range(eval_runner.chunks)]
    del embed
    report = dict(
        model=args.model,
        ternary=args.ternary,
        calibration_tokens=int(calib_ids.numel()),
        evaluation_tokens=int(eval_ids.numel()),
        steps=args.steps,
        note="CPU proxy: bf16 layer inputs (no quantized propagation); errors on held-out tokens",
        layers=[],
    )
    log(f"calibration {tuple(calib_ids.shape)}, evaluation {tuple(eval_ids.shape)}, threads {args.threads}")
    analyze = set(range(args.layers) if args.analyze_layers is None else args.analyze_layers)
    for index in range(args.layers):
        started = time.perf_counter()
        layer = source.load_layer(index, device)
        if index not in analyze:
            # Only propagate the bf16 activations.
            calib = [calib_runner.forward_layer(layer, h, c) for c, h in enumerate(calib)]
            held = [eval_runner.forward_layer(layer, h, c) for c, h in enumerate(held)]
            log(f"layer {index}: propagated in {time.perf_counter() - started:.1f}s")
            del layer
            gc.collect()
            continue
        linears = [name for name, module in layer.named_modules() if ternary_linear_filter(name, module)]
        capture = Capture(layer, linears)
        calib_out = [calib_runner.forward_layer(layer, h, c) for c, h in enumerate(calib)]
        calib_rows, calib_h, calib_ids_k = capture.close()
        capture = Capture(layer, linears)
        held_out = [eval_runner.forward_layer(layer, h, c) for c, h in enumerate(held)]
        held_rows, held_h, held_ids_k = capture.close()
        log(f"layer {index}: captured in {time.perf_counter() - started:.1f}s")
        stored = read_ternary_layer(args.ternary, index)
        modules = dict(layer.named_modules())
        record = dict(layer=index, type=config.layer_types[index], linears={})
        labels = ("gptq", "scale_tuned", f"gptq+eora{args.layer_rank}", f"scale_tuned+eora{args.layer_rank}")
        labels += (f"joint_eora{args.layer_rank}", "q8_0")
        configs = {label: {} for label in labels}
        grams = {}
        for name in linears:
            weight = modules[name].weight.detach().float()
            trits, scales = stored[name + ".weight"]
            entry, kept, gram = analyze_linear(
                name, weight, trits, scales, calib_rows[name].float(), held_rows[name].float(), args
            )
            grams[name] = gram
            record["linears"][name] = entry
            configs["gptq"][name] = dequantize_planes(trits, scales)
            configs["scale_tuned"][name] = kept["tuned"]
            configs[f"gptq+eora{args.layer_rank}"][name] = kept["base_eora"]
            configs[f"scale_tuned+eora{args.layer_rank}"][name] = kept["tuned_eora"]
            configs[f"joint_eora{args.layer_rank}"][name] = kept["joint"]
            configs["q8_0"][name] = q8_0_dequantize(*q8_0_quantize(weight.to(torch.bfloat16)))
            log(f"layer {index} {name}: {json.dumps({k: v for k, v in entry.items() if k != 'lowrank_bytes'})}")
        shared_weights = [modules[name].weight.detach().float() for name in SHARED]
        shared, block_tuned, shared_grams, shared_joint = analyze_shared(
            shared_weights,
            [configs["scale_tuned"][name] for name in SHARED],
            stored,
            calib_rows[SHARED[0]].float(),
            held_rows[SHARED[0]].float(),
            args,
        )
        record["shared_expert_block"] = shared
        log(f"layer {index} shared expert block: {json.dumps(shared)}")
        # The layer-level configs tune the shared expert as a block.
        for name, tuned_w, w, g, joint in zip(SHARED, block_tuned, shared_weights, shared_grams, shared_joint):
            configs["scale_tuned"][name] = tuned_w
            configs[f"scale_tuned+eora{args.layer_rank}"][name] = eora(w, tuned_w, g, args.layer_rank)
            configs[f"joint_eora{args.layer_rank}"][name] = joint
        routed, expert_weights = analyze_routed(
            layer, stored, calib_h.float(), calib_ids_k, held_h.float(), held_ids_k, args
        )
        record["routed_experts"] = routed
        log(f"layer {index} routed experts: {json.dumps(routed)}")

        # Layer-level local update error on the held-out tokens (bf16 inputs).
        parameters = dict(layer.named_parameters())
        original = {name: parameters[name + ".weight"].detach().clone() for name in linears}
        original_experts = (
            parameters[f"{EXPERTS}.gate_up_proj"].detach().clone(),
            parameters[f"{EXPERTS}.down_proj"].detach().clone(),
        )
        r, er = args.layer_rank, args.layer_expert_rank
        # Routed experts here: GPTQ or LQER (every expert); their scale tuning is
        # measured per block on the most-routed experts only (see routed_experts).
        layer_configs = {
            "gptq": ("gptq", "gptq"),
            "scale_tuned (mixers + shared)": ("scale_tuned", "gptq"),
            f"gptq+eora{r}": (f"gptq+eora{r}", "gptq"),
            f"gptq+eora{r}+lqer{er}": (f"gptq+eora{r}", f"lqer_{er}"),
            f"scale_tuned+eora{r}": (f"scale_tuned+eora{r}", "gptq"),
            f"scale_tuned+eora{r}+lqer{er}": (f"scale_tuned+eora{r}", f"lqer_{er}"),
            f"joint_eora{r}": (f"joint_eora{r}", "gptq"),
            f"joint_eora{r}+lqer{er}": (f"joint_eora{r}", f"lqer_{er}"),
            "q8_0 mixers+shared": ("q8_0", "gptq"),
            f"q8_0 mixers+shared+lqer{er}": ("q8_0", f"lqer_{er}"),
        }
        record["layer_local_update_error"] = {}
        for label, (linear_config, expert_config) in layer_configs.items():
            for name in linears:
                parameters[name + ".weight"].data.copy_(configs[linear_config][name].to(torch.bfloat16))
            parameters[f"{EXPERTS}.gate_up_proj"].data.copy_(expert_weights[expert_config][0])
            parameters[f"{EXPERTS}.down_proj"].data.copy_(expert_weights[expert_config][1])
            numerator = denominator = 0.0
            for c, h in enumerate(held):
                local = eval_runner.forward_layer(layer, h, c)
                numerator += float((local - held_out[c]).float().pow(2).sum())
                denominator += float((held_out[c] - h).float().pow(2).sum())
            record["layer_local_update_error"][label] = r6((numerator / denominator) ** 0.5)
        log(f"layer {index} local update error: {json.dumps(record['layer_local_update_error'])}")
        for name in linears:
            parameters[name + ".weight"].data.copy_(original[name])
        parameters[f"{EXPERTS}.gate_up_proj"].data.copy_(original_experts[0])
        parameters[f"{EXPERTS}.down_proj"].data.copy_(original_experts[1])
        record["seconds"] = round(time.perf_counter() - started, 1)
        report["layers"].append(record)
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
        # Propagate bf16 activations.
        calib, held = calib_out, held_out
        del layer, parameters, original, original_experts, expert_weights, configs, stored, grams
        del calib_rows, held_rows, calib_h, held_h
        gc.collect()
    log(f"done; report {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
