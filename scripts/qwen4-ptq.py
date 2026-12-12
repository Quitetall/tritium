#!/usr/bin/env python3
"""Post-training ternarization of Qwen4-35B-A3B with layer streaming, and its evaluation.

Subcommands (all paths explicit; nothing is written next to the checkpoint):

* ``prepare-data``: tokenize a calibration mix (Open-PerfectBlend chat + code +
  math, WikiText-2 train) and held-out evaluation text (WikiText-2 test and
  disjoint PerfectBlend rows) into fixed-length sequences.
* ``ngram-rows``: gather the PLE n-gram table rows the prepared tokens hash
  to (one sequential pass over the ~41 GB table).
* ``calibrate``: sequential (GPTQ-style) G128 ternarization with 1-3 planes
  (optionally per layer), optional G128-block GPTQ, optional post-fit
  corrections (``--scale-tune``: frozen-trit Adam scale tuning against the bf16
  outputs; ``--lowrank-rank`` / ``--lowrank-expert-rank``: activation-weighted
  low-rank error compensation, the ``lowrank-correction`` extension; see
  ``docs/research/qwen4-scale-tune-lowrank-2026-12-09.md``); writes the ternary
  checkpoint layer by layer.
  ``--extra-plane-experts`` gives listed routed experts extra planes, fitted
  jointly (the ``expert-extra-planes`` extension,
  ``docs/research/qwen4-expert-extra-planes-2026-12-09.md``); it composes with the
  mixer and shared-expert corrections, not with routed-expert ones.
* ``evaluate``: stream bf16 and one or more ternary models side by side over
  held-out text: per-layer relative errors, KL(bf16 || ternary), top-1
  agreement, perplexity.
* ``oracle``: reference outputs of a ternary checkpoint for a native executor:
  fp32 compute on the exactly dequantized weights, prefill plus greedy steps,
  full-vocabulary top-k log-probabilities.

See ``docs/research/qwen4-ptq-2026-12-04.md`` and
``docs/research/qwen4-ptq-multiplane-2026-12-04.md``.
"""

from __future__ import annotations

import os

# Before CUDA initializes: with torch.use_deterministic_algorithms this makes cuBLAS
# bit-reproducible (``evaluate`` runs its bf16 reference that way).
os.environ["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG") or ":4096:8"

import argparse
import concurrent.futures
import contextlib
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_bench import use_pure_python_tritium  # noqa: E402

use_pure_python_tritium()

from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator  # noqa: E402
from tritium.torch.qwen4_ptq import (
    KNOWN_EXTENSIONS,
    EXTRA_PLANE_SLOTS,
    EXTRA_PLANE_SUFFIX,
    GPTQ_ALGORITHM,
    LANGUAGE_PREFIX,
    LAYER_PREFIX,
    MIXER_STAGE,
    MLP_STAGE,
    NGRAM_MODULE,
    FitOptions,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    TernaryCheckpointWriter,
    check_extensions,
    check_layer_extra_planes,
    expert_extra_planes_manifest,
    experts_filter,
    fit_layer_expert_extra_planes,
    fold_extra_planes,
    gather_ngram_rows,
    load_text_config,
    ngram_row_ids,
    unpack_trits_d2,
    ternary_linear_filter,
)
from tritium.torch.qwen4_rotation import (  # noqa: E402
    MANIFEST_NAME,
    RotatedCheckpointWriter,
    RotationPlan,
    dequantized_layer,
    fit_layer_rotated,
    qwen4_input_widths,
    read_manifest,
    read_rotations,
    unrotate_chunked,
)
from tritium.torch.qwen4_corrections import (  # noqa: E402
    JOINT_ORDER,
    LOWRANK_MAX_EXPERT_RANK,
    LOWRANK_MAX_RANK,
    LOWRANK_SCHEME,
    LOWRANK_U_SUFFIX,
    LOWRANK_V_SUFFIX,
    SCALE_TUNE_ALGORITHM,
    SHARED,
    CorrectionOptions,
    InputSampler,
    correct_stage,
    declare_extensions,
    rows_per_call,
    snapshot_references,
)
from tritium.torch.ternary_corrections import ScaleTuneOptions  # noqa: E402
from tritium.torch import qwen4_distill as distill  # noqa: E402

STARTED = time.time()
NOISE_LABEL = "bf16-nondet"
#: Manifest extensions ``evaluate`` reads; a checkpoint with any other is refused.
EVALUATE_EXTENSIONS = KNOWN_EXTENSIONS
FORCED_SUFFIX = "@forced"


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:9.1f}s] {message}", flush=True)


# ---------------------------------------------------------------------------
# Data


def _arrow_rows(path: Path, limit: Optional[int] = None):
    import pyarrow as pa

    rows = []
    with pa.memory_map(str(path)) as source:
        for batch in pa.ipc.open_stream(source):
            rows.extend(batch.to_pylist())
            if limit is not None and len(rows) >= limit:
                return rows[:limit]
    return rows


def _chatml(conversation) -> str:
    roles = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
    parts = []
    for turn in conversation:
        role = roles.get(turn.get("from") or turn.get("role"), "user")
        content = turn.get("value") or turn.get("content") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def _pack(token_lists, length: int, count: int, eos: int) -> torch.Tensor:
    stream = []
    sequences = []
    for tokens in token_lists:
        stream.extend(tokens)
        stream.append(eos)
        while len(stream) >= length and len(sequences) < count:
            sequences.append(stream[:length])
            stream = stream[length:]
        if len(sequences) >= count:
            break
    if len(sequences) < count:
        raise ValueError(f"only {len(sequences)} sequences of {length} tokens available, need {count}")
    return torch.tensor(sequences, dtype=torch.int32)


def prepare_data(args) -> None:
    from tokenizers import Tokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer-compat" / "tokenizer.json"))
    eos = 248044
    blend_files = sorted(Path(args.perfectblend).glob("*.arrow"))
    # The first shard alone holds far more than enough rows; it mixes code, math and chat.
    blend = _arrow_rows(blend_files[0], limit=args.blend_rows)
    rng = random.Random(1234)
    rng.shuffle(blend)
    wiki = Path(args.wikitext)
    wiki_train = [row["text"] for row in _arrow_rows(wiki / "wikitext-train.arrow")]
    wiki_test = [row["text"] for row in _arrow_rows(wiki / "wikitext-test.arrow")]

    def documents(lines):
        doc = []
        for line in lines:
            if line.startswith(" = ") and not line.startswith(" = = ") and doc:
                yield "".join(doc)
                doc = []
            doc.append(line)
        if doc:
            yield "".join(doc)

    def encode(texts):
        for text in texts:
            yield tokenizer.encode(text, add_special_tokens=False).ids

    held_out = len(blend) // 2
    blend_calibration = (_chatml(row["conversations"]) for row in blend[:held_out])
    blend_eval = (_chatml(row["conversations"]) for row in blend[held_out:])
    length = args.length
    calibration = torch.cat(
        [
            _pack(encode(blend_calibration), length, args.calibration_blend, eos),
            _pack(encode(documents(wiki_train)), length, args.calibration_wiki, eos),
        ]
    )
    evaluation = torch.cat(
        [
            _pack(encode(documents(wiki_test)), length, args.eval_wiki, eos),
            _pack(encode(blend_eval), length, args.eval_blend, eos),
        ]
    )
    torch.save(
        dict(
            input_ids=calibration,
            sources=["perfectblend"] * args.calibration_blend + ["wikitext2-train"] * args.calibration_wiki,
        ),
        out / "calibration.pt",
    )
    torch.save(
        dict(
            input_ids=evaluation,
            sources=["wikitext2-test"] * args.eval_wiki + ["perfectblend-heldout"] * args.eval_blend,
        ),
        out / "evaluation.pt",
    )
    log(f"calibration {tuple(calibration.shape)}, evaluation {tuple(evaluation.shape)}")


# ---------------------------------------------------------------------------
# PLE rows


def ple_layers(config) -> list:
    return [index for index in range(config.num_hidden_layers) if index + 1 in config.ple_layer_ids]


def ngram_rows(args) -> None:
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    ids = torch.cat([torch.load(path, weights_only=True)["input_ids"] for path in args.tokens]).long()
    source = Qwen4LayerSource(config, checkpoint)
    saved = {}
    for index in ple_layers(config):
        layer = source.empty_layer(index)
        ngram = layer.ple.ple_embedding
        prefix = LAYER_PREFIX.format(index) + "ple.ple_embedding."
        buffers = checkpoint.load(
            [prefix + name for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
        )
        ngram.load_state_dict(
            {name[len(prefix) :]: value for name, value in buffers.items()}, strict=False, assign=True
        )
        rows = torch.cat([ngram_row_ids(ngram, ids[i : i + 64]) for i in range(0, ids.shape[0], 64)])
        log(f"layer {index}: {rows.numel()} n-gram lookups, {torch.unique(rows).numel()} distinct rows")
        compact = gather_ngram_rows(checkpoint, index, rows, log=log)
        saved[index] = dict(row_ids=compact.row_ids, rows=compact.rows)
    torch.save(saved, args.out)
    log(f"wrote {args.out}")


def load_ngram_rows(path: str):
    from tritium.torch.qwen4_ptq import CompactRowEmbedding

    saved = torch.load(path, weights_only=True)
    return {index: CompactRowEmbedding(value["row_ids"], value["rows"]) for index, value in saved.items()}


# ---------------------------------------------------------------------------
# Calibration


def parse_layer_planes(spec, layers: int, default: int) -> list:
    """``["11-23=3", "5=1"]`` -> planes per layer (``default`` elsewhere)."""

    planes = [default] * layers
    for item in spec or []:
        span, _, count = item.partition("=")
        first, _, last = span.partition("-")
        count = int(count)
        if count not in (1, 2, 3):
            raise SystemExit(f"--layer-planes {item!r}: planes must be 1, 2 or 3")
        for index in range(int(first), int(last or first) + 1):
            planes[index] = count
    return planes


def rotation_plan(args) -> Optional[RotationPlan]:
    """The ``--rotate`` Hadamard rotation plan (``None`` without the flag)."""

    if not args.rotate:
        return None
    full = lambda value: None if value in (None, 0) else value  # noqa: E731
    return RotationPlan(
        seed=args.rotation_seed,
        mixer_block=full(args.rotation_mixer_block),
        mlp_block=full(args.rotation_mlp_block),
        sites=tuple(args.rotation_sites) if args.rotation_sites else RotationPlan.sites,
    )


def parse_extra_plane_experts(specs, layers: int, experts: int) -> list:
    """``--extra-plane-experts`` -> one ascending expert list per layer.

    Each spec is a plan JSON from ``qwen4-expert-usage.py plan`` (its
    ``experts_by_layer``, or ``chosen``) or an inline ``LAYER:E,E,...``; specs add up.
    """

    chosen = [set() for _ in range(layers)]
    for spec in specs or []:
        path = Path(spec)
        if path.suffix == ".json" or path.exists():
            plan = json.loads(path.read_text())
            by_layer = plan.get("experts_by_layer")
            if by_layer is None:
                by_layer = [plan["chosen"].get(str(layer), []) for layer in range(layers)]
            if len(by_layer) > layers:
                raise SystemExit(f"--extra-plane-experts {spec}: {len(by_layer)} layers, the model has {layers}")
            items = [(layer, list(ids)) for layer, ids in enumerate(by_layer)]
        else:
            layer, _, ids = spec.partition(":")
            items = [(int(layer), [int(expert) for expert in ids.split(",") if expert])]
        for layer, ids in items:
            if not 0 <= layer < layers or any(not 0 <= expert < experts for expert in ids):
                raise SystemExit(f"--extra-plane-experts {spec}: layer or expert out of range")
            chosen[layer].update(int(expert) for expert in ids)
    return [sorted(ids) for ids in chosen]


def calibrate(args) -> None:
    device = torch.device("cuda")
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"][: args.sequences].long()
    runner = Qwen4ChunkRunner(config, ids, args.chunk, device)
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=load_ngram_rows(args.ngram_rows))
    plan = rotation_plan(args)
    corrections = correction_options(args)
    extra_by_layer = parse_extra_plane_experts(
        args.extra_plane_experts, config.num_hidden_layers, config.num_experts
    )
    # Before anything is written to --out.
    check_calibration_combination(corrections, extra_by_layer, plan)
    stale = Path(args.out) / MANIFEST_NAME
    if plan is None and stale.exists():
        # A previous run's manifest (possibly with rotation records) must not describe
        # the layers this run writes while it runs; the final manifest replaces it.
        log(f"removing the previous run's {stale}")
        stale.unlink()
    writer = (
        TernaryCheckpointWriter(args.out, args.model)
        if plan is None
        else RotatedCheckpointWriter(args.out, args.model, plan, qwen4_input_widths(config))
    )
    layers = args.layers or config.num_hidden_layers
    log(f"calibration tokens {ids.numel()} ({tuple(ids.shape)}), chunks {runner.chunks}, layers {layers}")
    layer_planes = parse_layer_planes(args.layer_planes, config.num_hidden_layers, args.planes)
    layer_options = {
        planes: FitOptions(planes=planes, gptq=args.gptq, expert_prior_tokens=args.expert_prior_tokens)
        for planes in set(layer_planes)
    }
    options = layer_options[args.planes] if args.planes in layer_options else next(iter(layer_options.values()))
    log(f"fit options {options}, planes by layer {layer_planes}, stages {not args.no_stages}")
    if plan is not None:
        log(f"rotation {json.dumps(plan.describe(qwen4_input_widths(config)))}")
    if corrections.enabled:
        log(f"corrections {corrections}")
    samplers = {}

    def load_layer(index, device, *rest):
        layer = source.load_layer(index, device, *rest)
        if corrections.enabled:
            # Bounded samples of the shared expert's input and, for the routed block
            # tuning only, of the routed experts' hidden rows with their top-k ids.
            expert_rows = args.correction_expert_rows if corrections.samples_routed else 0
            samplers[index] = InputSampler(
                layer,
                linears=[SHARED[0]],
                rows_per_call=rows_per_call(args.correction_rows, runner.chunks),
                max_rows=args.correction_rows,
                expert_rows_per_call=rows_per_call(expert_rows, runner.chunks) if expert_rows else 0,
                max_expert_rows=expert_rows,
            )
        return layer

    for index, experts in enumerate(extra_by_layer):
        if experts and layer_planes[index] + args.extra_planes > 3:
            raise SystemExit(
                f"layer {index} has {layer_planes[index]} planes: {args.extra_planes} extra would exceed 3"
            )
    if any(extra_by_layer):
        log(
            f"expert extra planes: {args.extra_planes} on {sum(map(len, extra_by_layer))} experts, "
            f"per layer {[len(experts) for experts in extra_by_layer]}"
        )
    summary = []
    pending = dict(fits=[], record={}, tensors={}, corrections={}, slots=None)

    def rounded(value):
        return None if value is None else round(value, 5)

    def on_layer(index, layer, statistics):
        started = time.perf_counter()
        references = (
            snapshot_references(layer, statistics, device=args.reference_device)
            if corrections.enabled
            else None
        )
        if plan is None:
            fits, slots = fit_layer_expert_extra_planes(
                layer, statistics, layer_options[layer_planes[index]], extra_by_layer[index], args.extra_planes
            )
            if slots is not None:
                pending["slots"] = slots
        else:
            # check_calibration_combination refused extra planes and corrections.
            fits = fit_layer_rotated(layer, statistics, layer_options[layer_planes[index]], plan)
        if corrections.enabled:
            samples = samplers[index].take()
            if statistics.final:
                samplers.pop(index).remove()
            torch.cuda.synchronize()
            corrected_at = time.perf_counter()
            stage = correct_stage(layer, statistics, fits, references, samples, corrections)
            fits = stage.fits
            pending["tensors"].update(stage.tensors)
            pending["corrections"].update(stage.records)
            torch.cuda.synchronize()
            pending["record"].setdefault("correction_seconds", []).append(
                round(time.perf_counter() - corrected_at, 2)
            )
            del references, samples, stage
        torch.cuda.synchronize()
        fitted = time.perf_counter()
        pending["fits"].extend(fits)
        record = pending["record"]
        record.setdefault("capture_seconds", []).append(round(statistics.seconds, 2))
        record.setdefault("fit_seconds", []).append(round(fitted - started, 2))
        for expert_stats in statistics.experts.values():
            counts = expert_stats.gate_up.counts
            record.update(
                experts_unrouted=int((counts == 0).sum()),
                expert_tokens_min=int(counts.min()),
                expert_tokens_median=int(counts.median()),
            )
        if not statistics.final:
            return
        fits = pending["fits"]
        dense = {
            name: value
            for name, value in layer.state_dict().items()
            if not name.startswith(NGRAM_MODULE)
        }
        dense.update(pending["tensors"])
        if pending["slots"] is not None:
            dense[EXTRA_PLANE_SLOTS] = pending["slots"]
        writer.write_layer(index, fits, dense)
        prefix = LAYER_PREFIX.format(index)
        for name, extra in pending["corrections"].items():
            writer.layers[index].setdefault(prefix + name, {}).update(extra)
        record = dict(
            layer=index,
            type=config.layer_types[index],
            tokens=statistics.tokens,
            **record,
            write_seconds=round(time.perf_counter() - fitted, 2),
            weighted_relative_error={item.name: rounded(item.relative_error) for item in fits},
            block_relative_error={item.name: rounded(item.block_relative_error) for item in fits},
            gptq_win_fraction={item.name: rounded(item.gptq_win) for item in fits},
            zero_fraction={
                item.name: [round(float((plane == 0).float().mean()), 4) for plane in item.fit.trits]
                for item in fits
            },
        )
        if pending["corrections"]:
            record["corrections"] = pending["corrections"]
        summary.append(record)
        log(json.dumps(record))
        pending["fits"] = []
        pending["record"] = {}
        pending["tensors"] = {}
        pending["corrections"] = {}
        pending["slots"] = None
        del fits

    calibrator = LayerStreamedCalibrator(
        num_layers=layers,
        load_layer=load_layer,
        forward_layer=runner.forward_layer,
        on_layer=on_layer,
        device=device,
        storage="pinned",
        linear_filter=ternary_linear_filter,
        expert_filter=experts_filter,
        diagonal=True,
        # A rotated fit needs the rotated diagonal, which depends on the input's
        # off-diagonal second moments: G128 blocks always, full Grams for wider blocks.
        block=args.gptq or plan is not None,
        # The corrections tune each mixer linear under its full input second moment.
        full=corrections.enabled or (plan is not None and plan.needs_full_gram()),
        propagate="quantized",
        stages=None if args.no_stages else [MIXER_STAGE, MLP_STAGE],
    )
    embed = [source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)]

    def layer0_inputs():
        for chunk in range(runner.chunks):
            yield runner.embed(embed[0], chunk)
        embed.clear()
        torch.cuda.empty_cache()

    calibrator.run(layer0_inputs())
    if args.layers is None or args.layers == config.num_hidden_layers:
        preserved = {
            name: tensor.contiguous()
            for name, tensor in checkpoint.load(
                [LANGUAGE_PREFIX + "embed_tokens.weight", "lm_head.weight"]
                + checkpoint.names(LANGUAGE_PREFIX + "hyper_connection_mixer.")
            ).items()
        }
        from safetensors.torch import save_file

        save_file(preserved, str(Path(args.out) / "preserved.safetensors"))
    timings = calibrator.timings
    extension = (
        expert_extra_planes_manifest(args.extra_planes, extra_by_layer) if any(extra_by_layer) else {}
    )
    write_manifest_with_extensions(
        writer,
        corrections.extensions,
        dict(
            **extension,
            calibration=dict(
                tokens=int(ids.numel()),
                sequences=int(ids.shape[0]),
                length=int(ids.shape[1]),
                sources=sorted(set(data["sources"][: args.sequences])),
                propagation="quantized (sequential, GPTQ-style)"
                + ("" if args.no_stages else "; per layer: mixer first, MLP/experts on quantized mixer output"),
                statistic="diagonal input second moment E[x^2]"
                + ("; G128 block second moments for GPTQ" if args.gptq else "")
                + f"; routed experts: routed tokens shrunk toward the layer's pooled routed tokens "
                f"({args.expert_prior_tokens:g} pseudo-tokens)"
                + (
                    ""
                    if plan is None
                    else "; rotated sites fit on R S R^T (full Gram for blocks wider than 128, "
                    "else the G128 blocks)"
                ),
            ),
            planes=args.planes if len(set(layer_planes)) == 1 else "per layer",
            planes_by_layer=layer_planes[: layers],
            gptq=dict(algorithm=GPTQ_ALGORITHM, damp=options.gptq_damp, rounds=options.gptq_rounds)
            if args.gptq
            else None,
            preserved_file="preserved.safetensors (embed_tokens, lm_head, hyper_connection_mixer)",
            ngram_table="not copied: read model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
            "shard_*.weight from the source checkpoint (bf16, unchanged)",
            layers_written=layers,
            **correction_manifest(args, corrections),
            timings=dict(
                load=round(timings.load, 1),
                forward=round(timings.forward, 1),
                callback=round(timings.callback, 1),
                total=round(time.time() - STARTED, 1),
            ),
        ),
    )
    (Path(args.out) / "calibration-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"done: load {timings.load:.1f}s forward {timings.forward:.1f}s callback {timings.callback:.1f}s")


def correction_options(args) -> CorrectionOptions:
    """The ``calibrate`` post-fit corrections of ``args``."""

    return CorrectionOptions(
        scale_tune=args.scale_tune,
        tune=ScaleTuneOptions(steps=args.scale_tune_steps, lr=args.scale_tune_lr),
        lowrank_rank=args.lowrank_rank,
        lowrank_expert_rank=args.lowrank_expert_rank,
        expert_tokens=args.correction_expert_tokens,
        expert_prior_tokens=args.expert_prior_tokens,
        expert_tie_groups=not args.expert_untied_scales,
        tune_experts=not args.no_expert_scale_tune,
    )


def check_calibration_combination(
    corrections: CorrectionOptions, extra_by_layer, plan: Optional[RotationPlan] = None
) -> None:
    """Refuse ``calibrate`` options that would silently drop part of what they ask for.

    Supported together: per-layer planes, GPTQ, the mixer and shared-expert corrections
    (``--scale-tune`` with ``--no-expert-scale-tune``, ``--lowrank-rank``) and
    ``--extra-plane-experts``; ``--rotate`` with per-layer planes and GPTQ. (Q8_0 linears
    come after ``calibrate``, from ``scripts/qwen4-q8-mixers.py``.) Refused:

    * ``--extra-plane-experts`` with routed-expert corrections (routed ``--scale-tune``,
      ``--lowrank-expert-rank``): they tune or correct a stack's ``P`` planes alone, so
      they would drop the extra planes from what calibration propagates and fit against
      the wrong ``W_hat``.
    * ``--rotate`` with any correction: the corrections fit ``W_hat`` against the bf16
      weights under the input second moment, while a rotated fit holds ``W R^T``; the
      stage would mix the two bases and drop the rotation record of a tuned fit.
    * ``--rotate`` with ``--extra-plane-experts``: the joint ``P + X`` fit of a hot expert
      is not implemented in the rotated basis.

    The checkpoint format and every reader compose all of these (``W = unrotate(stack
    planes, then extra planes) + U V``, with ``U`` / ``V`` on the unrotated input); only
    this writer does not produce the refused combinations yet."""

    if any(extra_by_layer) and corrections.corrects_routed:
        raise SystemExit(
            "--extra-plane-experts does not compose with routed-expert corrections: pass "
            "--no-expert-scale-tune with --scale-tune, and no --lowrank-expert-rank"
        )
    if plan is not None and corrections.enabled:
        raise SystemExit(
            "--rotate does not compose with --scale-tune / --lowrank-rank / --lowrank-expert-rank "
            "in calibrate yet: the corrections would fit the rotated planes against the unrotated "
            "weights"
        )
    if plan is not None and any(extra_by_layer):
        raise SystemExit(
            "--rotate does not compose with --extra-plane-experts in calibrate yet: the joint "
            "extra-plane fit is not implemented in the rotated basis"
        )


def write_manifest_with_extensions(writer, extensions, extra: dict) -> None:
    """``writer.write_manifest(extra)`` with ``extensions`` added to ``extra["extensions"]``.
    The list is merged, not set: another feature may list its own extension in ``extra``,
    and two ``extensions=`` keywords in one ``dict(...)`` would raise only after the whole
    calibration."""

    writer.write_manifest(declare_extensions(extra, extensions))


def correction_manifest(args, corrections: CorrectionOptions) -> dict:
    """Manifest entries of the post-fit corrections (none when they are off). The
    ``lowrank-correction`` extension itself is declared by
    :func:`write_manifest_with_extensions` (``corrections.extensions``)."""

    out = {}
    if corrections.scale_tune:
        out["scale_tune"] = dict(
            algorithm=SCALE_TUNE_ALGORITHM,
            steps=corrections.tune.steps,
            lr=corrections.tune.lr,
            final_lr=corrections.tune.final_lr,
            objectives="mixer linears: tr(E H E^T)/tr(W H W^T) with the full input second moment; "
            "shared and routed experts: SwiGLU block output on sampled inputs, accepted per expert on "
            "held-out samples; trits frozen, scales stay f16 G128 (no format change)",
            expert_tie_groups=corrections.expert_tie_groups,
            tune_experts=corrections.tune_experts,
            per_tensor="layers.<i>.<name>.scale_tune (before/after objective)",
        )
        if corrections.lowrank:
            out["scale_tune"]["order"] = JOINT_ORDER
    if corrections.lowrank:
        out["lowrank_correction"] = dict(
            scheme=LOWRANK_SCHEME,
            rank=corrections.lowrank_rank,
            expert_rank=corrections.lowrank_expert_rank,
            damp=corrections.lowrank_damp,
            per_tensor="layers.<i>.<name>.lowrank (rank, before/after objective, bytes)",
        )
    return out


# ---------------------------------------------------------------------------
# Evaluation


def _norm(x: torch.Tensor) -> float:
    return float(x.float().pow(2).sum())


@contextlib.contextmanager
def deterministic_algorithms(enabled: bool):
    """Deterministic kernels around a forward. The bf16 MoE sum scatters expert outputs with
    ``index_add_`` atomics, so two default runs of the same forward differ (KL ~0.039 vs
    each other, see the error-floor study); with this on, a rerun is bit-identical."""

    if not enabled:
        yield
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


@torch.no_grad()
def evaluate(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    det = bool(args.deterministic)
    noise = bool(args.noise_floor)
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"][: args.sequences].long()
    sources = data["sources"][: args.sequences]
    runner = Qwen4ChunkRunner(config, ids, args.chunk, device)
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=load_ngram_rows(args.ngram_rows))
    directories = [Path(path) for path in args.ternary]
    labels = args.label or [path.name for path in directories]
    if len(labels) != len(directories) or len(set(labels)) != len(labels):
        raise SystemExit("--label must give one distinct label per --ternary directory")
    quantized = {}
    for label, directory in zip(labels, directories):
        layers = sorted(
            index
            for index in range(config.num_hidden_layers)
            if (directory / f"layer-{index:02d}.safetensors").exists()
        )
        if args.ternary_layers is not None:
            layers = [index for index in layers if index < args.ternary_layers]
        quantized[label] = layers
    manifests = {}
    for label, directory in zip(labels, directories):
        manifest = distill.read_manifest(directory) if (directory / "tritium-ternary.json").exists() else {}
        try:
            distill.check_extensions(manifest, EVALUATE_EXTENSIONS, where=str(directory))
        except ValueError as error:
            raise SystemExit(str(error)) from None
        manifests[label] = manifest
    # --forced-routing: each config also runs with the reference forward's expert indices
    # and weights at every layer (the error study's ``route: forced``).
    forced = {label: label + FORCED_SUFFIX for label in labels} if args.forced_routing else {}
    stream_labels = labels + list(forced.values())
    base_label = dict({label: label for label in labels}, **{name: label for label, name in forced.items()})
    log(f"eval tokens {ids.numel()} ({tuple(ids.shape)}), ternary layers {quantized}")

    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    reference = [runner.embed(embed, chunk) for chunk in range(runner.chunks)]
    del embed
    streams = {label: [chunk.clone() for chunk in reference] for label in stream_labels}
    # The noise floor: a second bf16 stream on default (nondeterministic) kernels. Its
    # KL / top-1 / PPL against the deterministic reference is what any config is judged against.
    noise_stream = [chunk.clone() for chunk in reference] if noise else None
    log(f"reference deterministic={det}; noise-floor stream={noise}; logits in fp32")
    torch.cuda.empty_cache()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(source.layer_state, 0)
    per_layer = []
    for index in range(config.num_hidden_layers):
        started = time.perf_counter()
        state = future.result()
        if index + 1 < config.num_hidden_layers:
            future = executor.submit(source.layer_state, index + 1)
        layer = source.load_layer(index, device, state)
        del state
        loaded = time.perf_counter()
        with deterministic_algorithms(det), (distill.record_routes(layer) if forced else contextlib.nullcontext()) as routes:
            new_reference = [runner.forward_layer(layer, h, c) for c, h in enumerate(reference)]
        record = dict(layer=index, type=config.layer_types[index], configs={})
        if noise:
            noise_stream = [runner.forward_layer(layer, h, c) for c, h in enumerate(noise_stream)]
            numerator = sum(_norm(q - r) for q, r in zip(noise_stream, new_reference))
            denominator = sum(_norm(r) for r in new_reference)
            record["noise_floor"] = dict(stream_relative_error=math.sqrt(numerator / denominator))
        # Unquantized streams first, while the layer still holds bf16 weights.
        ordered = sorted(labels, key=lambda label: index in quantized[label])
        parameters = dict(layer.named_parameters())
        for label in ordered:
            restore = {}
            entry = dict(ternary=index in quantized[label])
            if entry["ternary"]:
                # Rotated tensors (hadamard-rotation) come back folded to W.
                dense = dequantized_layer(directories[labels.index(label)], index, device=device)
                for name, value in dense.items():
                    parameters[name].data.copy_(value.to(device))
                del dense
                # distilled-dense: trained bf16 tensors replace the source's, for this label only.
                restore = distill.apply_distilled_dense(parameters, directories[labels.index(label)], index, manifests[label])
                numerator = denominator = 0.0
                for c, h in enumerate(reference):
                    with deterministic_algorithms(det):
                        local = runner.forward_layer(layer, h, c)
                    numerator += _norm(local - new_reference[c])
                    denominator += _norm(new_reference[c] - h)
                    del local
                entry["local_update_relative_error"] = math.sqrt(numerator / denominator)
            with deterministic_algorithms(det):
                streams[label] = [runner.forward_layer(layer, h, c) for c, h in enumerate(streams[label])]
            numerator = sum(_norm(q - r) for q, r in zip(streams[label], new_reference))
            denominator = sum(_norm(r) for r in new_reference)
            entry["stream_relative_error"] = math.sqrt(numerator / denominator)
            record["configs"][label] = entry
            if label in forced:
                pinned = []
                for c, h in enumerate(streams[forced[label]]):
                    with deterministic_algorithms(det), distill.forced_routes(layer, routes[c]):
                        pinned.append(runner.forward_layer(layer, h, c))
                streams[forced[label]] = pinned
                numerator = sum(_norm(q - r) for q, r in zip(pinned, new_reference))
                record["configs"][forced[label]] = dict(
                    ternary=entry["ternary"], stream_relative_error=math.sqrt(numerator / denominator)
                )
                del pinned
            distill.restore_parameters(parameters, restore)
        reference = new_reference
        record["seconds"] = round(time.perf_counter() - started, 1)
        record["load_seconds"] = round(loaded - started, 1)
        per_layer.append(record)
        log(json.dumps(record))
        del layer, parameters
        gc.collect()
        torch.cuda.empty_cache()
        record["cuda_allocated_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    executor.shutdown()

    mixer, lm_head = source.head(device)
    lm_head = lm_head.float()  # fp32 logits: a bf16 ``mixed @ lm_head.T`` is a small noise source of its own
    keys = ("tokens", "kl", "top1", "nll_reference", "nll_ternary", "predicted")
    compared = stream_labels + ([NOISE_LABEL] if noise else [])
    totals = {label: {} for label in compared}
    slice_tokens = args.logit_slice
    for c in range(runner.chunks):
        chunk_ids = runner.ids(c).to(device)
        mixed_reference = mixer(reference[c])
        mixed = {label: mixer(streams[label][c]) for label in stream_labels}
        if noise:
            mixed[NOISE_LABEL] = mixer(noise_stream[c])
        for row in range(chunk_ids.shape[0]):
            source_label = sources[c * args.chunk + row]
            for start in range(0, chunk_ids.shape[1], slice_tokens):
                stop = min(chunk_ids.shape[1], start + slice_tokens)
                logp_r = torch.log_softmax(mixed_reference[row, start:stop].float() @ lm_head.T, dim=-1)
                targets_stop = min(stop, chunk_ids.shape[1] - 1)
                targets = chunk_ids[row, start + 1 : targets_stop + 1]
                span = max(targets_stop - start, 0)
                nll_reference = -float(logp_r[:span].gather(1, targets[:, None]).sum()) if span else 0.0
                for label in compared:
                    bucket = totals[label].setdefault(source_label, dict.fromkeys(keys, 0))
                    logp_q = torch.log_softmax(mixed[label][row, start:stop].float() @ lm_head.T, dim=-1)
                    bucket["kl"] += float((logp_r.exp() * (logp_r - logp_q)).sum())
                    bucket["top1"] += int((logp_r.argmax(-1) == logp_q.argmax(-1)).sum())
                    bucket["tokens"] += stop - start
                    if span:
                        bucket["nll_reference"] += nll_reference
                        bucket["nll_ternary"] -= float(logp_q[:span].gather(1, targets[:, None]).sum())
                        bucket["predicted"] += span
                    del logp_q
                del logp_r
        del mixed, mixed_reference

    def finish(bucket):
        return dict(
            tokens=bucket["tokens"],
            mean_kl_bf16_to_ternary=bucket["kl"] / bucket["tokens"],
            top1_agreement=bucket["top1"] / bucket["tokens"],
            perplexity_bf16=math.exp(bucket["nll_reference"] / bucket["predicted"]),
            perplexity_ternary=math.exp(bucket["nll_ternary"] / bucket["predicted"]),
        )

    results = {}
    for label in stream_labels:
        directory = directories[labels.index(base_label[label])]
        overall = dict.fromkeys(keys, 0)
        for bucket in totals[label].values():
            for key in keys:
                overall[key] += bucket[key]
        results[label] = dict(
            ternary=str(directory),
            ternary_layers=quantized[base_label[label]],
            overall=finish(overall),
            by_source={name: finish(bucket) for name, bucket in totals[label].items()},
        )
    noise_floor = None
    if noise:
        overall = dict.fromkeys(keys, 0)
        for bucket in totals[NOISE_LABEL].values():
            for key in keys:
                overall[key] += bucket[key]
        noise_floor = dict(
            label=NOISE_LABEL,
            description="nondeterministic bf16 rerun vs the deterministic bf16 reference",
            overall=finish(overall),
            by_source={name: finish(bucket) for name, bucket in totals[NOISE_LABEL].items()},
        )
    report = dict(
        model=str(args.model),
        evaluation_tokens=int(ids.numel()),
        sequence_length=int(ids.shape[1]),
        configs=results,
        per_layer=per_layer,
        seconds=round(time.time() - STARTED, 1),
        deterministic_reference=det,
        logits_dtype="float32",
        noise_floor=noise_floor,
        forced_routing=bool(forced),
    )
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for label in stream_labels:
        log(json.dumps({label: dict(overall=results[label]["overall"], by_source=results[label]["by_source"])}))
        line = results[label]["overall"]
        text = (f"{label}: KL {line['mean_kl_bf16_to_ternary']:.4f} top1 {line['top1_agreement']:.4f} "
                f"PPL {line['perplexity_ternary']:.4f} (reference {line['perplexity_bf16']:.4f})")
        if noise_floor is not None:
            floor = noise_floor["overall"]
            text += (f" | noise floor KL {floor['mean_kl_bf16_to_ternary']:.4f} top1 {floor['top1_agreement']:.4f} "
                     f"PPL {floor['perplexity_ternary']:.4f}")
        log(text)


# ---------------------------------------------------------------------------
# Oracle for a native executor


ORACLE_PROMPTS = (
    "The capital of France is",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "<|im_start|>user\nWhat is 17 times 23?<|im_end|>\n<|im_start|>assistant\n",
)


class ShardRowReader:
    """Reads individual rows of a layer's sharded n-gram table (sliced reads, cached)."""

    def __init__(self, checkpoint, layer: int) -> None:
        from safetensors import safe_open

        self.handles = []
        self.offsets = []
        offset = 0
        for name in checkpoint.ngram_shards(layer):
            handle = safe_open(str(checkpoint.directory / checkpoint.weight_map[name]), framework="pt")
            rows = handle.get_slice(name).get_shape()[0]
            self.handles.append((handle, name))
            self.offsets.append(offset)
            offset += rows
        self.total = offset
        self.cache = {}

    def embedding(self, row_ids: torch.Tensor):
        from tritium.torch.qwen4_ptq import CompactRowEmbedding

        wanted = torch.unique(row_ids.reshape(-1).long().cpu())
        for row in wanted.tolist():
            if row in self.cache:
                continue
            if not 0 <= row < self.total:
                raise ValueError(f"n-gram row {row} is beyond the table")
            shard = max(i for i, start in enumerate(self.offsets) if start <= row)
            handle, name = self.handles[shard]
            local = row - self.offsets[shard]
            self.cache[row] = handle.get_slice(name)[local : local + 1][0].clone()
        return CompactRowEmbedding(wanted, torch.stack([self.cache[row] for row in wanted.tolist()]))


def _topk(logprobs: torch.Tensor, k: int) -> dict:
    values, ids = torch.topk(logprobs, k, dim=-1)
    return dict(ids=ids.tolist(), logprobs=[[float(v) for v in row] for row in values.double()])


def tensor_checksum(value: torch.Tensor) -> dict:
    """The oracle's checksum of one tensor: shape, f64 sum and sum of squares of its
    values, and its first 8 values (what ``qwen4_ternary_oracle.rs`` compares)."""

    double = value.double()
    return dict(
        shape=list(value.shape),
        sum=float(double.sum()),
        sum_squares=float((double * double).sum()),
        first8=[float(v) for v in value.reshape(-1)[:8]],
    )


def oracle_checksums(state: dict, name: str) -> dict:
    """Checksum of the dequantized ``W_hat`` of ``name`` in a decoded layer state; a
    ``lowrank-correction`` adds ``lowrank`` with the checksums of its ``U`` and ``V``.
    ``W_hat`` and the factors are checked separately because the folded
    ``W_hat + U V`` depends on the matmul's summation order."""

    out = tensor_checksum(state[name])
    if name + LOWRANK_U_SUFFIX in state:
        u, v = state[name + LOWRANK_U_SUFFIX], state[name + LOWRANK_V_SUFFIX]
        out["lowrank"] = dict(rank=int(u.shape[-1]), u=tensor_checksum(u), v=tensor_checksum(v))
    return out


def fold_lowrank_corrections(state: dict) -> None:
    """Fold each ``<name>.lowrank_u`` / ``.lowrank_v`` pair of a decoded layer state into
    ``<name>`` in place: ``W = W_hat + U V`` (batched over stacked experts)."""

    for name in [name for name in state if name.endswith(LOWRANK_U_SUFFIX)]:
        base = name[: -len(LOWRANK_U_SUFFIX)]
        state[base] = state[base] + state.pop(name) @ state.pop(base + LOWRANK_V_SUFFIX)


@torch.no_grad()
def oracle(args) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from tritium.torch.gpu_ternary_fit import dequantize_planes
    from tritium.torch.qwen4_int8 import Q8_0_SCALES_SUFFIX, Q8_0_SUFFIX, q8_0_dequantize

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    ternary = Path(args.ternary)
    # Refuses an unknown format, rotation records without the extension (or on expert
    # extra planes), and extensions this oracle does not read (it reads every layer-file tensor, so
    # distilled-dense bf16 tensors are included).
    manifest = read_manifest(ternary)
    check_extensions(manifest)  # an extension this oracle does not read would go unseen
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = list(args.prompt or ORACLE_PROMPTS)
    sequences = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    log(f"prompts {[len(ids) for ids in sequences]} tokens; checkpoint {manifest['format']}")

    # Compressed layers stay in host memory; each pass dequantizes on the GPU.
    started = time.perf_counter()
    stored = []
    for index in range(config.num_hidden_layers):
        prefix = LAYER_PREFIX.format(index)
        tensors = load_file(str(ternary / f"layer-{index:02d}.safetensors"))
        stored.append({name[len(prefix) :]: value for name, value in tensors.items()})
    preserved = load_file(str(ternary / "preserved.safetensors"))
    log(f"loaded compressed checkpoint into host memory in {time.perf_counter() - started:.1f}s")

    def layer_state(index: int) -> dict:
        state = {}
        tensors = stored[index]
        for name, value in tensors.items():
            if name.endswith(".scales") or name.endswith(Q8_0_SCALES_SUFFIX):
                continue
            if name.endswith(Q8_0_SUFFIX):  # the q8_0-linears extension
                base = name[: -len(Q8_0_SUFFIX)]
                scales = tensors[base + Q8_0_SCALES_SUFFIX].to(device)
                state[base] = q8_0_dequantize(value.to(device), scales, torch.float32)
            elif name.endswith(".trits_d2"):
                base = name[: -len(".trits_d2")]
                trits = unpack_trits_d2(value.to(device))
                scales = tensors[base + ".scales"].to(device)
                if base.endswith(EXTRA_PLANE_SUFFIX):  # folded below, a plane at a time
                    state[base] = (trits, scales)
                    continue
                state[base] = dequantize_planes(trits, scales)
                del trits
            elif value.is_floating_point():
                state[name] = value.to(device=device, dtype=torch.float32)
            else:
                state[name] = value.to(device=device)
        # The expert-extra-planes extension, checked against the manifest as
        # read_ternary_layer checks it: each slot's planes join its expert.
        slots = state.pop(EXTRA_PLANE_SLOTS, None)
        extra = {
            name[: -len(EXTRA_PLANE_SUFFIX)]: state.pop(name)
            for name in [name for name in state if name.endswith(EXTRA_PLANE_SUFFIX)]
        }
        check_layer_extra_planes(manifest, index, slots, extra)
        for stack, (trits, scales) in extra.items():
            state[stack] = fold_extra_planes(state[stack], trits, scales, slots)
        # lowrank-correction factors stay separate here (f32 copies of the bf16
        # values): the checksums describe W_hat (with any extra planes folded in, as
        # above) and U / V, and the forward folds them in after the extra planes
        # (fold_lowrank_corrections).
        return state

    checksums = {}

    def record_checksums(index: int, state: dict) -> None:
        for name in manifest["layers"][str(index)]:
            if name.endswith(EXTRA_PLANE_SUFFIX):  # folded into its stack's checksum
                continue
            relative = name[len(LAYER_PREFIX.format(index)) :]
            checksums[name] = oracle_checksums(state, relative)

    source = Qwen4LayerSource(config, checkpoint, dtype=torch.float32)
    readers = {index: ShardRowReader(checkpoint, index) for index in ple_layers(config)}
    ngram_modules = {}
    for index in readers:
        layer = source.empty_layer(index)
        ngram = layer.ple.ple_embedding
        buffers = {
            name[len("ple.ple_embedding.") :]: value
            for name, value in stored[index].items()
            if name.startswith("ple.ple_embedding.")
        }
        ngram.load_state_dict(buffers, strict=False, assign=True)
        ngram_modules[index] = ngram

    embed = preserved[LANGUAGE_PREFIX + "embed_tokens.weight"].to(device=device, dtype=torch.float32)
    lm_head = preserved["lm_head.weight"].to(device=device, dtype=torch.float32)
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    mixer_prefix = LANGUAGE_PREFIX + "hyper_connection_mixer."
    mixer.load_state_dict(
        {
            name[len(mixer_prefix) :]: value.to(device=device, dtype=torch.float32)
            for name, value in preserved.items()
            if name.startswith(mixer_prefix)
        },
        assign=True,
    )
    mixer.eval()

    results = [dict(prompt=prompt, prompt_ids=list(ids), steps=[]) for prompt, ids in zip(prompts, sequences)]
    current = [list(ids) for ids in sequences]
    for step in range(args.steps):
        step_started = time.perf_counter()
        ids = [torch.tensor([sequence], dtype=torch.long) for sequence in current]
        runners = [Qwen4ChunkRunner(config, sequence, 1, device) for sequence in ids]
        for index, reader in readers.items():
            rows = torch.cat([ngram_row_ids(ngram_modules[index], sequence).reshape(-1) for sequence in ids])
            source.ngram_rows[index] = reader.embedding(rows)
        hidden = [runner.embed(embed, 0) for runner in runners]
        for index in range(config.num_hidden_layers):
            state = layer_state(index)
            if step == 0:
                # Of the stored planes (extra planes folded in), as the Rust reader sees
                # them, and the low-rank factors beside them.
                record_checksums(index, state)
            # W = unrotate(stored planes, then extra planes) + U V: the rotation is
            # undone first, the corrections act on the unrotated input.
            for name, rotation in read_rotations(ternary, index, manifest).items():
                state[name] = unrotate_chunked(rotation, state[name], device=device)
            fold_lowrank_corrections(state)
            layer = source.load_layer(index, device, state)
            del state
            hidden = [runner.forward_layer(layer, h, 0) for runner, h in zip(runners, hidden)]
            del layer
            gc.collect()
        for number, (h, result) in enumerate(zip(hidden, results)):
            logits = (mixer(h)[0] @ lm_head.T).float()
            logprobs = torch.log_softmax(logits.double(), dim=-1)
            if step == 0:
                result["prefill"] = dict(
                    positions=len(current[number]),
                    note="row t is the next-token distribution after prompt token t",
                    **_topk(logprobs, args.top_k),
                )
            last = logprobs[-1]
            token = int(torch.argmax(logits[-1]))
            result["steps"].append(
                dict(
                    step=step,
                    context_tokens=len(current[number]),
                    greedy_token=token,
                    greedy_logprob=float(last[token]),
                    greedy_text=tokenizer.decode([token]),
                    top=_topk(last[None], args.top_k),
                )
            )
            current[number].append(token)
        log(f"step {step}: {[r['steps'][-1]['greedy_token'] for r in results]} "
            f"({time.perf_counter() - step_started:.1f}s)")
    for result, sequence in zip(results, current):
        result["generated_ids"] = sequence[len(result["prompt_ids"]) :]
        result["generated_text"] = tokenizer.decode(result["generated_ids"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        checkpoint=str(ternary),
        checkpoint_format=manifest["format"],
        planes=manifest.get("planes"),
        planes_by_layer=manifest.get("planes_by_layer"),
        model=str(args.model),
        transformers_reference="transformers commit 6259c23, qwen4_moe modules",
        compute=dict(
            dtype="float32 (weights: exact f32 dequantization; bf16 tensors upcast to f32)",
            tf32=False,
            attention=config._attn_implementation,
            experts="grouped routed expert forward (tritium.torch.gpu_calibration.routed_expert_forward)",
            deltanet="transformers reference PyTorch fallbacks (no fla / causal_conv1d kernels)",
            kv_cache=False,
            greedy="argmax of fp32 logits, first index on ties",
            logprobs="log_softmax in float64 of fp32 logits over the full vocabulary",
        ),
        top_k=args.top_k,
        steps=args.steps,
        tokenizer_special_tokens="add_special_tokens=False (no BOS inserted)",
        results=results,
        dequantized_checksums=checksums,
        seconds=round(time.time() - STARTED, 1),
    )
    (out / "oracle.json").write_text(json.dumps(report, indent=1) + "\n")
    for result in results:
        log(f"{result['prompt']!r} -> {result['generated_text']!r}")


def rank_argument(limit: int):
    """argparse ``type`` of a correction rank in ``0..=limit``: a rank the readers refuse
    fails at parse time, not after the calibration."""

    def parse(text: str) -> int:
        value = int(text)
        if not 0 <= value <= limit:
            raise argparse.ArgumentTypeError(f"rank {value} outside 0..={limit}")
        return value

    return parse


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data")
    p.add_argument("--model", required=True)
    p.add_argument("--perfectblend", required=True, help="directory of Open-PerfectBlend .arrow files")
    p.add_argument("--wikitext", required=True, help="directory with wikitext-{train,test}.arrow")
    p.add_argument("--out", required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--blend-rows", type=int, default=40_000)
    p.add_argument("--calibration-blend", type=int, default=96)
    p.add_argument("--calibration-wiki", type=int, default=48)
    p.add_argument("--eval-wiki", type=int, default=16)
    p.add_argument("--eval-blend", type=int, default=16)
    p.set_defaults(func=prepare_data)

    p = sub.add_parser("ngram-rows")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=ngram_rows)

    p = sub.add_parser("calibrate")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--ngram-rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sequences", type=int, default=None)
    p.add_argument("--chunk", type=int, default=4, help="sequences per streamed chunk")
    p.add_argument("--layers", type=int, default=None, help="calibrate only the first N layers (pilot)")
    p.add_argument("--planes", type=int, default=1, choices=(1, 2, 3))
    p.add_argument("--gptq", action="store_true", help="G128 block GPTQ error feedback")
    p.add_argument("--no-stages", action="store_true", help="capture mixer and MLP in one pass")
    p.add_argument("--expert-prior-tokens", type=float, default=128.0)
    p.add_argument(
        "--layer-planes",
        nargs="+",
        default=None,
        help="per-layer plane counts overriding --planes, e.g. 11-23=3",
    )
    p.add_argument(
        "--rotate",
        action="store_true",
        help="Hadamard incoherence processing: fit W R^T and record R (hadamard-rotation)",
    )
    p.add_argument("--rotation-seed", type=lambda text: int(text, 0), default=RotationPlan.seed)
    p.add_argument(
        "--rotation-mixer-block",
        type=int,
        default=128,
        help="Walsh-Hadamard block of the mixer sites (0 = the input width; wider than 128 "
        "captures full input Grams)",
    )
    p.add_argument(
        "--rotation-mlp-block",
        type=int,
        default=128,
        help="Walsh-Hadamard block of the MLP sites (a power of two dividing 128: the routed "
        "experts share the site and have G128 statistics only)",
    )
    p.add_argument(
        "--rotation-sites",
        nargs="+",
        default=None,
        choices=("mixer_in", "mixer_out", "mlp_in", "mlp_down"),
        help="rotate only these input sites (any subset; the others are fitted unrotated)",
    )
    p.add_argument("--scale-tune", action="store_true", help="frozen-trit Adam tuning of the f16 scales")
    p.add_argument("--scale-tune-steps", type=int, default=300)
    p.add_argument("--scale-tune-lr", type=float, default=2e-3)
    p.add_argument(
        "--lowrank-rank",
        type=rank_argument(LOWRANK_MAX_RANK),
        default=0,
        help=f"rank of the mixer and shared-expert corrections (0: none; at most {LOWRANK_MAX_RANK})",
    )
    p.add_argument(
        "--lowrank-expert-rank",
        type=rank_argument(LOWRANK_MAX_EXPERT_RANK),
        default=0,
        help=f"rank of the routed-expert corrections (0: none; at most {LOWRANK_MAX_EXPERT_RANK}, "
        "~110 MiB of VRAM per unit of rank)",
    )
    p.add_argument("--correction-rows", type=int, default=8192, help="sampled shared-expert input rows")
    p.add_argument(
        "--correction-expert-rows", type=int, default=32768, help="sampled routed hidden rows (with their ids)"
    )
    p.add_argument("--correction-expert-tokens", type=int, default=1024, help="sampled tokens per expert at most")
    p.add_argument(
        "--expert-untied-scales",
        action="store_true",
        help="tune every routed-expert group scale (default: one factor per plane and row)",
    )
    p.add_argument(
        "--no-expert-scale-tune",
        action="store_true",
        help="with --scale-tune, leave the routed experts' scales at their GPTQ values",
    )
    p.add_argument(
        "--reference-device",
        default="cuda",
        help="where the bf16 weights the corrections fit against are held during a stage (cuda or cpu)",
    )
    p.add_argument(
        "--extra-plane-experts",
        nargs="+",
        default=None,
        help="routed experts that get extra planes: a qwen4-expert-usage.py plan JSON "
        "(experts_by_layer) or LAYER:E,E,... specs",
    )
    p.add_argument("--extra-planes", type=int, default=1, choices=(1, 2), help="extra planes per listed expert")
    p.set_defaults(func=calibrate)

    p = sub.add_parser("evaluate")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--ngram-rows", required=True)
    p.add_argument("--ternary", required=True, nargs="+", help="one or more ternary checkpoint dirs")
    p.add_argument("--label", nargs="+", default=None, help="one label per --ternary dir")
    p.add_argument("--report", required=True)
    p.add_argument("--sequences", type=int, default=None)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--ternary-layers", type=int, default=None)
    p.add_argument("--logit-slice", type=int, default=512)
    p.add_argument("--device", default="cuda", help="cuda (the real run) or cpu (tiny test models)")
    p.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="deterministic kernels for the bf16 reference and the ternary streams (bit-reproducible)",
    )
    p.add_argument(
        "--noise-floor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="extra nondeterministic bf16 stream; its KL/top-1/PPL vs the reference is the noise floor",
    )
    p.add_argument(
        "--forced-routing",
        action="store_true",
        help="also report each config as LABEL@forced: expert indices and weights pinned to the reference's",
    )
    p.set_defaults(func=evaluate)

    p = sub.add_parser("oracle")
    p.add_argument("--model", required=True)
    p.add_argument("--ternary", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", nargs="+", default=None)
    p.add_argument("--steps", type=int, default=16, help="greedy steps (the first is the prefill pass)")
    p.add_argument("--top-k", type=int, default=20)
    p.set_defaults(func=oracle)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
