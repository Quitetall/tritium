#!/usr/bin/env python3
"""Routed-expert usage of Qwen4-35B-A3B, and a third-plane budget built on it.

Subcommands:

* ``collect`` (GPU): stream the bf16 model layer by layer over prepared token
  sequences (the ``qwen4-ptq.py`` data, e.g. ``calibration.pt`` / ``evaluation.pt``)
  and count, per layer and expert, how many tokens the router sends there (top-k
  hits) and the routing weight mass they carry. ``--ternary DIR`` adds one stream
  per ternary checkpoint (its own routing on its own hidden states, as
  ``qwen4-ptq.py evaluate`` streams them). Writes JSON:
  ``{label: {counts: [L][E], mass: [L][E], tokens}}`` plus skew metrics.
* ``plan`` (CPU): from a usage JSON (or ``--uniform``) and a byte budget, pick
  the (layer, expert) pairs that get a third ternary plane, by routed traffic
  (each costs the same: one extra B3 plane of gate_up + down in the ragged
  resident stack, 688,128 bytes), and report the traffic-weighted coverage, per
  layer. ``--top-per-layer N`` instead takes each layer's N most-routed experts.
  ``--manifest`` skips layers already at 3 planes. The output's
  ``experts_by_layer`` is what ``qwen4-ptq.py calibrate --extra-plane-experts``
  reads (the ``expert-extra-planes`` extension,
  ``docs/research/qwen4-expert-extra-planes-2026-12-09.md``).

The calibration run stores only per-layer min/median routed-token counts
(``calibration-summary.json``), not per-expert counts, so ``collect`` has to run
once before a usage-driven plan exists. Example::

    PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python D=/mnt/4tb/tmp/tritium-qwen4-ptq/data
    $PY scripts/qwen4-expert-usage.py collect --model /mnt/2tb/models/qwen4-35b-a3b \\
        --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --sequences 64 \\
        --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq --out usage.json
    $PY scripts/qwen4-expert-usage.py plan usage.json --budget-gib 3.0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import sys
import time
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1] / "crates" / "tritium-py" / "python" / "tritium"
for _name, _path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        _module.__path__ = [str(_path)]
        sys.modules[_name] = _module

#: Resident bytes of one B3 plane-tile (256 coefficients): 52 payload bytes and
#: two f16 scales. An extra plane in the ragged expert stack adds exactly this per
#: tile; the allocation map and rank prefixes are per tile, so they do not grow.
B3_PLANE_TILE_BYTES = 56


def extra_plane_bytes(hidden: int = 2048, inter: int = 512, planes: int = 1) -> int:
    """Resident bytes of ``planes`` extra planes on one routed expert (gate_up
    ``[2I, H]`` + down ``[H, I]``) in the ragged stack."""

    tiles = 2 * inter * (hidden // 256) + hidden * (inter // 256)
    return planes * tiles * B3_PLANE_TILE_BYTES


#: One extra plane on one routed expert of Qwen4-35B-A3B (gate_up [1024, 2048] +
#: down [2048, 512]): 12,288 plane-tiles. (The 691,384 of the earlier plan priced
#: a separate tensor with its own allocation map.)
THIRD_PLANE_BYTES = extra_plane_bytes()
STARTED = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:9.1f}s] {message}", flush=True)


def skew(counts) -> dict:
    """Skew metrics of one layer's per-expert counts."""

    total = sum(counts)
    experts = len(counts)
    if total == 0:
        return dict(total=0)
    ordered = sorted(counts, reverse=True)
    cumulative = []
    running = 0
    for value in ordered:
        running += value
        cumulative.append(running / total)
    probabilities = [value / total for value in counts if value]
    entropy = -sum(p * math.log(p) for p in probabilities)
    # Gini of the per-expert share (0 = uniform, -> 1 = one expert takes all).
    ascending = ordered[::-1]
    gini = sum((2 * (i + 1) - experts - 1) * value for i, value in enumerate(ascending)) / (experts * total)
    return dict(
        total=total,
        max_over_mean=ordered[0] * experts / total,
        min_over_mean=ordered[-1] * experts / total,
        unrouted=sum(1 for value in counts if value == 0),
        gini=gini,
        normalized_entropy=entropy / math.log(experts),
        experts_for_50_percent=next(i + 1 for i, share in enumerate(cumulative) if share >= 0.5),
        experts_for_80_percent=next(i + 1 for i, share in enumerate(cumulative) if share >= 0.8),
        experts_for_90_percent=next(i + 1 for i, share in enumerate(cumulative) if share >= 0.9),
        top_coverage={str(n): cumulative[n - 1] for n in (8, 16, 32, 64, 128) if n <= experts},
    )


def collect(args) -> None:
    import torch

    from tritium.torch.qwen4_ptq import (
        LANGUAGE_PREFIX,
        Qwen4ChunkRunner,
        Qwen4LayerSource,
        SafetensorsCheckpoint,
        load_text_config,
    )
    from tritium.torch.qwen4_rotation import dequantized_layer

    if args.deterministic:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"][: args.sequences].long()
    runner = Qwen4ChunkRunner(config, ids, args.chunk, device)
    saved = torch.load(args.ngram_rows, weights_only=True)
    from tritium.torch.qwen4_ptq import CompactRowEmbedding

    ngram_rows = {index: CompactRowEmbedding(value["row_ids"], value["rows"]) for index, value in saved.items()}
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=ngram_rows)
    directories = [Path(path) for path in args.ternary]
    labels = ["bf16"] + [path.name for path in directories]
    experts = config.num_experts
    counts = {label: [] for label in labels}
    mass = {label: [] for label in labels}
    log(f"tokens {ids.numel()} ({tuple(ids.shape)}), streams {labels}")

    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    streams = {label: [runner.embed(embed, c) for c in range(runner.chunks)] for label in labels}
    del embed
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(source.layer_state, 0)
    for index in range(config.num_hidden_layers):
        started = time.perf_counter()
        state = future.result()
        if index + 1 < config.num_hidden_layers:
            future = executor.submit(source.layer_state, index + 1)
        layer = source.load_layer(index, device, state)
        del state
        gate = layer.mlp.gate
        original = gate.forward
        tally = {}

        def counting(hidden_states, _original=original, _tally=tally):
            logits, scores, idx = _original(hidden_states)
            flat = idx.reshape(-1)
            _tally["counts"] += torch.bincount(flat, minlength=experts).to(torch.int64)
            _tally["mass"] += torch.zeros(experts, dtype=torch.float64, device=flat.device).index_add_(
                0, flat, scores.reshape(-1).double()
            )
            return logits, scores, idx

        gate.forward = counting
        parameters = dict(layer.named_parameters())
        for label, directory in zip(labels, [None] + directories):
            if directory is not None:
                # Folds hadamard-rotation tensors back to W (and refuses what it cannot read).
                dense = dequantized_layer(directory, index, device=device)
                for name, value in dense.items():
                    parameters[name].data.copy_(value.to(device))
                del dense
            tally["counts"] = torch.zeros(experts, dtype=torch.int64, device=device)
            tally["mass"] = torch.zeros(experts, dtype=torch.float64, device=device)
            with torch.no_grad():
                streams[label] = [runner.forward_layer(layer, h, c) for c, h in enumerate(streams[label])]
            counts[label].append(tally["counts"].cpu().tolist())
            mass[label].append(tally["mass"].cpu().tolist())
        gate.forward = original
        log(json.dumps(dict(layer=index, seconds=round(time.perf_counter() - started, 1),
                            skew={label: skew(counts[label][-1]) for label in labels})))
        del layer, parameters
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    executor.shutdown()
    report = dict(
        model=str(args.model),
        tokens_file=str(args.tokens),
        tokens=int(ids.numel()),
        top_k=config.num_experts_per_tok,
        experts=experts,
        deterministic=bool(args.deterministic),
        streams={
            label: dict(
                counts=counts[label],
                mass=mass[label],
                skew=[skew(row) for row in counts[label]],
            )
            for label in labels
        },
        seconds=round(time.time() - STARTED, 1),
    )
    Path(args.out).write_text(json.dumps(report) + "\n")
    log(f"wrote {args.out}")


def plan(args) -> None:
    if args.uniform:
        layers, experts = args.uniform
        counts = [[1] * experts for _ in range(layers)]
        source = f"uniform {layers}x{experts}"
    else:
        report = json.loads(Path(args.usage).read_text())
        stream = report["streams"][args.stream]
        counts = stream["counts"]
        source = f"{args.usage} [{args.stream}]"
    layers = len(counts)
    experts = len(counts[0])
    # Layers whose stack already has 3 planes cannot take an extra one.
    eligible = [True] * layers
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        by_layer = manifest.get("planes_by_layer") or [manifest["planes"]] * layers
        eligible = [int(planes) + args.extra_planes <= 3 for planes in by_layer[:layers]]
        eligible += [True] * (layers - len(eligible))
    plane_bytes = args.plane_bytes * args.extra_planes
    if args.top_per_layer is not None:
        budget = None
        slots = None
    else:
        budget = int(args.budget_gib * 2**30) if args.budget_gib is not None else args.budget_bytes
        slots = budget // plane_bytes
    totals = [sum(row) for row in counts]
    # Every layer carries the same routed traffic (tokens x top_k), so each
    # (layer, expert)'s share of all routed traffic is its count / grand total; a
    # third plane cuts that expert's weight error ~7x, so traffic share is the
    # first-order benefit per (equal) byte. `--layer-weight` scales layers (e.g.
    # by measured sensitivity) when known.
    weights = [1.0] * layers
    if args.layer_weights:
        weights = json.loads(Path(args.layer_weights).read_text())
    grand = sum(weight * total for weight, total in zip(weights, totals))
    pairs = sorted(
        (
            (weights[layer] * counts[layer][expert] / grand, layer, expert)
            for layer in range(layers)
            if eligible[layer]
            for expert in range(experts)
        ),
        reverse=True,
    )
    if args.top_per_layer is not None:
        # Each eligible layer's N most-routed experts (ties to the lower expert id).
        chosen = []
        for layer in range(layers):
            if eligible[layer]:
                ranked = sorted(range(experts), key=lambda expert: (-counts[layer][expert], expert))
                chosen.extend(
                    (weights[layer] * counts[layer][expert] / grand, layer, expert)
                    for expert in ranked[: args.top_per_layer]
                )
    else:
        chosen = pairs[: min(slots, len(pairs))]
    coverage = sum(share for share, _, _ in chosen)
    per_layer = [0] * layers
    per_layer_share = [0.0] * layers
    for share, layer, expert in chosen:
        per_layer[layer] += 1
        per_layer_share[layer] += share
    experts_by_layer = [sorted(expert for _, l, expert in chosen if l == layer) for layer in range(layers)]
    result = dict(
        source=source,
        budget_bytes=budget,
        top_per_layer=args.top_per_layer,
        plane_bytes=args.plane_bytes,
        extra_planes=args.extra_planes,
        resident_bytes=len(chosen) * plane_bytes,
        resident_gib=len(chosen) * plane_bytes / 2**30,
        ineligible_layers=[layer for layer in range(layers) if not eligible[layer]],
        experts_with_third_plane=len(chosen),
        of=layers * experts,
        traffic_weighted_coverage=coverage,
        per_layer_experts=per_layer,
        per_layer_coverage=[share / (weights[layer] * totals[layer] / grand) if totals[layer] else 0.0 for layer, share in enumerate(per_layer_share)],
        chosen={str(layer): experts_by_layer[layer] for layer in range(layers)},
        experts_by_layer=experts_by_layer,
        pairs=[[layer, expert] for layer in range(layers) for expert in experts_by_layer[layer]],
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in ("chosen", "experts_by_layer", "pairs")},
            indent=1,
        )
    )
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="count routed tokens per expert (GPU)")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--ngram-rows", required=True)
    p.add_argument("--sequences", type=int, default=64)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--ternary", action="append", default=[])
    p.add_argument("--device", default="cuda")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--nondeterministic", dest="deterministic", action="store_false")
    p.add_argument("--out", required=True)
    p = sub.add_parser("plan", help="choose third-plane experts under a byte budget (CPU)")
    p.add_argument("usage", nargs="?")
    p.add_argument("--stream", default="bf16")
    p.add_argument("--uniform", type=int, nargs=2, metavar=("LAYERS", "EXPERTS"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--budget-gib", type=float)
    group.add_argument("--budget-bytes", type=int)
    group.add_argument("--top-per-layer", type=int, help="each layer's N most-routed experts, no budget")
    p.add_argument("--plane-bytes", type=int, default=THIRD_PLANE_BYTES, help="resident bytes of one extra plane")
    p.add_argument("--extra-planes", type=int, default=1, choices=(1, 2))
    p.add_argument("--manifest", help="ternary manifest: skip layers whose planes + extra exceed 3")
    p.add_argument("--layer-weights", help="JSON list of per-layer weights")
    p.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(args)
    else:
        if not args.uniform and not args.usage:
            parser.error("plan needs a usage JSON or --uniform")
        plan(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
