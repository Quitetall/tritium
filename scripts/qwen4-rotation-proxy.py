#!/usr/bin/env python3
"""CPU proxy for Hadamard rotation of the Qwen4 ternary linears (no GPU).

For each weight matrix (a row sample of it) and each of 1, 2 and 3 planes, fit
the G128 multi-plane ternary code with the production fitter
(``gpu_ternary_fit.fit_planes_diagonal``, plus ``gptq_refine_planes`` when the
metric has off-diagonal structure) three ways:

* ``none``: the weight as is (the current recipe);
* ``h128``: ``W R^T`` with ``R = H_128 D`` (block Hadamard over each G128 group);
* ``full``: ``W R^T`` with ``R = H_C D`` over the whole input width ``C``.

and report, in the input basis (``W_hat = Q(W R^T) R``; ``R`` is orthogonal):

* ``rel_fro = ||W - W_hat||_F / ||W||_F`` (per-matrix relative error);
* ``out_rel = sqrt(tr(E S E^T) / tr(W S W^T))`` with ``E = W - W_hat``: the
  output-weighted proxy, ``S`` the input second moment. With ``S = I`` it equals
  ``rel_fro``.

The fitter sees what the pipeline gives it: the diagonal and G128 blocks of
``S`` (or of ``R S R^T`` when rotated).

Subcommands:

* ``synthetic``: Gaussian, outlier-column, heavy-tailed and sparse-spike weights,
  under ``S = I`` and a synthetic outlier-activation ``S``;
* ``capture``: run one bf16 decoder layer of the real checkpoint on CPU over a
  few calibration sequences and save every linear's input second moment
  (full Gram for linears, per-expert G128 blocks pooled with the pipeline's
  shrinkage) -- there are no saved calibration statistics on disk;
* ``real``: sampled rows of real tensors (mixer projections, shared expert,
  routed experts) read on CPU, under ``S = I`` and, for layers with a
  ``capture`` file, the captured ``S``;
* ``table``: Markdown tables from the JSON results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_bench import use_pure_python_tritium  # noqa: E402

use_pure_python_tritium()

from tritium.torch.gpu_ternary_fit import GROUP_SIZE, fit_planes_diagonal, gptq_refine_planes  # noqa: E402
from tritium.torch.qwen4_rotation import HadamardRotation, _blocks_of_full  # noqa: E402

STARTED = time.time()
VARIANTS = ("none", "h128", "full")


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:8.1f}s] {message}", flush=True)


def rotation_for(variant: str, width: int, seed: int) -> Optional[HadamardRotation]:
    if variant == "none":
        return None
    block = GROUP_SIZE if variant == "h128" else width
    return HadamardRotation(width=width, block=block, seed=seed)


def errors(weight: torch.Tensor, hat: torch.Tensor, gram: Optional[torch.Tensor]) -> Dict[str, float]:
    w = weight.double()
    e = w - hat
    rel_fro = float(e.norm() / w.norm())
    if gram is None:
        out_rel = rel_fro
    else:
        num = float(((e @ gram) * e).sum())
        den = float(((w @ gram) * w).sum())
        out_rel = math.sqrt(max(num, 0.0) / den)
    return dict(rel_fro=rel_fro, out_rel=out_rel)


def run_jobs(jobs: List[dict], planes_list, done=frozenset(), on_rows=None) -> List[dict]:
    """Fit every job (``label, weight [R, C], gram or None, metric, seed``) in every variant
    and plane count. The fitter's cost is mostly per call, so jobs of one width and metric
    kind are fitted together: one ``fit_planes_diagonal`` (and, with a Gram, one
    ``gptq_refine_planes``) per (width, metric kind, planes) over all jobs x variants."""

    groups: Dict[tuple, List[dict]] = {}
    for job in jobs:
        groups.setdefault((tuple(job["weight"].shape), job["gram"] is None), []).append(job)
    out = []
    for (shape, identity), members in groups.items():
        columns = shape[1]
        for planes in planes_list:
            todo = [
                job
                for job in members
                if not all((job["label"], job["metric"], planes, v) in done for v in VARIANTS)
            ]
            if not todo:
                continue
            started = time.time()
            weights, diagonals, blocks, rotations = [], [], [], []
            for job in todo:
                for variant in VARIANTS:
                    rotation = rotation_for(variant, columns, job["seed"])
                    w = job["weight"].double()
                    if rotation is not None:
                        w = rotation.rotate_weight(w)
                    weights.append(w.float())
                    rotations.append(rotation)
                    if identity:
                        diagonals.append(torch.ones(columns, dtype=torch.float64))
                    else:
                        gram = job["gram"]
                        if rotation is not None:
                            gram = rotation.transform_second_moment(gram)
                        diagonals.append(torch.diagonal(gram).clone())
                        blocks.append(_blocks_of_full(gram))
                        del gram
            batch = torch.stack(weights)
            fit = fit_planes_diagonal(batch, torch.stack(diagonals), planes=planes, zero_metric="identity")
            if not identity:
                fit, _ = gptq_refine_planes(batch, torch.stack(blocks), fit, damp=0.01, rounds=2)
            hats = fit.dequantize(torch.float64)
            seconds = round((time.time() - started) / len(rotations), 1)
            rows = []
            for index, rotation in enumerate(rotations):
                job = todo[index // len(VARIANTS)]
                hat = hats[index]
                if rotation is not None:
                    hat = rotation.unrotate_weight(hat)
                row = dict(
                    matrix=job["label"],
                    metric=job["metric"],
                    planes=planes,
                    variant=VARIANTS[index % len(VARIANTS)],
                    gptq=not identity,
                    rows=int(shape[0]),
                    cols=int(columns),
                    seconds=seconds,
                    **errors(job["weight"], hat, job["gram"]),
                )
                rows.append(row)
                log(json.dumps(row))
            out += rows
            if on_rows is not None:
                on_rows(rows)
            del batch, fit, hats, weights, diagonals, blocks
    return out


# ---------------------------------------------------------------------------
# Synthetic


def synthetic_weights(family: str, rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    std = 1.0 / math.sqrt(cols)
    w = torch.randn(rows, cols, generator=generator, dtype=torch.float64) * std
    if family == "gaussian":
        pass
    elif family == "outlier_columns":
        # 1% of input channels 10x larger in every row (weights tied to outlier activations).
        picked = torch.randperm(cols, generator=generator)[: max(1, cols // 100)]
        w[:, picked] *= 10.0
    elif family == "heavy_tail":
        # Student-t, 3 degrees of freedom, scaled to the same std.
        normal = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
        chi = torch.distributions.Chi2(torch.tensor(3.0, dtype=torch.float64)).sample((rows, cols))
        w = normal / torch.sqrt(chi / 3.0) * std / math.sqrt(3.0)
    elif family == "sparse_spikes":
        spikes = torch.rand(rows, cols, generator=generator, dtype=torch.float64) < 0.002
        w = torch.where(spikes, w * 25.0, w)
    else:
        raise ValueError(family)
    return w.float()


def synthetic_gram(cols: int, generator: torch.Generator) -> torch.Tensor:
    """An activation second moment with lognormal channel scales, 0.5% massive channels
    (100x variance) and a rank-16 correlated component, normalized to trace ``cols``."""

    scales = torch.exp(torch.randn(cols, generator=generator, dtype=torch.float64) * 0.75)
    massive = torch.randperm(cols, generator=generator)[: max(1, cols // 200)]
    scales[massive] *= 10.0
    tokens = 4 * cols
    x = torch.randn(tokens, cols, generator=generator, dtype=torch.float64) * scales
    low = torch.randn(tokens, 16, generator=generator, dtype=torch.float64) @ (
        torch.randn(16, cols, generator=generator, dtype=torch.float64) * scales * 0.5
    )
    x = x + low
    gram = x.T @ x / tokens
    gram = 0.5 * (gram + gram.T)
    return gram * (cols / float(torch.trace(gram)))


def synthetic(args) -> None:
    torch.set_num_threads(args.threads)
    results = []
    generator = torch.Generator().manual_seed(args.seed)
    gram = synthetic_gram(args.cols, generator)
    jobs = []
    for family in args.families:
        weight = synthetic_weights(family, args.rows, args.cols, generator)
        for metric in args.metrics:
            jobs.append(
                dict(
                    label=f"synthetic/{family}",
                    weight=weight,
                    gram=None if metric == "identity" else gram,
                    metric=metric,
                    seed=args.seed + 17,
                )
            )

    def save(rows):
        results.extend(rows)
        Path(args.out).write_text(json.dumps(dict(kind="synthetic", results=results), indent=1) + "\n")

    run_jobs(jobs, args.planes, on_rows=save)
    log("done")


# ---------------------------------------------------------------------------
# Real tensors


def _open(model: Path):
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name: str, select=None) -> torch.Tensor:
        with safe_open(str(model / index[name]), framework="pt") as handle:
            if select is None:
                return handle.get_tensor(name)
            return handle.get_slice(name)[select]

    return read


def sample_rows(weight: torch.Tensor, rows: int, seed: int) -> torch.Tensor:
    if weight.shape[0] <= rows:
        return weight
    generator = torch.Generator().manual_seed(seed)
    picked = torch.sort(torch.randperm(weight.shape[0], generator=generator)[:rows]).values
    return weight[picked]


REAL_LINEARS = {
    "deltanet": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
    "attention": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj"),
    "shared": ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"),
}


def real(args) -> None:
    torch.set_num_threads(args.threads)
    model = Path(args.model)
    read = _open(model)
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    prefix = "model.language_model.layers.{}."
    captured = {}
    for path in args.stats or []:
        data = torch.load(path, weights_only=True)
        captured[int(data["layer"])] = data
    results = []
    out = Path(args.out)
    existing = json.loads(out.read_text())["results"] if out.exists() and args.resume else []
    done = {(row["matrix"], row["metric"], row["planes"], row["variant"]) for row in existing}
    results = list(existing)
    for layer in args.layers:
        kind = "attention" if text["layer_types"][layer] == "full_attention" else "deltanet"
        jobs = []
        for name in REAL_LINEARS[kind] + REAL_LINEARS["shared"]:
            jobs.append((f"layer{layer}/{name}", prefix.format(layer) + name + ".weight", None, name))
        for expert in args.experts:
            jobs.append(
                (f"layer{layer}/expert{expert}.gate_up", prefix.format(layer) + "mlp.experts.gate_up_proj", expert, "gate_up")
            )
            jobs.append(
                (f"layer{layer}/expert{expert}.down", prefix.format(layer) + "mlp.experts.down_proj", expert, "down")
            )
        stats = captured.get(layer)
        batch = []
        for label, tensor, expert, short in jobs:
            weight = read(tensor) if expert is None else read(tensor, expert)
            weight = sample_rows(weight.float(), args.rows, zlib.crc32(label.encode()))
            gram = None
            if stats is not None:
                key = short.split(".")[-1] if expert is None else f"expert{expert}.{short}"
                gram = stats["grams"].get(key)
            if gram is None or args.metric_mode == "both":
                batch.append(dict(label=label, weight=weight, gram=None, metric="identity", seed=args.seed + layer))
            if gram is not None:
                batch.append(
                    dict(label=label, weight=weight, gram=gram.double(), metric="captured", seed=args.seed + layer)
                )

        def save(rows):
            results.extend(rows)
            out.write_text(json.dumps(dict(kind="real", results=results), indent=1) + "\n")

        run_jobs(batch, args.planes, done=done, on_rows=save)
        del batch
    log("done")


# ---------------------------------------------------------------------------
# Capture (one bf16 layer on CPU)


def capture(args) -> None:
    """Second moments of every ternary linear's input in layer ``--layer`` (bf16 forward on CPU,
    layers ``0..layer-1`` run first to produce its input)."""

    from tritium.torch.gpu_calibration import SharedInputCapture, capture_routed_experts
    from tritium.torch.gpu_ternary_fit import shrink_expert_statistics
    from tritium.torch.qwen4_ptq import (
        LANGUAGE_PREFIX,
        Qwen4ChunkRunner,
        Qwen4LayerSource,
        SafetensorsCheckpoint,
        load_text_config,
        ternary_linear_filter,
    )

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"][: args.sequences, : args.length].long()
    runner = Qwen4ChunkRunner(config, ids, args.chunk, device)
    ngram_rows = {}
    if args.ngram_rows:
        from tritium.torch.qwen4_ptq import CompactRowEmbedding

        saved = torch.load(args.ngram_rows, weights_only=True)
        ngram_rows = {
            index: CompactRowEmbedding(value["row_ids"], value["rows"])
            for index, value in saved.items()
            if index <= args.layer
        }
        del saved
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=ngram_rows)
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    hidden = [runner.embed(embed, chunk) for chunk in range(runner.chunks)]
    del embed
    for index in range(args.layer + 1):
        log(f"loading layer {index}")
        layer = source.load_layer(index, device)
        if index < args.layer:
            hidden = [runner.forward_layer(layer, h, c) for c, h in enumerate(hidden)]
            del layer
            continue
        named = dict(layer.named_modules())
        linears = [name for name, module in named.items() if ternary_linear_filter(name, module)]
        with SharedInputCapture(layer, modules=linears, device=device, full=True, block=True,
                                compute_dtype=torch.float64) as shared, capture_routed_experts(
            named["mlp.experts"], device=device, block=True, compute_dtype=torch.float64
        ) as experts:
            with torch.no_grad():
                for c, h in enumerate(hidden):
                    runner.forward_layer(layer, h, c)
                    shared.end_batch()
                    log(f"chunk {c + 1}/{len(hidden)}")
        grams = {}
        for site in shared.sites:
            gram = site.statistics.full_gram()
            for name in site.modules:
                grams[name.split(".")[-1]] = gram
        for parameter, stats in (("gate_up", experts.gate_up), ("down", experts.down)):
            blocks = shrink_expert_statistics(stats.block_sum, stats.counts, prior_tokens=128.0)
            for expert in args.experts:
                # Only the G128 blocks exist per expert: the Gram is their block diagonal.
                gram = torch.block_diag(*blocks[expert])
                grams[f"expert{expert}.{parameter}"] = gram
        torch.save(
            dict(
                layer=args.layer,
                tokens=int(ids.numel()),
                note="full Gram for linears; block-diagonal (G128) per-expert Gram, shrunk toward the "
                "layer's pooled routed tokens (128 pseudo-tokens), for routed experts",
                counts=experts.gate_up.counts.tolist(),
                grams=grams,
            ),
            args.out,
        )
        log(f"saved {sorted(grams)} to {args.out}")
        if args.summary:
            summary = input_variance_summary(args.layer, int(ids.numel()), shared.sites, experts)
            Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
            log(f"input variance spread written to {args.summary}")


def _spread(diagonal: torch.Tensor) -> Dict[str, object]:
    """Max, median and max/median of one input's per-channel second moments ``E[x_i^2]``."""

    d = diagonal.double().flatten()
    median = float(d.median())
    return dict(
        width=int(d.numel()),
        max=float(d.max()),
        median=median,
        max_over_median=float(d.max()) / median if median > 0 else None,
    )


def input_variance_summary(layer: int, tokens: int, sites, experts) -> dict:
    """The outlier statistic quoted in the rotation doc: per input site, the max/median of
    the diagonal of ``S = E[x x^T]`` (routed experts: pooled over all routed tokens)."""

    out = {}
    for site in sites:
        entry = _spread(site.statistics.full_gram().diagonal())
        entry["modules"] = list(site.modules)
        out[site.modules[0]] = entry
    for parameter, stats in (("gate_up_proj", experts.gate_up), ("down_proj", experts.down)):
        total = float(stats.counts.sum())
        pooled = torch.diagonal(stats.block_sum.sum(dim=0), dim1=-2, dim2=-1).reshape(-1) / max(total, 1.0)
        entry = _spread(pooled)
        entry["modules"] = [f"mlp.experts.{parameter} (pooled over routed tokens)"]
        out[f"mlp.experts.{parameter}"] = entry
    return dict(
        kind="input-variance",
        layer=layer,
        tokens=tokens,
        statistic="max / median over input channels of E[x_i^2] (the diagonal of the captured S)",
        sites=out,
    )


# ---------------------------------------------------------------------------
# Table


def table(args) -> None:
    rows = []
    for path in args.results:
        rows += json.loads(Path(path).read_text())["results"]
    key = lambda row: (row["matrix"], row["metric"], row["planes"])  # noqa: E731
    grouped: Dict[tuple, Dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(key(row), {})[row["variant"]] = row
    print("| matrix | S | P | rel_fro none | h128 | full | out_rel none | h128 | full | best gain (out) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (matrix, metric, planes), by in sorted(grouped.items()):
        if not all(v in by for v in VARIANTS):
            continue
        fro = [by[v]["rel_fro"] for v in VARIANTS]
        out = [by[v]["out_rel"] for v in VARIANTS]
        best = min(out[1:])
        print(
            f"| {matrix} | {metric} | {planes} | "
            + " | ".join(f"{value:.4f}" for value in fro)
            + " | "
            + " | ".join(f"{value:.4f}" for value in out)
            + f" | {100 * (1 - best / out[0]):+.1f}% |"
        )
    # Summary: geometric-mean ratio of out_rel (rotated / none) per variant, planes and family.
    print()
    print("| family | S | P | n | geomean out_rel ratio h128/none | full/none |")
    print("|---|---|---|---|---|---|")
    summary: Dict[tuple, List[tuple]] = {}
    for (matrix, metric, planes), by in grouped.items():
        if not all(v in by for v in VARIANTS):
            continue
        family = matrix.split("/")[0] if matrix.startswith("synthetic") else _family(matrix)
        summary.setdefault((family, metric, planes), []).append(
            (by["h128"]["out_rel"] / by["none"]["out_rel"], by["full"]["out_rel"] / by["none"]["out_rel"])
        )
    for (family, metric, planes), ratios in sorted(summary.items()):
        g = [math.exp(sum(math.log(r[i]) for r in ratios) / len(ratios)) for i in (0, 1)]
        print(f"| {family} | {metric} | {planes} | {len(ratios)} | {g[0]:.3f} | {g[1]:.3f} |")


def _family(matrix: str) -> str:
    name = matrix.split("/", 1)[1]
    if name.startswith("expert"):
        return "routed experts"
    if "shared_expert" in name:
        return "shared expert"
    return "mixer"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("synthetic")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--cols", type=int, default=2048)
    p.add_argument("--planes", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--families", nargs="+", default=["gaussian", "outlier_columns", "heavy_tail", "sparse_spikes"])
    p.add_argument("--metrics", nargs="+", default=["identity", "synthetic"])
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--threads", type=int, default=12)
    p.set_defaults(func=synthetic)
    p = sub.add_parser("real")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 3, 21])
    p.add_argument("--experts", type=int, nargs="+", default=[0, 101, 202])
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--planes", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--stats", nargs="*", default=None, help="capture files (per layer)")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--metric-mode",
        choices=("auto", "both"),
        default="auto",
        help="auto: the captured S where a --stats file has it, else identity; both: also identity",
    )
    p.set_defaults(func=real)
    p = sub.add_parser("capture")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--sequences", type=int, default=2)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--experts", type=int, nargs="+", default=[0, 101, 202])
    p.add_argument("--ngram-rows", default=None, help="qwen4-ptq.py ngram-rows output (layers past the PLE layer)")
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None, help="also write the per-site input-variance spread (JSON)")
    p.add_argument("--threads", type=int, default=12)
    p.set_defaults(func=capture)
    p = sub.add_parser("table")
    p.add_argument("results", nargs="+")
    p.set_defaults(func=table)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
