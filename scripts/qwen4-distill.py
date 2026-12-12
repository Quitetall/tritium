#!/usr/bin/env python3
"""Block-wise distillation of the Qwen4-35B-A3B ternary checkpoint on one GPU.

Subcommands (all paths explicit):

* ``run``: distill decoder layers ``--layers FIRST-LAST`` of a ternary checkpoint
  (``--start``) against the bf16 model, one layer at a time, and write the result as a
  format-v2 checkpoint (``--out``) layer by layer. Layers before ``FIRST`` run as bf16.
  Streams live in ``--work`` (NVMe; 16 KiB per token per stream); ``progress.json``
  there makes the run resumable per layer: rerun the same command to continue.
* ``subset``: a view of a checkpoint restricted to a layer range (symlinked layer
  files and a filtered manifest), so ``qwen4-ptq.py evaluate`` compares a partial
  distilled checkpoint with its matched baseline on the same layers.
* ``estimate``: steps and disk of a run without running it.

See ``docs/research/qwen4-blockwise-distill-2026-12-09.md`` and
``crates/tritium-py/python/tritium/torch/qwen4_distill.py``.
"""

from __future__ import annotations

import os

# Before CUDA initializes: deterministic cuBLAS under torch.use_deterministic_algorithms.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG") or ":4096:8"

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_bench import use_pure_python_tritium  # noqa: E402

use_pure_python_tritium()

from tritium.torch.qwen4_distill import (  # noqa: E402
    BlockwiseDistiller,
    DistillOptions,
    LossWeights,
    TRAINABLE_GROUPS,
    EXPERT_GROUPS,
    estimate,
    held_out_split,
    parse_groups,
    parse_layer_range,
    read_manifest,
)
from tritium.torch.qwen4_ptq import (  # noqa: E402
    CompactRowEmbedding,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    load_text_config,
)

STARTED = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:9.1f}s] {message}", flush=True)


def load_ngram_rows(path: str):
    saved = torch.load(path, weights_only=True)
    return {index: CompactRowEmbedding(value["row_ids"], value["rows"]) for index, value in saved.items()}


def options_from(args) -> DistillOptions:
    return DistillOptions(
        train=parse_groups(args.train),
        epochs=args.epochs,
        batch_sequences=args.batch_sequences,
        micro_sequences=args.micro_sequences,
        lr_scales=args.lr_scales,
        lr_latents=args.lr_latents,
        lr_lowrank=args.lr_lowrank,
        lr_dense=args.lr_dense,
        final_lr=args.final_lr,
        reassign_every=args.reassign_every,
        lowrank_rank=args.lowrank_rank,
        lowrank_init=args.lowrank_init,
        loss=LossWeights(
            alpha=args.alpha,
            route_kl=args.route_kl,
            route_margin=args.route_margin,
            route_weight=args.route_weight,
            route_delta=args.route_delta,
        ),
        grad_clip=args.grad_clip,
        latent_moments=args.latent_moments,
        accept_on_held_out=not args.no_accept,
        checkpoint_mixer=not args.no_checkpoint_mixer,
        seed=args.seed,
        expert_chunk=args.expert_chunk,
    )


def sequences(args):
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"].long()
    if args.sequences is not None:
        ids = ids[: args.sequences]
    train, held = held_out_split(ids.shape[0], args.held_out)
    if len(train) % args.micro_sequences:
        drop = len(train) % args.micro_sequences
        log(f"dropping the last {drop} training sequences (not a multiple of --micro-sequences)")
        train = train[: len(train) - drop]
    return ids, train, held


def disk_check(work: Path, needed: int, limit: float) -> None:
    """Refuse a run whose streams would push the work filesystem past ``limit`` used."""

    probe = work if work.exists() else work.parent
    while not probe.exists():
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    after = (usage.used + needed) / (usage.used + usage.free)  # as df reports Use%
    log(f"work filesystem: {usage.free / 2**30:.0f} GiB free, peak streams ~{needed / 2**30:.0f} GiB, "
        f"{after:.1%} used at the peak")
    if after > limit:
        raise SystemExit(f"the streams would fill {probe} past {limit:.0%} ({after:.1%}); use a smaller --sequences "
                         "or another --work, or raise --disk-limit")


def run(args) -> None:
    options = options_from(args)
    device = torch.device(args.device)
    config = load_text_config(args.model)
    layers = parse_layer_range(args.layers, config.num_hidden_layers)
    ids, train, held = sequences(args)
    ordered = torch.cat([ids[train], ids[held]])
    tokens = ordered.numel()
    plan = estimate(tokens, layers[1] - layers[0] + 1, options, length=ordered.shape[1],
                    width=config.hc_count * config.hidden_size, experts=config.num_experts)
    log(f"sequences: {len(train)} training + {len(held)} held-out x {ordered.shape[1]} tokens; layers {layers}; "
        f"options {json.dumps(options.describe())}; plan {plan}")
    if args.dry_run:
        return
    work = Path(args.work)
    if not (work / "progress.json").exists():
        disk_check(work, int(plan["peak_work_gib"] * 2**30), args.disk_limit)
    torch.manual_seed(options.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    checkpoint = SafetensorsCheckpoint(args.model)
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=load_ngram_rows(args.ngram_rows))
    runner = Qwen4ChunkRunner(config, ordered, args.micro_sequences, device)
    distiller = BlockwiseDistiller(
        config=config,
        source=source,
        runner=runner,
        train_sequences=len(train),
        held_sequences=len(held),
        start=args.start,
        out=args.out,
        work=work,
        layers=layers,
        options=options,
        device=device,
        run_deterministic=not args.no_deterministic,
        identity=dict(model=str(args.model), tokens=str(args.tokens), sequences=args.sequences, held_out=args.held_out,
                      held_indices=held),
        stop_after=args.stop_after,
        keep_streams=args.keep_streams,
        log=log,
    )
    records = distiller.run()
    summary = [
        dict(layer=r["layer"], accepted=r["accepted"],
             before=r["held_out_before"]["stream_relative_error"], after=r["held_out_after"]["stream_relative_error"],
             local_before=r["held_out_before"]["local_update_relative_error"],
             local_after=r["held_out_after"]["local_update_relative_error"])
        for r in records
    ]
    log(f"held-out stream / local update relative error by layer: {json.dumps(summary)}")


def subset(args) -> None:
    """A symlinked view of ``--checkpoint`` with only ``--layers`` (for ``qwen4-ptq.py evaluate``)."""

    source = Path(args.checkpoint).resolve()
    manifest = read_manifest(source)
    total = len(manifest.get("planes_by_layer") or []) or 40
    first, last = parse_layer_range(args.layers, total)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    for index in range(first, last + 1):
        name = f"layer-{index:02d}.safetensors"
        if not (source / name).exists():
            raise SystemExit(f"{source} has no {name}")
        (out / name).symlink_to(source / name)
    manifest["layers"] = {key: value for key, value in (manifest.get("layers") or {}).items() if first <= int(key) <= last}
    manifest["layers_written"] = last - first + 1
    manifest["subset_of"] = dict(checkpoint=str(source), layers=f"{first}-{last}")
    if "distilled_dense" in manifest:
        prefixes = tuple(f"model.language_model.layers.{i}." for i in range(first, last + 1))
        manifest["distilled_dense"] = [name for name in manifest["distilled_dense"] if name.startswith(prefixes)]
    (out / "tritium-ternary.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"wrote {out}: layers {first}-{last} of {source}")


def estimate_command(args) -> None:
    options = options_from(args)
    config = load_text_config(args.model)
    first, last = parse_layer_range(args.layers, config.num_hidden_layers)
    tokens = args.sequences * args.length
    print(json.dumps(estimate(tokens, last - first + 1, options, length=args.length,
                              width=config.hc_count * config.hidden_size, experts=config.num_experts), indent=1))


def add_training_arguments(p) -> None:
    groups = ", ".join(list(EXPERT_GROUPS) + list(TRAINABLE_GROUPS))
    p.add_argument("--train", default="scales,latents,router",
                   help=f"comma-separated trainable groups: {groups}")
    p.add_argument("--layers", required=True, help="FIRST-LAST decoder layers to distill (earlier layers run bf16)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-sequences", type=int, default=2, help="sequences per optimizer step")
    p.add_argument("--micro-sequences", type=int, default=1, help="sequences per forward/backward")
    p.add_argument("--lr-scales", type=float, default=1e-4)
    p.add_argument("--lr-latents", type=float, default=2e-5)
    p.add_argument("--lr-lowrank", type=float, default=1e-4)
    p.add_argument("--lr-dense", type=float, default=2e-5, help="router, norms, hyper-connections")
    p.add_argument("--final-lr", type=float, default=0.1, help="cosine floor, as a fraction of each learning rate")
    p.add_argument("--reassign-every", type=int, default=16, help="steps between STE re-ternarizations")
    p.add_argument("--lowrank-rank", type=int, default=0)
    p.add_argument("--lowrank-init", default="lqer", choices=("lqer", "zero", "checkpoint"))
    p.add_argument("--alpha", type=float, default=0.0, help="weight of the local target f_T(X_S)")
    p.add_argument("--route-kl", type=float, default=0.0, help="router-softmax KL weight")
    p.add_argument("--route-margin", type=float, default=0.0, help="top-k margin hinge weight")
    p.add_argument("--route-weight", type=float, default=0.0, help="top-k weight MSE weight")
    p.add_argument("--route-delta", type=float, default=0.0625, help="teacher margin above which tokens are hinged")
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--latent-moments", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--no-accept", action="store_true", help="keep a trained layer even if held-out loss got worse")
    p.add_argument("--no-checkpoint-mixer", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expert-chunk", type=int, default=16, help="experts per chunk in the element-wise passes")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run")
    p.add_argument("--model", required=True, help="bf16 Hugging Face checkpoint (the teacher)")
    p.add_argument("--start", required=True, help="ternary checkpoint the student starts from")
    p.add_argument("--tokens", required=True, help="calibration tokens (.pt with input_ids)")
    p.add_argument("--ngram-rows", required=True, help="PLE n-gram rows of those tokens")
    p.add_argument("--out", required=True, help="output checkpoint directory")
    p.add_argument("--work", required=True, help="stream / progress directory (NVMe)")
    p.add_argument("--sequences", type=int, default=None)
    p.add_argument("--held-out", type=int, default=8, help="sequences held out for the per-layer before/after log")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--stop-after", type=int, default=None, help="stop after this layer (resume later)")
    p.add_argument("--keep-streams", action="store_true")
    p.add_argument("--disk-limit", type=float, default=0.90, help="refuse to fill the work filesystem past this")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    add_training_arguments(p)
    p.set_defaults(func=run)

    p = sub.add_parser("subset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=subset)

    p = sub.add_parser("estimate")
    p.add_argument("--model", required=True)
    p.add_argument("--sequences", type=int, required=True)
    p.add_argument("--length", type=int, default=2048)
    add_training_arguments(p)
    p.set_defaults(func=estimate_command)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
