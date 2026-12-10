#!/usr/bin/env python3
"""Exact device bytes of the resident Qwen4 executor for a checkpoint (CPU only, no CUDA).

Mirrors every allocation of ``CudaBackend::build_qwen4_resident``
(``crates/tritium-cuda/src/cuda/backend/qwen4_resident.rs``) and of the loader
(``Qwen4TernaryResident::load``): resident SALT V2 B3 ternary tensors (uniform
ledger: per 256-weight tile and plane 52 payload bytes and 4 scale bytes, a 2-bit
allocation-map code per tile, a 4-byte rank prefix per 256 tiles), Q8_0 tensors
(1 byte per weight + an f16 per 32), bf16 and f32 parameters, the decode and
batched-prefill activation buffers, the KV caches and the DeltaNet / PLE states.
The CUDA context, loaded modules and allocator rounding are not included: measure
them once on the GPU (the oracle test prints the pool delta of a real load).

Ternary tensors are read from the checkpoint manifest (``planes`` /
``planes_by_layer``); Q8_0 ones from ``q8_0_linears`` (the ``q8_0-linears``
extension). ``--what-if-q8`` prices the Q8_0 variant of a plain checkpoint,
``--layer-planes 24-39=3`` overrides plane counts per layer (as ``qwen4-ptq.py
calibrate --layer-planes`` would write them), and ``--third-plane-experts N`` adds
one plane to N individual routed experts.

Expert extra planes (the ``expert-extra-planes`` extension,
``docs/research/qwen4-expert-extra-planes-2026-12-09.md``) are priced exactly: the
loader merges them into the layer's ragged expert stack, so each extra plane of an
expert adds 56 bytes per 256-weight tile (payload + scales) and nothing to the
allocation map or rank prefixes. The experts come from the manifest's
``expert_extra_planes``, a ``qwen4-expert-usage.py plan`` JSON (``--expert-plan``),
or ``--extra-plane-top N`` (N experts in every layer that can take them);
``--sweep-top N ...`` prints the total and headroom for several N.

Low-rank corrections (the ``lowrank-correction`` extension, ``y = W_hat x + U (V x)``,
bf16 ``U [rows, r]`` / ``V [r, cols]``) are priced from the manifest's
``lowrank_correction`` ranks, or as a what-if with ``--lowrank-rank R`` (mixer
projections and the shared expert; a Q8_0 linear carries none) and
``--lowrank-expert-rank R`` (every routed expert), plus the executor's ``t = V x``
scratch (decode and one prefill chunk).

Example::

    python scripts/qwen4-resident-budget.py /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq --what-if-q8 --json out.json
    python scripts/qwen4-resident-budget.py /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers \
        --sweep-top 0 8 16 32 64 128 256
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TILE = 256
B3_TILE_PAYLOAD = 52
B3_TILE_SCALES = 4
RANK_STRIDE_TILES = 256
RANK_PREFIX_BYTES = 4
Q8_BLOCK = 32
STREAM_ROWS_MAX = 8
PREFILL_CHUNK = 256
DESCRIPTOR_BYTES = 8 * 8
ARGMAX_BLOCKS = 128
MIXER_LINEARS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
SHARED_LINEARS = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")


def b3_bytes(rows: int, cols: int, planes: int) -> int:
    """``upload_salt_v2_b3_uniform``: payload + scales + allocation map + rank prefixes."""

    if cols % TILE:
        raise ValueError(f"{rows}x{cols} is not whole 256-column tiles")
    tiles = rows * cols // TILE
    payload = tiles * planes * B3_TILE_PAYLOAD
    scales = tiles * planes * B3_TILE_SCALES
    allocation_map = tiles * 2 // 8
    rank_prefixes = (max(tiles, 1) - 1) // RANK_STRIDE_TILES * RANK_PREFIX_BYTES
    return payload + scales + allocation_map + rank_prefixes


def extra_plane_bytes(h: int, inter: int, planes: int = 1) -> int:
    """``upload_salt_v2_b3_row_planes``: what ``planes`` extra planes on one routed expert add to its
    layer's ragged stack (gate_up ``[2I, H]`` + down ``[H, I]``) -- payload and scales per tile only."""

    tiles = 2 * inter * h // TILE + h * inter // TILE
    return planes * tiles * (B3_TILE_PAYLOAD + B3_TILE_SCALES)


def q8_bytes(rows: int, cols: int) -> int:
    return rows * cols + rows * (cols // Q8_BLOCK) * 2


def f32(n: int) -> int:
    return 4 * max(n, 1)


def budget(
    model_dir: Path,
    config: dict,
    manifest: dict,
    q8: set,
    third_plane_experts: int,
    max_context: int,
    extra_by_layer: list | None = None,
    extra_planes: int = 1,
):
    t = config.get("text_config", config)
    h = t["hidden_size"]
    c = t["hc_count"]
    r = t["hc_lowrank"]
    ch = c * h
    vocab = t["vocab_size"]
    layers = t["num_hidden_layers"]
    types = t["layer_types"]
    experts = t["num_experts"]
    top_k = t["num_experts_per_tok"]
    inter = t["moe_intermediate_size"]
    slots = top_k + 1
    kh, vh = t["linear_num_key_heads"], t["linear_num_value_heads"]
    dk, dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
    kernel = t["linear_conv_kernel_dim"]
    key_width = kh * dk
    value_width = vh * dv
    conv_width = 2 * key_width + value_width
    heads, kv_heads, head_dim = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    query_width = heads * head_dim
    kv_width = kv_heads * head_dim
    rotary = int(head_dim * t.get("partial_rotary_factor", t.get("rope_parameters", {}).get("partial_rotary_factor", 1.0)))
    ple_dim = t.get("ple_embed_dim", 0) if t.get("ple_layer_ids") else 0
    ple_kernel = t.get("ple_conv_kernel_size", 0)
    ple_dilation = t.get("ngram_size", 0)
    max_context = min(max_context, t.get("indexer_budget", max_context))
    planes_by_layer = manifest.get("planes_by_layer") or [manifest["planes"]] * layers

    def linear(module: str, rows: int, cols: int, planes: int) -> tuple[str, int]:
        if module in q8:
            return "q8", q8_bytes(rows, cols)
        return "ternary", b3_bytes(rows, cols, planes)

    rows_out = {}

    def add(key: str, value: int) -> None:
        rows_out[key] = rows_out.get(key, 0) + value

    for index in range(layers):
        planes = planes_by_layer[index]
        # Hyper-connections: [down | inject] bf16, up bf16, norm f32 (twice per layer).
        add("hyper_connections (bf16/f32)", 2 * ((r + c) * ch * 2 + ch * r * 2 + ch * 4))
        if types[index] == "linear_attention":
            for module, rows, cols in (
                ("linear_attn.in_proj_qkv", conv_width, h),
                ("linear_attn.in_proj_z", value_width, h),
                ("linear_attn.out_proj", h, value_width),
            ):
                kind, size = linear(module, rows, cols, planes)
                add(f"mixer projections ({kind})", size)
            add("descriptors", (0 if "linear_attn.in_proj_qkv" in q8 else 2 * DESCRIPTOR_BYTES)
                + (0 if "linear_attn.out_proj" in q8 else DESCRIPTOR_BYTES))
            add("DeltaNet b|a (bf16) + params (f32)", 2 * vh * h * 2 + conv_width * kernel * 4 + dv * 4 + 2 * vh * 4)
            add("DeltaNet conv + recurrent state", conv_width * kernel * 4 + vh * dk * dv * 4)
        else:
            for module, rows, cols in (
                ("self_attn.q_proj", 2 * query_width, h),
                ("self_attn.k_proj", kv_width, h),
                ("self_attn.v_proj", kv_width, h),
                ("self_attn.o_proj", h, query_width),
            ):
                kind, size = linear(module, rows, cols, planes)
                add(f"mixer projections ({kind})", size)
            add("descriptors", (0 if "self_attn.q_proj" in q8 else 3 * DESCRIPTOR_BYTES)
                + (0 if "self_attn.o_proj" in q8 else DESCRIPTOR_BYTES))
            add("attention q/k norms (f32)", 2 * head_dim * 4)
            add(f"attention KV cache ({max_context} positions)", 2 * max_context * kv_width * 4)
        shared_q8 = "mlp.shared_expert.gate_proj" in q8
        stacked = experts if shared_q8 else experts + 1
        add("routed experts (ternary)", b3_bytes(experts * 2 * inter, h, planes) + b3_bytes(experts * h, inter, planes))
        if shared_q8:
            add("shared expert (q8)", q8_bytes(2 * inter, h) + q8_bytes(h, inter))
            # The stack without the shared expert: same tile count minus its tiles.
            add("routed experts (ternary)", 0)
        else:
            # Stacked with the routed experts: one tensor each, so price the difference.
            add(
                "shared expert (ternary)",
                b3_bytes(stacked * 2 * inter, h, planes) - b3_bytes(experts * 2 * inter, h, planes)
                + b3_bytes(stacked * h, inter, planes) - b3_bytes(experts * h, inter, planes),
            )
        add("router + shared gate (bf16)", (experts + 1) * h * 2)
        add("descriptors", 2 * DESCRIPTOR_BYTES)
    if third_plane_experts:
        # One plane each in the ragged stack (``expert-extra-planes``).
        per_expert = extra_plane_bytes(h, inter)
        add(f"third plane on {third_plane_experts} routed experts", third_plane_experts * per_expert)
    hot = sum(extra_by_layer or ())
    if hot:
        add(
            f"expert extra planes ({extra_planes} on {hot} routed experts)",
            hot * extra_plane_bytes(h, inter, extra_planes),
        )
    if ple_dim:
        add("PLE kv_proj (bf16) + norms/conv (f32)", (ch + h) * ple_dim * 2 + 3 * ch * 4 + ch * ple_kernel * 4)
        add("PLE conv state", (ple_kernel - 1) * ple_dilation * ch * 4)
    add("final mixer (bf16/f32)", r * ch * 2 + ch * r * 2 + ch * 4)
    add("lm_head (bf16)", vocab * h * 2)
    decode = (
        16 + f32(h + ple_dim) + 2 * f32(ch) + f32((r + c) * c) + f32(ch) + f32(r + c) + 2 * f32(h)
        + f32(conv_width) + 2 * f32(value_width) + f32(2 * query_width) + 2 * f32(kv_width)
        + 3 * f32(query_width) + f32(experts + 1) + 4 * slots + f32(top_k) + f32(slots * 2 * inter)
        + f32(slots * inter) + f32(slots * h) + f32(ch + h) + 2 * f32(ch) + f32(vocab)
        + 4 * ARGMAX_BLOCKS * 2 + 4 + f32(rotary // 2)
    )
    add("decode activations", decode)
    n = min(PREFILL_CHUNK, max_context)
    max_items = -(-n * top_k // STREAM_ROWS_MAX) + min(experts, n * top_k) + -(-n // STREAM_ROWS_MAX)
    prefill = (
        16 * n + f32(n * (h + ple_dim)) + 3 * f32(n * ch) + f32(n * c) + f32(n * (r + c) * c)
        + f32(n * (r + c)) + 2 * f32(n * h) + f32(n * conv_width) + f32(n * value_width)
        + f32(n * 2 * vh) + f32(n * conv_width) + 2 * f32(n * key_width) + 2 * f32(n * vh)
        + 2 * f32(n * value_width) + f32(n * 2 * query_width) + 2 * f32(n * kv_width)
        + 3 * f32(n * query_width) + f32(n * (experts + 1)) + 4 * n * top_k + f32(n * top_k)
        + 4 * n * slots + 4 * 3 * max_items + 4 + f32(n * slots * 2 * inter) + f32(n * slots * inter)
        + f32(n * slots * h) + f32(n * (ch + h)) + 2 * f32(n * ch)
    )
    add(f"batched prefill activations (chunk {n})", prefill)
    total = sum(rows_out.values())
    return rows_out, total


def lowrank_rows(config: dict, q8: set, rank: int, expert_rank: int, max_context: int) -> dict:
    """Device bytes of rank-``rank`` corrections on every ternary mixer projection and
    shared-expert linear and rank-``expert_rank`` ones on every routed expert."""

    t = config.get("text_config", config)
    h, inter, experts, top_k = t["hidden_size"], t["moe_intermediate_size"], t["num_experts"], t["num_experts_per_tok"]
    key_width = t["linear_num_key_heads"] * t["linear_key_head_dim"]
    value_width = t["linear_num_value_heads"] * t["linear_value_head_dim"]
    query_width = t["num_attention_heads"] * t["head_dim"]
    kv_width = t["num_key_value_heads"] * t["head_dim"]
    shapes = {
        "linear_attention": (
            ("linear_attn.in_proj_qkv", 2 * key_width + value_width, h),
            ("linear_attn.in_proj_z", value_width, h),
            ("linear_attn.out_proj", h, value_width),
        ),
        "full_attention": (
            ("self_attn.q_proj", 2 * query_width, h),
            ("self_attn.k_proj", kv_width, h),
            ("self_attn.v_proj", kv_width, h),
            ("self_attn.o_proj", h, query_width),
        ),
    }
    shared = (("mlp.shared_expert.gate_proj", inter, h), ("mlp.shared_expert.up_proj", inter, h),
              ("mlp.shared_expert.down_proj", h, inter))
    out = {}
    for kind in t["layer_types"]:
        if rank:
            for module, rows, cols in shapes[kind] + shared:
                if module not in q8:
                    key = f"low-rank r={rank} " + ("shared expert" if module.startswith("mlp.") else "mixers")
                    out[key] = out.get(key, 0) + 2 * rank * (rows + cols)
        if expert_rank:
            key = f"low-rank r={expert_rank} routed experts"
            out[key] = out.get(key, 0) + experts * 2 * expert_rank * ((2 * inter + h) + (h + inter))
    width = max(rank, expert_rank * top_k)
    if width:
        out["low-rank t scratch (decode + prefill chunk)"] = 4 * width * (1 + min(PREFILL_CHUNK, max_context))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="ternary checkpoint directory (tritium-ternary.json)")
    parser.add_argument("--source", help="bf16 source with config.json (default: the manifest's)")
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--what-if-q8", action="store_true", help="price mixers + shared expert at Q8_0")
    parser.add_argument("--layer-planes", action="append", default=[], help="e.g. 24-39=3 (repeatable)")
    parser.add_argument("--third-plane-experts", type=int, default=0)
    parser.add_argument("--expert-plan", help="qwen4-expert-usage.py plan JSON: its experts get extra planes")
    parser.add_argument("--extra-plane-top", type=int, help="N extra-plane experts in every layer that can take them")
    parser.add_argument("--extra-planes", type=int, default=None, help="extra planes per expert (default: manifest's, else 1)")
    parser.add_argument("--sweep-top", type=int, nargs="+", help="totals for N = each value per layer")
    parser.add_argument("--card-bytes", type=int, default=24564 * 2**20,
                        help="device memory (RTX 4090: 24,564 MiB as nvidia-smi reports it)")
    parser.add_argument("--context-reserve", type=int, default=600 * 2**20,
                        help="CUDA context, modules and allocator slack to keep free (estimate)")
    parser.add_argument("--lowrank-rank", type=int, default=None,
                        help="what-if: rank of mixer / shared-expert corrections (default: the manifest's)")
    parser.add_argument("--lowrank-expert-rank", type=int, default=None,
                        help="what-if: rank of routed-expert corrections (default: the manifest's)")
    parser.add_argument("--json", help="write the breakdown here")
    args = parser.parse_args(argv)
    directory = Path(args.checkpoint)
    manifest = json.loads((directory / "tritium-ternary.json").read_text())
    source = Path(args.source or manifest["source"])
    config = json.loads((source / "config.json").read_text())
    q8 = set(manifest.get("q8_0_linears", ()))
    if args.layer_planes:
        layers = config.get("text_config", config)["num_hidden_layers"]
        planes = list(manifest.get("planes_by_layer") or [manifest["planes"]] * layers)
        for item in args.layer_planes:
            span, _, count = item.partition("=")
            first, _, last = span.partition("-")
            for index in range(int(first), int(last or first) + 1):
                planes[index] = int(count)
        manifest["planes_by_layer"] = planes
    if args.what_if_q8:
        q8 |= set(MIXER_LINEARS) | set(SHARED_LINEARS)
    text = config.get("text_config", config)
    layer_count = text["num_hidden_layers"]
    planes_by_layer = manifest.get("planes_by_layer") or [manifest["planes"]] * layer_count
    spec = manifest.get("expert_extra_planes") or {}
    extra_planes = args.extra_planes or int(spec.get("planes", 1))
    eligible = [planes + extra_planes <= 3 for planes in planes_by_layer]
    extra_by_layer = [len(experts) for experts in spec.get("experts_by_layer", [])] or None
    if args.expert_plan:
        plan = json.loads(Path(args.expert_plan).read_text())
        by_layer = plan.get("experts_by_layer") or [plan["chosen"].get(str(i), []) for i in range(layer_count)]
        extra_by_layer = [len(experts) for experts in by_layer]
    if args.extra_plane_top is not None:
        extra_by_layer = [args.extra_plane_top if ok else 0 for ok in eligible]
    if extra_by_layer and any(n and not ok for n, ok in zip(extra_by_layer, eligible)):
        raise SystemExit(f"extra planes requested on a layer whose planes + {extra_planes} exceed 3")
    rows, total = budget(
        directory, config, manifest, q8, args.third_plane_experts, args.max_context, extra_by_layer, extra_planes
    )
    declared = manifest.get("lowrank_correction") or {}
    rank = declared.get("rank", 0) if args.lowrank_rank is None else args.lowrank_rank
    expert_rank = declared.get("expert_rank", 0) if args.lowrank_expert_rank is None else args.lowrank_expert_rank
    # Low-rank corrections add to every variant priced below (the sweep included).
    lowrank = lowrank_rows(config, q8, rank, expert_rank, args.max_context)
    for key, value in lowrank.items():
        rows[key] = value
        total += value
    width = max(len(key) for key in rows)
    for key, value in sorted(rows.items(), key=lambda item: -item[1]):
        print(f"{key:<{width}}  {value:>15,d} B  {value / 2**30:8.3f} GiB")
    headroom = args.card_bytes - total - args.context_reserve
    print(f"{'total (allocations)':<{width}}  {total:>15,d} B  {total / 2**30:8.3f} GiB")
    print(f"{'card':<{width}}  {args.card_bytes:>15,d} B  {args.card_bytes / 2**30:8.3f} GiB")
    print(f"{'reserve (context/modules/slack, est.)':<{width}}  {args.context_reserve:>15,d} B")
    print(f"{'headroom':<{width}}  {headroom:>15,d} B  {headroom / 2**30:8.3f} GiB")
    sweep = []
    if args.sweep_top:
        layers_eligible = sum(eligible)
        print(f"\nexpert extra planes: {extra_planes} each, {extra_plane_bytes(text['hidden_size'], text['moe_intermediate_size'], extra_planes):,d} B per expert, "
              f"{layers_eligible} of {layer_count} layers eligible")
        print(f"{'N/layer':>8} {'experts':>8} {'extra GiB':>10} {'total GiB':>10} {'headroom GiB':>13}")
        for top in args.sweep_top:
            per_layer = [top if ok else 0 for ok in eligible]
            _, swept = budget(
                directory, config, manifest, q8, args.third_plane_experts, args.max_context, per_layer, extra_planes
            )
            _, base = budget(directory, config, manifest, q8, args.third_plane_experts, args.max_context, None)
            swept += sum(lowrank.values())
            base += sum(lowrank.values())
            room = args.card_bytes - swept - args.context_reserve
            sweep.append(dict(top_per_layer=top, experts=sum(per_layer), extra_bytes=swept - base,
                              total=swept, headroom=room))
            print(f"{top:>8} {sum(per_layer):>8} {(swept - base) / 2**30:>10.3f} {swept / 2**30:>10.3f} "
                  f"{room / 2**30:>13.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(
            checkpoint=str(directory), q8_0_linears=sorted(q8), max_context=args.max_context,
            planes_by_layer=manifest.get("planes_by_layer") or manifest["planes"],
            third_plane_experts=args.third_plane_experts, lowrank_rank=rank, lowrank_expert_rank=expert_rank,
            rows=rows, total=total, card=args.card_bytes,
            context_reserve=args.context_reserve, headroom=headroom,
            extra_planes=extra_planes, extra_plane_experts_by_layer=extra_by_layer, sweep=sweep,
        ), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
