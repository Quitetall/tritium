#!/usr/bin/env python3
"""Compare complete, fixed-routing Qwen4 MoE outputs and extra-plane budgets on CPU."""

import argparse
import json
from pathlib import Path
import resource
import time

import torch
from torch.nn import functional as F
from safetensors import safe_open

from salt_frontier import (
    DATA, LANGUAGE_PREFIX, LAYER_PREFIX, Qwen4ChunkRunner, Qwen4LayerSource,
    SafetensorsCheckpoint, dequantize_planes, digest, geometric, load_text_config,
    pack_trits_d2, payload, sha256_file, unpack_trits_d2,
)
from tritium.torch.qwen4_int8 import q8_0_dequantize
from tritium.torch.qwen4_ptq import extra_plane_slots, slot_experts


EXPERTS = 256
HIDDEN = 2048
WEIGHTS = 3 * 512 * HIDDEN
SPLITS = {
    "calibration": "69044b910734810430eb6186c124104a12ed22d1404738fed5289e9016f1ecc6",
    "evaluation": "f011a341549ece2668f881ae311776083d43d4947941dbeb1d38f5b80ba16215",
}
FILES = {
    "config": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "index": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "manifest": "3ac4de7fbcae1fe26431ff55bc0c4e1decfd38d365fe210bb8d96153e80b48b8",
    "layer": "6dc6a9e2e557ed16c03771936f4346cc841a3dd506e0461b146656c23ceb1f70",
}
CAL_ROUTES = "69047f790df02e6b476f0aa2026ad9aaaeadc653049a377ef3c18ba1eac055a0"
BUDGETS = (8, 16, 32, 64, 128)


def sequences(data):
    rows = {}
    for split, expected in DATA.items():
        path = data / (split + ".pt")
        if sha256_file(path) != expected:
            raise ValueError(f"wrong {split} file")
        tokens = torch.load(path, weights_only=True, map_location="cpu")["input_ids"]
        subset = tokens[::9, :256] if split == "calibration" else tokens[1::2, :256]
        ids = subset.long().contiguous()
        if ids.shape != (16, 256) or digest(ids) != SPLITS[split]:
            raise ValueError(f"wrong {split} rows")
        rows[split] = ids
    if set(map(digest, rows["calibration"])) & set(map(digest, rows["evaluation"])):
        raise ValueError("calibration overlap")
    return rows


def capture(config, layer, embed, ids):
    runner = Qwen4ChunkRunner(config, ids, 1, torch.device("cpu"))
    chunks = []

    def visit(_module, args):
        chunks.append(tuple(v.detach().clone() for v in args))

    handle = layer.mlp.experts.register_forward_pre_hook(visit)
    try:
        for i in range(runner.chunks):
            runner.forward_layer(layer, runner.embed(embed, i), i)
    finally:
        handle.remove()
    if len(chunks) != len(ids):
        raise ValueError("missing expert inputs")
    x, selected, weights = (torch.cat(items) for items in zip(*chunks))
    if (x.shape != (4096, HIDDEN) or selected.shape != (4096, 8)
            or selected.shape != weights.shape or not torch.isfinite(x).all()
            or not torch.isfinite(weights).all() or (weights < 0).any()
            or (selected < 0).any() or (selected >= EXPERTS).any()
            or (selected.sort().values.diff() == 0).any()):
        raise ValueError("invalid fixed routing")
    return x.float(), selected.long(), weights.float()


def output(x, gate_up, down):
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    intermediate = F.silu(gate) * up
    return F.linear(intermediate, down), intermediate


def shared(x, layer, package):
    """Return the BF16-source and Q8 shared branches after their common gate."""
    expert = layer.mlp.shared_expert
    dense, quant, size = [], [], 0
    for name in ("gate_proj", "up_proj", "down_proj"):
        weight = getattr(expert, name).weight
        prefix = LAYER_PREFIX.format(0) + f"mlp.shared_expert.{name}.weight"
        q, d = [package.get_tensor(prefix + suffix) for suffix in (".q8_0", ".q8_0_scales")]
        if q.dtype != torch.int8 or d.dtype != torch.float16 or q.shape != weight.shape:
            raise ValueError("bad shared expert Q8 shape")
        size += q.nbytes + d.nbytes
        quant.append(q8_0_dequantize(q, d))
        dense.append(weight.float())
    gate = F.linear(x, layer.mlp.shared_expert_gate.weight.float()).sigmoid()
    results = [output(x, torch.cat(values[:2]), values[2])[0] * gate for values in (dense, quant)]
    return *results, size


def fit_extra(w, base, calibration):
    diagonal = (calibration.double().square().mean(0).clamp_min(1e-12)
                if len(calibration) else torch.ones(w.shape[1], dtype=torch.float64))
    return geometric(w - base, diagonal, 1)


def matrix(package, key, i, w, calibration):
    prefix = LAYER_PREFIX.format(0) + "mlp.experts." + key
    raw = package.get_slice(prefix + ".trits_d2")[:, i].contiguous()
    scale = package.get_slice(prefix + ".scales")[:, i].contiguous()
    trits = unpack_trits_d2(raw)
    if (trits.shape != (2, *w.shape) or scale.shape != (2, w.shape[0], w.shape[1] // 128)
            or not torch.equal(pack_trits_d2(trits), raw) or not torch.isfinite(scale).all()):
        raise ValueError("invalid stored P2 tensor")
    base = dequantize_planes(trits, scale)
    extra = fit_extra(w, base, calibration)
    extended = base + dequantize_planes(*extra)
    d2, b3 = payload(*extra)
    if d2 != w.numel() // 256 * 68 or b3 != w.numel() // 256 * 56:
        raise ValueError("unexpected third plane storage")
    return base, extended, dict(source=digest(w), d2=digest(raw), scales=digest(scale),
                                p2=digest(base), p3=digest(extended), extra_d2_bytes=d2,
                                extra_b3_bytes=b3, extra_codes=digest(pack_trits_d2(extra[0])),
                                extra_scales=digest(extra[1]))


def energy(x):
    return x.double().square().sum().item()


def accumulate(data, layer, package, *, matrix_changes=False):
    """Collect complete errors and per-slot changes, always in routing order."""
    buffers = {}
    for split, (x, ids, weights) in data.items():
        ref, q8, size = shared(x, layer, package)
        buffers[split] = dict(reference=ref.clone(), base=q8.clone(), shared=ref-q8,
                              gate=q8.clone(), down=q8.clone(), q8_bytes=size,
                              changes=torch.empty(*ids.shape, HIDDEN),
                              visited=torch.zeros_like(ids, dtype=torch.bool))
        if matrix_changes:
            for name in ("gate_delta", "down_delta"):
                buffers[split][name] = torch.empty_like(buffers[split]["changes"])
    train = data["calibration"]
    expert_records = []
    for i in range(EXPERTS):
        start = time.monotonic()
        w1 = layer.mlp.experts.gate_up_proj[i].float()
        w2 = layer.mlp.experts.down_proj[i].float()
        cal = train[0][(train[1] == i).any(1)]
        inter = output(cal, w1, w2)[1]
        a, u, gate_info = matrix(package, "gate_up_proj", i, w1, cal)
        b, v, down_info = matrix(package, "down_proj", i, w2, inter)
        record = dict(expert=i, gate_up=gate_info, down=down_info)
        for split, (x, ids, weights) in data.items():
            buf = buffers[split]
            pos, slot = torch.where(ids == i)
            rows = x[pos]
            route = weights[pos, slot, None]
            ref, _ = output(rows, w1, w2)
            p2, h2 = output(rows, a, b)
            p3, h3 = output(rows, u, v)
            gate = F.linear(h3, b)
            down = F.linear(h2, v)
            for name, values in (("reference", ref), ("base", p2), ("gate", gate), ("down", down)):
                buf[name].index_add_(0, pos, route * values)
            if matrix_changes:
                buf["gate_delta"][pos, slot] = route * (gate-p2)
                buf["down_delta"][pos, slot] = route * (down-p2)
            buf["changes"][pos, slot] = route * (p3-p2)
            buf["visited"][pos, slot] = True
            record[split] = dict(count=len(pos), route_energy=energy(route),
                                 ref_energy=energy(route*ref), p2_loss=energy(route*(ref-p2)),
                                 p3_loss=energy(route*(ref-p3)))
            if matrix_changes:
                record[split].update(gate_loss=energy(route*(ref-gate)),
                                     down_loss=energy(route*(ref-down)))
        record["seconds"] = time.monotonic() - start
        expert_records.append(record)
        if (i+1) % 16 == 0:
            print("experts", i+1, "peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    for buf in buffers.values():
        if not buf["visited"].all() or not torch.isfinite(buf["changes"]).all():
            raise ValueError("missing or invalid routed result")
    return buffers, expert_records


def interactions(error, delta, ids, experts):
    """Gain in squared error, including pairwise terms at co-routed positions."""
    if delta.shape[:2] != ids.shape or error.shape != (len(ids), delta.shape[-1]):
        raise ValueError("bad interaction shape")
    gain = torch.zeros(experts, dtype=torch.float64)
    gram = torch.zeros(experts * experts, dtype=torch.float64)
    for start in range(0, len(ids), 128):
        idx = ids[start:start+128]
        e = error[start:start+128].double()
        d = delta[start:start+128].double()
        cross = torch.bmm(d, d.transpose(-1, -2))
        marginal = 2 * (e[:, None, :] * d).sum(-1) - cross.diagonal(dim1=-1, dim2=-2)
        gain.index_add_(0, idx.flatten(), marginal.flatten())
        pairs = idx[:, :, None] * experts + idx[:, None, :]
        gram.index_add_(0, pairs.flatten(), cross.flatten())
    return gain, gram.reshape(experts, experts)


def greedy(gain, gram):
    if (gram.shape != (len(gain), len(gain)) or not torch.isfinite(gain).all()
            or not torch.isfinite(gram).all()):
        raise ValueError("invalid objective")
    rest = gain.clone()
    order = []
    for _ in range(len(gain)):
        best = int(rest.argmax())
        order.append(best)
        rest -= 2 * gram[best]
        rest[best] = -torch.inf
    return order


def policies(records, calibration, ids):
    def sort(key):
        return sorted(range(len(records)), key=lambda i: (-key(records[i]["calibration"]), i))

    gains, gram = interactions(calibration["reference"]-calibration["base"], calibration["changes"],
                               ids, len(records))
    return {
        "random": torch.randperm(len(records), generator=torch.Generator().manual_seed(20261222)).tolist(),
        "hits": sort(lambda r: r["count"]),
        "route": sort(lambda r: r["route_energy"]),
        "gain": sort(lambda r: r["p2_loss"] - r["p3_loss"]),
        "joint": greedy(gains, gram),
    }


def storage(ids, chosen, experts=EXPERTS):
    slots = extra_plane_slots(experts, chosen)
    if slot_experts(slots) != sorted(chosen):
        raise ValueError("slot map round trip")
    depths = (slots >= 0).long() + 2
    mixed = 0 < len(chosen) < experts
    sizes = {}
    for codec, size in (("d2", 68), ("b3", 56)):
        per_plane = WEIGHTS // 256 * size
        table = int(depths.sum()) * per_plane + int(mixed) * slots.nbytes
        if len(ids) % 8:
            raise ValueError("partial reuse group")
        reuse = torch.zeros(len(ids)//8, experts, dtype=torch.bool)
        reuse.scatter_(1, ids.reshape(len(ids)//8, -1), True)
        sizes[codec] = dict(bytes=table, bpw=table*8/(experts*WEIGHTS),
                            per_token=depths[ids].sum().item()*per_plane/len(ids),
                            reuse8=(reuse*depths).sum().item()*per_plane/len(ids))
    return sizes


def measure(buf, ids, chosen, variant):
    ref, base = buf["reference"], buf["base"]
    if variant in ("gate", "down"):
        pred = buf[variant]
    else:
        mask = torch.zeros(EXPERTS, dtype=torch.bool)
        mask[chosen] = True
        pred = base.clone()
        for slot in range(ids.shape[1]):
            index = mask[ids[:, slot]]
            pred[index] += buf["changes"][index, slot]
    error = (ref-pred).double()
    per_seq = error.reshape(16, -1).square().sum(1)
    norm = ref.double().reshape(16, -1).square().sum(1)
    if (norm <= 0).any() or not error.isfinite().all():
        raise ValueError("degenerate evaluation")
    return dict(relative=per_seq.sum().item()/norm.sum().item(),
                sequence_ratio=(per_seq/norm).tolist(),
                energy=norm.tolist(), loss=per_seq.tolist(), result=digest(pred))


def run(args):
    begin = time.monotonic()
    paths = dict(config=args.model / "config.json", index=args.model / "model.safetensors.index.json",
                 manifest=args.ternary / "tritium-ternary.json", layer=args.ternary / "layer-00.safetensors")
    if any(sha256_file(path) != FILES[key] for key, path in paths.items()):
        raise ValueError("wrong model or PTQ layer")
    config = load_text_config(args.model)
    if config.hidden_act != "silu":
        raise ValueError("expected SiLU")
    source = Qwen4LayerSource(config, SafetensorsCheckpoint(args.model))
    layer = source.load_layer(0, torch.device("cpu"))
    embed = source.dense(LANGUAGE_PREFIX+"embed_tokens.weight", torch.device("cpu"))
    data = {name: capture(config, layer, embed, ids) for name, ids in sequences(args.data).items()}
    if digest(data["calibration"][1]) != CAL_ROUTES:
        raise ValueError("calibration routing drift")
    meta = dict(files=FILES, sources=DATA, subsets=SPLITS, threads=torch.get_num_threads(),
                torch=torch.__version__, script=sha256_file(Path(__file__)),
                routes={name: [digest(x) for x in fields] for name, fields in data.items()})
    print("captured", meta["routes"], flush=True)
    yield dict(kind="inputs", **meta)
    with safe_open(str(paths["layer"]), framework="pt") as package:
        buffers, records = accumulate(data, layer, package)
    for record in records:
        yield dict(kind="expert", **record)
    rankings = policies(records, buffers["calibration"], data["calibration"][1])
    for name, order in rankings.items():
        if sorted(order) != list(range(EXPERTS)):
            raise ValueError("bad ranking")
        yield dict(kind="order", method=name, ids=order)
    runs = [("p2", []), ("gate", None), ("down", None), ("p3", list(range(EXPERTS)))]
    runs.extend((name, order[:n]) for n in BUDGETS for name, order in rankings.items())
    for method, selected in runs:
        row = dict(kind="mixture", method=method, selected=selected)
        for split, (_, ids, _) in data.items():
            buf = buffers[split]
            result = measure(buf, ids, selected, method)
            if selected is not None:
                result.update(storage(ids, selected))
            else:
                # Matrix-specific precision attribution covers all experts.
                fraction = 2/3 if method == "gate" else 1/3
                for codec, cost in storage(ids, []).items():
                    result[codec] = {key: value*(1+fraction/2) for key, value in cost.items()}
                    result[codec]["bytes"] = round(result[codec]["bytes"])
            result["shared_q8_bytes"] = buf["q8_bytes"]
            result["shared_error_energy"] = energy(buf["shared"])
            row[split] = result
        yield row
    yield dict(kind="end", seconds=time.monotonic()-begin,
               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "ternary", "data", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    with args.output.open("x") as stream:
        for record in run(args):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
