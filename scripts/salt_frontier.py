#!/usr/bin/env python3
"""Layer-local, held-out SALT experiments. Never writes checkpoints or calibration tokens."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import torch
from safetensors import safe_open

from qwen4_bench import sha256_file, use_pure_python_tritium

use_pure_python_tritium()
from tritium.torch.gpu_ternary_fit import dequantize_planes, fit_planes_diagonal  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX, LAYER_PREFIX, Qwen4ChunkRunner, Qwen4LayerSource, SafetensorsCheckpoint,
    load_text_config, pack_trits_d2, unpack_trits_d2,
)
from tritium.torch.ternary_corrections import (  # noqa: E402
    exact_linear_scales, fit_lowrank_correction, normalized_gram, relative_output_error,
    linear_normal_equations,
)

DATA = {
    "calibration": "9660f71b9af3745354dd0d26a3eec9dbb8c46dea2ff30ee0983d70127b5bb7b0",
    "evaluation": "0b73e70426c06234585f9ddc6b3b1c450b5e38ee9592407ae810cc27142acb14",
}


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def b3_tile_bytes(t):
    """Independently pack and check 256-trit, 52-byte execution tiles."""
    digits = t.reshape(-1, 256).to(torch.int16) + 1
    if not ((0 <= digits) & (digits <= 2)).all():
        raise ValueError("non-ternary input")
    full = torch.nn.functional.pad(digits, (0, 4), value=1).reshape(-1, 52, 5)
    places = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16)
    packed = (full * places).sum(-1).to(torch.uint8)
    restored = (packed[..., None].to(torch.int16) // places) % 3
    if not torch.equal(full, restored):
        raise ValueError("tile packing did not round-trip")
    return packed


def geometric(weight, diagonal, planes):
    """Balanced base-three digits with a jointly fitted scale per G128."""
    if planes not in (1, 2, 3, 4):
        raise ValueError("unsupported geometric depth")
    rows, width = weight.shape
    w = weight.double().reshape(rows, -1, 128)
    d = diagonal.double().reshape(1, -1, 128)
    limit = (3**planes - 1) // 2
    step = (w.abs().amax(-1) / limit).clamp_min(1e-20)
    for _ in range(10):
        symbols = (w / step[..., None]).round().clamp(-limit, limit)
        numerator = (w * d * symbols).sum(-1)
        denominator = (d * symbols.square()).sum(-1)
        step = torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), step)
    symbols = (w / step.clamp_min(1e-20)[..., None]).round().clamp(-limit, limit).long()
    parts, scales = [], []
    for p in range(planes):
        trits = (symbols + 1) % 3 - 1
        parts.append(trits.reshape(rows, width).to(torch.int8))
        scales.append((step * 3**p).half())
        symbols = (symbols - trits) // 3
    assert not symbols.any()
    return torch.stack(parts[::-1]), torch.stack(scales[::-1])


def refit(weight, trits, scales, x):
    """Optimize the full row output objective, accept only after FP16 rounding."""
    solved = exact_linear_scales(weight, trits, normalized_gram(x))
    # Fold sign into the group to preserve nonnegative scale semantics.
    direction = torch.where(solved < 0, -1, 1).to(torch.int8).repeat_interleave(128, dim=-1)
    proposed = (trits * direction, solved.abs().half())
    old = dequantize_planes(trits, scales)
    new = dequantize_planes(*proposed)
    def loss(w):
        return ((weight.double() - w.double()) @ x.double().T).square().sum(1)

    keep = loss(new) < loss(old)
    return tuple(torch.where(keep[None, :, None], a, b)
                 for a, b in zip(proposed, (trits, scales)))


def choose(marginal, budget):
    """Greedy P1/P2/P3 allocation with pooled gains for a nonconcave step."""
    if marginal.ndim != 2 or marginal.shape[0] != 2:
        raise ValueError("expected two marginal gains per tile")
    n = marginal.shape[1]
    if budget < n or budget > 3 * n or not marginal.isfinite().all():
        raise ValueError("invalid allocation budget or gains")
    # Fits at different precision are independent. Pool any increasing
    # pair so sorting accounts for the full cost of selecting P3.
    pooled = marginal.mean(0)
    adjusted = torch.stack([torch.maximum(marginal[0], pooled),
                            torch.minimum(marginal[1], pooled)])
    order = torch.argsort(adjusted.flatten(), descending=True, stable=True)
    selected = torch.zeros_like(adjusted, dtype=torch.bool)
    selected.view(-1)[order[:budget - n]] = True
    assert not torch.any(selected[1] & ~selected[0])
    return selected.long().sum(0) + 1


def variable(weight, alternatives, x, budget, metric):
    # Score the isolated output change of each tile, without inspecting
    # held-out examples. Cross-tile error correlations are measured after assembly.
    rows, width = weight.shape
    losses = []
    for t, s in alternatives:
        residual = (weight - dequantize_planes(t, s)).reshape(rows, -1, 256).double()
        if metric == "output":
            diff = torch.einsum("rtk,ntk->rtn", residual, x.double().reshape(len(x), -1, 256))
            losses.append(diff.square().mean(-1).flatten())
        elif metric == "weight":
            losses.append(residual.square().sum(-1).flatten())
        else:
            raise ValueError(metric)
    count = choose(torch.stack([losses[0]-losses[1], losses[1]-losses[2]]), budget)
    dense = torch.zeros_like(weight).reshape(-1, 256)
    for k, pair in enumerate(alternatives, 1):
        values = dequantize_planes(*pair).reshape_as(dense)
        dense[count == k] = values[count == k]
    return dense.reshape_as(weight), count


def payload(t, s):
    if s.dtype != torch.float16 or s.numel() * 128 != t.numel():
        raise ValueError("expected one FP16 scale per 128 trits")
    d2 = pack_trits_d2(t)
    if not torch.equal(unpack_trits_d2(d2), t):
        raise ValueError("D2 round trip")
    return d2.numel() + s.nbytes, b3_tile_bytes(t).numel() + s.nbytes


def anchored(weight, trits, scales, x, prior):
    """Solve a damped correction centered on the stored scales, round and retest."""
    if not 0 < prior < float("inf"):
        raise ValueError("expected finite positive prior")
    a, b, _ = linear_normal_equations(weight, trits, normalized_gram(x))
    dim = a.shape[1]
    s0 = scales.permute(1, 0, 2).reshape(len(weight), dim).double()
    strength = a.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-20) * (prior / len(x))
    eye = torch.eye(dim, dtype=a.dtype, device=a.device)
    rhs = b - (a @ s0[..., None]).squeeze(-1)
    step = torch.linalg.solve(a + strength[:, None, None] * eye, rhs[..., None]).squeeze(-1)
    proposed = (s0 + step).clamp_min(0.).half().reshape(len(weight), 2, -1).permute(1, 0, 2)
    old = weight - dequantize_planes(trits, scales)
    new = weight - dequantize_planes(trits, proposed)
    # A conservative trust region measured without validation samples.
    def energy(e):
        return (e.double() @ x.double().T).square().sum(1)

    keep = ((energy(new) < energy(old)) &
            (new.double().square().sum(1) <= old.double().square().sum(1) * 1.01))
    return trits, torch.where(keep[None, :, None], proposed, scales)


def row_costs(weight, base, candidate, x):
    """Squared output error of every P2/P3 assignment for each row."""
    n, width = weight.shape
    tiles = width // 256
    if width % 256 or not 1 <= tiles <= 8:
        raise ValueError("requires one through eight whole tiles")
    flags = (torch.arange(1 << tiles)[:, None] >> torch.arange(tiles)) & 1
    activations = x.double().reshape(-1, tiles, 256)
    delta = (candidate.double() - base.double()).reshape(n, tiles, 256)
    change = torch.einsum("ntk,rtk->rtn", activations, delta)
    initial = (weight.double() - base.double()) @ x.double().T
    # Expand the squared norm to include cross-tile terms, without creating
    # a dense [rows, assignments, calibration tokens] tensor.
    c = initial.square().sum(1, keepdim=True)
    b = (change * initial[:, None, :]).sum(-1)
    a = change @ change.transpose(-1, -2)
    z = flags.double()
    losses = c - 2 * (b @ z.T) + ((z @ a) * z[None, :, :]).sum(-1)
    return losses, flags


def optimal_rows(losses, flags):
    """Minimum whole-row objective for every global tile budget."""
    rows = losses.shape[0]
    tiles = flags.shape[1]
    levels = torch.arange(tiles + 1)
    group = flags.sum(1)
    indices = [torch.where(group == i)[0] for i in levels]
    winners = torch.stack([ids[losses[:, ids].argmin(1)] for ids in indices], dim=1)
    costs = losses.gather(1, winners)
    prev = torch.zeros(1, dtype=losses.dtype)
    back = []
    for r in range(rows):
        candidates = torch.full((tiles + 1, prev.numel() + tiles), torch.inf, dtype=losses.dtype)
        for i in range(tiles + 1):
            candidates[i, i:i+len(prev)] = costs[r, i] + prev
        prev, chosen = candidates.min(0)
        back.append(chosen)

    def solution(budget):
        if not 0 <= budget <= tiles * rows:
            raise ValueError("invalid budget")
        mask = torch.zeros(rows, tiles, dtype=torch.bool)
        for r in reversed(range(rows)):
            k = int(back[r][budget])
            mask[r] = flags[winners[r, k]].bool()
            budget -= k
        assert budget == 0
        return mask

    return prev, solution


def upgrades(weight, stored, extra, x, metric):
    """Select a fixed budget of tiles by calibration data only."""
    base, candidate = [dequantize_planes(*pair) for pair in (stored, extra)]
    width = weight.shape[1] // 256
    n = weight.numel() // 256
    a = (weight - base).reshape(-1, width, 256).double()
    b = (weight - candidate).reshape_as(a).double()
    if metric == "row":
        losses, flags = row_costs(weight, base, candidate, x)
        _, select = optimal_rows(losses, flags)
    else:
        def score(e):
            if metric == "weight":
                return e.square().sum(-1)
            if metric == "output":
                return torch.einsum("ntk,rtk->rtn", x.double().reshape(-1, width, 256), e).square().mean(-1)
            raise ValueError(metric)

        order = torch.argsort((score(a) - score(b)).flatten(), stable=True, descending=True)

        def select(k):
            mask = torch.zeros(n, dtype=torch.bool)
            mask[order[:k]] = True
            return mask

    for eighths in (1, 2, 4, 6, 7):
        budget = n * eighths // 8
        mask = select(budget).flatten()
        assert int(mask.sum()) == budget
        bits = 1 << torch.arange(8)
        selectors = (mask.reshape(-1, 8) * bits).sum(-1).byte()
        assert torch.equal(((selectors[:, None] & bits) != 0).flatten(), mask)
        d2 = b3 = selectors.nbytes
        dense = torch.empty_like(weight).reshape(-1, 256)
        for active, (t, s) in ((~mask, stored), (mask, extra)):
            p = len(t)
            tiles = t.reshape(p,-1,256)[:,active]
            scales = s.reshape(p,-1,2)[:,active]
            dense[active] = dequantize_planes(tiles, scales)
            cost = payload(tiles, scales)
            d2 += cost[0]
            b3 += cost[1]
        yield (eighths, dense.reshape_as(weight), (d2,b3),
               {"tiles":[0, n-budget, budget], "selector_bits":1, "selector_hash":digest(selectors)})


def followup(w, stored, x, measured, record):
    measured("stored-gptq", stored)
    for prior in (32, 128, 512, 2048):
        measured(f"anchor-{prior}", anchored(w, *stored, x, prior))
    third = measured("geometric-p3", geometric(w, x.double().square().mean(0).clamp_min(1e-12), 3))
    for metric in ("weight", "output", "row"):
        for k, approx, sizes, info in upgrades(w, stored, third, x, metric):
            record(f"upgrade-{metric}-{k}", approx, sizes, info)



def evaluate(weight, stored, x, held, routed, tag, study="initial"):
    records = []
    diagonal = x.double().square().mean(0).clamp_min(1e-12)
    w = weight.float()
    x, held = x.float(), held.float()

    def record(name, approx, sizes, extra=None):
        if not approx.isfinite().all():
            raise ValueError("nonfinite reconstruction")
        a, b = sizes
        row = dict(method=name, d2_bytes=a, b3_bytes=b,
                   d2_bpw=a * 8 / w.numel(), b3_bpw=b * 8 / w.numel(),
                   relative_weight=float((w-approx).double().square().sum() / w.double().square().sum()),
                   calibration=relative_output_error(w, approx, x),
                   held=relative_output_error(w, approx, held),
                   held_route=relative_output_error(w, approx, held * routed[:, None]),
                   decoded_sha256=digest(approx))
        records.append({**row, **(extra or {})})

    def measured(name, pair):
        record(name, dequantize_planes(*pair), payload(*pair))
        return pair

    def fit(w, d, planes):
        f = fit_planes_diagonal(w, d, planes=planes, max_iterations=6, em_restarts=2)
        return f.trits, f.scales

    if study == "anchored":
        followup(w, stored, x, measured, record)
    else:
        measured("stored-gptq", stored)
        measured("stored-refit", refit(w, *stored, x))
        for planes in range(1, 5):
            measured(f"geometric-p{planes}", geometric(w, diagonal, planes))
        measured("identity-p2", fit(w, torch.ones_like(diagonal), 2))
        alternatives = []
        for planes in range(1, 4):
            pair = measured(f"diagonal-p{planes}", fit(w, diagonal, planes))
            alternatives.append(pair)
        measured("diagonal-refit", refit(w, *alternatives[1], x))
        base = dequantize_planes(*stored)
        residual = fit(w-base, diagonal, 1)
        measured("residual-p3", tuple(torch.cat([a, b]) for a, b in zip(stored, residual)))
        for rank in (2, 8):
            c = fit_lowrank_correction(w - base, rank, diagonal=diagonal)
            extra = c.u.nbytes + c.v.nbytes
            record(f"rank-{rank}", base + c.dense(), tuple(v + extra for v in payload(*stored)),
                   {"factor_bytes": extra})
        tiles = w.numel() // 256
        for metric in ("weight", "output"):
            for quarter in (5, 6, 7, 8, 9, 10, 11):
                budget = tiles*quarter//4
                dense, counts = variable(w, alternatives, x, budget, metric)
                histogram = torch.bincount(counts, minlength=4)[1:].tolist()
                assert int(counts.sum()) == budget
                # Include an actual two-bit count stream. The example excludes the
                # package envelope, rank directory and allocation alignment.
                tags = pack_trits_d2((counts-2).to(torch.int8))
                assert torch.equal(unpack_trits_d2(tags) + 2, counts)
                d2, b3 = tags.nbytes, tags.nbytes
                for i,(t,s) in enumerate(alternatives, 1):
                    mask = counts==i
                    if mask.any():
                        t = t.reshape(i,-1,256)[:,mask]
                        s = s.reshape(i,-1,2)[:,mask]
                        a,b = payload(t,s)
                        d2 += a
                        b3 += b
                record(f"{metric}-mix-{quarter}", dense, (d2,b3), {"tiles":histogram})
    return dict(tensor=tag, shape=list(weight.shape), source=digest(weight),
                calibration_rows=len(x), held_rows=len(held), calibration_digest=digest(x),
                held_digest=digest(held), held_routing_digest=digest(routed), records=records)


def inputs(source, config, data, layer):
    """Capture the same BF16 MLP inputs and top-k weights in each split."""
    result = {}
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", torch.device("cpu"))
    for name, expected in DATA.items():
        path = data / (name + ".pt")
        if sha256_file(path) != expected:
            raise ValueError(f"{name} dataset mismatch")
        tokens = torch.load(path, weights_only=True, map_location="cpu")["input_ids"]
        if tokens.ndim != 2 or len(tokens) < 16 or tokens.shape[1] < 256:
            raise ValueError("short token split")
        # Spread over the corpus instead of measuring a single contiguous slice.
        ids = tokens[::len(tokens)//16, :256][:16].long().contiguous()
        runner = Qwen4ChunkRunner(config, ids, 1, torch.device("cpu"))
        batch = []

        def capture(_module, args):
            batch.append(tuple(v.detach().clone() for v in args))

        hook = layer.mlp.experts.register_forward_pre_hook(capture)
        try:
            for i in range(runner.chunks):
                runner.forward_layer(layer, runner.embed(embed, i), i)
        finally:
            hook.remove()
        if len(batch) != 16:
            raise ValueError("missing expert routing")
        hidden, indices, weights = [torch.cat(items) for items in zip(*batch)]
        if hidden.shape != (4096, 2048) or indices.shape != (4096, 8) or weights.shape != indices.shape:
            raise ValueError("unexpected model geometry")
        result[name] = hidden, indices, weights
    return result["calibration"], result["evaluation"]


def samples(data, expert):
    x, ids, weights = data
    if expert is None:
        return x, torch.ones(len(x))
    row, slot = torch.where(ids == expert)
    return x[row], weights[row, slot].float()


def select_experts(ids):
    counts = torch.bincount(ids.flatten().long(), minlength=256)
    order = torch.argsort(counts, descending=True, stable=True)
    eligible = order[counts[order] >= 32]
    if len(eligible) < 8:
        raise ValueError("too few routed experts with calibration coverage")
    return eligible[torch.linspace(0, len(eligible) - 1, 8).round().long()].tolist()


def analyze(args):
    model, quant, data = args.model, args.ternary, args.data
    config = load_text_config(model)
    source = Qwen4LayerSource(config, SafetensorsCheckpoint(model))
    layer = source.load_layer(0, torch.device("cpu"))
    calibration, evaluation = inputs(source, config, data, layer)
    selected = select_experts(calibration[1])
    print("expert panel", selected, flush=True)
    report = dict(layer=0, selected=selected, sources=DATA, torch=torch.__version__,
                  config=sha256_file(model / "config.json"),
                  index=sha256_file(model / "model.safetensors.index.json"),
                  manifest=sha256_file(quant / "tritium-ternary.json"),
                  stored=sha256_file(quant / "layer-00.safetensors"),
                  routes=[digest(split[1]) for split in (calibration, evaluation)])
    yield report
    with safe_open(str(quant / "layer-00.safetensors"), framework="pt") as package:
        for expert in [None, *selected]:
            start = time.monotonic()
            x, train_routes = samples(calibration, expert)
            held, routes = samples(evaluation, expert)
            tag = "shared" if expert is None else f"expert-{expert}"
            if len(held) == 0:
                yield dict(tensor=tag, skipped="no held-out hits", calibration_rows=len(x))
                continue
            if expert is None:
                key = "mlp.shared_expert.gate_proj.weight"
                w = layer.mlp.shared_expert.gate_proj.weight
            else:
                key = "mlp.experts.gate_up_proj"
                w = layer.mlp.experts.gate_up_proj[expert, :512]
            # Use the same 64 output channels of the gate projection for all fits.
            prefix = LAYER_PREFIX.format(0) + key
            pair = []
            for suffix in (".trits_d2", ".scales"):
                view = package.get_slice(prefix + suffix)
                pair.append(view[:, :512] if expert is None else view[:, expert, :512])
            t, s = pair
            t, s = unpack_trits_d2(t[:, ::8].contiguous()), s[:, ::8].contiguous()
            if t.shape != (2, 64, 2048) or s.shape != (2, 64, 16):
                raise ValueError("expected P2 G128")
            result = evaluate(w[::8].contiguous(), (t,s), x, held, routes, tag, args.study)
            result.update(seconds=time.monotonic() - start, train_route_energy=train_routes.square().sum().item(),
                          held_route_energy=routes.square().sum().item(),
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            print(tag, len(x), len(held), result["seconds"], flush=True)
            yield result
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "ternary", "data", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--study", choices=("initial", "anchored"), default="initial")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(1)
    with args.output.open("x") as file:
        for record in analyze(args):
            print(json.dumps(record, allow_nan=False), file=file, flush=True)


if __name__ == "__main__":
    main()
