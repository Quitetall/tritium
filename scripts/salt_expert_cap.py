"""Check fixed per-expert residual budgets on held-out layer-zero Qwen4 routes.

The calibration step sees one expert at a time. A chosen plan is frozen for all
its calls. No per-request plane selection or change to checkpoint loading.
"""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import salt_moe_output as moe
import salt_route_budget as route
import torch
from safetensors import safe_open
from salt_frontier import b3_tile_bytes
from torch.nn import functional as F

PRIOR = (
    Path(__file__).resolve().parents[1]
    / "docs/experiments/salt/route-reserve-20261222/reserve.jsonl"
)
PRIOR_SHA = "1e48d35595b25096e63107e8941b811bad8e12278435717ea958171dcc92e592"
PANELS = {
    4: "bd0cb51559110e460278a9ac0c12aaa3320266eac89293ed2943e3c1ff0f62da",
    5: "2f49f23347b0c4d1ded2f44d198a6c5f051b182d49b54e7198f96dd6c247dfd4",
}
BUDGETS = (32, 64, 128)
BASE = moe.WEIGHTS // 256
METHODS = ("weight", "output", "refit")
# Counts are in pairs of tiles. A two-tile down row and a sixteen-tile
# gate/up channel each preserve all of the original 256-wide allocations.
PAIR_COST = 8


def panels(data):
    old = route.reserve_subsets(data)
    seen = set(
        map(
            moe.digest,
            torch.cat(
                [
                    *old.values(),
                    route.subsets(data)["check"],
                    moe.sequences(data)["evaluation"],
                ]
            ),
        )
    )
    if len(seen) != 80:
        raise ValueError("unexpected earlier panel overlap")
    raw = torch.load(data / "calibration.pt", map_location="cpu", weights_only=True)[
        "input_ids"
    ]
    result = {"calibration": old["calibration"]}
    for offset, expected in PANELS.items():
        subset = raw[offset::9, :256].long().contiguous()
        keys = set(map(moe.digest, subset))
        if (
            subset.shape != (16, 256)
            or len(keys) != 16
            or keys & seen
            or moe.digest(subset) != expected
        ):
            raise ValueError("invalid development panel")
        result[f"check{offset}"] = subset
        seen.update(keys)
    return result


def layers(dataset, model, quant):
    files = {
        "config": model / "config.json",
        "index": model / "model.safetensors.index.json",
        "manifest": quant / "tritium-ternary.json",
        "layer": quant / "layer-00.safetensors",
    }
    if any(moe.sha256_file(p) != moe.FILES[k] for k, p in files.items()):
        raise ValueError("unrecognized P2 source")
    samples = panels(dataset)
    config = moe.load_text_config(model)
    if config.hidden_act != "silu":
        raise ValueError("wrong expert activation")
    source = moe.Qwen4LayerSource(config, moe.SafetensorsCheckpoint(model))
    cpu = torch.device("cpu")
    layer = source.load_layer(0, cpu)
    embed = source.dense(moe.LANGUAGE_PREFIX + "embed_tokens.weight", cpu)
    inputs = {k: moe.capture(config, layer, embed, ids) for k, ids in samples.items()}
    if moe.digest(inputs["calibration"][1]) != moe.CAL_ROUTES:
        raise ValueError("calibration routes changed")
    return files["layer"], layer, inputs


def matrix(package, name, index, weight, calibration, prior):
    stem = moe.LAYER_PREFIX.format(0) + "mlp.experts." + name
    codes = package.get_slice(stem + ".trits_d2")[:, index].contiguous()
    scales = package.get_slice(stem + ".scales")[:, index].contiguous()
    trits = moe.unpack_trits_d2(codes)
    if trits.shape != (2, *weight.shape) or scales.shape != (
        2,
        len(weight),
        weight.shape[1] // 128,
    ):
        raise ValueError("invalid expert shape")
    if scales.dtype != torch.float16 or not torch.equal(
        codes, moe.pack_trits_d2(trits)
    ):
        raise ValueError("noncanonical input")
    base = moe.dequantize_planes(trits, scales)
    extra = moe.fit_extra(weight, base, calibration)
    extended = base + moe.dequantize_planes(*extra)
    if not torch.isfinite(extended).all():
        raise ValueError("nonfinite expert")
    identity = [
        weight,
        codes,
        scales,
        base,
        extended,
        moe.pack_trits_d2(extra[0]),
        extra[1],
    ]
    keys = ["source", "d2", "scales", "p2", "p3", "extra_codes", "extra_scales"]
    if any(moe.digest(t) != prior[k] for k, t in zip(keys, identity, strict=True)):
        raise ValueError(f"expert {index} {name} differs from frozen control")
    return (base, extended), (
        torch.cat((trits, extra[0])),
        torch.cat((scales, extra[1])),
    )


def ordered(gain):
    if gain.ndim != 1 or not len(gain) or not gain.isfinite().all():
        raise ValueError("expected finite vector")
    return gain.argsort(descending=True, stable=True)


def allocate(gate, down, units):
    """Exact separable optimum with stable IDs. Ties favor more down rows."""
    if type(units) is not int or not 0 <= units <= len(down) + PAIR_COST * len(gate):
        raise ValueError("bad budget")
    gi, di = ordered(gate), ordered(down)

    def prefix(values, order):
        return F.pad(values[order].double().cumsum(0), (1, 0))

    low = max(0, (units - len(down) + PAIR_COST - 1) // PAIR_COST)
    high = min(len(gate), units // PAIR_COST)
    if low > high:
        raise ValueError("unreachable budget")
    options = torch.arange(low, high + 1)
    scores = prefix(gate, gi)[options] + prefix(down, di)[units - PAIR_COST * options]
    count = int(options[scores.argmax()])
    return gi[:count], di[: units - PAIR_COST * count]


def selection(width, ids):
    if (
        ids.ndim != 1
        or ids.dtype != torch.long
        or (ids < 0).any()
        or (ids >= width).any()
        or ids.unique().numel() != len(ids)
    ):
        raise ValueError("invalid row selection")
    flags = torch.zeros(width, dtype=torch.bool)
    flags[ids] = True
    return flags


def score_down(target, base, upgraded, route_weight):
    # Output rows do not interact for fixed hidden activations.
    return (
        ((target - base) * route_weight).double().square()
        - ((target - upgraded) * route_weight).double().square()
    ).sum(0)


def fit_options(weights, gate, down, cal, route_weight):
    """Predict response in calibration space, then retest nonlinear interactions."""
    wg, wd = weights
    a, u = gate
    b, v = down
    middle = len(b.T)
    if len(a) != 2 * middle or len(b) != 4 * middle:
        raise ValueError("expected 4:1 expert geometry")

    def energy(w):
        return w.double().square().sum(1)

    wg_gain = (energy(wg - a) - energy(wg - u)).view(2, -1).sum(0)
    wd_gain = energy(wd - b) - energy(wd - v)
    if (
        route_weight.shape != (len(cal), 1)
        or not route_weight.isfinite().all()
        or (route_weight < 0).any()
    ):
        raise ValueError("invalid route weights")
    if len(cal):
        target, _ = moe.output(cal, wg, wd)
        base, h2 = moe.output(cal, a, b)
        _, h3 = moe.output(cal, u, v)
        delta = h3 - h2
        error = target - base
        # The effect of changing one gate/up channel is a rank-one
        # contribution along its existing column in the P2 down matrix.
        projected = F.linear(error, b.T)
        gain = (
            2 * projected.double() * delta.double()
            - delta.double().square() * energy(b.T)
        )
        g = (gain * route_weight.double().square()).sum(0)
        d = score_down(target, base, F.linear(h2, v), route_weight)
    else:
        g, d = wg_gain, wd_gain
    order = ordered(g)
    for budget in BUDGETS:
        units = budget * (middle * PAIR_COST + len(b)) // moe.EXPERTS
        yield "weight", budget, allocate(wg_gain, wd_gain, units)
        naive = allocate(g, d, units)
        yield "output", budget, naive
        if not len(cal):
            yield "refit", budget, naive
            continue
        # Re-evaluate complete gate prefixes on calibration rows. Each
        # prefix has a fresh exact down-row choice after the nonlinearities.
        minimum = max(0, (units - len(b) + PAIR_COST - 1) // PAIR_COST)
        maximum = min(middle, units // PAIR_COST)
        grid = sorted(
            {minimum + (maximum - minimum) * i // 4 for i in range(5)} | {len(naive[0])}
        )
        best = None
        for n in grid:
            gi = order[:n]
            activity = h2.clone()
            activity[:, gi] = h3[:, gi]
            y2 = F.linear(activity, b)
            y3 = F.linear(activity, v)
            gains = score_down(target, y2, y3, route_weight)
            di = ordered(gains)[: units - PAIR_COST * n]
            pred = y2.clone()
            pred[:, di] = y3[:, di]
            loss = moe.energy((target - pred) * route_weight)
            if best is None or loss < best[0]:
                best = (loss, gi, di)
        yield "refit", budget, best[1:]


def depth_masks(gi, di, hidden):
    gm = selection(hidden // 4, gi)
    dm = selection(hidden, di)
    return gm.repeat(2), dm


def select_matrices(a, b, flags):
    return torch.where(flags[:, None], b, a)


def record_planes(planes, selected):
    trits, scales = planes
    if (
        trits.ndim != 3
        or trits.shape[0] != 3
        or trits.shape[-1] % 256
        or scales.shape != (*trits.shape[:2], trits.shape[-1] // 128)
    ):
        raise ValueError("invalid wire geometry")
    if (
        scales.dtype != torch.float16
        or not scales.isfinite().all()
        or (scales < 0).any()
    ):
        raise ValueError("invalid scales")
    if selected.shape != (trits.shape[1],) or selected.dtype != torch.bool:
        raise ValueError("bad row flags")
    flags = selected.repeat_interleave(trits.shape[-1] // 256)
    depths = flags.to(torch.uint8) + 2
    keep = torch.arange(3) < depths[:, None]
    payload = trits.view(3, -1, 256).permute(1, 0, 2)[keep].contiguous()
    factors = scales.view(3, -1, 2).permute(1, 0, 2)[keep].contiguous()
    if ((factors == 0) & payload.view(-1, 2, 128).ne(0).any(-1)).any():
        raise ValueError("nonzero trits on zero scale")
    d2 = moe.pack_trits_d2(payload)
    if not torch.equal(moe.unpack_trits_d2(d2), payload):
        raise ValueError("invalid packed trits")
    return depths, d2, factors


def write_planes(dst, planes, mask):
    depths, d2, factors = record_planes(planes, mask)
    for t in (depths, d2):
        dst.write(t.numpy().tobytes())
    dst.write(factors.numpy().astype("<f2", copy=False).tobytes())
    # Also run an independent B3 roundtrip, without preserving model bytes.
    b3 = b3_tile_bytes(moe.unpack_trits_d2(d2))
    return {
        "depths": moe.digest(depths),
        "d2": moe.digest(d2),
        "b3": moe.digest(b3),
        "scales": moe.digest(factors),
        "planes": len(d2),
        "tiles": len(depths),
    }


def inputs_record(data):
    return {
        "kind": "inputs",
        "torch": torch.__version__,
        "files": moe.FILES,
        "datasets": moe.DATA,
        "prior_sha256": PRIOR_SHA,
        "tensors": {k: list(map(moe.digest, v)) for k, v in data.items()},
        "panels": PANELS,
        "source": {
            Path(p).name: moe.sha256_file(Path(p))
            for p in (__file__, route.__file__, moe.__file__)
        },
    }


def run(args):
    start = time.monotonic()
    if moe.sha256_file(PRIOR) != PRIOR_SHA:
        raise ValueError("changed reserve controls")
    previous = [json.loads(l) for l in PRIOR.read_bytes().splitlines()]
    old_experts = {v["expert"]: v for v in previous if v["kind"] == "expert"}
    old_arms = {v["planes"]: v for v in previous if v.get("mode") == "control"}
    if len(old_experts) != moe.EXPERTS:
        raise ValueError("incomplete control set")
    package, layer, data = layers(args.data, args.model, args.ternary)
    info = inputs_record(data)
    if info["tensors"]["calibration"] != previous[0]["tensors"]["calibration"]:
        raise ValueError("calibration tensors differ")
    yield info
    arms = ["p2", "p3"] + [f"{method}-{n}" for n in BUDGETS for method in METHODS]
    buffers = {}
    visited = {}
    with (
        safe_open(str(package), framework="pt") as pack,
        args.staging.open("xb") as staging,
    ):
        for key, (x, ids, _) in data.items():
            ref, shared, qbytes = moe.shared(x, layer, pack)
            visited[key] = torch.zeros_like(ids, dtype=torch.bool)
            buffers[key] = {
                "reference": ref,
                "shared": qbytes,
                **{k: shared.clone() for k in arms},
            }
        for index in range(moe.EXPERTS):
            wg = layer.mlp.experts.gate_up_proj[index].float()
            wd = layer.mlp.experts.down_proj[index].float()
            inputs, routes, prob = data["calibration"]
            pos, slot = torch.where(routes == index)
            cal = inputs[pos]
            inter = moe.output(cal, wg, wd)[1]
            expected = old_experts[index]
            gate, gplanes = matrix(
                pack, "gate_up_proj", index, wg, cal, expected["gate_up"]
            )
            down, dplanes = matrix(
                pack, "down_proj", index, wd, inter, expected["down"]
            )
            a, u = gate
            b, v = down
            plans = list(fit_options((wg, wd), gate, down, cal, prob[pos, slot, None]))
            selections = {}
            manifests = {}
            for method, n, (g, d) in plans:
                name = f"{method}-{n}"
                mask = depth_masks(g, d, moe.HIDDEN)
                if 16 * len(g) + 2 * len(d) != BASE * n // moe.EXPERTS:
                    raise ValueError("invalid per-expert cap")
                packed = torch.cat((mask[0][: len(wd.T)], mask[1])).numpy()
                selections[name] = {
                    "gate": len(g),
                    "down": len(d),
                    "mask": hashlib.sha256(packed).hexdigest(),
                }
                if name == "refit-64":
                    manifests = {
                        "gate_up": write_planes(staging, gplanes, mask[0]),
                        "down": write_planes(staging, dplanes, mask[1]),
                    }
            counters = {}
            for split, (x, ids, weights) in data.items():
                buf = buffers[split]
                pos, slot = torch.where(ids == index)
                visited[split][pos, slot] = True
                x0 = x[pos]
                r = weights[pos, slot, None]
                ref, _ = moe.output(x0, wg, wd)
                p2, h2 = moe.output(x0, a, b)
                p3, h3 = moe.output(x0, u, v)
                now = {"count": len(pos)}
                for name, y in (("reference", ref), ("p2", p2), ("p3", p3)):
                    buf[name].index_add_(0, pos, y * r)
                    if name != "reference":
                        now[name] = moe.energy((ref - y) * r)
                if split == "calibration":
                    for k in ("p2", "p3"):
                        if now[k] != expected[split][k + "_loss"]:
                            raise ValueError(f"changed {k} calibration expert {index}")
                for method, n, (g, d) in plans:
                    name = f"{method}-{n}"
                    h = h2.clone()
                    h[:, g] = h3[:, g]
                    result = F.linear(h, b)
                    result[:, d] = F.linear(h, v)[:, d]
                    if index in (0, 1, 166, 255):
                        gm, dm = depth_masks(g, d, moe.HIDDEN)
                        explicit, _ = moe.output(
                            x0, select_matrices(a, u, gm), select_matrices(b, v, dm)
                        )
                        torch.testing.assert_close(
                            result, explicit, atol=2e-5, rtol=2e-5
                        )
                    buf[name].index_add_(0, pos, result * r)
                    now[name] = moe.energy((ref - result) * r)
                counters[split] = now
            yield {
                "kind": "expert",
                "expert": index,
                "selection": selections,
                "metrics": counters,
                "staging": manifests,
            }
            if (index + 1) % 16 == 0:
                print("experts", index + 1, flush=True)
    for split, buf in buffers.items():
        if not visited[split].all():
            raise ValueError("incomplete routes")
        ids = data[split][1]
        counts = [route.frequencies(group, moe.EXPERTS) for group in ids.split(256)]
        yield {
            "kind": "traffic",
            "split": split,
            "serial": [int(r["serial"].sum()) for r in counts],
            "reuse8": [int(r["reuse8"].sum()) for r in counts],
        }
        ref = buf["reference"]
        norm = ref.double().reshape(16, -1).square().sum(1)
        for arm in arms:
            measured = (ref - buf[arm]).double().reshape(16, -1).square().sum(1)
            if not measured.isfinite().all() or not (norm > 0).all():
                raise ValueError("bad output error")
            if split == "calibration" and arm in old_arms:
                # The earlier P3 summation added slot deltas to the P2 sum.
                # Compare the same finite objective allowing FP32 order.
                torch.testing.assert_close(
                    measured,
                    torch.tensor(old_arms[arm][split]["loss"], dtype=torch.float64),
                    rtol=2e-5,
                    atol=1e-9,
                )
            yield {
                "kind": "mixture",
                "split": split,
                "arm": arm,
                "loss": measured.tolist(),
                "norm": norm.tolist(),
                "shared_q8_bytes": buf["shared"],
                "output": moe.digest(buf[arm]),
                "relative": float(measured.sum() / norm.sum()),
            }
    yield {
        "kind": "end",
        "seconds": time.monotonic() - start,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "staging_sha256": moe.sha256_file(args.staging),
        "staging_bytes": args.staging.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "ternary", "data", "staging", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    with args.output.open("x") as stream:
        for row in run(args):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
