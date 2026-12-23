#!/usr/bin/env python3
"""Fit optional SALT residuals against separate storage and routed payload budgets."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from safetensors import safe_open
import torch

import salt_moe_output as moe


# Each upgrade is one group of 512 by 2048 weights for down, two for gate/up
# or three for both. A joint upgrade uses its measured nonlinear gain.
OPTIONS = ("p2_loss", "down_loss", "gate_loss", "p3_loss")
HOLDOUT = "10d7b1b1fe4b685b87f39f3e2022ca430c8f4614c9312ec0ba173bdcb6ea8deb"
BUDGETS = (32, 64, 128)
RESERVE_PANELS = {
    2: "9ba622fb7d5f21e3a9c56342f688022815e34582663b36c0b7475f305f937481",
    3: "f782372cad60c96bfc60c3cde0bf6cff70f05a35f99f16885295a1572296b6dc",
}


def subsets(root):
    earlier = moe.sequences(root)
    cal = torch.load(root / "calibration.pt", map_location="cpu", weights_only=True)["input_ids"]
    hold = cal[1::9, :256].long().contiguous()
    if hold.shape != (16, 256) or moe.digest(hold) != HOLDOUT:
        raise ValueError("wrong check sequences")
    old = set(map(moe.digest, torch.cat(list(earlier.values()))))
    new = set(map(moe.digest, hold))
    if len(new) != len(hold) or new & old:
        raise ValueError("panel overlap")
    return dict(calibration=earlier["calibration"], check=hold)


def reserve_subsets(root):
    previous = subsets(root)
    inputs = torch.load(root / "calibration.pt", map_location="cpu", weights_only=True)["input_ids"]
    seen = set(map(moe.digest, torch.cat(list(previous.values()))))
    rows = dict(calibration=previous["calibration"])
    for start, checksum in RESERVE_PANELS.items():
        x = inputs[start::9, :256].long().contiguous()
        keys = set(map(moe.digest, x))
        if x.shape != (16, 256) or moe.digest(x) != checksum or len(keys) != 16 or seen & keys:
            raise ValueError("wrong reserve panel")
        seen.update(keys)
        rows[f"check{start}"] = x
    return rows


def frequencies(ids, experts):
    if (ids.ndim != 2 or not ids.numel() or len(ids) % 8 or (ids < 0).any()
            or (ids >= experts).any() or (ids.sort().values.diff() == 0).any()):
        raise ValueError("bad route indices")
    unique = torch.zeros(len(ids)//8, experts, dtype=torch.bool)
    unique.scatter_(1, ids.reshape(len(unique), -1), True)
    return dict(serial=torch.bincount(ids.flatten(), minlength=experts).numpy(),
                reuse8=unique.sum(0).numpy())


def cost(plan, counts):
    # One slot map can serve both tensors only when their assignments coincide.
    depth = torch.tensor(plan, dtype=torch.long)
    n = len(depth)
    if not n or depth.ndim != 1 or (depth < 0).any() or (depth > 3).any():
        raise ValueError("invalid options")
    maps = set()
    for flag in (1, 2):
        subset = tuple(torch.where((depth & flag) != 0)[0].tolist())
        slots = moe.extra_plane_slots(n, subset)
        if tuple(moe.slot_experts(slots)) != subset:
            raise ValueError("invalid slot map")
        if 0 < len(subset) < n:
            maps.add(subset)
    size = {}
    for key, block in (("d2", 68), ("b3", 56)):
        unit = moe.WEIGHTS // 3 // 256 * block
        table = int((depth+6).sum()) * unit + len(maps)*n*4
        size[key] = dict(bytes=table, bpw=8*table/(n*moe.WEIGHTS), map_bytes=len(maps)*n*4)
        for name, hits in counts.items():
            size[key][name] = int(hits @ (depth.numpy()+6)) * unit
    return size


def solve(gain, hits, space, limit, *, whole=False):
    """Exact storage DP inside a traffic-price search, with a dual upper bound.

    An entry in the DP holds the best score using at most its capacity.
    The candidate at every price gives either a feasible assignment or a
    dual upper bound (or both). Return the best feasible assignment seen.
    """
    gain = np.asarray(gain, dtype=np.float64)
    hits = np.asarray(hits)
    if (hits.ndim != 1 or not len(hits) or hits.dtype.kind not in "iu"
            or (hits < 0).any() or gain.shape != (len(hits), 4)
            or not np.isfinite(gain).all() or (gain[:, 0] != 0).any()
            or not 0 <= space <= 3*len(hits) or limit < 0):
        raise ValueError("bad allocation inputs")
    options = (3,) if whole else (1, 2, 3)
    prices = hits[:, None]*np.arange(4)
    selected = np.arange(len(hits))
    best = np.zeros(len(hits), dtype=np.int64)
    achieved = 0.
    bound = float("inf")
    back = np.empty((len(hits), space+1), dtype=np.uint8)

    def search(price):
        nonlocal achieved, bound, best
        values = gain-price*prices
        prev = np.zeros(space+1)
        back.fill(0)
        for expert, row in enumerate(values):
            new = prev.copy()
            for option in options:
                if option > space:
                    continue
                candidate = prev[:-option]+row[option]
                better = candidate > new[option:]
                back[expert, option:][better] = option
                np.maximum(new[option:], candidate, out=new[option:])
            prev = new
        plan = np.empty(len(hits), dtype=np.int64)
        left = space
        for expert in range(len(hits)-1, -1, -1):
            plan[expert] = back[expert, left]
            left -= plan[expert]
        bound = min(bound, float(prev[space])+price*limit)
        value = float(gain[selected, plan].sum())
        traffic = int(plan @ hits)
        if traffic <= limit and value > achieved:
            best, achieved = plan, value
        return traffic

    if search(0.) > limit:
        # Beyond this price every positive-traffic option has negative score.
        lo, hi = 0., max(1., 2.*float(gain.max()))
        if search(hi) > limit:
            raise ValueError("unbounded price")
        for _ in range(32):
            mid = (lo+hi)/2
            if search(mid) > limit:
                lo = mid
            else:
                hi = mid
    if best.sum() > space or best @ hits > limit or bound+1e-9*max(1., achieved) < achieved:
        raise ValueError("invalid budget or bound")
    return dict(plan=best.tolist(), gain=achieved, upper=max(bound, achieved),
                used=int(best.sum()), reads=int(hits @ best), space=space, limit=limit)


def policies(calibration, counts, *, reserve=False):
    gain = np.asarray([[item["p2_loss"]-item[key] for key in OPTIONS] for item in calibration])
    for n in BUDGETS:
        space = 3*n
        modes = ("serial", "reuse8") if reserve else ("static", "serial", "reuse8")
        for mode in modes:
            hits = counts["serial" if mode == "static" else mode]
            limit = int(hits.sum())*3
            if mode != "static":
                limit = limit*n//len(hits)
            if reserve:
                for percent in (0, 10, 20):
                    result = solve(gain, hits, space, limit*(100-percent)//100)
                    yield dict(planes="matrix", budget=n, mode=mode, reserve=percent,
                               nominal=limit, **result)
            else:
                for whole in (True, False):
                    result = solve(gain, hits, space, limit, whole=whole)
                    yield dict(planes="whole" if whole else "matrix", budget=n, mode=mode, **result)


def compose(buf, ids, plan):
    choices = torch.tensor(plan)[ids]
    pred = buf["base"].clone()
    for slot in range(ids.shape[1]):
        for index, name in enumerate(("down_delta", "gate_delta", "changes"), 1):
            active = choices[:, slot] == index
            pred[active] += buf[name][active, slot]
    return pred


def score(buf, ids, plan, counts):
    pred = compose(buf, ids, plan)
    ref = buf["reference"]
    loss = (ref-pred).double().reshape(16, -1).square().sum(1)
    norm = ref.double().reshape(16, -1).square().sum(1)
    if not loss.isfinite().all() or not (norm > 0).all():
        raise ValueError("nonfinite or degenerate output")
    return dict(loss=loss.tolist(), energy=norm.tolist(), result=moe.digest(pred),
                relative=float(loss.sum()/norm.sum()), **cost(plan, counts))


def run(args):
    begin = time.monotonic()
    paths = dict(config=args.model / "config.json", index=args.model / "model.safetensors.index.json",
                 manifest=args.ternary / "tritium-ternary.json", layer=args.ternary / "layer-00.safetensors")
    if any(moe.sha256_file(path) != moe.FILES[key] for key, path in paths.items()):
        raise ValueError("wrong BF16 source or P2 layer")
    config = moe.load_text_config(args.model)
    if config.hidden_act != "silu":
        raise ValueError("wrong activation")
    source = moe.Qwen4LayerSource(config, moe.SafetensorsCheckpoint(args.model))
    layer = source.load_layer(0, torch.device("cpu"))
    embed = source.dense(moe.LANGUAGE_PREFIX+"embed_tokens.weight", torch.device("cpu"))
    sample = reserve_subsets(args.data) if args.reserve else subsets(args.data)
    data = {k: moe.capture(config, layer, embed, v) for k, v in sample.items()}
    if moe.digest(data["calibration"][1]) != moe.CAL_ROUTES:
        raise ValueError("calibration drift")
    counts = {k: frequencies(v[1], moe.EXPERTS) for k, v in data.items()}
    yield dict(kind="inputs", files=moe.FILES, datasets=moe.DATA, torch=torch.__version__,
               code=[moe.sha256_file(Path(p)) for p in (__file__, moe.__file__)],
               subsets={k: moe.digest(v) for k, v in sample.items()},
               tensors={k: list(map(moe.digest, v)) for k, v in data.items()},
               counts={k: {j: x.tolist() for j, x in v.items()} for k, v in counts.items()})
    with safe_open(str(paths["layer"]), framework="pt") as package:
        buffers, records = moe.accumulate(data, layer, package, matrix_changes=True)
    for record in records:
        yield dict(kind="expert", **record)
    controls = [dict(mode="control", planes=name, plan=[i]*moe.EXPERTS)
                for i, name in enumerate(("p2", "down", "gate", "p3"))]
    plans = list(policies([r["calibration"] for r in records], counts["calibration"],
                          reserve=args.reserve))
    if args.reserve:
        for k, (_, ids, _) in data.items():
            samples = [frequencies(group, moe.EXPERTS) for group in ids.split(256)]
            if len(samples) != 16:
                raise ValueError("incomplete route counts")
            yield dict(kind="sequence_counts", split=k,
                       counts={mode: [sample[mode].tolist() for sample in samples]
                               for mode in ("serial", "reuse8")})
    for policy in controls + plans:
        result = dict(kind="mixture", **policy)
        for split in data:
            ids = data[split][1]
            buf = buffers[split]
            result[split] = score(buf, ids, policy["plan"], counts[split])
            result[split]["shared_q8_bytes"] = buf["q8_bytes"]
            if policy["planes"] in ("gate", "down"):
                torch.testing.assert_close(compose(buf, ids, policy["plan"]), buf[policy["planes"]],
                                           rtol=2e-5, atol=1e-6)
        yield result
    yield dict(kind="end", seconds=time.monotonic()-begin,
               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "ternary", "data", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--reserve", action="store_true",
                        help="use two separate panels and reserve 0, 10 or 20 percent of extra payload")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    with args.output.open("x") as stream:
        for row in run(args):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
