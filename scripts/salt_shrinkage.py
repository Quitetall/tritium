"""Compare fixed-size SALT row assignments with disjoint Qwen4 route panels."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import salt_expert_cap as cap
import torch
from safetensors import safe_open
from salt_expert_cap import moe, route
from torch.nn import functional as F

PREVIOUS = cap.PRIOR.parent.parent / "expert-cap-20261223/trials.jsonl"
PREVIOUS_SHA = "88c172cf0d87deed06ee0ba75f00e32e63b922d9c5f7c2328bf3055e67532bc0"
PANELS = {
    "calibration": moe.SPLITS["calibration"],
    "cal6": "ffa5472c7317d676382a1d24babcfaba49f0c59c2ef846e397325b7caaa06103",
    "cal7": "a15620ce00e00b1daac7000b615ca8337e12cfa1b300bb85e78aaeec492aca34",
    "cal8": "97b9c8e960e97a2fe24abd7efdf41503641165b8a1f4b5a1e862e73152908959",
    "eval0": "105ef205562d2a93b2dedc54d3ceb08a55babb4b54a3cf73292ad679edd08c5b",
}
METHODS = ("direct16", "prior16", "direct32", "prior32")
ARMS = ("p2", "p3", *(f"{m}-{n}" for m in METHODS for n in cap.BUDGETS))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def panels(path):
    old = cap.panels(path)
    early = moe.sequences(path)
    used = [
        *route.reserve_subsets(path).values(),
        route.subsets(path)["check"],
        early["evaluation"],
        old["check4"],
        old["check5"],
    ]
    seen = set(map(moe.digest, torch.cat(used)))
    require(len(seen) == 112, "earlier panel overlap")
    result = {"calibration": old["calibration"]}
    for key in ("cal6", "cal7", "cal8", "eval0"):
        file = "evaluation" if key == "eval0" else "calibration"
        indices = (
            slice(0, None, 2) if file == "evaluation" else slice(int(key[-1]), None, 9)
        )
        raw = torch.load(path / (file + ".pt"), weights_only=True, map_location="cpu")
        ids = raw["input_ids"][indices, :256].long().contiguous()
        hashes = set(map(moe.digest, ids))
        require(
            ids.shape == (16, 256)
            and len(hashes) == 16
            and not hashes & seen
            and moe.digest(ids) == PANELS[key],
            key,
        )
        seen.update(hashes)
        result[key] = ids
    require(len(seen) == 176, "panel count")
    return result


def load(args):
    files = {
        "config": args.model / "config.json",
        "index": args.model / "model.safetensors.index.json",
        "manifest": args.ternary / "tritium-ternary.json",
        "layer": args.ternary / "layer-00.safetensors",
    }
    require(
        {k: moe.sha256_file(v) for k, v in files.items()} == moe.FILES, "wrong source"
    )
    samples = panels(args.data)
    config = moe.load_text_config(args.model)
    require(config.hidden_act == "silu", "wrong expert activation")
    source = moe.Qwen4LayerSource(config, moe.SafetensorsCheckpoint(args.model))
    cpu = torch.device("cpu")
    layer = source.load_layer(0, cpu)
    embed = source.dense(moe.LANGUAGE_PREFIX + "embed_tokens.weight", cpu)
    data = {k: moe.capture(config, layer, embed, ids) for k, ids in samples.items()}
    return files["layer"], layer, data


def background(x):
    """Use the same rows regardless of routing. Check rows never enter this prior."""
    require(x.ndim == 2 and len(x) == 4096, "expected sixteen 256-token sequences")
    return x[8::16].contiguous()


def augment(x, weights, prior):
    """Combine routed rows and a fixed mass of ordinary calibration activations."""
    require(
        x.ndim == prior.ndim == 2 and x.shape[1] == prior.shape[1] and len(prior) > 0,
        "prior rows",
    )
    require(
        weights.shape == (len(x), 1)
        and weights.isfinite().all()
        and (weights >= 0).all(),
        "route weights",
    )
    squared = weights.double().square()
    mass = float(squared.sum())
    if not mass:
        return prior, weights.new_ones((len(prior), 1)), 0.0
    effective = mass * mass / float(squared.square().sum())
    scale = (64 * mass / (len(prior) * effective)) ** 0.5
    extra = weights.new_full((len(prior), 1), scale)
    require(extra.isfinite().all() and (extra > 0).all(), "nonfinite or zero prior")
    return torch.cat((x, prior)), torch.cat((weights, extra)), effective


def routed(data, index):
    x, ids, weights = data
    pos, slot = torch.where(ids == index)
    return x[pos], weights[pos, slot, None], pos


def fits(first, second, prior):
    x, w = first
    for n in (16, 32):
        if n == 32:
            x, w = (torch.cat(pair) for pair in zip(first, second, strict=True))
        more, combined, effective = augment(x, w, prior)
        yield f"direct{n}", x, w, effective
        yield f"prior{n}", more, combined, effective


def plan(weights, gate, down, first, second, prior):
    choices = {}
    effective = {}
    for method, x, w, n in fits(first, second, prior):
        effective[method] = n
        for tag, budget, ids in cap.fit_options(weights, gate, down, x, w):
            if tag != "refit":
                continue
            g, d = ids
            require(
                16 * len(g) + 2 * len(d) == cap.BASE * budget // moe.EXPERTS,
                "expert plane count",
            )
            choices[f"{method}-{budget}"] = ids
    require(set(choices) == set(ARMS[2:]), "missing method or budget")
    return choices, effective


def mask_record(g, d):
    gm, dm = cap.depth_masks(g, d, moe.HIDDEN)
    flags = torch.cat((gm[: moe.HIDDEN // 4], dm))
    return {"gate": len(g), "down": len(d), "mask": moe.digest(flags)}


def score(index, split, buffers, data, choices, weights, gate, down):
    x, r, pos = routed(data, index)
    wg, wd = weights
    a, u = gate
    b, v = down
    ref, _ = moe.output(x, wg, wd)
    p2, h2 = moe.output(x, a, b)
    p3, h3 = moe.output(x, u, v)
    counters = {"count": len(pos)}

    def add(key, y):
        buffers[key].index_add_(0, pos, y * r)
        if key != "reference":
            counters[key] = moe.energy((ref - y) * r)

    add("reference", ref)
    add("p2", p2)
    add("p3", p3)
    for name, (g, d) in choices.items():
        h = h2.clone()
        h[:, g] = h3[:, g]
        prediction = F.linear(h, b)
        prediction[:, d] = F.linear(h, v)[:, d]
        if index in (0, 1, 6, 166, 255):
            gm, dm = cap.depth_masks(g, d, moe.HIDDEN)
            explicit, _ = moe.output(
                x, cap.select_matrices(a, u, gm), cap.select_matrices(b, v, dm)
            )
            torch.testing.assert_close(
                prediction,
                explicit,
                atol=2e-5,
                rtol=2e-5,
                msg=f"nonlinear projection {split} {index} {name}",
            )
        add(name, prediction)
    return counters


def mixtures(key, buffers, ids):
    counts = [route.frequencies(rows, moe.EXPERTS) for rows in ids.split(256)]
    yield {
        "kind": "traffic",
        "split": key,
        **{k: [int(c[k].sum()) for c in counts] for k in ("serial", "reuse8")},
    }
    ref = buffers["reference"]

    def energy(rows):
        return rows.double().reshape(16, -1).square().sum(1)

    norm = energy(ref)
    for name in ARMS:
        loss = energy(ref - buffers[name])
        require(
            loss.isfinite().all() and norm.isfinite().all() and (norm > 0).all(),
            "nonfinite mixture",
        )
        yield {
            "kind": "mixture",
            "split": key,
            "arm": name,
            "norm": norm.tolist(),
            "loss": loss.tolist(),
            "relative": float(loss.sum() / norm.sum()),
            "output": moe.digest(buffers[name]),
            "shared_q8_bytes": buffers["shared"],
        }


def read(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, path)
    return [json.loads(l) for l in data.splitlines()]


def run(args):
    start = time.monotonic()
    earlier = read(PREVIOUS, PREVIOUS_SHA)
    old = {r["expert"]: r for r in earlier if r["kind"] == "expert"}
    matrices = {
        r["expert"]: r for r in read(cap.PRIOR, cap.PRIOR_SHA) if r["kind"] == "expert"
    }
    require(set(matrices) == set(old) == set(range(moe.EXPERTS)), "incomplete controls")
    package, layer, data = load(args)
    tensors = {k: list(map(moe.digest, v)) for k, v in data.items()}
    prior = background(data["calibration"][0])
    info = cap.inputs_record(data)
    for key in ("torch", "files", "prior_sha256", "datasets", "source"):
        require(info[key] == earlier[0][key], f"input drift {key}")
    require(
        tensors["calibration"] == earlier[0]["tensors"]["calibration"],
        "routing changed",
    )
    yield info | {
        "panels": PANELS,
        "prior": moe.digest(prior),
        "previous": PREVIOUS_SHA,
        "runner": moe.sha256_file(Path(__file__)),
    }
    buffers = {}
    with (
        safe_open(str(package), framework="pt") as pack,
        args.staging.open("xb") as staging,
    ):
        for k, (x, _, _) in data.items():
            ref, shared, size = moe.shared(x, layer, pack)
            buffers[k] = {
                "reference": ref,
                "shared": size,
                **{n: shared.clone() for n in ARMS},
            }
        for i in range(moe.EXPERTS):
            wg = layer.mlp.experts.gate_up_proj[i].float()
            wd = layer.mlp.experts.down_proj[i].float()
            first = routed(data["calibration"], i)[:2]
            second = routed(data["cal6"], i)[:2]
            inter = moe.output(first[0], wg, wd)[1]
            gate, gplanes = cap.matrix(
                pack, "gate_up_proj", i, wg, first[0], matrices[i]["gate_up"]
            )
            down, dplanes = cap.matrix(
                pack, "down_proj", i, wd, inter, matrices[i]["down"]
            )
            choices, counts = plan((wg, wd), gate, down, first, second, prior)
            selection = {k: mask_record(*ids) for k, ids in choices.items()}
            for n in cap.BUDGETS:
                require(
                    selection[f"direct16-{n}"] == old[i]["selection"][f"refit-{n}"],
                    f"control mask {i} {n}",
                )
            gm, dm = cap.depth_masks(*choices["prior32-64"], moe.HIDDEN)
            staged = {
                "gate_up": cap.write_planes(staging, gplanes, gm),
                "down": cap.write_planes(staging, dplanes, dm),
            }
            scores = {
                k: score(i, k, buffers[k], d, choices, (wg, wd), gate, down)
                for k, d in data.items()
            }
            for arm in ("p2", "p3", *(f"direct16-{n}" for n in cap.BUDGETS)):
                control = old[i]["metrics"]["calibration"][
                    arm.replace("direct16", "refit")
                ]
                require(
                    scores["calibration"][arm] == control, f"expert control {i} {arm}"
                )
            yield {
                "kind": "expert",
                "expert": i,
                "effective": counts,
                "selection": selection,
                "metrics": scores,
                "staging": staged,
            }
            if (i + 1) % 16 == 0:
                print(
                    "experts",
                    i + 1,
                    "wall",
                    round(time.monotonic() - start),
                    flush=True,
                )
    controls = {
        v["arm"]: v
        for v in earlier
        if v["kind"] == "mixture" and v["split"] == "calibration"
    }
    for key, batch in buffers.items():
        for record in mixtures(key, batch, data[key][1]):
            if key == "calibration" and record["kind"] == "mixture":
                original = record["arm"].replace("direct16", "refit")
                if original in controls:
                    require(
                        record | {"arm": original} == controls[original],
                        "mixture replay",
                    )
            yield record
    yield {
        "kind": "end",
        "seconds": time.monotonic() - start,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "staging_sha256": moe.sha256_file(args.staging),
        "staging_bytes": args.staging.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "ternary", "data", "output", "staging"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    with args.output.open("x") as out:
        for record in run(args):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
