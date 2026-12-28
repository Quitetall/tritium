"""Verify the frozen study grid and compute gain retention and per-seed endpoints."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from frontier_campaign import panel
from frontier_confirm import grid as confirmation_grid
from frontier_followup import cells
from frontier_tuned import ARMS, select


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root, name):
    rates = json.loads((root / "rates.json").read_bytes())
    dense = json.loads((root / "dense-rates.json").read_bytes())
    if name == "low":
        grid = []
        for size in (1, 2, 3, 4):
            pilots = [
                json.loads(
                    (root / "low-tune" / f"60-fixed-{size}-{rate}.json").read_bytes()
                )
                for rate in (64.0, 256.0, 1024.0)
            ]
            require(
                all(
                    x["seed"] == 60
                    and x["size"] == size
                    and x["pilot"]
                    and x["steps"] == 200
                    for x in pilots
                ),
                "invalid low pilot",
            )
            best = min(pilots, key=lambda x: x["final"])["rate"]
            grid.extend((s, "fixed", size, best) for s in (62, 63, 64))
    elif name == "sized":
        selected = select(root)
        require(
            selected == json.loads((root / "size-rates.json").read_bytes()),
            "pilot selection drift",
        )
        grid = [
            (seed, arm, size, selected[f"{arm}-{size}"])
            for seed in (62, 63, 64)
            for arm, sizes in ARMS.items()
            for size in sizes
        ]
    elif name == "follow":
        grid = list(cells(rates, dense))
    elif name in ("fine", "matched", "transfer"):
        grid = [
            (
                seed,
                k,
                size,
                dense["fixed"]
                if size == 100
                else rates["lora" if k == "lora" else "fixed"],
            )
            for seed, k, size in confirmation_grid(name)
        ]
    else:
        grid = [
            (seed, k, size, rates["lora" if k == "lora" else "fixed"])
            for seed, k, size in panel(name)
        ]
    output = []
    known = set()
    for seed, k, size, rate in grid:
        suffix = f"-{rate}" if name in ("sized", "low") else ""
        path = root / name / f"{seed}-{k}-{size}{suffix}.json"
        known.add(path.name)
        row = json.loads(path.read_bytes())
        require(
            (seed, k, size, rate)
            == tuple(row[f] for f in ("seed", "method", "size", "rate")),
            "cell identity",
        )
        require(
            not row["pilot"]
            and row["steps"] == 500
            and row["domain"] == ("rust" if name in ("rust", "transfer") else "wiki"),
            "study",
        )
        require(
            [r[0] for r in row["curve"]] == [100, 200, 300, 400, 500]
            and row["curve"][-1][1] == row["final"],
            "curve",
        )
        require(
            all(math.isfinite(x[1]) and 0 < x[1] < 100 for x in row["curve"]), "loss"
        )
        width, depth = (512, 5) if name == "scale" else (208, 3)
        n = 8 * depth * width**2
        trainable = (
            12 * depth * width * size
            if k == "lora"
            else size * 256
            if k == "compact"
            else round(n // 256 * size / 100) * 256
        )
        require(row["n"] == n and row["trainable"] == trainable, "geometry")
        if k == "lora":
            state = 8 * trainable + 8 * depth * 4
        else:
            state = trainable // 256 * 8 + (
                n if k == "retain" else 0 if k == "continuous" else trainable
            )
        require(row["state"] == state, "state accounting")
        expected_model = {
            "lora": trainable * 4,
            "compact": trainable,
            "continuous": n * 4,
        }.get(k, n)
        require(row["adapter_bytes"] == expected_model, "model accounting")
        require(
            (row["wiki_after"] is not None) == (name in ("rust", "transfer")),
            "retention",
        )
        output.append(row)
    require(known == {p.name for p in (root / name).glob("*.json")}, "unexpected trial")
    for field in ("initial", "base", "train_hash", "eval_hash", "wiki_initial"):
        require(len({r[field] for r in output}) == 1, "unpaired " + field)
    return output


def summary(rows):
    result = {}
    for method, size in sorted({(r["method"], r["size"]) for r in rows}):
        group = sorted(
            [r for r in rows if (r["method"], r["size"]) == (method, size)],
            key=lambda r: r["seed"],
        )
        require(len({x["seed"] for x in group}) == len(group), "duplicate")
        values = [r["final"] for r in group]
        r = group[0]
        result[f"{method}-{size}"] = {
            "mean": mean(values),
            "sd": stdev(values) if len(values) > 1 else None,
            "values": values,
            "gain": r["initial"] - mean(values),
            "positions": r["trainable"],
            "state": r["state"],
            "model": r["adapter_bytes"],
            "median_payload": median(x["payload"] for x in group),
            "median_rss": median(x["peak_kib"] for x in group) / 1024,
            "time": median(x["seconds"] for x in group),
            "forget": mean(x["wiki_after"] - x["wiki_initial"] for x in group)
            if r["wiki_after"] is not None
            else None,
        }
    return result


def threshold(rows):
    d = summary(rows)
    dense = d["fixed-100"]["gain"]
    peak = max(v["gain"] for k, v in d.items() if k.startswith("fixed-"))

    def minimum(target):
        return (
            min(
                (
                    int(k.split("-")[-1])
                    for k, v in d.items()
                    if k.startswith("fixed-") and v["gain"] >= target * 0.9
                ),
                default=None,
            )
            if target > 0
            else None
        )

    return {
        "dense_gain": dense,
        "best_gain": peak,
        "min_vs_dense": minimum(dense),
        "min_vs_best": minimum(peak),
    }


def report(root):
    wiki, follow, rust, scale = [
        load(root, name) for name in ("wiki", "follow", "rust", "scale")
    ]
    for field in ("base", "train_hash", "eval_hash", "initial"):
        require(wiki[0][field] == follow[0][field], "paired control drift")
    discovery = [r for r in wiki if r["size"] != 100] + [
        r for r in follow if r["seed"] <= 53
    ]
    held = [r for r in follow if r["seed"] >= 54]
    fine, matched, transfer = [load(root, k) for k in ("fine", "matched", "transfer")]
    for first, second in [(wiki, fine), (wiki, matched), (rust, transfer)]:
        require(
            all(
                first[0][k] == second[0][k]
                for k in ("base", "initial", "train_hash", "eval_hash")
            ),
            "confirmation drift",
        )
    sized = load(root, "sized") + load(root, "low")
    require(
        all(
            x["base"] == wiki[0]["base"]
            and x["train_hash"] == wiki[0]["train_hash"]
            and x["eval_hash"] == wiki[0]["eval_hash"]
            for x in sized
        ),
        "sweep drift",
    )
    data = {
        "fine": fine,
        "matched": matched,
        "transfer": transfer,
        "sized": sized,
        "wiki": wiki,
        "tuned": discovery,
        "held": held,
        "rust": rust,
        "scale": scale,
    }
    return {
        k: {
            "initial": v[0]["initial"],
            "arms": summary(v),
            "threshold": threshold(v) if k not in ("matched", "transfer") else None,
            "per_seed": {
                s: threshold([r for r in v if r["seed"] == s])
                if k not in ("matched", "transfer")
                else None
                for s in sorted({r["seed"] for r in v})
            },
        }
        for k, v in data.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.root), allow_nan=False, indent=2))
