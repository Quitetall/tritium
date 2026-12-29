"""Check inventories, matched exposures, checkpoint identity and projected SALT results."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from plasticity_results import check, read

PANELS = {
    "mask": "linear cosine exp step both packed",
    "lr": "linear cosine exp step flat low",
    "select": "first last attention ffn low high",
    "domainruns": "closed random reopen restart",
    "pilot": "flat.001 flat.003 flat.01 decay.001 decay.003 decay.01",
    "lora2": "flat decay",
    "rates": "mask lr both ffn low high",
    "trigger": "closed random reopen trigger",
    "timed": "timed opposite",
    "scale": "mask lr low high bf16",
    **{f"mix{rate}": "mask lr mix mixffn" for rate in (256, 512, 1024)},
}


def inventory(root):
    runs = {}
    mature = read(root / "mature.jsonl")
    check([r["step"] for r in mature[1::2]] == [500, 1000, 1500, 2000], "pretrain")
    check(
        mature[2]["checkpoint"]
        == "6232f0ce99d953b4cba02b320e30f2f9402c21022c59b1eeaae862f02975ddca",
        "pilot reproduction",
    )
    for panel, labels in PANELS.items():
        seeds = (
            [80]
            if panel == "pilot"
            else [84]
            if panel == "scale"
            else range(85, 88)
            if panel in ("trigger", "timed")
            else range(88, 91)
            if panel.startswith("mix")
            else range(81, 84)
        )
        paths = {
            (root / panel / f"{k}-{s}.json"): (k, s)
            for k in labels.split()
            for s in seeds
        }
        check(set((root / panel).glob("*.json")) == set(paths), panel)
        for path, (k, s) in paths.items():
            d = json.loads(path.read_bytes())
            base = (
                mature[-1]["checkpoint"]
                if panel == "scale"
                else "116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130"
            )
            check(
                d["seed"] == s
                and d["base"] == base
                and d["pilot"] == (panel == "pilot"),
                "identity",
            )
            check(
                math.isfinite(d["final"]) and d["curve"][-1][0] == d["final"], "score"
            )
            domain = panel in ("trigger", "domainruns", "timed")
            steps = (
                150
                if domain
                else 100
                if panel == "scale"
                else 200
                if panel == "pilot"
                else 500
            )
            periods = steps // 25 * (3 if domain else 1)
            check(
                d["steps"] == steps
                and len(d["rates"]) == periods
                and len(d["curve"]) == (4 if domain else 2),
                "periods",
            )
            if d["arm"] != "bf16":
                check(
                    len(d["counts"])
                    == len(d["storage"])
                    == len(d["opened"])
                    == periods,
                    "storage",
                )
                check(all(0 < c <= d["blocks"] for c in d["counts"]), "count")
            runs[panel, k, s] = d
    for (p, k, s), r in runs.items():
        if p == "mask" and k == "packed":
            x = runs["mask", "linear", s]
            check(
                all(r[z] == x[z] for z in ("counts", "flips", "weight_hash", "final")),
                "packing",
            )
        if p == "timed" and k == "timed":
            check(
                r["curve"][:3] == runs["trigger", "trigger", s]["curve"][:3],
                "first opening drift",
            )
        if p in ("trigger", "domainruns"):
            x = runs[p, "random", s]
            check(x["curve"][1] == r["curve"][1], "pre-switch mismatch")
            if k == "reopen":
                check(r["counts"] == x["counts"], "reopen budget")
        if p == "lora2":
            rates = [
                v for (a, b, _), v in runs.items() if a == "pilot" and b.startswith(k)
            ]
            check(r["rate"] == min(rates, key=lambda v: v["final"])["rate"], "tuning")
        if p.startswith("mix") or (p == "lr" and k not in ("flat", "low")):
            x = runs[p, "mask", s] if p.startswith("mix") else runs["mask", k, s]
            check(
                all(
                    math.isclose(a * b, c * d, rel_tol=1e-12)
                    for a, b, c, d in zip(
                        x["counts"], x["rates"], r["counts"], r["rates"], strict=True
                    )
                ),
                "exposure",
            )
    return runs


def quality(path):
    meta, *layers, end = read(path)
    check(
        len(set(meta["cases"])) == len(set(meta["calibration"])) == 12
        and set(meta["cases"]).isdisjoint(meta["calibration"]),
        "split",
    )
    check([r["layer"] for r in layers] == list(range(40)), "layers")
    for i, n in ((11, 2), (23, 62)):
        row = layers[i]
        gains = row["projected_gain"]
        check(len(gains) == 256 and all(map(math.isfinite, gains)), "gains")
        check(
            sorted(sorted(range(256), key=lambda j: -gains[j])[:n])
            == row["plans"]["projected"],
            "selection",
        )
        for plan in row["plans"].values():
            check(
                len(plan) == len(set(plan)) == n and all(0 <= j < 256 for j in plan),
                "budget",
            )
    results = end["results"]
    check(
        set(results) == {"bf16", "projected", "weighted", "p2", "random", "adaptive"},
        "streams",
    )
    summary = {}
    for name, r in results.items():
        check(
            len(r["pred"]) == len(r["kl"]) == len(end["gold"]) == 12
            and all(map(math.isfinite, r["kl"])),
            "scores",
        )
        check(r["pred"] == [v.index(max(v)) for v in r["choices"]], "logits")
        check(
            sum(x == y for x, y in zip(end["gold"], r["pred"], strict=True))
            == r["correct"],
            "gold",
        )
        summary[name] = {
            "correct": r["correct"],
            "kl": mean(r["kl"]),
            "changes": sum(
                x != y for x, y in zip(results["bf16"]["pred"], r["pred"], strict=True)
            ),
        }
    return summary


def report(root):
    runs = inventory(root)
    out = {}
    for panel, labels in PANELS.items():
        out[panel] = {}
        for k in labels.split():
            rows = [r for (p, label, _), r in runs.items() if p == panel and label == k]
            vals = [r["final"] for r in rows]
            out[panel][k] = {
                "values": vals,
                "mean": mean(vals),
                "sd": stdev(vals) if len(vals) > 1 else None,
                "active": 100 * mean(mean(r["counts"]) / r["blocks"] for r in rows)
                if rows[0]["counts"]
                else None,
                "curve": [
                    [mean(x) for x in zip(*stage, strict=True)]
                    for stage in zip(*(r["curve"] for r in rows), strict=True)
                ],
            }
    return {
        "runs": len(runs),
        "panels": out,
        "quality": quality(root / "quality2.jsonl"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(report(p.parse_args().root), indent=2, allow_nan=False))
