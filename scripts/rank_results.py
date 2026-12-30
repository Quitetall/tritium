"""Rebuild matched exposure, long-stream and timing results from the study ledger."""

import argparse
import csv
import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path
from statistics import mean, median

from plasticity_results import check
from rank_bank import layout
from rank_campaign import cells, rates
from rank_study import sequence
from ternary_memory import BASES, CAPS

FIRST = ("small", "coverage", "labels", "stress", "large", "biglabels", "bigcoverage")


def expected(panel):
    if panel in FIRST:
        return [(k, r, p) for k, r, p, _ in cells(panel)]
    if panel in ("reach", "bigreach"):
        return [("rank", 24, "lru")]
    if panel == "long":
        return [
            (k, r, "lru")
            for k, r in [("rank", 24), ("sparse", 4), ("mixed", 12), ("bf16", 4)]
        ]
    if panel == "archive":
        return [(k, r, "lru") for k, r in [("rank", 24), ("sparse", 4), ("mixed", 12)]]
    if panel == "three":
        return [("rank", 24, "admit"), ("bf16", 4, "admit")]
    if panel in ("admit", "protect"):
        return [
            (k, r, p)
            for k, r in [("rank", 24), ("bf16", 4), ("sparse", 4)]
            for p in (
                ("lru", "merge", "admit") if panel == "admit" else ("admit", "protect")
            )
        ]
    raise ValueError(panel)


def measures(d):
    steps = list(accumulate(d["lengths"]))[:-1]
    hits = sum(any(x <= e["step"] < x + 10 for e in d["events"]) for x in steps)
    reads = d.get("readouts", [])
    return {
        "bpb": d["final"],
        "coverage": 100 * mean(d["coverage"]),
        "hits": hits,
        "switches": len(steps),
        "extra": len(d["events"]) - hits,
        **{
            name: sum(e["action"] == name for e in d["events"])
            for name in ("evict", "merge", "admit", "bypass")
        },
        "skipped": d.get("bypassed", 0),
        "read_bpb": mean(x["bpb"] for x in reads) if reads else None,
        "bytes": d["used"],
        "rss_mib": d["peak_kib"] / 1024,
        "tokens_s": (d["tokens"] - 512 * d.get("bypassed", 0)) / d["seconds"],
        "moves": d["moves"],
        **(d["bench"]["ms"] if d.get("bench") else {}),
    }


def load(root):
    chosen = rates(root)
    streams = {}
    routes = {}
    rows = {}
    for panel in (
        "pilot",
        *FIRST,
        "confirm",
        "long",
        "admit",
        "three",
        "protect",
        "archive",
        "reach",
        "bigreach",
    ):
        paths = sorted((root / panel).glob("*.json"))
        large = panel in ("large", "biglabels", "bigcoverage", "long", "bigreach")
        width = 768 if large else 208
        digest, _, depth, _ = BASES[width]
        mode = (
            "pilot"
            if panel == "pilot"
            else "long"
            if panel == "long"
            else "large"
            if large
            else "stress"
            if panel in ("stress", "admit", "three", "protect")
            else "small"
        )
        for path in paths:
            d = json.loads(path.read_bytes())
            seed, k, r, p = d["seed"], d["kind"], d["rank"], d["policy"]
            name = (
                path.stem.split("-", 1)[1]
                if panel in ("pilot", "confirm")
                else f"{k}-{r}-{p}"
            )
            key = (panel, name, seed)
            check(
                key not in rows and d["base"] == digest and d["mode"] == mode,
                "identity",
            )
            check(
                (d["order"], d["lengths"]) == sequence(seed, mode)
                and d["tokens"] == sum(d["lengths"]) * 512,
                "schedule",
            )
            check(
                streams.setdefault((seed, mode), d["stream"]) == d["stream"],
                "stream drift",
            )
            domains = len(set(d["order"]))
            check(
                len(d["routes"]) == len(d["coverage"]) == len(d["scores"]) == domains
                and all(math.isfinite(x) for x in d["scores"])
                and sum(d["scores"]) / domains == d["final"],
                "score",
            )
            check(all(0 <= v <= 1 for v in d["coverage"]), "support")
            slots = 2 if panel in ("stress", "admit", "protect") else 3
            check(d["slots"] == slots, "slot count")
            cap = CAPS[width]
            restricted = panel in ("coverage", "bigcoverage", "reach", "bigreach")
            blocks = 5700 if large else 700
            if restricted and k == "sparse":
                cap = 17920 + 452 * blocks
            f, b, used = layout(width, depth, slots, cap, k, r)
            if restricted and k != "sparse":
                used += 4 * blocks
            check(
                (
                    d["used"],
                    d["blocks"],
                    d["factors"],
                    d.get("restrict", False) if panel == "pilot" else d["restrict"],
                    d["cap"],
                )
                == (used, b, f, restricted and k != "sparse", cap)
                and used <= cap,
                "memory",
            )
            if restricted:
                check(
                    max(d["coverage"]) <= blocks / (8 * depth * width**2 // 256) + 1e-6,
                    "mask",
                )
            if panel in FIRST or panel == "archive":
                check(d["rate"] == chosen[k, r], "rate")
            if p in ("lru", "merge", "utility"):
                trace = [(v["step"], v["slot"], v["action"]) for v in d["events"]]
                check(
                    routes.setdefault((mode, seed, slots, p), (trace, d["routes"]))
                    == (trace, d["routes"]),
                    "router mismatch",
                )
            if panel == "archive":
                orig = rows["small", name, seed][0]
                check(
                    d["scores"] == orig["scores"] and d["moves"] == orig["moves"],
                    "reload drift",
                )
                check(
                    (root / "images" / f"{seed}-{k}.tra").stat().st_size == used,
                    "image bytes",
                )
            if panel == "protect":
                check(len(d["readouts"]) == domains, "readout")
                if seed <= 128 and p == "admit":
                    check(
                        rows["admit", name, seed][0]["scores"] == d["scores"], "repeat"
                    )
            rows[key] = (d, path)
        if panel == "pilot":
            continue
        seeds = (
            range(120, 123)
            if large
            else range(123, 126)
            if panel == "confirm"
            else range(126, 132)
            if panel == "protect"
            else range(126, 129)
            if panel in ("admit", "three")
            else range(117, 120)
        )
        names = (
            ["rank", "half", "double", "bf16", "sparse", "mix4", "mix12"]
            if panel == "confirm"
            else [f"{k}-{r}-{p}" for k, r, p in expected(panel)]
        )
        check(
            {key for key in rows if key[0] == panel}
            == {(panel, n, s) for n in names for s in seeds},
            panel,
        )
    return rows


def report(rows):
    panels = {}
    for (panel, name, seed), (d, _) in rows.items():
        if panel == "pilot":
            continue
        group = panel if panel != "protect" or seed < 129 else "fresh"
        panels.setdefault(group, {}).setdefault(name, []).append(measures(d))
    out = {}
    for panel, arms in panels.items():
        out[panel] = {}
        for name, items in arms.items():
            values = [i["bpb"] for i in items]
            result = {"values": values}
            for key in items[0]:
                vals = [i[key] for i in items]
                if vals[0] is not None:
                    fn = (
                        sum
                        if key
                        in (
                            "evict",
                            "merge",
                            "admit",
                            "bypass",
                            "hits",
                            "extra",
                            "switches",
                            "skipped",
                        )
                        else median
                        if key in ("tokens_s", "rss_mib", "live", "cache", "base")
                        else mean
                    )
                    result[key] = fn(vals)
            out[panel][name] = result
    return out


def write(root, dest):
    rows = load(root)
    dest.mkdir()
    prior = root.parent / "ternary-memory-1230/verified/all-runs.csv"
    with prior.open() as f:
        history = list(csv.reader(f))
    check(len(history) == 953, "prior inventory")
    for row in history[1:]:
        check(
            hashlib.sha256((root.parent / row[0] / row[-2]).read_bytes()).hexdigest()
            == row[-1],
            "prior receipt",
        )
    records = []
    for (panel, name, seed), (d, path) in rows.items():
        target = {
            "pilot": "three train tails",
            "stress": "four domains",
            "large": "three domains 64 windows",
            "long": "three domains 64 windows",
            "small": "three domains 256 windows",
        }[d["mode"]]
        history.append(
            [
                root.name,
                panel,
                name,
                seed,
                d["base"],
                target,
                d["final"],
                str(path.relative_to(root)),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ]
        )
        records.append(
            {
                "panel": panel,
                "name": name,
                "seed": seed,
                "rate": d["rate"],
                "rank": d["rank"],
                "mode": d["mode"],
                "scores": d["scores"],
                **measures(d),
            }
        )
    with (dest / "all-runs.csv").open("w") as f:
        csv.writer(f).writerows(history)
    with (dest / "results.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        w.writeheader()
        w.writerows(records)
    (dest / "panels.json").write_text(
        json.dumps(report(rows), allow_nan=False, indent=2)
    )
    print(len(rows), len(history) - 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    write(a.root, a.dest)
