"""Reconstruct study tables without inference. See docs/research/paper-findings.md."""

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


def paired(pairs):
    if not pairs:
        raise ValueError("empty pairing")
    out = Counter()
    for a, b in pairs:
        out["items"] += 1
        out["changed"] += a != b
        if isinstance(a, list):
            if not a or not b:
                raise ValueError("empty generation")
            out["first_changed"] += a[0] != b[0]
    return dict(out)


def quality(rows):
    records = {}
    for r in rows:
        if r["task"] == "mmlu":
            if any(
                type(r.get(x)) is not int or r[x] not in range(4)
                for x in ("gold", "choice")
            ):
                raise ValueError("invalid answer")
        elif not r.get("tokens") or r["tokens"][0] != r.get("first"):
            raise ValueError("invalid continuation")
        key = r["task"], r["id"]
        group = records.setdefault(r["bits"], {})
        if key in group:
            raise ValueError("duplicate item")
        group[key] = r
    ref = records[16]
    if set(records) != {4, 8, 16} or Counter(k[0] for k in ref) != {
        "mmlu": 57,
        "code": 8,
        "gsm8k": 8,
        "instructions": 8,
    }:
        raise ValueError("pilot inventory")
    report = {}
    for arm, data in records.items():
        if data.keys() != ref.keys() or any(
            r["input"] != ref[k]["input"] or r.get("gold") != ref[k].get("gold")
            for k, r in data.items()
        ):
            raise ValueError("unpaired inputs")
        result = {}
        for task in ("mmlu", "gsm8k", "code", "instructions"):
            keys = [k for k in ref if k[0] == task]
            field = "choice" if task == "mmlu" else "tokens"
            result[task] = paired([(ref[k][field], data[k][field]) for k in keys])
            if task == "mmlu":
                flags = [
                    (
                        ref[k]["choice"] == ref[k]["gold"],
                        data[k]["choice"] == ref[k]["gold"],
                    )
                    for k in keys
                ]
                result[task].update(
                    correct=sum(b for _, b in flags),
                    wins=sum(b and not a for a, b in flags),
                    losses=sum(a and not b for a, b in flags),
                )
        report[arm] = result
    return report


def training(rows, study="training"):
    arms = [
        "sgd",
        "ste",
        "ema",
        "ema-sign",
        "eat4",
        "eat8",
        "eat16",
        "eat32",
        "bounded32",
        "p2",
        "grow",
        "random-grow",
    ]
    runs = {(r["arm"], r["seed"]): r for r in rows}
    seeds = range(1, 6)
    matched = ("eat32", "grow", "random-grow")
    control = "ste"
    if study == "growth":
        arms = ["grow", "grow4x", "grow16x"]
        matched = arms
        control = "grow"
    if study == "replicate":
        arms = ["sgd", "ste", "eat8", "eat32", "p2-16x", "grow", "grow16x"]
        matched = ("eat32", "grow", "grow16x")
        seeds = range(6, 11)

    if study == "range":
        arms = ["sgd-wide", "sgd-fast", "p2-16x"]
        matched = ()
        control = "sgd-fast"
        seeds = range(6, 11)
    if len(rows) != len(runs) or set(runs) != {(a, s) for a in arms for s in seeds}:
        raise ValueError("incomplete experiment")
    for seed in seeds:
        if len({runs[a, seed]["initial"] for a in arms}) != 1:
            raise ValueError("initialization differs")
        if matched and len({runs[a, seed]["bpb"][0] for a in matched}) != 1:
            raise ValueError("growth baseline drift")
    out = {}
    for arm in arms:
        group = [runs[arm, s] for s in seeds]
        values = [r["bpb"][-1] for r in group]
        if any(
            r["steps"] != 500 or not all(map(math.isfinite, r["bpb"])) for r in group
        ):
            raise ValueError("invalid training")
        delta = [
            v - runs[control, s]["bpb"][-1] for s, v in zip(seeds, values, strict=True)
        ]
        out[arm] = {
            "mean_bpb": mean(values),
            "sd": stdev(values),
            f"delta_vs_{control}": mean(delta),
            f"wins_vs_{control}": sum(d < 0 for d in delta),
            "projection_state": group[0]["projection_state_bytes"],
            "reversals": sum(r["reversals"] for r in group),
            "moves": sum(r["moves"] for r in group),
            "second_moves": sum(r["extra_moves"] for r in group),
        }
    return out


def qwen(root):
    bench = runpy.run_path(str(Path(__file__).with_name("qwen4-foundation-bench.py")))
    paths = [root / x for x in ("p2-preread", "mixed-preread")]
    data = bench["qb"].DATA_DIR
    bench["compare"](paths, data)
    requests = bench["tasks"](data)
    left, right = [bench["replay"](p, requests)[1:] for p in paths]
    out = {}
    for task in ("chat", "gsm8k"):
        x, y = [r[0]["tasks"][task]["samples"] for r in (left, right)]
        entries = [
            (a["result"]["text"], b["result"]["text"])
            for a, b in zip(left[1], right[1], strict=True)
            if a["id"].startswith(task + "/")
        ]
        out[task] = paired(entries)
        out[task].update(
            wins=sum(
                b["correct"] and not a["correct"] for a, b in zip(x, y, strict=True)
            ),
            losses=sum(
                a["correct"] and not b["correct"] for a, b in zip(x, y, strict=True)
            ),
            correct=[sum(s["correct"] for s in samples) for samples in (x, y)],
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "study", choices=["quality", "training", "qwen", "growth", "replicate", "range"]
    )
    p.add_argument("source", type=Path)
    a = p.parse_args()
    if a.study == "qwen":
        report = qwen(a.source)
    else:
        meta, *raw = [json.loads(l) for l in a.source.read_text().splitlines()]
        report = {
            "inputs": meta,
            "results": quality(raw) if a.study == "quality" else training(raw, a.study),
        }
    print(json.dumps(report, indent=2, allow_nan=False))
