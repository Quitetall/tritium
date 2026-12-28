"""Reconstruct paired outcomes, check frozen identities and reject partial studies."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(file):
    return [json.loads(row) for row in file.read_text().splitlines()]


def adaptation(root):
    from selective_plasticity import ARMS

    pre = read(root / "pretrain.jsonl")
    check(
        [x["step"] for x in pre[1:-1]] == list(range(500, 3001, 500)),
        "pretraining history",
    )
    baseline = pre[-2]["bpb"]
    records = {}
    for k in ARMS[1:]:
        if k == "fixed-random":
            continue
        group = []
        for seed in [41] if k == "none" else [41, 42, 43]:
            first, *curve, last = read(root / "arms" / f"{seed}-{k}.jsonl")
            check(
                first["checkpoint"] == pre[-1]["checkpoint"]
                and first["meta"] == pre[0]["meta"],
                "provenance",
            )
            check(
                first["reference"] == baseline
                and first["arm"] == last["arm"] == k
                and first["seed"] == last["seed"] == seed,
                "identity",
            )
            if k != "random":
                check(
                    first["initial"] == baseline and first["base"] == pre[-1]["trits"],
                    "pretrained start",
                )
            if k != "joint":
                check(
                    first["base"] == last["base_end"] and not last["base_moves"],
                    "base changed",
                )
            check(
                [x["step"] for x in curve]
                == ([0] if k == "none" else [100, 200, 300, 400, 500]),
                "incomplete curve",
            )
            check(
                all(math.isfinite(x["bpb"]) and x["bpb"] > 0 for x in curve)
                and curve[-1]["bpb"] == last["final"],
                "loss",
            )
            hits = [x for x in curve if x["bpb"] <= baseline - 0.02]
            check(
                last["crossed"]
                == (
                    {"step": hits[0]["step"], "seconds": hits[0]["seconds"]}
                    if hits
                    else None
                ),
                "target",
            )
            group.append(last)
        state = {r["projection_state"] + r["shared_state"] for r in group}
        check(len(state) == 1, "state drift")
        final = [r["final"] for r in group]
        records[k] = {
            "mean": mean(final),
            "sd": stdev(final) if len(final) > 1 else None,
            "seeds": final,
            "state": state.pop(),
            "projection_state": last["projection_state"],
            "projection_storage": last["projection_bytes"],
            "median_peak_mib": median(r["peak_kib"] for r in group) / 1024,
            "steps_to_target": [
                r["crossed"]["step"] if r["crossed"] else None for r in group
            ],
            "training_seconds": [r["elapsed"] for r in group],
            "seconds_to_target": [
                r["crossed"]["seconds"] if r["crossed"] else None for r in group
            ],
            "switches": [r["switches"] for r in group],
            "blocks_seen": [r["blocks_seen"] for r in group],
        }
    d = [
        x - y
        for x, y in zip(
            records["carry8"]["seeds"], records["ste"]["seeds"], strict=True
        )
    ]
    return {
        "baseline": baseline,
        "arms": records,
        "paired8_ste": d,
        "mean_delta": mean(d),
        "sd_delta": stdev(d),
    }


def quality(path):
    meta, *layers, data = read(path)
    cases = meta["cases"]
    check(
        len(cases) == len(set(cases)) == 57
        and len(meta["calibration"]) == 12
        and not set(cases) & set(meta["calibration"]),
        "panel",
    )
    check([r["layer"] for r in layers] == list(range(40)), "layers")
    check(
        sorted(i for batch in meta["batches"] for i in batch) == list(range(57)),
        "batches",
    )
    plans = {}
    for r in layers:
        if r["layer"] not in (11, 23):
            continue
        count = 2 if r["layer"] == 11 else 62
        check(
            set(r["plans"])
            == {"adaptive", "route", "activation", "weighted", "random"},
            "missing plans",
        )
        for arm, ids in r["plans"].items():
            check(
                len(set(ids)) == len(ids) == count and min(ids) >= 0 and max(ids) < 256,
                "unequal cost",
            )
            plans.setdefault(arm, [[] for _ in range(40)])[r["layer"]] = ids
    check(len(plans) == 5, "plan count")
    gold = data["gold"]
    scores = data["results"]
    check(
        len(gold) == 57
        and all(g in range(4) for g in gold)
        and set(scores) == set(plans) | {"p2", "int4", "int8", "bf16"},
        "study inventory",
    )
    report = {}
    ref = scores["bf16"]
    base = scores["p2"]
    for k, v in scores.items():
        check(
            all(len(v[name]) == 57 for name in ("pred", "kl", "choices", "top")),
            "missing values",
        )
        check(all(math.isfinite(x) and x >= -1e-5 for x in v["kl"]), "KL")
        check(
            all(len(row) == 4 and all(map(math.isfinite, row)) for row in v["choices"]),
            "answer logits",
        )
        pred = [r.index(max(r)) for r in v["choices"]]
        check(
            pred == v["pred"]
            and v["correct"] == sum(a == b for a, b in zip(pred, gold, strict=True)),
            "scores",
        )
        diff = [x - y for x, y in zip(v["kl"], base["kl"], strict=True)]
        report[k] = {
            "correct": v["correct"],
            "mean_kl": mean(v["kl"]),
            "median_delta": median(diff),
            "lower": sum(x < 0 for x in diff),
            "changed_bf16": sum(x != y for x, y in zip(pred, ref["pred"], strict=True)),
            "changed_p2": sum(x != y for x, y in zip(pred, base["pred"], strict=True)),
            "mean_without_best": mean(sorted(diff)[1:]),
        }
    return {"arms": report, "plans": plans}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["adapt", "quality"])
    p.add_argument("path", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            (adaptation if a.mode == "adapt" else quality)(a.path),
            indent=2,
            allow_nan=False,
        )
    )
