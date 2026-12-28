"""Replay complete WikiText and matched Qwen4 study logs into paper tables."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def training(meta, rows, study="training"):
    expected = {
        "training": ["sgd", "sgd-fast", "ste", "eat8", "eat32", "p2-16x", "grow16x"],
        "residual": ["frozen-ste", "frozen-sgd", "frozen8"],
        "confirm": ["sgd-fast", "p2-16x", "frozen-ste", "frozen32", "frozen8"],
        "fast": ["ste", "eat8", "eat32"],
        "freeze": ["p2-16x", "frozen32", "frozen8"],
        "long": ["sgd-fast", "ste", "eat8", "p2-16x", "frozen32", "frozen8"],
    }
    steps = 2000 if study in ("long", "fast", "residual", "confirm") else 500
    control = "ste" if study != "freeze" else "p2-16x"
    if study in ("residual", "confirm"):
        control = "frozen-ste"
    arms = meta["arms"]
    seeds = meta["seeds"]
    require(
        arms == expected[study]
        and seeds == (list(range(14, 19)) if study == "confirm" else [11, 12, 13]),
        "study inventory",
    )
    require(
        (meta["width"], meta["depth"], meta["heads"], meta["eval_targets"])
        == (96, 3, 4, 65536),
        "geometry",
    )
    require(
        meta["train"]["split"] == "train"
        and meta["evaluation"]["split"] == "validation"
        and meta["train"]["sha256"] != meta["evaluation"]["sha256"],
        "split",
    )
    runs = {(x["seed"], x["arm"]): x for x in rows}
    require(
        len(runs) == len(rows) and set(runs) == {(s, k) for s in seeds for k in arms},
        "missing or duplicate run",
    )
    for r in rows:
        require(
            (
                r["batch"],
                r["steps"],
                r["context"],
                r["lr"],
                r["projection_params"],
                r["other_params"],
            )
            == (8, steps, 64, 80 if study == "fast" else 16, 221184, 56896),
            "run config",
        )
        require(
            len(r["bpb"]) == 2
            and all(math.isfinite(x) and x > 0 for x in [r["initial"], *r["bpb"]]),
            "invalid loss",
        )
    for s in seeds:
        require(len({runs[s, k]["initial"] for k in arms}) == 1, "initialization")
        if study == "training":
            require(
                runs[s, "grow16x"]["bpb"][0] == runs[s, "eat32"]["bpb"][0],
                "growth drift",
            )
    result = {}
    for k in arms:
        group = [runs[s, k] for s in seeds]
        finals = [r["bpb"][-1] for r in group]
        state = {r["projection_state_bytes"] for r in group}
        require(len(state) == 1, "state drift")
        result[k] = {
            "mean_bpb": mean(finals),
            "sd": stdev(finals),
            "by_seed": finals,
            f"delta_{control}": mean(
                runs[s, k]["bpb"][-1] - runs[s, control]["bpb"][-1] for s in seeds
            ),
            "projection_state": state.pop(),
            "shared_state": group[0]["shared_adam_bytes"],
            "moves": sum(r["moves"] for r in group),
            "reversals": sum(r["reversals"] for r in group),
            "extra_moves": sum(r["extra_moves"] for r in group),
        }
    return result


def quality(meta, rows):
    cases = meta["cases"]
    n = len(cases)
    require(
        n == 12
        and len(set(cases)) == n
        and len(rows) == 41
        and [r["layer"] for r in rows[:-1]] == list(range(40)),
        "incomplete panel",
    )
    require(
        all(r["targets"] and len(r["p2_sha256"]) == 64 for r in rows[:-1]),
        "layer identity",
    )
    data = rows[-1]["results"]
    require(set(data) == {"bf16", "int8", "int4", "p2", "adaptive"}, "arm inventory")
    gold = rows[-1]["gold"]
    require(
        len(gold) == n and all(type(x) is int and 0 <= x < 4 for x in gold),
        "invalid answer",
    )
    result = {}
    for k, d in data.items():
        for field in ("pred", "top", "choices", "kl"):
            require(len(d[field]) == n, "ragged stream")
        require(
            all(len(x) == 4 and all(map(math.isfinite, x)) for x in d["choices"]),
            "logits",
        )
        require(all(math.isfinite(x) and x >= -1e-5 for x in d["kl"]), "KL")
        pred = [x.index(max(x)) for x in d["choices"]]
        require(
            pred == d["pred"]
            and d["correct"] == sum(a == b for a, b in zip(pred, gold, strict=True)),
            "scores",
        )
        ref = data["bf16"]
        triples = list(zip(pred, ref["pred"], gold, strict=True))
        result[k] = {
            "correct": d["correct"],
            "changed": sum(a != b for a, b, _ in triples),
            "wins": sum(a == g and b != g for a, b, g in triples),
            "losses": sum(a != g and b == g for a, b, g in triples),
            "top1_changed": sum(
                a != b for a, b in zip(d["top"], ref["top"], strict=True)
            ),
            "mean_kl": mean(d["kl"]),
        }
    a, b = data["adaptive"], data["p2"]
    result["adaptive_vs_p2"] = {
        "kl_lower": sum(x < y for x, y in zip(a["kl"], b["kl"], strict=True)),
        "changed": [
            case
            for case, x, y in zip(cases, a["pred"], b["pred"], strict=True)
            if x != y
        ],
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "study",
        choices=[
            "quality",
            "training",
            "long",
            "freeze",
            "fast",
            "residual",
            "confirm",
        ],
    )
    p.add_argument("source", type=Path)
    args = p.parse_args()
    meta, *rows = [json.loads(line) for line in args.source.read_text().splitlines()]
    print(
        json.dumps(
            quality(meta, rows)
            if args.study == "quality"
            else training(meta, rows, args.study),
            allow_nan=False,
            indent=2,
        )
    )
