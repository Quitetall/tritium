"""Cross-fit allocation choice using full-vocabulary answer KL, without gold labels."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from plasticity_results import check, read


def evaluate(path):
    meta, *layers, end = read(path)
    check([x["layer"] for x in layers] == list(range(40)), "layer inventory")
    check(len(set(meta["cases"])) == 57 and len(end["gold"]) == 57, "panel")
    names = ["adaptive", "weighted", "p2"]
    for i, n in [(11, 2), (23, 62)]:
        for k in names[:2]:
            ids = layers[i]["plans"][k]
            check(
                len(ids) == len(set(ids)) == n and all(0 <= j < 256 for j in ids),
                "allocation",
            )
    arms = {}
    for k in names:
        x = end["results"][k]
        check(
            len(x["kl"]) == len(x["pred"]) == 57
            and all(math.isfinite(v) for v in x["kl"]),
            "scores",
        )
        arms[k] = {
            "kl": mean(x["kl"]),
            "correct": sum(a == b for a, b in zip(x["pred"], end["gold"], strict=True)),
        }
    return meta, layers, arms


def compare(left, right):
    a, x, u = evaluate(left)
    b, y, v = evaluate(right)
    check(
        a["inputs"] == b["inputs"] and set(a["cases"]).isdisjoint(b["cases"]),
        "overlap or drift",
    )
    for i in [11, 23]:
        for k in ["adaptive", "weighted"]:
            check(x[i]["plans"][k] == y[i]["plans"][k], "plan mismatch")
    pairs = []
    for train, test in [(u, v), (v, u)]:
        for candidates in [("adaptive", "weighted"), ("adaptive", "weighted", "p2")]:
            k = min(candidates, key=lambda c: train[c]["kl"])
            pairs.append(
                {
                    "candidates": candidates,
                    "selected": k,
                    "calibration": train[k]["kl"],
                    "test": test[k],
                    "delta": test[k]["kl"] - test["p2"]["kl"],
                }
            )
    return {"first": u, "second": v, "folds": pairs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.left, a.right), indent=2))
