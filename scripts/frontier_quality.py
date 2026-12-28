"""Recompute the 57-item allocation comparison and check the five random plans."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, median, stdev

from plasticity_results import check, read


def verify(meta, layers, data):
    ids = meta["cases"]
    check(
        len(ids) == len(set(ids)) == len({k.split("/")[1] for k in ids}) == 57,
        "item inventory",
    )
    check(
        len(set(meta["calibration"])) == 12
        and set(ids).isdisjoint(meta["calibration"]),
        "calibration",
    )
    check(sorted(i for g in meta["batches"] for i in g) == list(range(57)), "batches")
    check([l["layer"] for l in layers] == list(range(40)), "layers")
    controls = [f"random{i}" for i in range(5)]
    expected = {"weighted", "joint", "adaptive", *controls}
    for i, count in [(11, 2), (23, 62)]:
        layer = layers[i]
        check(
            set(layer["plans"]) == expected and len(layer["joint_curve"]) == count + 1,
            "plans",
        )
        for arm, plan in layer["plans"].items():
            check(
                len(set(plan)) == len(plan) == count
                and all(0 <= x < 256 for x in plan),
                "budget",
            )
        for j, k in enumerate(controls):
            check(
                layer["plans"][k]
                == sorted(
                    random.Random(20261229 + 100 * j + i).sample(range(256), count)
                ),
                "random plan drift",
            )
    scores = data["results"]
    gold = data["gold"]
    check(
        set(scores) == expected | {"int4", "int8", "p2", "bf16"}
        and len(gold) == 57
        and all(g in range(4) for g in gold),
        "arm inventory",
    )
    out = {}
    for arm, r in scores.items():
        check(all(len(r[k]) == 57 for k in ("pred", "choices", "top", "kl")), "length")
        check(
            all(len(row) == 4 and all(map(math.isfinite, row)) for row in r["choices"])
            and all(math.isfinite(k) and k >= -1e-5 for k in r["kl"]),
            "numerics",
        )
        check([v.index(max(v)) for v in r["choices"]] == r["pred"], "prediction")
        triples = list(zip(gold, r["pred"], scores["p2"]["pred"], strict=True))
        check(sum(x == y for x, y, _ in triples) == r["correct"], "score")
        diffs = [v - b for v, b in zip(r["kl"], scores["p2"]["kl"], strict=True)]
        out[arm] = {
            "correct": r["correct"],
            "mean_kl": mean(r["kl"]),
            "median_delta": median(diffs),
            "gains": sum(x == y and x != z for x, y, z in triples),
            "losses": sum(x != y and x == z for x, y, z in triples),
            "lower": sum(v < 0 for v in diffs),
            "changed_bf16": sum(
                x != y for x, y in zip(r["pred"], scores["bf16"]["pred"], strict=True)
            ),
        }
    values = [out[k]["mean_kl"] for k in controls]
    return {
        "arms": out,
        "random_mean": mean(values),
        "random_sd": stdev(values),
        "joint_beats": sum(out["joint"]["mean_kl"] < x for x in values),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    a = parser.parse_args()
    meta, *layers, data = read(a.source)
    print(json.dumps(verify(meta, layers, data), indent=2, allow_nan=False))
