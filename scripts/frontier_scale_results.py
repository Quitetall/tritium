"""Check the larger checkpoint and its extra adaptation seeds independently."""

import argparse
import json
from pathlib import Path

from frontier_results import load, require


def scale_rows(root):
    first = load(root, "scale")
    checkpoint = json.loads((root / "scale.jsonl").read_text().splitlines()[-1])[
        "checkpoint"
    ]
    expected = {(61, "fixed", k, 1024.0) for k in [10, 50, 75]} | {
        (62, "fixed", k, 1024.0) for k in [5, 25, 100]
    }
    expected.update([(61, "fixed", 25, 256.0), (61, "continuous", 100, 64.0)])
    for seed in (61, 62):
        expected.update([(seed, "fixed", 100, 256.0), (seed, "lora", 8, 0.003)])
    extra = [
        json.loads(p.read_bytes()) for p in sorted((root / "scalef").glob("*.json"))
    ]
    require(
        len(extra) == len(expected)
        and {(r["seed"], r["method"], r["size"], r["rate"]) for r in extra} == expected,
        "scale follow-up",
    )
    for r in first + extra:
        require(
            r["base"] == checkpoint
            and r["n"] == 10485760
            and r["steps"] == 500
            and not r["pilot"],
            "checkpoint",
        )
        require(
            all(r[k] == first[0][k] for k in ("train_hash", "eval_hash", "initial")),
            "split",
        )
        require(
            [w[0] for w in r["curve"]] == [100, 200, 300, 400, 500]
            and 0 < r["final"] == r["curve"][-1][1] < 100,
            "curve",
        )
    return first + extra


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(scale_rows(p.parse_args().root), indent=2, allow_nan=False))
