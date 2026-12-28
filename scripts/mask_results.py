"""Compare sparse masks and select a fixed control without using follow-up rows."""

import argparse
import json
from pathlib import Path
from statistics import mean

from plasticity_results import check, read


def compare(root):
    out = {}
    base = read(root / "pretrain.jsonl")[-1]
    for arm in ("fixed-random", "fixed-first", "rotate-random", "dynamic"):
        scores = []
        for seed in (41, 42, 43):
            h, *history, r = read(root / "masks" / f"{seed}-{arm}.jsonl")
            check(
                r["arm"] == h["arm"] == arm and r["seed"] == h["seed"] == seed,
                "mask identity",
            )
            check(
                r["base_end"] == h["base"] == base["trits"]
                and h["checkpoint"] == base["checkpoint"],
                "weights",
            )
            check(
                [x["step"] for x in history] == [100, 200, 300, 400, 500]
                and history[-1]["bpb"] == r["final"],
                "history",
            )
            if arm == "dynamic":
                prev = read(root / "arms" / f"{seed}-dynamic.jsonl")[-1]
                for k in [
                    "extra_end",
                    "final",
                    "projection_state",
                    "switches",
                    "blocks_seen",
                ]:
                    check(prev[k] == r[k], "dynamic replay mismatch")
            scores.append(r["final"])
        out[arm] = {"mean": mean(scores), "values": scores}
    return {
        "outcomes": out,
        "fixed": min(("fixed-random", "fixed-first"), key=lambda k: out[k]["mean"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(compare(p.parse_args().root), indent=2, allow_nan=False))
