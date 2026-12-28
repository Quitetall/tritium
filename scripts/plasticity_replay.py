"""Validate seed blocks, saved inference checkpoints and sampled times to target."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

from mask_results import compare
from plasticity_results import check, read


def collect(root, weights):
    fixed = compare(root)["fixed"]
    all_rows = []
    for pretrain, folder, seeds, mode, arms in (
        (
            "pretrain",
            "held",
            range(44, 47),
            "held",
            ["ste", "carry8", "dynamic", fixed],
        ),
        (
            "pretrain32",
            "rep",
            range(47, 50),
            "shared",
            ["ste", "carry8", "sgd", "dynamic", "fixed-random"],
        ),
        (
            "pretrain32",
            "rep",
            range(47, 50),
            "frozen",
            ["ste", "carry8", "sgd", "dynamic", "fixed-random", "random"],
        ),
    ):
        header, *history, identity = read(root / (pretrain + ".jsonl"))
        target = history[-1]["bpb"] - 0.02
        for seed in seeds:
            for arm in arms:
                name = f"{seed}-{arm}" if folder == "held" else f"{seed}-{mode}-{arm}"
                first, *curve, r = read(root / folder / (name + ".jsonl"))
                check(
                    first["seed"] == r["seed"] == seed
                    and first["arm"] == r["arm"] == arm,
                    "identity",
                )
                check(
                    first["checkpoint"] == identity["checkpoint"]
                    and r["base_end"] == first["base"],
                    "base changed",
                )
                if arm != "random":
                    check(
                        first["base"] == identity["trits"]
                        and first["initial"] == history[-1]["bpb"],
                        "pretrained start",
                    )
                if folder == "rep":
                    check(
                        first["meta"] == header["meta"]
                        and first["train_shared"] == (mode == "shared"),
                        "shared policy",
                    )
                    check((r["shared_state"] > 0) == (mode == "shared"), "shared state")
                    if weights:
                        check(
                            hashlib.sha256(
                                (weights / (name + ".pt")).read_bytes()
                            ).hexdigest()
                            == r["saved_hash"],
                            "checkpoint hash",
                        )
                check(
                    [x["step"] for x in curve] == [100, 200, 300, 400, 500]
                    and curve[-1]["bpb"] == r["final"],
                    "curve",
                )
                check(
                    all(0 < x["bpb"] < 100 and 0 < x["seconds"] for x in curve),
                    "loss/time",
                )
                hits = [x for x in curve if x["bpb"] <= target]
                all_rows.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "mode": mode,
                        "baseline": history[-1]["bpb"],
                        "final": r["final"],
                        "time": r["elapsed"],
                        "target": hits[0]["seconds"] if hits else None,
                        "peak_mib": r["peak_kib"] / 1024,
                        "state": r["projection_state"] + r.get("shared_state", 983880),
                        "projection": r["projection_state"],
                        "switches": r.get("switches", 0),
                    }
                )
    return all_rows


def summarize(rows):
    out = {}
    for mode in ("held", "shared", "frozen"):
        subset = [r for r in rows if r["mode"] == mode]
        summary = {}
        for arm in sorted({r["arm"] for r in subset}):
            group = [r for r in subset if r["arm"] == arm]
            check(len(group) == len({r["seed"] for r in group}) == 3, "seeds")
            check(len({r["state"] for r in group}) == 1, "state drift")
            values = [r["final"] for r in group]
            hits = [r["target"] for r in group if r["target"] is not None]
            summary[arm] = {
                "mean": mean(values),
                "sd": stdev(values),
                "state": group[0]["state"],
                "peak_mib": median(r["peak_mib"] for r in group),
                "seconds": median(r["time"] for r in group),
                "reached": len(hits),
                "to_target": median(hits) if hits else None,
            }
        out[mode] = summary
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    rows = collect(a.root, a.weights)
    print(
        json.dumps(
            {"summary": summarize(rows), "runs": rows}, indent=2, allow_nan=False
        )
    )
