"""Reconstruct the adaptation panels, failing on incomplete pairs or unequal budgets."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from plasticity_results import check, read

PANELS = {
    "main2": "adaptive matched ranked fixed anneal full sticky narrow",
    "lowprecision2": "int8 bf16 lora",
    "feedback": "feedback guided fresh warm rms8",
    "probe": "probe replay static aligned",
    "sequence": "adaptive matched fixed lora",
    "age500": "adaptive fixed full",
    "age1500": "adaptive fixed full",
    "order": "anneal reverse equal fixed bf16 dense",
    "rate": "anneal reverse equal full",
    "reversal": "freeze pressure",
    "replay": "pressure_replay",
    "largepanel": "adaptive matched fixed lora full",
    "trainedpanel": "adaptive matched fixed lora full",
    "compact2": "691-256 691-1024 704-256 704-1024 234-1024",
}


def inventory(root):
    bases = {
        x: read(root / (x + ".jsonl"))[-1]["checkpoint"]
        for x in ["maturity", "trained", "large"]
    }
    for k, v in zip([500, 1500], [2, 5], strict=True):
        bases[f"age{k}"] = read(root / "maturity.jsonl")[v]["checkpoint"]
    check(
        bases["maturity"]
        == "116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130",
        "base drift",
    )
    out = {}
    for name, arms in PANELS.items():
        large = name.endswith("panel")
        seeds = (
            [74]
            if large
            else [75, 76, 77]
            if name in ("order", "rate", "reversal", "replay")
            else [71, 72, 73]
        )
        base = bases.get(name.removesuffix("panel"), bases["maturity"])
        expected = {f"{arm}-{s}.json" for s in seeds for arm in arms.split()}
        check({p.name for p in (root / name).glob("*.json")} == expected, name)
        for arm in arms.split():
            for seed in seeds:
                d = json.loads((root / name / f"{arm}-{seed}.json").read_bytes())
                check(
                    d["base"] == base
                    and seed == d["seed"]
                    and math.isfinite(d["final"]),
                    "identity",
                )
                if name == "compact2":
                    check(
                        f"{d['size']}-{int(d['rate'])}" == arm
                        and d["method"] == "compact"
                        and d["steps"] == 500,
                        "compact",
                    )
                    count = d["size"]
                    d.update(
                        counts=[count] * 20,
                        blocks=4056,
                        union=count,
                        peak_state=d["state"],
                        adapter=d["adapter_bytes"],
                        curve=[[d["initial"]], [d["final"]]],
                    )
                else:
                    steps = 50 if large else 300 if name == "sequence" else 500
                    check(
                        d["arm"] == arm
                        and d["steps"] == steps
                        and d["final"] == d["curve"][-1][0]
                        and not d["cuda"],
                        "arm drift",
                    )
                    check(len(d["curve"]) == (4 if name == "sequence" else 2), "stages")
                    check(
                        len(d["counts"])
                        == (
                            0
                            if arm in ("int8", "lora", "bf16", "rms8")
                            else steps // 25
                        ),
                        "schedule",
                    )
                    check(
                        len(d["masks"]) == len(d["counts"]) == len(d["changes"]),
                        "masks",
                    )
                check(
                    all(0 < c <= d["union"] <= d["blocks"] for c in d["counts"]),
                    "bounds",
                )
                out[name, arm, seed] = d
    for (name, arm, seed), d in out.items():
        partner = {
            "matched": "adaptive",
            "guided": "feedback",
            "fresh": "feedback",
            "replay": "probe",
            "pressure_replay": "pressure",
            "freeze": "anneal",
        }.get(arm)
        if partner:
            group = {"pressure_replay": "reversal", "freeze": "order"}.get(arm, name)
            check(
                d["counts"] == out[group, partner, seed]["counts"], "unmatched budget"
            )
        if arm == "reverse":
            a = out[name, "anneal", seed]["counts"]
            check(
                a[::-1] == d["counts"]
                and sum(a) == sum(out[name, "equal", seed]["counts"]),
                "order",
            )
    return out


def report(root):
    runs = inventory(root)
    summary = {}
    for name, arms in PANELS.items():
        summary[name] = {}
        for arm in arms.split():
            rows = [v for (p, k, _), v in runs.items() if p == name and k == arm]
            values = [r["final"] for r in rows]
            summary[name][arm] = {
                "values": values,
                "mean": mean(values),
                "sd": stdev(values) if len(values) > 1 else None,
                "active": mean(100 * mean(r["counts"]) / r["blocks"] for r in rows)
                if rows[0]["counts"]
                else None,
                "union": mean(100 * r["union"] / r["blocks"] for r in rows)
                if rows[0]["counts"]
                else None,
                "bytes": max(r["peak_state"] + r["adapter"] for r in rows),
                "curve": [
                    [mean(values) for values in zip(*stage, strict=True)]
                    for stage in zip(*(r["curve"] for r in rows), strict=True)
                ],
            }
    return {"runs": len(runs), "panels": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2, allow_nan=False))
