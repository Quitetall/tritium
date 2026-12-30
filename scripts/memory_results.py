"""Verify the paired three-domain campaign, then summarize each protocol separately."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from plasticity_results import check
from ternary_memory import BASES, CAPS, HEADER

SMALL = (103, 104, 105)
LARGE = (106, 107, 108)
NEW = (110, 111, 112)
PANELS = {
    "small": (SMALL, "shared matched oracle auto erase reset"),
    "large": (LARGE, "shared matched oracle auto lora"),
    "bridge": (LARGE, "shared oracle auto lora"),
    "extra": (LARGE, "auto shared lora-bank"),
    "controls": (SMALL, "lora-bank lora-clear"),
    "cycles": (SMALL, "auto shared oracle"),
    "overflow": (SMALL, "auto"),
    "repeat": (NEW, "shared auto oracle code lora-bank"),
    "horizon": (LARGE, "shared auto oracle code lora-bank"),
    "capacity": (LARGE, "auto"),
    **{k: (SMALL + NEW, "auto") for k in ("two", "long", "pairs")},
    **{
        f"budget{cap}": (SMALL, "auto oracle shared lora")
        for cap in (92160, 184320, 368640)
    },
}
PILOTS = {
    "pilot": "lora",
    "ctlpilot": "lora-clear lora-bank",
    "pilot368640": "shared auto",
    "pilot184320": "lora shared auto",
    "pilot92160": "lora shared auto",
}


def validate(row):
    width = row["width"]
    arm = row["arm"]
    slots = row["slots"]
    stages = row["stages"]
    order = [0, 1, 2, 1, 0] if row["seed"] % 2 else [0, 2, 1, 2, 0]
    if len(stages) == 9:
        order += order[1:]
    check([s["domain"] for s in stages] == order, "domain order")
    check(row["base"] == BASES[width][0], "base")
    if arm.startswith("lora"):
        layers = BASES[width][2]
        expected = (
            HEADER
            + 12 * width * layers * row["rank"] * 2 * (5 if arm == "lora-bank" else 3)
            + layers * 32
        )
    else:
        expected = HEADER + slots * 1024 + row["blocks"] * (260 + slots * 64)
    check(
        expected <= row["cap"] and all(s["used"] == expected for s in stages), "bytes"
    )
    check(
        all(
            len(s["scores"]) == 3 and all(math.isfinite(x) for x in s["scores"])
            for s in stages
        ),
        "scores",
    )
    check(row["final"] == sum(stages[-1]["scores"]) / 3, "endpoint")
    if arm in ("oracle", "lora-bank", "erase"):
        for i, s in enumerate(stages):
            check(s["slot"] == s["domain"] and s["routes"] == [0, 1, 2], "oracle route")
            for d in range(3):
                before = row["initial"] if i == 0 else stages[i - 1]["scores"]
                if d != s["domain"]:
                    check(s["scores"][d] == before[d], "inactive loss drift")
    if arm == "auto":
        check(
            all(
                0 <= s["slot"] < slots and all(0 <= x < slots for x in s["routes"])
                for s in stages
            ),
            "slot",
        )


def load(root):
    data = {}
    pilots = {}
    for group, arms in PILOTS.items():
        rows = [
            json.loads(p.read_bytes()) for p in sorted((root / group).glob("*.json"))
        ]
        check(
            len(rows) == sum(3 if k.startswith("lora") else 2 for k in arms.split()),
            "pilots",
        )
        for row in rows:
            validate(row)
            check(
                row["pilot"] and row["seed"] == 109 and row["steps"] == 40,
                "pilot identity",
            )
        for k in arms.split():
            cells = [r for r in rows if r["arm"] == k]
            check(
                sorted(x["rate"] for x in cells)
                == ([0.001, 0.003, 0.01] if k.startswith("lora") else [256, 1024]),
                "grid",
            )
            pilots[group, k] = min(cells, key=lambda x: x["final"])["rate"]
    identities = {}
    for group, (seeds, arms) in PANELS.items():
        width = 768 if group in ("large", "extra", "horizon", "capacity") else 208
        cap = int(group[6:]) if group.startswith("budget") else CAPS[width]
        steps = 24 if group in ("bridge", "extra", "large") else 100
        expected = {(s, k) for s in seeds for k in arms.split()}
        for p in sorted((root / group).glob("*.json")):
            r = json.loads(p.read_bytes())
            validate(r)
            s, k = r["seed"], r["arm"]
            check((s, k) in expected, "unexpected or duplicate")
            expected.remove((s, k))
            check(
                not r["pilot"]
                and (r["cap"], r["width"], r["steps"], len(r["stages"]))
                == (cap, width, steps, 9 if group == "cycles" else 5),
                "protocol",
            )
            check(
                r.get("lookahead", 1)
                == (
                    8
                    if group in ("pairs", "two", "long")
                    or (group == "extra" and k == "auto")
                    else 1
                )
                and r.get("pairs", False) == (group == "pairs"),
                "routing",
            )
            if group.startswith("budget"):
                key = "auto" if k == "oracle" else k
                pilot = "pilot" if k == "lora" and cap == 368640 else f"pilot{cap}"
                check(r["rate"] == pilots[pilot, key], "pilot choice")
            if group == "controls":
                check(r["rate"] == pilots["ctlpilot", k], "control choice")
            ident = (s, steps, len(r["stages"]))
            check(
                identities.setdefault(ident, r["stream"]) == r["stream"], "stream drift"
            )
            data[group, k, s] = r
        check(not expected, f"missing {group}")
    return data


def measures(row):
    stages = row["stages"]
    final = stages[-1]["scores"]
    # Loss difference across each uninterrupted absence, including last absence.
    gaps = []
    for d in range(3):
        seen = [i for i, r in enumerate(stages) if r["domain"] == d]
        for i, j in zip(seen, seen[1:] + [len(stages)], strict=True):
            if j > i + 1:
                gaps.append(stages[j - 1]["scores"][d] - stages[i]["scores"][d])
    return {
        "final": row["final"],
        "worst": max(final),
        "gap": mean(gaps),
        "evictions": sum(r["evicted"] for r in stages),
        "used": stages[0]["used"],
        "peak_mib": row["peak_kib"] / 1024,
        **dict(zip(("wiki", "rust", "python"), final, strict=True)),
    }


def report(data):
    result = {}
    for panel, (seeds, arms) in PANELS.items():
        result[panel] = {}
        for arm in arms.split():
            rows = [measures(data[panel, arm, s]) for s in seeds]
            values = [x["final"] for x in rows]
            result[panel][arm] = {
                **{k: mean(x[k] for x in rows) for k in rows[0]},
                "values": values,
                "sd": stdev(values),
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(report(load(a.root)), indent=2, allow_nan=False))
