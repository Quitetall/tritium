"""Check paired orders, archived slot identity, threshold traces and tuning choices."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from control_results import verify_policy
from control_study import schedule
from fair_results import digest, metrics, table
from plasticity_results import check
from rank_bank import layout
from scale_results import check_trace
from ternary_memory import BASES, CAPS
from timescale import RATES, cells, filename

PACKED = ("packed", "packed_decay", "joint")


def validate_trace(d, arm, rate, events):
    trace = d["trace"]
    if arm != "bf4":
        scalar = [
            {k: v for k, v in t.items() if k not in ("raw_rms", "threshold", "scale")}
            for t in trace
        ]
        check_trace({**d, "trace": scalar}, events, rate, True)
    acts = d["activations"]
    check(len(acts) == len(events) + 1, "activation count")
    prev = None
    inactive = None
    age = 0
    for j, (a, e) in enumerate(
        zip(acts, [{"action": "allocate", "step": 0, "slot": 0}, *events], strict=True)
    ):
        slot = e["slot"]
        new = e["action"] in ("allocate", "evict")
        keep = slot == prev and not new
        check(
            (a["slot"], a["previous"], a["keep"], a["step"])
            == (slot, prev, keep, e["step"]),
            "state reuse",
        )
        restored = arm in PACKED and not new and slot != prev and slot == inactive
        check(a.get("restored", False) == restored, "restore")
        if prev is not None and prev != slot:
            inactive = prev
        prev = slot
        if "before_decay" in a:
            check(0 <= a["after_decay"] <= a["before_decay"], "decay")
            if not keep and not restored:
                check(a["before_decay"] == 0, "stale carry")
            if arm not in ("decay", "packed_decay", "joint"):
                check(a["after_decay"] == a["before_decay"], "unexpected decay")
        if arm == "bf4":
            if not keep:
                age = 0
            stop = acts[j + 1]["step"] if j + 1 < len(acts) else len(trace)
            for t in trace[a["step"] : stop]:
                age += 1
                check(
                    t["age"] == age and t["rate"] == rate * e.get("multiplier", 1.0),
                    "AdamW history",
                )
    if arm not in ("eat24", "bf4", "reset"):
        for t in trace:
            check(
                len(t["raw_rms"]) == len(t["scale"]) == len(t["threshold"]) == 7,
                "layer count",
            )
            global_rms = math.sqrt(mean(x * x for x in t["raw_rms"]))
            for x, g, h in zip(t["raw_rms"], t["scale"], t["threshold"], strict=True):
                desired = (
                    min(2.0, max(0.5, math.sqrt(global_rms / max(x, 1e-12))))
                    if arm in ("layer", "joint")
                    else 1.0
                )
                check(math.isclose(g, desired, rel_tol=1e-5), "gain")
                target = (
                    min(64, max(40, 64 * math.sqrt(x / 3e-5)))
                    if arm in ("threshold", "joint")
                    else 64
                )
                check(isinstance(h, int) and abs(h - target) <= 0.50002, "threshold")


def records(root, seeds, rates=None):
    for seed in seeds:
        signature = None
        stress = seed >= 184
        jobs = (
            [(arm, "eat24", 128) for arm in ("reset", "packed", "packed_decay")]
            if stress
            else cells(seed, rates)
        )
        for arm, name, rate in jobs:
            path = (
                root
                / "runs"
                / (f"{seed}-{arm}.json" if stress else filename(seed, arm, rate))
            )
            d = json.loads(path.read_bytes())
            base, _, depth, _ = BASES[768]
            f, _, size = layout(
                768,
                depth,
                2,
                CAPS[768],
                "bf16" if name == "bf4" else "rank",
                4 if name == "bf4" else 24,
            )
            if arm in PACKED:
                size += f // 2 + 2
            if arm in ("threshold", "joint"):
                size += 2 * depth
            check(
                (d["base"], d["seed"], d["variant"], d["factors"], d["used"])
                == (base, seed, arm, f, size)
                and size <= CAPS[768],
                "identity",
            )
            check(math.isfinite(d["final"]) and d["final"] > 0, "finite")
            if stress:
                events = [
                    {"step": 32, "slot": 1, "action": "allocate"},
                    {"step": 64, "slot": 0, "action": "reuse"},
                    {"step": 96, "slot": 1, "action": "reuse"},
                ]
                check(
                    len(d["trace"]) == 128
                    and len(d["scores"]) == 4
                    and d["final"] == mean(d["scores"][2:]),
                    "stress endpoint",
                )
                sig = (
                    d["stream"],
                    d["scores"][:2],
                    [t["moves"] for t in d["trace"][:64]],
                )
            else:
                events = d["events"]
                order, lengths = schedule(seed, "transfer")
                check(
                    (
                        d["arm"],
                        d["name"],
                        d["rate"],
                        d["start"],
                        d["size"],
                        d["steps"],
                        len(d["trace"]),
                    )
                    == (
                        "continuous",
                        name,
                        rate,
                        392 if seed <= 180 else 800,
                        64,
                        948,
                        948,
                    ),
                    "protocol",
                )
                pos = 0
                for x, n, k in zip(d["stages"], lengths, order, strict=True):
                    check(
                        (x["domain"], x["steps"]) == (k, n)
                        and 0 <= x["moves"] <= f * n,
                        "stage",
                    )
                    if name != "bf4":
                        check(
                            sum(t["moves"] for t in d["trace"][pos : pos + n])
                            == x["moves"],
                            "moves",
                        )
                    pos += n
                check(
                    len(d["cycles"]) == 3
                    and all(
                        len(z) == 8 and all(math.isfinite(x) and x > 0 for x in z)
                        for z in [d["read"], d["frozen"], *d["cycles"]]
                    ),
                    "scores",
                )
                check(d["final"] == mean(d["cycles"][-1]), "final")
                sig = (
                    d["stream"],
                    d["frozen"],
                    [(e["step"], e["tv"]) for e in events],
                    d["torch"],
                )
                verify_policy(d)
            validate_trace(d, arm, rate, events)
            if signature is None:
                signature = sig
            check(sig == signature, "unpaired streams")
            yield path, d


def choose(root):
    scores = {(name, r): [] for name, grid in RATES.items() for r in grid}
    for _, d in records(root, (179, 180)):
        scores[d["name"], d["rate"]].append(d["final"])
    return {
        name: min(grid, key=lambda r: mean(scores[name, r]))
        for name, grid in RATES.items()
    }


def write(root, dest):
    rates = choose(root)
    check(rates == json.loads((root / "rates.json").read_text()), "rate drift")
    with (root.parent / "scale-probe-1230/verified/all-runs.csv").open() as f:
        ledger = list(csv.DictReader(f))
    check(len(ledger) == 1674, "ledger")
    for row in ledger:
        check(
            digest(root.parent / row["campaign"] / row["source"]) == row["sha256"],
            "old hash",
        )
    paths = set()
    rows = []
    layers = []
    stress = []
    groups = {}
    for p, d in records(root, range(179, 186), rates):
        paths.add(p)
        arm = d["variant"]
        seed = d["seed"]
        restored = sum(a.get("restored", False) for a in d["activations"])
        removed = sum(
            a.get("before_decay", 0) - a.get("after_decay", 0) for a in d["activations"]
        )
        if seed >= 184:
            panel = "stress"
            stress.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "restores": restored,
                    "removed": removed,
                    "scores": d["scores"],
                    "bpb": d["final"],
                    "moves": sum(t["moves"] for t in d["trace"]),
                    "bytes": d["used"],
                }
            )
        else:
            panel = "tune" if seed <= 180 else "test"
            m = {
                **metrics(d),
                "restores": restored,
                "removed": removed,
                "kept": sum(a["keep"] for a in d["activations"]),
            }
            key = (panel, arm, d["rate"])
            groups.setdefault(key, []).append(m)
            rows.append(
                {"panel": panel, "seed": seed, "arm": arm, "rate": d["rate"], **m}
            )
            if "raw_rms" in d["trace"][0]:
                for i in range(7):
                    layers.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "layer": i,
                            **{
                                k: mean(t[k][i] for t in d["trace"])
                                for k in ("raw_rms", "scale", "threshold")
                            },
                        }
                    )
        ledger.append(
            {
                "campaign": root.name,
                "panel": panel,
                "condition": p.stem.split("-", 1)[1],
                "seed": seed,
                "base_sha256": d["base"],
                "endpoint": f"{panel} 64 windows per domain",
                "bpb": d["final"],
                "source": str(p.relative_to(root)),
                "sha256": digest(p),
            }
        )
    check(
        len(paths) == 39 and paths == set((root / "runs").glob("*.json")), "inventory"
    )
    dest.mkdir()
    table(dest / "all-runs.csv", ledger)
    table(dest / "stress.csv", stress)
    table(dest / "outcomes.csv", rows)
    table(dest / "layers.csv", layers)
    table(
        dest / "means.csv",
        [
            {
                "panel": panel,
                "arm": arm,
                "rate": rate,
                **{k: mean(m[k] for m in ms) for k in ms[0]},
            }
            for (panel, arm, rate), ms in groups.items()
        ],
    )
    print(len(paths), len(ledger))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.verify:
        write(a.root, a.verify)
    else:
        rates = choose(a.root)
        with (a.root / "rates.json").open("x") as out:
            json.dump(rates, out, indent=2)
        print(rates)
