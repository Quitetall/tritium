"""Refuse incomplete cells or unpaired schedules before reporting paired differences."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from control_results import verify_policy
from control_study import schedule
from fair_reuse import GRID, cells, filename
from plasticity_results import check
from rank_bank import layout
from ternary_memory import BASES, CAPS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(root, seeds, rates=None):
    for seed in seeds:
        identity = None
        width = 768 if seed >= 173 else 208
        base, _, depth, _ = BASES[width]
        order, lengths = schedule(seed, "transfer" if seed >= 173 else "memory")
        for name, rate, policy in cells(seed, rates):
            path = root / "runs" / filename(seed, name, rate, policy)
            d = json.loads(path.read_bytes())
            check(
                (
                    d["seed"],
                    d["name"],
                    d["rate"],
                    d["arm"],
                    d["base"],
                    d["start"],
                    d["size"],
                )
                == (
                    seed,
                    name,
                    rate,
                    policy,
                    base,
                    0 if seed <= 166 else 256,
                    64 if seed >= 173 else 128,
                ),
                "identity",
            )
            stages = d["stages"]
            check(
                [x["domain"] for x in stages] == order
                and [x["steps"] for x in stages] == lengths
                and sum(lengths) == d["steps"],
                "schedule",
            )
            signature = (
                d["stream"],
                d["frozen"],
                [(e["step"], e["tv"]) for e in d["events"]],
                d["torch"],
            )
            if identity is None:
                identity = signature
            check(signature == identity, "paired inputs")
            kind, rank = (
                ("bf16", int(name[2:]))
                if name.startswith("bf")
                else ("rank", int(name[3:]))
            )
            f, _, used = layout(width, depth, 2, CAPS[width], kind, rank)
            check((d["used"], d["factors"]) == (used, f), "budget")
            check(all(0 <= z["moves"] <= f * z["steps"] for z in stages), "moves")
            check(
                len(d["cycles"]) == 3
                and all(
                    len(s) == 8 and all(math.isfinite(v) and v > 0 for v in s)
                    for s in [*d["cycles"], d["read"], d["frozen"]]
                ),
                "scores",
            )
            check(
                all(math.isfinite(z["after"]) and z["after"] > 0 for z in stages),
                "retention",
            )
            for j, s in enumerate(d["cycles"]):
                end = stages[8 * j + 7]
                check(end["after"] == s[end["domain"]], "cycle drift")
            check(d["final"] == mean(d["cycles"][-1]), "final")
            verify_policy(d)
            yield path, d


def choose(root):
    tuning = {(k, v): [] for k, grid in GRID.items() for v in grid}
    for _, d in records(root, range(165, 167)):
        tuning[d["name"], d["rate"]].append(d["final"])
    return {k: min(grid, key=lambda v: mean(tuning[k, v])) for k, grid in GRID.items()}


def metrics(d):
    scores = d["cycles"][-1]
    after = {x["domain"]: x["after"] for x in d["stages"]}
    moves = sum(x["moves"] for x in d["stages"])
    return {
        "bpb": mean(scores),
        "frozen": mean(d["frozen"]),
        "gain": mean(d["frozen"]) - mean(scores),
        "read": mean(d["read"]),
        "worst": max(scores),
        "last": mean(after.values()),
        "forget": mean(scores[i] - after[i] for i in range(8)),
        "first_cycle": mean(d["cycles"][0]),
        "second_cycle": mean(d["cycles"][1]),
        "moves": moves,
        "pct": 100 * moves / (d["steps"] * d["factors"]),
        "bytes": d["used"],
        "probes": d["probes"],
        "admit": sum(e["action"] == "admit" for e in d["events"]),
        "evict": sum(e["action"] == "evict" for e in d["events"]),
        "seconds": d["seconds"],
    }


def table(path, rows):
    with path.open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write(root, dest):
    rates = choose(root)
    check(json.loads((root / "rates.json").read_text()) == rates, "rate selection")
    archive = root.parent / "value-control-1230/verified/all-runs.csv"
    with archive.open() as f:
        ledger = list(csv.DictReader(f))
    check(len(ledger) == 1546, "prior ledger")
    for row in ledger:
        check(
            digest(root.parent / row["campaign"] / row["source"]) == row["sha256"],
            "prior hash",
        )
    rows = []
    groups = {}
    sources = set()
    paired = {}
    for path, d in records(root, range(165, 175), rates):
        sources.add(path)
        seed = d["seed"]
        panel = "tune" if seed <= 166 else "large" if seed >= 173 else "small"
        key = (panel, d["name"], d["arm"], d["rate"])
        m = metrics(d)
        groups.setdefault(key, []).append(m)
        paired[seed, d["name"], d["arm"]] = m
        rows.append(
            dict(
                panel=panel,
                seed=seed,
                name=d["name"],
                policy=d["arm"],
                rate=d["rate"],
                **m,
            )
        )
        ledger.append(
            {
                "campaign": root.name,
                "panel": panel,
                "condition": path.stem.split("-", 1)[1],
                "seed": seed,
                "base_sha256": d["base"],
                "endpoint": f"8 domains {d['size']} windows offset {d['start'] + 8}",
                "bpb": d["final"],
                "source": str(path.relative_to(root)),
                "sha256": digest(path),
            }
        )
    check(
        sources == set((root / "runs").glob("*.json")) and len(sources) == 88,
        "inventory",
    )
    summary = []
    for (panel, name, policy, rate), ms in groups.items():
        summary.append(
            dict(
                panel=panel,
                name=name,
                policy=policy,
                rate=rate,
                **{k: mean(m[k] for m in ms) for k in ms[0]},
            )
        )
    diffs = []
    for seed in range(167, 175):
        combos = (
            [("eat24", "bf4", "continuous")]
            if seed >= 173
            else [
                (a, b, "continuous")
                for a, b in (("eat20", "bf4"), ("eat4", "bf4"), ("eat28", "bf5"))
            ]
            + [("eat20", "bf4", p) for p in ("fixed", "lru")]
        )
        for a, b, policy in combos:
            left, right = (paired[seed, k, policy] for k in (a, b))
            diffs.append(
                dict(
                    seed=seed,
                    left=a,
                    right=b,
                    policy=policy,
                    **{k: left[k] - right[k] for k in left},
                )
            )
    dest.mkdir()
    for name, items in [
        ("all-runs", ledger),
        ("outcomes", rows),
        ("means", summary),
        ("paired", diffs),
    ]:
        table(dest / (name + ".csv"), items)
    print(len(rows), len(ledger), len(diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.verify:
        write(a.root, a.verify)
    else:
        rates = choose(a.root)
        with (a.root / "rates.json").open("x") as f:
            json.dump(rates, f, indent=2)
        print(rates)
