"""Verify full paired panels and retain per-seed, per-vote and BLUT receipts."""

import argparse
import csv
import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path
from statistics import mean, median

from control_study import ALT, POLICIES, VARIANTS, schedule
from plasticity_results import check
from rank_bank import layout
from ternary_memory import BASES, CAPS


def inventory():
    for seed in range(145, 151):
        group = "large" if seed >= 148 else "small"
        for arm in VARIANTS:
            yield group, seed, arm
        if group == "small":
            yield group, seed, "rounding"
            for rate in (16, 32, 64):
                for arm in ("base", "gain", "combined", "feedback"):
                    yield f"rate{rate}", seed, arm
    for seed in range(151, 154):
        for arm in (*POLICIES, "fixed", "current", "recency"):
            yield "memory", seed, arm
    for seed in (154, 155):
        for arm in ("lru", "history", "joint", "continuous"):
            yield "transfer", seed, arm
    for seed in range(162, 165):
        for arm in ("lru", "history", "continuous", "fixed", "current", "recency"):
            yield "memory", seed, arm
    for seed in range(159, 162):
        for arm in ("lru", "history", "continuous", "slow", "restart", "resume"):
            yield "memory", seed, arm
    for seed in range(156, 159):
        for arm in ("rounding", "base", "norm", "bf16"):
            yield "small", seed, arm


def metrics(row):
    edges = list(accumulate(row["lengths"]))[:-1]
    hits = sum(any(t <= e["step"] < t + 10 for e in row["events"]) for t in edges)
    votes = [e for e in row["policy"] if "committed" in e]
    diag = row["diagnostics"]

    def ratio(num, den):
        total = sum(v[den] for v in diag)
        return sum(v[num] for v in diag) / total if total else None

    return {
        "bpb": row["final"],
        "worst": max(row["scores"]),
        "admit": sum(e["action"] == "admit" for e in row["events"]),
        "evict": sum(e["action"] == "evict" for e in row["events"]),
        "read": mean(row["read"]) if row["read"] else None,
        "moves": row["moves"],
        "hits": hits,
        "extra": len(row["events"]) - hits,
        "skipped": row.get("skipped", 0),
        "probes": row["probes"],
        "trials": len(votes),
        "accept": sum(e["committed"] for e in votes),
        "merges": sum(e["action"] == "merge" for e in row["events"]),
        "coverage": 100 * mean(x[2] for x in row["coverage"]),
        "nonzero": 100 * mean(x[0] for x in row["coverage"]),
        "pair_ratio": ratio("row_sum", "row_abs"),
        "energy": ratio("combined_energy", "linear_energy"),
        "bytes": row["used"],
        "targets_s": 512 * (row["steps"] - row.get("skipped", 0)) / row["seconds"],
        "rss": row["peak"] / 1024,
    }


def verify_policy(d):
    arm = d["arm"]
    misses = {e["step"]: e for e in d["events"] if "multiplier" in e}
    decisions = [p for p in d["policy"] if "victim" in p]
    check(list(misses) == [p["step"] for p in decisions], "missing miss")
    trials = arm in ("trial", "joint", "restart", "resume")
    votes = [p for p in d["policy"] if "committed" in p]
    check(
        [v["trial_step"] for v in votes] == (list(misses) if trials else []),
        "trial sequence",
    )
    check(len(decisions) + len(votes) == len(d["policy"]), "unknown decision")
    skipped = 0
    probes = len(range(0, d["steps"], 8))
    for v in votes:
        t = v["trial_step"] + 8
        check(bool(v.get("unfinished")) == (t >= d["steps"]), "trial timing")
        if t < d["steps"]:
            probes += 2
            if not v["committed"] and arm in ("trial", "joint"):
                skipped += (
                    next((e["step"] for e in d["events"] if e["step"] > t), d["steps"])
                    - t
                )
    check(d.get("skipped", 0) == skipped, "skipped updates")
    for p in decisions:
        e = misses[p["step"]]
        probes += int(p["step"] % 8 != 0)
        best = min(range(2), key=p["losses"].__getitem__)
        gain = max(0.0, p["losses"][-1] - p["losses"][best])
        costs = p["costs"]
        conf = gain / (gain + 0.10 + (0 if arm == "current" else costs[best]))
        check(conf == p["confidence"], "confidence")
        k = p["victim"]
        if arm not in ("lru", "recency"):
            check(costs[k] == min(costs), "historical eviction")
        reuse = arm == "slow" or (
            gain > 0
            and arm in ("continuous", "joint", "resume", "fixed", "current", "recency")
        )
        merge = "merge_risk" in p and p["merge_risk"] < costs[k]
        action = "admit" if reuse else "merge" if merge else "evict"
        rate = (
            0.15
            if arm == "slow"
            else 0.10 + 0.90 * conf
            if reuse and arm != "fixed"
            else 1.0
        )
        check(
            (e["action"], e["slot"], e["multiplier"])
            == (action, best if reuse else k, rate),
            "write decision",
        )
    check(d["probes"] == probes, "probes")


def verify(root):
    streams = {}
    records = {}
    expected = set(inventory())
    paths = {root / g / f"{seed}-{arm}.json" for g, seed, arm in expected}
    check(
        paths
        == {p for g in {g for g, _, _ in expected} for p in (root / g).glob("*.json")},
        "panel inventory",
    )
    for group, seed, arm in sorted(expected):
        p = root / group / f"{seed}-{arm}.json"
        d = json.loads(p.read_bytes())
        mode = "small" if group.startswith("rate") else group
        width = 768 if mode in ("transfer", "large") else 208
        digest, _, depth, _ = BASES[width]
        check(
            (d["arm"], d["mode"], d["seed"], d["base"])
            == (arm, mode, seed, ALT if seed == 155 else digest),
            "identity",
        )
        key = (mode, 154 if mode == "transfer" else seed)
        check(streams.setdefault(key, d["stream"]) == d["stream"], "unpaired batches")
        check(
            (d["order"], d["lengths"]) == schedule(key[1], mode)
            and sum(d["lengths"]) == d["steps"],
            "schedule",
        )
        memory = mode in ("memory", "transfer")
        domains = 8 if memory else 3
        check(
            len(d["scores"]) == domains
            and all(math.isfinite(x) for x in d["scores"])
            and d["final"] == sum(d["scores"]) / domains,
            "scores",
        )
        check(len(d["read"]) == (domains if memory else 0), "read controls")
        rank = 4 if arm == "bf16" else 20 if mode == "memory" else 24
        check(d["width"] == width and d.get("rank", rank) == rank, "dimensions")
        check(
            all(math.isfinite(v) and v > 0 for v in d["scores"] + d["read"]),
            "finite BPB",
        )
        if memory:
            verify_policy(d)
        slots = 2 if memory else 3
        f, _, size = layout(
            width, depth, slots, CAPS[width], "bf16" if arm == "bf16" else "rank", rank
        )
        if arm in ("gain", "combined"):
            size += slots * 4 * depth * 4
        if arm == "rounding":
            size += f // 256 * 4
        if arm in ("joint", "trial", "future", "restart", "resume"):
            size += slots * f // 4 + (0 if arm == "future" else 2048)
        check(size == d["used"] <= d["cap"] == CAPS[width], "budget")
        if arm in ("joint", "trial", "restart", "resume"):
            votes = [v for v in d["policy"] if "committed" in v]
            check(
                len(votes) == len([e for e in d["policy"] if "victim" in e]),
                "open trial",
            )
            for vote in votes:
                if not vote.get("unfinished"):
                    check(
                        vote["step"] == vote["trial_step"] + 8
                        and vote["committed"]
                        == (vote["current"] + vote["margin"] < vote["old"]),
                        "vote",
                    )
        if not memory and arm != "bf16":
            check(
                d["first"][0] > 0 and (d["first"][1] > 0) == (arm == "pair"),
                "initial gradient",
            )
        label = (
            "ablation"
            if seed >= 162
            else "recovery"
            if seed >= 159
            else "fresh"
            if seed >= 156
            else group
        )
        records[label, seed, arm] = d, p
    return records


def write(root, dest):
    records = verify(root)
    groups = {}
    outcomes = []
    decisions = []
    with (root.parent / "evidence-value-1230/verified/all-runs.csv").open() as f:
        ledger = list(csv.reader(f))
    check(len(ledger) == 1374, "historical count")
    for row in ledger[1:]:
        check(
            hashlib.sha256((root.parent / row[0] / row[-2]).read_bytes()).hexdigest()
            == row[-1],
            "historical hash",
        )
    for (g, seed, k), (d, path) in records.items():
        rel = str(path.relative_to(root))
        scores = metrics(d)
        groups.setdefault(g, {}).setdefault(k, []).append(scores)
        outcomes.append(
            {"panel": g, "seed": seed, "arm": k, "scores": d["scores"], **scores}
        )
        decisions.extend({"source": rel, **v} for v in d["policy"])
        ledger.append(
            [
                root.name,
                g,
                k,
                seed,
                d["base"],
                f"{len(d['scores'])} domains {64 if d['width'] == 768 else 128} windows",
                d["final"],
                rel,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ]
        )
    summary = {}
    for g, arms in groups.items():
        summary[g] = {}
        for k, rows in arms.items():
            stats = {"values": [i["bpb"] for i in rows]}
            for name in rows[0]:
                fn = (
                    sum
                    if name
                    in (
                        "trials",
                        "accept",
                        "hits",
                        "evict",
                        "admit",
                        "extra",
                        "skipped",
                        "merges",
                        "probes",
                    )
                    else median
                    if name in ("targets_s", "rss")
                    else mean
                )
                if all(r[name] is not None for r in rows):
                    stats[name] = fn(r[name] for r in rows)
            summary[g][k] = stats
    dest.mkdir()
    (dest / "panels.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (dest / "all-runs.csv").open("w") as f:
        csv.writer(f).writerows(ledger)
    for name, entries in [("outcomes", outcomes), ("decisions", decisions)]:
        with (dest / (name + ".csv")).open("w") as f:
            table = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in entries for k in r))
            )
            table.writeheader()
            table.writerows(entries)
    print(len(records), len(ledger) - 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    write(args.root, args.dest)
