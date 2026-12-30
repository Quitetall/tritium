"""Cross-check the BLUT campaign, control identities, budgets and event traces."""

import argparse
import csv
import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path
from statistics import mean, median

from plasticity_results import check
from rank_bank import layout
from rank_study import sequence
from ternary_memory import BASES, CAPS
from value_bank import MODES
from value_campaign import panel, selection


def specs(root):
    rates, best = selection(root)
    for v in MODES:
        for r in [16, 64, 128]:
            yield "pilot", 132, "pilot", v, r, "lru", 3
    for group, first in [("small", 133), ("large", 136), ("memory", 139)]:
        for seed in range(first, first + 3):
            for v, r, p, s in panel(group, rates, best):
                yield (
                    group,
                    seed,
                    "extended" if group == "memory" else group,
                    v,
                    r,
                    p,
                    s,
                )
    for seed in range(133, 136):
        for v in ("pair", "balanced"):
            yield "factorial", seed, "small", v, 128, "lru", 3
    for seed in range(136, 139):
        yield "factorialbig", seed, "large", "pair", 128, "lru", 3
        for v in ("base", "both", "bf16"):
            yield "long", seed, "long", v, 0.003 if v == "bf16" else 128, "lru", 3
    for seed in range(139, 142):
        for p in ("lru", "guard", "effective"):
            yield "historypair", seed, "extended", "both", 128, p, 2
    for seed in range(142, 145):
        for v in ("base", "both", "scale", "bf16"):
            yield "repeat", seed, "small", v, 0.003 if v == "bf16" else 128, "lru", 3
        for p in ("lru", "history", "guard", "retry"):
            yield "retry", seed, "extended", "both", 128, p, 2
        yield "retry", seed, "extended", "bf16", 0.003, "history", 2


def load(root):
    rows = {}
    streams = {}
    traces = {}
    for group, seed, mode, v, rate, policy, slots in specs(root):
        key = (group, seed, v, rate, policy)
        paths = [
            p
            for p in (root / group).glob(f"{seed}-{v}-*-{policy}.json")
            if float(p.stem.split("-")[2]) == rate
        ]
        check(len(paths) == 1 and key not in rows, str(key))
        path = paths[0]
        row = json.loads(path.read_bytes())
        w = 768 if mode in ("large", "long") else 208
        base, _, depth, _ = BASES[w]
        kind = "bf16" if v == "bf16" else "rank"
        rank = 4 if kind == "bf16" else 24
        check(
            (
                row["base"],
                row["kind"],
                row["rank"],
                row["variant"],
                row["policy"],
                row["rate"],
                row["slots"],
                row["seed"],
                row["mode"],
            )
            == (
                base,
                kind,
                rank,
                "base" if kind == "bf16" else v,
                policy,
                rate,
                slots,
                seed,
                mode,
            ),
            "identity",
        )
        check(
            (row["order"], row["lengths"]) == sequence(seed, mode)
            and row["tokens"] == 512 * sum(row["lengths"]),
            "sequence",
        )
        check(
            streams.setdefault((seed, mode), row["stream"]) == row["stream"],
            "stream drift",
        )
        check(
            row["cap"] == CAPS[w]
            and row["used"] == layout(w, depth, slots, CAPS[w], kind, rank)[2],
            "bytes",
        )
        check(
            len(row["scores"]) == len(set(row["order"])) == len(row["routes"])
            and all(map(math.isfinite, row["scores"]))
            and sum(row["scores"]) / len(row["scores"]) == row["final"],
            "scores",
        )
        check(all(0 <= x < slots for x in row["routes"]), "slots")
        check(
            all(a >= b - 1e-4 for a, b in row["merge_errors"]), "compression regression"
        )
        if kind == "rank":
            check(
                row["first"][0] > 0
                and (row["first"][1] > 0) == (v in ("pair", "both", "scale")),
                "gradient path",
            )
        if policy in ("lru", "merge", "effective"):
            trace = [(e["step"], e["slot"], e["action"]) for e in row["events"]]
            check(
                traces.setdefault(
                    (seed, mode, "lru" if policy == "lru" else "merge"), trace
                )
                == trace,
                "router drift",
            )
        if mode == "extended":
            check(
                len(row["readouts"]) == 6
                and all(math.isfinite(z["bpb"]) for z in row["readouts"]),
                "readouts",
            )
        rows[key] = (row, path)
    for group in {k[0] for k in rows}:
        check(
            len(list((root / group).glob("*.json")))
            == sum(k[0] == group for k in rows),
            "inventory",
        )
    return rows


def measures(d):
    events = d["events"]
    edges = list(accumulate(d["lengths"]))[:-1]
    hits = sum(
        any(start <= ev["step"] < start + 10 for ev in events) for start in edges
    )
    result = {
        "bpb": d["final"],
        "moves": d["moves"],
        "support": 100 * mean(d["coverage"]),
        "used": d["used"],
        "skipped": d["bypassed"],
        "hits": hits,
        "switches": len(edges),
        "other": len(events) - hits,
        "probes": (d.get("probes", 0) if d["mode"] == "pilot" else d["probes"])
        + sum(e.get("losses") is not None and "decision" not in e for e in events),
        "tokens_s": (d["tokens"] - 512 * d["bypassed"]) / d["seconds"],
        "rss": d["peak_kib"] / 1024,
    }
    for action in ("merge", "evict", "bypass", "admit"):
        result[action] = sum(e["action"] == action for e in events)
    if d["readouts"]:
        result["read"] = mean(x["bpb"] for x in d["readouts"])
    if d.get("magnitude"):
        result["support1"] = 100 * mean(x[0] for x in d["magnitude"])
        result["support2"] = 100 * mean(x[1] for x in d["magnitude"])
    return result


def aggregate(rows):
    groups = {}
    for (g, seed, v, rate, p), (d, _) in rows.items():
        groups.setdefault(g, {}).setdefault(f"{v}-{rate:g}-{p}", []).append(measures(d))
    report = {}
    for g, arms in groups.items():
        report[g] = {}
        for name, items in arms.items():
            result = {"values": [v["bpb"] for v in items]}
            for key in set.intersection(*(set(i) for i in items)):
                fn = (
                    sum
                    if key
                    in (
                        "merge",
                        "evict",
                        "admit",
                        "bypass",
                        "hits",
                        "switches",
                        "other",
                        "probes",
                        "skipped",
                    )
                    else median
                    if key in ("tokens_s", "rss")
                    else mean
                )
                result[key] = fn(v[key] for v in items)
            report[g][name] = result
    return report


def write(root, dest):
    rows = load(root)
    prior = root.parent / "autonomous-rank-1230/verified/all-runs.csv"
    with prior.open() as f:
        history = list(csv.reader(f))
    check(len(history) == 1218, "history")
    for r in history[1:]:
        check(
            hashlib.sha256((root.parent / r[0] / r[-2]).read_bytes()).hexdigest()
            == r[-1],
            "old receipt",
        )
    out = []
    events = []
    for (g, seed, v, rate, p), (d, path) in rows.items():
        label = f"{v}-{rate:g}-{p}"
        target = {
            "extended": "six domains, 256 windows",
            "pilot": "train tails",
            "small": "three domains, 256 windows",
            "large": "three domains, 64 windows",
            "long": "three domains, 64 windows",
        }[d["mode"]]
        relative = str(path.relative_to(root))
        history.append(
            [
                root.name,
                g,
                label,
                seed,
                d["base"],
                target,
                d["final"],
                relative,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ]
        )
        out.append(
            {
                "source": relative,
                "group": g,
                "variant": v,
                "seed": seed,
                "rate": rate,
                "policy": p,
                "scores": d["scores"],
                "first_grad": d["first"],
                **measures(d),
            }
        )
        events.extend({"source": relative, **e} for e in d["events"])
    dest.mkdir()
    for name, records in [("events", events), ("outcomes", out)]:
        with (dest / f"{name}.csv").open("w") as f:
            table = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
            )
            table.writeheader()
            table.writerows(records)
    with (dest / "all-runs.csv").open("w") as f:
        csv.writer(f).writerows(history)
    (dest / "panels.json").write_text(
        json.dumps(aggregate(rows), sort_keys=True, allow_nan=False, indent=2)
    )
    print(len(rows), len(history) - 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    write(a.root, a.dest)
