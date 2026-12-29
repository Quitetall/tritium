"""Verify paired continual runs and index historical results without pooling protocols."""

import argparse
import csv
import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path
from statistics import mean

from joint_plasticity import BASE, CAP, INITIAL, REPLAY, N, lengths, replay
from plasticity_results import check


def detection(lengths, events):
    edges = list(accumulate(lengths))[:-1]
    hits = [any(x <= i < x + 10 for i in events) for x in edges]
    return sum(hits[::2]), sum(hits[1::2]), len(events) - sum(hits)


FRESH = (
    "joint",
    "random",
    "residual",
    "rate",
    "mask",
    "off",
    "oracle",
    "flat",
    "wiki",
    "rust",
)


DECISION = ("joint", "random", "off", "always", "rate", "mask", "up")


def verify(root, folder="runs"):
    fresh = folder == "window"
    seeds = (94, 95, 96) if fresh else (91, 92, 93)
    arms = FRESH if fresh else INITIAL
    if folder == "decision":
        seeds = (97, 98, 99)
        arms = DECISION
    if folder == "online":
        seeds = (100, 101, 102)
        arms = ("joint", "online", "small")
    paths = {
        (seed, k): root / folder / f"{seed}-{k}.json" for seed in seeds for k in arms
    }
    if fresh:
        for seed in (91, 92, 93):
            paths[seed, "joint"] = root / f"window/{seed}-joint.json"
    check(
        set((root / folder).glob("*.json")) == set(paths.values()), "incomplete panel"
    )
    rows = {}
    for (seed, k), path in paths.items():
        d = json.loads(path.read_bytes())
        steady = k in ("wiki", "rust")
        check(d.get("scenario", "switch") == (k if steady else "switch"), "stream type")
        check(
            d.get("window", False)
            == (folder != "runs" and k not in ("off", "oracle", "flat", "up")),
            "detector",
        )
        check(
            (d["arm"], d["seed"], d["base"], d["lengths"])
            == ("joint" if steady or k == "always" else k, seed, BASE, lengths(seed)),
            "identity",
        )
        if folder == "online":
            check(
                d["harder"]
                and d["events"] == [i for i, r in d["detected"] if r > 1.05],
                "online decision",
            )
        if folder == "decision":
            check(
                d["harder"] == (k in ("joint", "random", "rate", "mask")),
                "decision mode",
            )
            if k in ("joint", "always"):
                check(
                    d["events"]
                    == [i for i, r in d["detected"] if k == "always" or r > 1.05],
                    "event filter",
                )
        ref = rows.get((seed, "joint"), d)
        if not steady:
            check(d["stream"] == ref["stream"], "input drift")
        if fresh and seed < 94:
            old = json.loads((root / f"runs/{seed}-joint.json").read_bytes())
            check(old["stream"] == d["stream"], "repeat drift")
        check(
            len(d["curve"]) == 5
            and len(d["scores"]) == 2
            and mean(d["scores"]) == d["final"]
            and all(math.isfinite(x) for x in d["scores"]),
            "scores",
        )
        steps = sum(d["lengths"])
        rec = d["records"]
        check(
            [r["step"] for r in rec]
            == sorted(set(range(0, steps, 10)) | set(d["events"])),
            "refresh",
        )
        check(
            all(0 < r["count"] <= CAP and 0 < r["rate"] <= 1024 for r in rec), "limits"
        )
        if k == "oracle":
            check(d["events"] == list(accumulate(d["lengths"]))[:-1], "oracle")
        if k in REPLAY:
            check(d["events"] == ref["events"], "event drift")
            for a, b in zip(rec, ref["records"], strict=True):
                n, lr = replay(k, b["count"], b["rate"])
                check((a["count"], a["rate"]) == (n, lr), "budget drift")
        duration = [
            b - a["step"]
            for a, b in zip(rec, [x["step"] for x in rec[1:]] + [steps], strict=True)
        ]
        check(min(duration) > 0 and sum(duration) == steps, "duration")
        d["active"] = (
            100
            * sum(w * r["count"] for w, r in zip(duration, rec, strict=True))
            / (N * steps)
        )
        d["stage"] = mean(x[i % 2] for i, x in enumerate(d["curve"]))
        d["hits"] = detection(d["lengths"], d["events"])
        if steady:
            d["hits"] = (0, 0, len(d["events"]))
            d["stage"] = mean(x[int(k == "rust")] for x in d["curve"])
        rows[seed, k] = d
    return rows


def report(rows, seeds=(91, 92, 93), arms=INITIAL):
    out = {}
    for k in arms:
        panel = [rows[s, k] for s in seeds]
        out[k] = {
            name: mean(d[name] for d in panel) for name in ("active", "final", "stage")
        }
        out[k]["scores"] = [
            mean(v) for v in zip(*(d["scores"] for d in panel), strict=True)
        ]
        out[k]["values"] = [d["final"] for d in panel]
        out[k]["hits"] = [sum(v) for v in zip(*(d["hits"] for d in panel), strict=True)]
    return out


def archive(root):
    """Map each prior CSV record back to a unique immutable JSON source."""
    for name, file, count in [
        ("plasticity-frontier-1228", "all-adapters.csv", 328),
        ("adaptive-evidence-1229", "runs.csv", 154),
        ("consolidation-1230", "runs.csv", 155),
    ]:
        folder = root.parent / name
        checks = {
            k.removeprefix("./"): h
            for h, k in (
                line.split("  ", 1)
                for line in (folder / "SHA256SUMS").read_text().splitlines()
            )
        }
        with (folder / file).open() as f:
            entries = list(csv.DictReader(f))
        check(len(entries) == count, "historical inventory")
        seen = set()
        for row in entries:
            panel = row["panel"]
            seed = int(row["seed"])
            path = row.get("source") or f"{panel}/{row['condition']}-{seed}.json"
            check(path not in seen and path in checks, "receipt " + path)
            seen.add(path)
            raw = (folder / path).read_bytes()
            check(hashlib.sha256(raw).hexdigest() == checks[path], "hash mismatch")
            d = json.loads(raw)
            check(
                d["seed"] == seed
                and d["base"] == row["base"]
                and d["final"] == float(row["final"]),
                "historical mismatch",
            )
            target = "WikiText validation"
            if d.get("pilot"):
                target = "train tail"
            elif d.get("domain") == "rust":
                target = "Rust"
            elif panel in ("sequence", "trigger", "domainruns", "timed"):
                target = "WikiText after Rust"
            yield [
                name,
                panel,
                row.get("condition") or Path(path).stem,
                seed,
                d["base"],
                target,
                d["final"],
                path,
                checks[path],
            ]


def write_index(root, rows, path):
    with path.open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "campaign",
                "panel",
                "condition",
                "seed",
                "base_sha256",
                "endpoint",
                "bpb",
                "source",
                "sha256",
            ]
        )
        w.writerows(archive(root))
        for (folder, s, k), d in rows.items():
            p = f"{folder}/{s}-{k}.json"
            w.writerow(
                [
                    root.name,
                    folder,
                    k,
                    s,
                    BASE,
                    "mean WikiText and Rust",
                    d["final"],
                    p,
                    hashlib.sha256((root / p).read_bytes()).hexdigest(),
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--index", type=Path)
    a = p.parse_args()
    rows = verify(a.root)
    new = verify(a.root, "window")
    decision = verify(a.root, "decision")
    online = verify(a.root, "online")
    if a.index:
        combined = {
            (group, s, k): v
            for group, data in [
                ("runs", rows),
                ("window", new),
                ("decision", decision),
                ("online", online),
            ]
            for (s, k), v in data.items()
        }
        write_index(a.root, combined, a.index)
    print(
        json.dumps(
            {
                "initial": report(rows),
                "online": report(online, (100, 101, 102), ("joint", "online", "small")),
                "decision": report(decision, (97, 98, 99), DECISION),
                "repeat": report(new, arms=("joint",)),
                "fresh": report(new, (94, 95, 96), FRESH),
            },
            indent=2,
            allow_nan=False,
        )
    )
