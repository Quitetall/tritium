"""Rebuild the frozen comparisons and counter identities without running training."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("pair", "probe1", "probe3", "probe8")
SETS = ("mnist", "fashion")
CONTROLS = ("ste", "carry")
SEEDS = range(1, 6)
GRID = range(12)
PREV = HERE.parent / "p2-layer-rates-20261223"
POINTS = (0, 5000, 10000, 15000, 20000)


def require(check, message):
    if not check:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (
        r["dataset"],
        r["arm"],
        int(r["hidden"]),
        int(r["output"]),
        int(r["seed"]),
        int(r["step"]),
    )


def frozen():
    env = json.loads((HERE / "environment.json").read_bytes())
    require(
        env["commit"] == "bb7e0fbc9ffb5e6ffc96c53d4e67a914c47fdfe4"
        and env["tree"] == "7304e59617a64362a7d920c602d4bfdec66962a6"
        and env["status"] == ""
        and env["workers"] == 2,
        "source",
    )
    require(
        env["executable"]
        == "d18a05a93b3be9a6afade4a201dc57694ab7faf87ab0bfa8f85a50e186d9e2e5"
        and env["runner"]
        == "71b5a603102cb47d54dd282153ca1b2c1166c9fe9921fc52aaced5c6bfd4f6b9",
        "program",
    )
    require(
        env["protocol"]
        == sha(HERE / "protocol.md")
        == "6fda4050505f8f4eca7029dd15daedc0ae8713b3c65f27c16fc3b9f34df9924c",
        "protocol",
    )
    require(
        env["controls"]
        == sha(PREV / "curve.csv")
        == "38d3ca3d554a95235936a2c6743b5c6e77b4363dc477c613ceaa655187d5bcae",
        "earlier curve",
    )
    require(
        env["data"] == json.loads((PREV / "environment.json").read_bytes())["data"]
        and len(env["data"]) == 4,
        "training inputs",
    )
    require(
        sha(HERE / "environment.json")
        == "7e80bfb4f59bf6041df087df489f4f3c7bbea0e4949a9b0b2bf0d010f9a64e1f",
        "changed environment",
    )


def pair_ci(values):
    require(len(values) == 5, "seed cohort")
    centre = statistics.mean(values)
    band = 2.7764451051977987 * statistics.stdev(values) / math.sqrt(5)
    return f"{centre:+.3f} [{centre - band:+.3f}, {centre + band:+.3f}]"


def counter_check(r, prev):
    t = int(r["transitions"])
    require(
        t
        == int(r["plus"]) + int(r["minus"])
        == int(r["hidden_transitions"]) + int(r["output_transitions"]),
        "movement",
    )
    require(
        int(r["coarse_changes"]) + int(r["fine_changes"]) == t + int(r["both"]),
        "digit accounting",
    )
    require(
        0 <= int(r["numerator_reversals"]) <= t <= int(r["signals"])
        and t <= int(r["distance"]),
        "trajectory",
    )
    require(int(r["rounded"]) <= int(r["signals"]), "rounded")
    for layer in ("coarse", "fine"):
        for event in ("reversals", "jumps"):
            require(
                int(r[layer + "_" + event]) <= int(r[layer + "_changes"]), "trit count"
            )
    if r["arm"] in ARMS:
        require(
            int(r["clamps"]) == int(r["coarse_jumps"]) == int(r["skips"]) == 0
            and int(r["distance"]) == t,
            "one step",
        )
        require(
            int(r["both"]) == int(r["fine_jumps"]) == int(r["coarse_changes"]), "carry"
        )
    radius = {"probe1": 1, "probe3": 3, "probe8": 8}.get(r["arm"], 0)
    require(radius == int(r["radius"]), "radius")
    counts = {}
    for label in ("reachable", "positive", "negative", "retained", "triggered"):
        v = list(map(int, r[label].split()))
        require(len(v) == 8 and not any(v[radius:]), label)
        before = list(map(int, prev[label].split())) if prev else [0] * 8
        require(
            all(
                x >= p and (prev is not None or not x)
                for x, p in zip(v, before, strict=True)
            ),
            label,
        )
        counts[label] = v
    for n, p, m, rnd, taken in zip(*counts.values(), strict=True):
        require(n >= p + m >= rnd >= taken and p >= taken, "credit")
    if radius:
        require(
            sum(counts["triggered"]) == int(r["hidden_transitions"]), "trigger count"
        )
        require(
            sum(counts["retained"]) <= int(r["signals"]) - int(r["rounded"]), "retained"
        )
    return counts


def validate():
    frozen()
    past = {key(r): r for r in rows(PREV / "curve.csv")}
    require(
        sha(HERE / "curve.csv")
        == "53ec782cfba72032886f9b9a7a61b61ed5589408f92ec9c75a02682c9d68c6fa",
        "changed observations",
    )
    source = rows(HERE / "curve.csv")
    data = {key(r): r for r in source}
    require(len(data) == len(source) and len(past) == 1496, "duplicate or missing key")
    selections = {}
    jobs = set()
    for arm in ARMS:
        for h in GRID:
            jobs.add(("mnist", arm, h, 7, 101))
        scores = {
            h: int(data["mnist", arm, h, 7, 101, 10000]["loss_sum"]) for h in GRID
        }
        selections[arm] = [min(GRID, key=lambda h: (scores[h], h)), 7]
    require(
        selections == json.loads((HERE / "selected.json").read_bytes())
        and selections["pair"] == selections["probe1"],
        "selection",
    )
    for ds in SETS:
        for seed in SEEDS:
            for arm in ARMS:
                jobs.add((ds, arm, *selections[arm], seed))
                jobs.add((ds, arm, 7, 7, seed))
            for arm in CONTROLS:
                jobs.add((ds, arm, 1, 1, seed))
    require(
        data.keys()
        == {
            (*j, step) for j in jobs for step in POINTS if j[-1] != 101 or step <= 10000
        },
        "coverage",
    )
    columns = set(past[next(iter(past))]) - {
        "dataset",
        "arm",
        "seed",
        "hidden",
        "output",
        "step",
        "load1",
        "train_us",
        "instrumentation_bytes",
        "changes",
        "jumps",
        "reversals",
    }
    fields = columns - {"state_bytes", "correct", "count", "loss_sum", "model", "bank"}
    matches = 0
    counts = {}
    for job in sorted(jobs):
        ds, arm, h, o, seed = job
        prev = None
        for step in POINTS[: 3 if seed == 101 else 5]:
            point = (*job, step)
            r = data[point]
            require(
                int(r["state_bytes"]) == 203264
                and int(r["instrumentation_bytes"]) == 304896,
                "storage",
            )
            for n in ("bank", "model"):
                require(len(bytes.fromhex(r[n])) == 32, n)
            require(
                int(r["loss_sum"]) >= 0
                and 0
                <= int(r["correct"])
                <= int(r["count"])
                == (1000 if seed == 101 else 4000),
                "scores",
            )
            require(math.isfinite(float(r["load1"])) and float(r["load1"]) >= 0, "load")
            require(
                (
                    int(r["train_us"]) > int(prev["train_us"])
                    if prev
                    else int(r["train_us"]) == 0
                ),
                "elapsed",
            )
            for f in fields | {"numerator_reversals"}:
                require(int(r[f]) >= int(prev[f]) if prev else int(r[f]) == 0, f)
            counts[point] = counter_check(r, prev)
            old = past.get((ds, "pair" if arm == "probe1" else arm, h, o, seed, step))
            if old:
                require(all(r[k] == old[k] for k in columns), point)
                matches += 1
            if arm == "probe1":
                paired = data[ds, "pair", h, o, seed, step]
                require(
                    all(r[k] == paired[k] for k in columns | {"numerator_reversals"}),
                    "adjacent probe",
                )
            if step == 0:
                control = past[ds, "pair", 7, 7, seed, 0]
                require(
                    all(r[k] == control[k] for k in ["model", "loss_sum", "correct"]),
                    "initial model",
                )
                if arm in ARMS:
                    require(r["bank"] == control["bank"], "initial counters")
            prev = r
    require(matches == 272, "history")
    print(
        "observations",
        len(data),
        "unique jobs",
        len(jobs),
        "historical matches",
        matches,
    )
    print("selected hidden shifts", selections)
    return data, counts, selections


def report(data, counts, choices):
    print(
        "Start load range",
        min(float(v["load1"]) for v in data.values()),
        max(float(v["load1"]) for v in data.values()),
    )
    for ds in SETS:
        values = {}
        for arm, h, o in sorted(
            {(a, h, o) for d, a, h, o, seed, step in data if d == ds and seed != 101}
        ):
            keys = [(ds, arm, h, o, n, 20000) for n in SEEDS]
            final = [data[k] for k in keys]
            acc = [int(r["correct"]) / 40 for r in final]
            values[arm, h, o] = acc

            def mean(field, final=final):
                return statistics.mean(int(r[field]) for r in final)

            def total(field, min_distance=1, keys=keys):
                return sum(sum(counts[k][field][min_distance - 1 :]) for k in keys)

            print(
                f"{ds} {arm} ({h},{o}) accuracy {statistics.mean(acc):.3f} ± {statistics.stdev(acc):.3f}"
                f" loss {mean('loss_sum') / 4000:.1f}"
                f" median examples/s {statistics.median(20000000000 / int(r['train_us']) for r in final):.0f}"
                f" transitions {mean('transitions'):.1f} hidden {mean('hidden_transitions'):.1f}"
                f" level reversals {mean('numerator_reversals'):.1f}"
                f" trit reversals {mean('coarse_reversals') + mean('fine_reversals'):.1f}"
                f" both {mean('both'):.1f} rounded {100 * mean('rounded') / mean('signals'):.2f}%"
            )
            if arm.startswith("probe"):
                print(
                    "  triggers beyond distance three",
                    total("triggered", 4),
                    "distant fraction",
                    total("triggered", 2) / total("triggered"),
                )
                print(
                    "  reachable, nonzero, rounded nonzero, triggered above one, triggered total",
                    total("reachable"),
                    total("positive") + total("negative"),
                    total("retained"),
                    total("triggered", 2),
                    total("triggered"),
                )
                print(
                    "  distant reachable, nonzero, rounded nonzero",
                    total("reachable", 2),
                    total("positive", 2) + total("negative", 2),
                    total("retained", 2),
                )
            trace = [
                statistics.mean(
                    int(data[ds, arm, h, o, n, s]["correct"]) / 40 for n in SEEDS
                )
                for s in POINTS
            ]
            print("  step means", *(f"{x:.3f}" for x in trace))

        def contrast(lhs, rhs, values=values, ds=ds):
            print(
                ds,
                lhs,
                "minus",
                rhs,
                pair_ci([a - b for a, b in zip(values[lhs], values[rhs], strict=True)]),
            )

        for a in ("probe3", "probe8"):
            contrast((a, 7, 7), ("probe1", 7, 7))

        for a in ("probe1", "probe3", "probe8"):
            contrast((a, *choices[a]), ("ste", 1, 1))
            contrast((a, *choices[a]), ("carry", 1, 1))


if __name__ == "__main__":
    report(*validate())
