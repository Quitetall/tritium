"""Validate the archived study from the observations without running the optimizer."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "p2-probes-20261226"
SETS = ("mnist", "fashion")
ARMS = ("probe8", "probe8_keep", "bin", "bin_keep")
SEEDS = range(1, 6)
POINTS = range(0, 20001, 5000)
HISTOGRAMS = ("reachable", "positive", "negative", "retained", "triggered")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observations(path, digest):
    require(sha(path) == digest, path.name)
    with path.open(newline="") as stream:
        rows = {}
        for r in csv.DictReader(stream):
            key = (
                r["dataset"],
                r["arm"],
                int(r["hidden"]),
                int(r["output"]),
                int(r["seed"]),
                int(r["step"]),
            )
            require(key not in rows, key)
            rows[key] = r
    return rows


def design(rows):
    jobs = {("mnist", a, h, 7, 101) for a in ARMS for h in range(12)}
    rates = {}
    for arm in ARMS:
        scores = [
            (int(rows["mnist", arm, h, 7, 101, 10000]["loss_sum"]), h)
            for h in range(12)
        ]
        h = min(scores)[1]
        rates[arm] = [h, 7]
        if h in (0, 11):
            print("Boundary selection", arm, h)
    require(
        rates == read(HERE / "selected.json") and rates["probe8"] == [7, 7], "rates"
    )
    for ds in SETS:
        for seed in SEEDS:
            for a in ARMS:
                jobs.add((ds, a, 7, 7, seed))
                jobs.add((ds, a, *rates[a], seed))
            jobs.update((ds, a, 1, 1, seed) for a in ("carry", "ste"))
    require(
        rows.keys()
        == {
            (*key, step)
            for key in jobs
            for step in POINTS
            if key[-1] != 101 or step <= 10000
        },
        "incomplete grid or missing trajectories",
    )
    return jobs, rates


def accounting(point, previous):
    arm = point["arm"]
    direct = arm in ARMS
    fields = (
        "clamps",
        "signals",
        "rounded",
        "coarse_changes",
        "coarse_jumps",
        "coarse_reversals",
        "fine_changes",
        "fine_jumps",
        "fine_reversals",
        "transitions",
        "plus",
        "minus",
        "skips",
        "distance",
        "both",
        "hidden_transitions",
        "output_transitions",
        "opposed",
        "numerator_reversals",
        "seeded",
        "excess_kept",
    )
    p = {f: int(point[f]) for f in fields}
    diff = {f: p[f] - int(previous[f]) if previous else p[f] for f in fields}
    require(
        all(v >= 0 for v in diff.values()) and (previous or not any(diff.values())),
        "counter regression",
    )
    t = diff["transitions"]
    require(
        t
        == diff["plus"] + diff["minus"]
        == diff["hidden_transitions"] + diff["output_transitions"]
        and t + diff["both"] == diff["coarse_changes"] + diff["fine_changes"]
        and diff["numerator_reversals"] <= t <= diff["distance"]
        and t <= diff["signals"]
        and diff["rounded"] <= diff["signals"],
        "movement",
    )
    for plane in ("coarse", "fine"):
        require(
            max(diff[plane + "_jumps"], diff[plane + "_reversals"])
            <= diff[plane + "_changes"],
            "trits",
        )
    if direct:
        require(
            diff["distance"] == t
            and diff["coarse_jumps"] == diff["skips"] == diff["clamps"] == 0,
            "one level",
        )
        require(
            diff["both"] == diff["coarse_changes"] == diff["fine_jumps"],
            "balanced carry",
        )
    if not arm.endswith("_keep"):
        require(diff["seeded"] == 0, "unexpected retention")
    n = diff["seeded"]
    require(n <= t and n <= diff["excess_kept"] <= n * 32, "retention count")
    radius = 8 if arm.startswith("probe8") else 0
    require(radius == int(point["radius"]), "radius")
    changes = []
    for label in HISTOGRAMS:
        counts = list(map(int, point[label].split()))
        before = list(map(int, previous[label].split())) if previous else [0] * 8
        require(
            len(counts) == 8
            and not any(counts[radius:])
            and (previous or not any(counts)),
            label,
        )
        changes.append([v - w for v, w in zip(counts, before, strict=True)])
    for reachable, positive, negative, retained, triggered in zip(
        *changes, strict=True
    ):
        require(
            reachable >= positive + negative >= retained >= triggered >= 0
            and positive >= triggered
            and negative >= 0,
            "probe histogram",
        )
    if radius:
        require(
            sum(changes[-1]) == diff["hidden_transitions"]
            and sum(changes[-2]) <= diff["signals"] - diff["rounded"],
            "crossing totals",
        )


def validate():
    env = read(HERE / "environment.json")
    require(
        sha(HERE / "environment.json")
        == "66386843379ad284a1b18992971d2255955447c264988d96c9489d527b8de526"
        and env["status"] == ""
        and env["workers"] == 2,
        "environment",
    )
    require(
        env["commit"] == "396c0c7a54a256839b3222cbaaf62f58f9de1bd6"
        and env["tree"] == "187025e6f82865ee098985d22bfdb129259e0625",
        "source",
    )
    require(
        env["runner"]
        == "e02580595b4fe61ecf9f43a9a320a8d045fb2cee8d420591401acc8bde469977"
        and env["executable"]
        == "18c0e29811d1ba3c7fb1b6777f6f284c4aab76a2c93614f464f3f117637da120",
        "executable",
    )
    require(
        env["protocol"]
        == sha(HERE / "protocol.md")
        == "d0d604fa22d7d24c173ea66060bcc821dd39cae120515883f6e6c3f0c5254bd1",
        "protocol",
    )
    require(
        env["data"] == read(PREV / "environment.json")["data"]
        and len(env["data"]) == 4
        and all("/train-" in n for n in env["data"]),
        "training data",
    )
    require(
        env["controls"]
        == "53ec782cfba72032886f9b9a7a61b61ed5589408f92ec9c75a02682c9d68c6fa",
        "earlier observations",
    )
    past = observations(PREV / "curve.csv", env["controls"])
    rows = observations(
        HERE / "curve.csv",
        "11e04177fb989cd4a79728ee6966438a6af7aeac0f1dc8624af186f790c03dd8",
    )
    jobs, rates = design(rows)
    replay = 0
    for job in sorted(jobs):
        ds, arm, _h, _o, seed = job
        prev = None
        for step in POINTS:
            if seed == 101 and step > 10000:
                break
            key = (*job, step)
            r = rows[key]
            require(
                int(r["instrumentation_bytes"]) == 304896
                and int(r["state_bytes"]) == 203264,
                "physical state",
            )
            require(
                0
                <= int(r["correct"])
                <= int(r["count"])
                == (1000 if seed == 101 else 4000)
                and int(r["loss_sum"]) >= 0,
                "scores",
            )
            require(
                all(len(bytes.fromhex(r[n])) == 32 for n in ("model", "bank")),
                "identity",
            )
            require(math.isfinite(float(r["load1"])) and float(r["load1"]) >= 0, "load")
            require(
                int(r["train_us"]) > int(prev["train_us"])
                if prev
                else int(r["train_us"]) == 0,
                "time",
            )
            accounting(r, prev)
            if not step:
                baseline = past[ds, "probe8", 7, 7, seed, 0]
                require(
                    all(r[k] == baseline[k] for k in ("correct", "loss_sum", "model")),
                    "initialization",
                )
                require(
                    arm not in ARMS or r["bank"] == baseline["bank"], "initial bank"
                )
            if arm in ("probe8", "ste", "carry"):
                require(
                    all(
                        r[k] == v
                        for k, v in past[key].items()
                        if k not in ("load1", "train_us")
                    ),
                    "old trajectory",
                )
                replay += 1
            prev = r
    require(replay == 186, "missing references")
    print(len(jobs), "distinct jobs,", len(rows), "points,", replay, "archived matches")
    print("Selected", rates)
    return rows, rates


def interval(values):
    require(len(values) == 5, "seed cohort")
    d = statistics.mean(values)
    margin = statistics.stdev(values) * 2.7764451051977987 / math.sqrt(5)
    return f"{d:+.3f} [{d - margin:+.3f}, {d + margin:+.3f}]"


def report(rows, rates):
    loads = [float(r["load1"]) for r in rows.values()]
    print("Initial load range", min(loads), max(loads))
    for ds in SETS:
        acc = {}
        for a, h, o in sorted(
            {(a, h, o) for d, a, h, o, n, _ in rows if d == ds and n != 101}
        ):
            final = [rows[ds, a, h, o, n, 20000] for n in SEEDS]
            scores = [int(r["correct"]) / 40 for r in final]
            acc[a, h, o] = scores

            def mean(field, final=final):
                return statistics.mean(int(r[field]) for r in final)

            speed = statistics.median(20000000000 / int(r["train_us"]) for r in final)
            trace = [
                statistics.mean(
                    int(rows[ds, a, h, o, n, s]["correct"]) / 40 for n in SEEDS
                )
                for s in POINTS
            ]
            print(
                f"{ds} {a} ({h},{o}) accuracy {statistics.mean(scores):.3f} ± {statistics.stdev(scores):.3f}"
                f" loss {mean('loss_sum') / 4000:.1f} median examples/s {speed:.0f}"
                f" transitions {mean('transitions'):.1f} hidden {mean('hidden_transitions'):.1f}"
                f" weight reversals {mean('numerator_reversals'):.1f}"
                f" trit reversals {mean('coarse_reversals') + mean('fine_reversals'):.1f}"
                f" seeded {mean('seeded'):.1f} retained {mean('excess_kept'):.1f}"
                f" rounded {100 * mean('rounded') / mean('signals'):.2f}%"
            )
            print("  step means", *(f"{x:.3f}" for x in trace))

        def contrast(lhs, rhs, acc=acc, ds=ds):
            diff = [a - b for a, b in zip(acc[lhs], acc[rhs], strict=True)]
            print(
                ds, lhs, "minus", rhs, interval(diff), "wins", sum(x > 0 for x in diff)
            )
            return diff

        contrast(("bin", 7, 7), ("probe8", 7, 7))
        b = contrast(("bin_keep", 7, 7), ("bin", 7, 7))
        p = contrast(("probe8_keep", 7, 7), ("probe8", 7, 7))
        print(
            ds,
            "retention interaction",
            interval([x - y for x, y in zip(b, p, strict=True)]),
        )
        for a in ARMS:
            contrast((a, *rates[a]), ("ste", 1, 1))
            contrast((a, *rates[a]), ("carry", 1, 1))


if __name__ == "__main__":
    report(*validate())
