"""Recompute selection, exact tied controls and paired comparisons from the saved curves."""

import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "p2-levels-20261223"
ARMS = ("pair", "carry", "ste")
SEEDS = range(1, 6)
SETS = ("mnist", "fashion")
GRID = [(h, o) for h in range(12) for o in range(12)]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check():
    env = json.loads((HERE / "environment.json").read_bytes())
    require(
        env["status"] == ""
        and env["commit"] == "080ad894e68493b0ec5950538b718f457d893df0"
        and env["workers"] == 2
        and env["layer_rates"],
        "wrong source",
    )
    require(
        env["runner"]
        == "2d0ae7cd28f5e24ea00aa15dea063ff5193f81aa5ac06a52921f9793183dd22f"
        and env["executable"]
        == "9c965d1840c6fbe90bdd46b8cd47c07e592c83adc36216f0340efdcb876562cd",
        "wrong program",
    )
    require(
        hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
        == "28b48d2e84f700ca608bb157d704a424c97709ea0f533231cf0eba73a793c803",
        "design drift",
    )
    old = json.loads((PREVIOUS / "environment.json").read_bytes())
    require(env["data"] == old["data"] and len(env["data"]) == 4, "training inputs")
    prior = rows(PREVIOUS / "curve.csv")
    controls = {
        (r["dataset"], r["arm"], int(r["seed"]), int(r["shift"]), int(r["step"])): r
        for r in prior
        if r["arm"] in ARMS
    }
    initial = {
        (r["dataset"], r["arm"], int(r["seed"])): r
        for r in prior
        if r["arm"] in ARMS and int(r["step"]) == 0
    }
    require(len(controls) == 222 and len(initial) == 33, "reference cohort")
    raw = rows(HERE / "curve.csv")
    index = {
        (
            r["dataset"],
            r["arm"],
            int(r["seed"]),
            (int(r["hidden"]), int(r["output"])),
            int(r["step"]),
        ): r
        for r in raw
    }
    require(len(index) == len(raw), "duplicate observation")
    choices = {}
    jobs = set()
    for arm in ARMS:
        jobs.update(("mnist", arm, 101, s) for s in GRID)
        scores = {s: int(index["mnist", arm, 101, s, 10000]["loss_sum"]) for s in GRID}
        choices[arm] = {}
        for policy in ["tied", "split"]:
            best = min(
                [s for s in GRID if policy == "split" or s[0] == s[1]],
                key=lambda s: (scores[s], s),
            )
            choices[arm][policy] = best
            jobs.update((ds, arm, seed, best) for ds in SETS for seed in SEEDS)
    require(
        json.loads(json.dumps(choices))
        == json.loads((HERE / "selected.json").read_bytes()),
        "incorrect selections",
    )
    expect = set()
    checked = 0
    counters = (
        "signals",
        "rounded",
        "clamps",
        "transitions",
        "hidden_transitions",
        "output_transitions",
        "skips",
        "distance",
        "both",
        "plus",
        "minus",
        "opposed",
        "coarse_changes",
        "fine_changes",
        "coarse_reversals",
        "fine_reversals",
        "coarse_jumps",
        "fine_jumps",
        "changes",
        "reversals",
        "jumps",
    )
    for job in sorted(jobs):
        ds, arm, seed, (h, o) = job
        last = {}
        train = -1
        for step in range(0, 10001 if seed == 101 else 20001, 5000):
            key = (*job, step)
            expect.add(key)
            r = index[key]
            require(
                0
                <= int(r["correct"])
                <= int(r["count"])
                == (1000 if seed == 101 else 4000)
                and int(r["loss_sum"]) >= 0,
                key,
            )
            require(
                int(r["state_bytes"]) == int(r["instrumentation_bytes"]) == 203264, key
            )
            require(all(len(bytes.fromhex(r[k])) == 32 for k in ["bank", "model"]), key)
            require(
                math.isfinite(float(r["load1"]))
                and int(r["train_us"]) > train
                and bool(int(r["train_us"])) == bool(step),
                key,
            )
            train = int(r["train_us"])
            m = {k: int(r[k]) for k in counters}
            require(
                all(n >= last.get(k, 0) and (step or not n) for k, n in m.items()), key
            )
            last = m
            t = m["transitions"]
            require(
                t
                == m["hidden_transitions"] + m["output_transitions"]
                == m["plus"] + m["minus"]
                <= m["signals"],
                key,
            )
            require(
                m["skips"] <= t <= m["distance"] and m["rounded"] <= m["signals"], key
            )
            require(t + m["both"] == m["changes"], key)
            for stat in ["changes", "reversals", "jumps"]:
                require(m[stat] == m["coarse_" + stat] + m["fine_" + stat], key)
            for plane in ["coarse", "fine"]:
                require(
                    max(m[plane + "_jumps"], m[plane + "_reversals"])
                    <= m[plane + "_changes"],
                    key,
                )
            if arm == "pair":
                require(
                    t == m["distance"]
                    and m["skips"] == m["clamps"] == m["coarse_jumps"] == 0,
                    key,
                )
                require(m["fine_jumps"] == m["coarse_changes"] == m["both"], key)
            if not step:
                require(
                    all(
                        initial[ds, arm, seed][k] == r[k]
                        for k in ("correct", "loss_sum", "model", "bank")
                    ),
                    key,
                )
            compare = controls.get((ds, arm, seed, h, step))
            if h == o and compare:
                require(
                    all(
                        compare[k] == r[k]
                        for k in compare.keys() & r.keys() - {"train_us", "load1"}
                    ),
                    key,
                )
                checked += 1
    require(checked >= 72 and set(index) == expect, "control coverage or surplus data")
    print("jobs", len(jobs), "observations", len(index), "historical rows", checked)
    return choices, index, prior


def difference(a, b):
    diffs = [
        (int(x["correct"]) - int(y["correct"])) / 40 for x, y in zip(a, b, strict=True)
    ]
    d = st.mean(diffs)
    e = 2.776445105 * st.stdev(diffs) / math.sqrt(len(diffs))
    return f"{d:+.3f} [{d - e:+.3f}, {d + e:+.3f}]"


def report(choices, index, prior):
    for ds in SETS:
        groups = {}
        for arm in ARMS:
            for policy, pair in choices[arm].items():
                cases = [index[ds, arm, i, pair, 20000] for i in SEEDS]
                groups[arm, policy] = cases

                def avg(key, cases=cases):
                    return st.mean(int(r[key]) for r in cases)

                acc = [int(r["correct"]) / 40 for r in cases]
                rate = st.median(2e10 / int(r["train_us"]) for r in cases)
                print(
                    f"{ds} {arm} {policy} {pair} {st.mean(acc):.3f} ± {st.stdev(acc):.3f} loss={avg('loss_sum') / 4000:.1f} rate={rate:.0f} hidden={avg('hidden_transitions'):.0f} output={avg('output_transitions'):.0f} flips={avg('changes'):.0f} reversals={avg('reversals'):.0f} rounded={avg('rounded') / avg('signals'):.4f}"
                )
            print(
                ds,
                arm,
                "split minus tied",
                difference(groups[arm, "split"], groups[arm, "tied"]),
            )
        for base in ["ste", "carry"]:
            print(
                ds,
                "split pair minus",
                base,
                difference(groups["pair", "split"], groups[base, "split"]),
            )
        for control in ["pair", "salt/cost@6"]:
            other = sorted(
                [
                    r
                    for r in prior
                    if r["arm"] == control
                    and r["dataset"] == ds
                    and r["step"] == "20000"
                ],
                key=lambda r: int(r["seed"]),
            )
            require([int(r["seed"]) for r in other] == list(SEEDS), control)
            print(
                ds,
                "split pair minus original",
                control,
                difference(groups["pair", "split"], other),
            )


if __name__ == "__main__":
    report(*check())
