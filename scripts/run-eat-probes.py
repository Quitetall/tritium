"""Compare direct hidden credits and replay frozen controls using only training images."""

import argparse
import csv
import json
import os
import platform
import runpy
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEVELS = runpy.run_path(Path(__file__).with_name("run-eat-levels.py"))
ROOT = LEVELS["STUDY"]
STUDY = ROOT / "p2-probes-20261226"
PREVIOUS = ROOT / "p2-layer-rates-20261223" / "curve.csv"
ARMS = ("pair", "probe1", "probe3", "probe8")
CONTROL = {"ste": (1, 1), "carry": (1, 1)}
RADII = {"probe1": 1, "probe3": 3, "probe8": 8}
BIN_ARMS = ("probe8", "probe8_keep", "bin", "bin_keep")
BIN_STUDY = ROOT / "p2-bin-credit-20261227"
RADII["probe8_keep"] = 8
GRID = tuple((h, 7) for h in range(12))
require, digest, write, tool = (
    LEVELS[k] for k in ("require", "digest", "write", "tool")
)


def selection(rows, arms=ARMS):
    scores = {}
    for r in rows:
        key = r["arm"], tuple(r["shift"])
        require(key not in scores and r["seed"] == 101, "repeated tuning input")
        scores[key] = r["curve"][-1]["eval"]["loss_sum"]
    require(
        scores.keys() == {(arm, s) for arm in arms for s in GRID}, "incomplete grid"
    )
    choices = {a: min(GRID, key=lambda s: (scores[a, s], s)) for a in arms}
    if arms == ARMS:
        require(choices["probe1"] == choices["pair"], "adjacent rate changed")
    else:
        require(arms == BIN_ARMS and choices["probe8"] == (7, 7), "probe8 rate changed")
    return choices


def jobs(choices, arms=ARMS):
    plans = list(
        dict.fromkeys(
            [(a, s) for a in arms for s in (choices[a], (7, 7))] + list(CONTROL.items())
        )
    )
    for ds in ("mnist", "fashion"):
        for seed in range(1, 6):
            k = (seed - 1) % len(plans)
            group = plans[k:] + plans[:k]
            if seed % 2 == 0:
                group.reverse()
            for arm, shift in group:
                yield ds, arm, shift, seed


def compare(result, expected):
    for p, q in zip(result["curve"], expected["curve"], strict=True):
        for field in ("at", "eval", "stats", "numerator_reversals"):
            require(p[field] == q[field], f"replay mismatch in {field}")
        if result["arm"] == expected["arm"]:
            require(p["probes"] == q["probes"], "probe replay mismatch")
            for field in ("seeded", "excess_kept"):
                require(p.get(field) == q.get(field), f"replay mismatch in {field}")


def control_id(ds, arm, shifts, seed, step):
    return ds, arm, shifts[0], shifts[1], seed, step


def references(previous=PREVIOUS):
    with previous.open() as stream:
        source = list(csv.DictReader(stream))
    old = {
        control_id(
            r["dataset"],
            r["arm"],
            (int(r["hidden"]), int(r["output"])),
            int(r["seed"]),
            int(r["step"]),
        ): r
        for r in source
    }
    size = 1496 if previous == PREVIOUS else 444
    require(len(old) == len(source) == size, "reference archive")
    return old


def retained(arm, point, before):
    fields = ("seeded", "excess_kept")
    if not arm.endswith("_keep"):
        require(not any(k in point for k in fields), "unexpected excess")
        return before
    n, value = (point.get(k) for k in fields)
    require(type(n) is int and type(value) is int, "missing excess")
    transitions = point["stats"]["transitions"]
    dn = n - before[0]
    require(
        0 <= dn <= transitions - before[2] and dn <= value - before[1] <= 32 * dn,
        "retention bounds",
    )
    return n, value, transitions


def match_probe(r, point):
    fields = (
        point["eval"]
        | point["stats"]
        | {
            "numerator_reversals": point["numerator_reversals"],
            **{k: " ".join(map(str, v)) for k, v in point["probes"].items()},
        }
    )
    require(
        r is not None and all(str(v) == r[k] for k, v in fields.items()),
        "probe control drift",
    )


def verify(result, item, refs, old, *, bins=False):
    ds, arm, shifts, seed = item
    original = arm if arm in CONTROL else "pair"
    radius = RADII.get(arm, 0)
    require(result["arm"] == arm and result["radius"] == radius, "arm identity")
    require(result["numerator_directions"] == LEVELS["N"], "direction bytes")
    # Reuse the direct movement and split checks on the original schema.
    LEVELS["verify"](
        result | {"arm": original}, ds, original, shifts, seed, refs, split=True
    )
    prior = {}
    previous_reversals = 0
    excess = (0, 0, 0)
    for point in result["curve"]:
        step = point["at"]
        excess = retained(arm, point, excess)
        stats, probes = point["stats"], point["probes"]
        rev = point["numerator_reversals"]
        require(previous_reversals <= rev <= stats["transitions"], "numerator movement")
        previous_reversals = rev
        require(
            set(probes)
            == {"reachable", "positive", "negative", "retained", "triggered"},
            "counter set",
        )
        for field, values in probes.items():
            require(len(values) == 8 and not any(values[radius:]), "invalid distance")
            require(
                all(
                    type(n) is int and n >= prev and (step or n == 0)
                    for n, prev in zip(values, prior.get(field, [0] * 8), strict=True)
                ),
                "probe counter drift",
            )
        prior = probes
        for n, p, m, r, t in zip(
            *(
                probes[k]
                for k in ("reachable", "positive", "negative", "retained", "triggered")
            ),
            strict=True,
        ):
            require(n >= p + m >= r >= t and t <= p, "unreachable probe")
        if radius:
            require(
                sum(probes["triggered"]) == stats["hidden_transitions"],
                "missing hidden transitions",
            )
            require(
                sum(probes["retained"]) <= stats["signals"] - stats["rounded"],
                "rounded probes",
            )
        if bins:
            if arm in CONTROL or arm == "probe8":
                match_probe(old.get(control_id(ds, arm, shifts, seed, step)), point)
            continue
        ref = old.get(control_id(ds, original, shifts, seed, step))
        if arm in ("pair", "probe1", "carry", "ste") and ref is not None:
            for k, v in (point["eval"] | stats).items():
                require(str(v) == ref[k], f"old {original} drift in {k}")
        elif (
            arm in CONTROL
            or arm in ("pair", "probe1")
            and (seed == 101 or shifts == (7, 7))
        ):
            raise ValueError("missing prior trajectory")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "datasets", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--study", choices=("probes", "bins"), default="probes")
    args = cli.parse_args()
    bins = args.study == "bins"
    arms = BIN_ARMS if bins else ARMS
    study = BIN_STUDY if bins else STUDY
    previous = STUDY / "curve.csv" if bins else PREVIOUS
    exe, root, out = (
        x.resolve() for x in (args.executable, args.datasets, args.output)
    )
    refs, old = LEVELS["controls"](), references(previous)
    files = ROOT / "transfer-20261222/input.sha256"
    data = {
        n: h
        for h, n in (l.split() for l in files.read_text().splitlines())
        if "/train-" in n
    }
    require(
        len(data) == 4 and all(digest(root / n) == h for n, h in data.items()),
        "training inputs",
    )
    out.mkdir()
    meta = {
        "commit": tool("git", "rev-parse", "HEAD"),
        "tree": tool("git", "rev-parse", "HEAD^{tree}"),
        "status": tool("git", "status", "--porcelain"),
        "executable": digest(exe),
        "runner": digest(Path(__file__)),
        "controls": digest(previous),
        "protocol": digest(study / "protocol.md"),
        "workers": args.workers,
        "host": platform.platform(),
        "rustc": tool("rustc", "-Vv"),
        "cpu": Path("/proc/cpuinfo")
        .read_text()
        .split("model name")[1]
        .splitlines()[0]
        .strip(": \t"),
        "data": data,
    }
    write(out / "environment.json", meta)
    require(not meta["status"], "clean source required")

    def run(job, repeat=False):
        ds, arm, shifts, seed = job
        name = f"{ds}-{arm}-{shifts[0]}-{shifts[1]}-{seed}"
        previous_result = out / (name + ".json")
        if repeat:
            name += "-repeat"
        cmd = [
            str(exe),
            "--levels",
            str(root / ds),
            arm,
            ",".join(map(str, shifts)),
            str(seed),
        ]
        rec = {
            "dataset": ds,
            "arm": arm,
            "shift": shifts,
            "seed": seed,
            "command": cmd,
            "repeat": repeat,
            "start": time.time(),
            "load": os.getloadavg(),
        }
        write(out / (name + ".started.json"), rec)
        try:
            raw = subprocess.run(
                cmd, capture_output=True, text=True, timeout=480, check=True
            )
            rec.update(
                end=time.time(),
                end_load=os.getloadavg(),
                stderr=raw.stderr,
                result=json.loads(raw.stdout),
            )
            verify(rec["result"], job, refs, old, bins=bins)
            if repeat:
                compare(
                    rec["result"], json.loads(previous_result.read_bytes())["result"]
                )
            write(out / (name + ".json"), rec)
        except Exception as exc:
            rec.update(
                failed=time.time(),
                error=str(exc),
                diagnostic=str(getattr(exc, "stderr", None)),
            )
            write(out / (name + ".failed.json"), rec)
            raise
        print("verified", name, flush=True)
        return rec["result"]

    def adjacent(batch):
        for (ds, arm, shifts, seed), result in batch.items():
            if arm == "probe1":
                compare(result, batch[ds, "pair", shifts, seed])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        grid = [
            ("mnist", a, s, 101)
            for i, s in enumerate(GRID)
            for a in arms[i % len(arms) :] + arms[: i % len(arms)]
        ]
        tune = dict(zip(grid, pool.map(run, grid), strict=True))
        adjacent(tune)
        choices = selection(tune.values(), arms)
        write(out / "selected.json", choices)
        print("fixed", choices, flush=True)
        plan = list(jobs(choices, arms))
        validation = dict(zip(plan, pool.map(run, plan), strict=True))
        adjacent(validation)
        for arm in arms:
            run(("fashion", arm, choices[arm], 5), repeat=True)
    require(
        meta["executable"] == digest(exe) and meta["runner"] == digest(Path(__file__)),
        "program changed",
    )
    require(
        meta["commit"] == tool("git", "rev-parse", "HEAD")
        and not tool("git", "status", "--porcelain"),
        "source changed",
    )
    require(
        all(digest(root / n) == h for n, h in data.items()), "training inputs changed"
    )
    write(
        out / "completed.json",
        {
            "tuning": len(tune),
            "validation": len(plan),
            "repeated": len(arms),
            "end": time.time(),
        },
    )


if __name__ == "__main__":
    main()
