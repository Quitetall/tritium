#!/usr/bin/env python3
"""Preregistered full-coverage loss-credit sweep and paired holdout report.

Pass a release example, raw training IDX directory and a fresh output directory.
Retain failed invocations. Restart only from an unchanged executable and protocol.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "ste/carry": [4],
    "ste/half": [4],
    "ste/fp32": list(range(2, 7)),
    "ste/bop": list(range(0, 10)),
    **{signal + "/carry": list(range(2, 8))
       for signal in ("chord", "edge", "raw-chord", "raw-edge")},
    "raw-edge/half": list(range(2, 8)),
    "raw-edge/packed": list(range(2, 8)),
}
RANGE_ARMS = {
    "ste/carry": [4],
    "raw-edge/half": [4],
    "raw-edge/packed": [5],
    "raw-edge/stream": [4],
    **{"raw-edge/" + rule: [3, 4, 5, 6] for rule in
       ("linear9", "linear11", "taper11", "taper15", "adjacent", "adaptive")},
}
PLANE_ARMS = {
    "ste/carry": [4], "raw-edge/linear9": [4], "salt/one": [4],
    **{"salt/"+name: [2,3,4,5,6] for name in ("two","grow","output","cost")},
}
MATCHED_ARMS = {
    "ste/carry": [4], "salt/one":[4],
    "int8/shift": [1, 2, 3, 4, 5], "float/sgd": [4, 5, 6, 7, 8],
    **{"salt/" + name: [2, 3, 4, 5, 6] for name in
       ("cost", "ste16", "master", "output", "master-output", "hints")},
}
SIGNAL_ARMS = {
    "ste/carry": [4], "salt/cost": [4], "salt/master": [4], "salt/ste16": [5],
    **{"salt/" + name: [3, 4, 5, 6] for name in
       ("a8", "a4", "e8", "e4", "a8e8", "a4e4", "scale", "scale8", "hyst", "hyst8")},
}
SCALE_ARMS = {
    "ste/carry": [4],
    **{f"salt/{rule}@{setting}": list(range(2, 8))
       for rule in ("cost", "master", "ste16")
       for setting in ("6", "9", "12", "18", "24", "adaptive", "wide")},
}
SEEDS = [1, 2, 3, 4, 5]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd):
    return subprocess.check_output(cmd, text=True, cwd=ROOT, timeout=20).strip()


def observation(row):
    last = row["curve"][-1]["eval"]
    return {"accuracy": 100 * last["correct"] / last["count"],
            "loss": last["loss_sum"] / last["count"],
            "changes": row["changes"], "reversals": row["reversals"],
            "direct_jumps": row["jumps"], "underflows": row["underflow"],
            "saturations": row["saturated"], "payload": row["state_bytes"],
            "steps_per_second": row["steps"] * 1e6 / row["train_us"]}


def aggregate(rows):
    baseline = [observation(x) for x in rows["ste/carry"]]
    summary = {}
    for arm, results in rows.items():
        assert [x["seed"] for x in results] == SEEDS
        values = [observation(x) for x in results]
        stats = {}
        for metric in baseline[0]:
            samples = [x[metric] for x in values]
            paired = [v - base[metric] for v, base in zip(samples, baseline)]
            half = 2.776445105 * statistics.stdev(paired) / len(paired) ** .5
            diff = statistics.mean(paired)
            stats[metric] = dict(mean=statistics.mean(samples),
                                 sd=statistics.stdev(samples), paired=diff,
                                 interval=[diff - half, diff + half])
        summary[arm] = stats
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--study", choices=["credit", "range", "planes", "matched", "signal", "scale"], default="credit")
    args = p.parse_args()
    arms = {"credit": ARMS, "range": RANGE_ARMS, "planes": PLANE_ARMS, "matched": MATCHED_ARMS, "signal": SIGNAL_ARMS, "scale": SCALE_ARMS}[args.study]
    exe, data, out = (path.resolve() for path in (args.exe, args.data, args.out))
    ref = ROOT / "docs/experiments/eat-o/credit-20261002/protocol.json"
    expected = json.loads(ref.read_text())["data_sha256"]
    if any(sha(data / name) != digest for name, digest in expected.items()):
        raise ValueError("training IDX hash mismatch")
    out.mkdir(parents=True, exist_ok=True)

    def write(name, value):
        path = out / name
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"existing {name} differs")
        else:
            with path.open("x") as file:
                json.dump(value, file, indent=2, sort_keys=True)
                file.write("\n")

    write("protocol.json", dict(
        arms=arms, tune_seed=101, paired_seeds=SEEDS, selection="min(loss_sum, param)",
        data=expected, machine=platform.platform(), rust=run(["rustc", "-Vv"]),
        commit=run(["git", "rev-parse", "HEAD"]), script=sha(__file__), binary=sha(exe),
        status=run(["git", "status", "--porcelain"]), workers=args.workers,
        cpu=Path("/proc/cpuinfo").read_text().split("model name")[1].splitlines()[0]))

    def trial(item):
        arm, param, seed, stage = item
        key = f"{stage}-{arm.replace('/', '-')}-{param}-{seed}"
        cmd = list(map(str, [exe, data, arm, param, seed, stage]))
        result = out / (key + ".json")
        if not result.exists():
            start = time.monotonic()
            record = dict(command=cmd, utc=time.time(), load=os.getloadavg())
            write(key + f"-{time.time_ns()}.started.json", record)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=210,
                                      check=True)
                row = json.loads(proc.stdout)
                final = row["curve"][-1]
                steps, count = (10000, 1000) if stage == "tune" else (20000, 4000)
                if (row["steps"] != steps or final["at"] != steps or
                        final["eval"]["count"] != count or
                        not 0 <= final["eval"]["correct"] <= count or
                        row["weights"] != 101632 or
                        row["train_us"] <= 0):
                    raise ValueError("invalid trial output")
                record.update(verified=True, stderr=proc.stderr, elapsed=time.monotonic()-start,
                              end_load=os.getloadavg(), result=row)
                write(result.name, record)
            except Exception as exc:
                record.update(error=str(exc), stderr=str(getattr(exc, "stderr", None)))
                write(key + f"-{time.time_ns()}.failed.json", record)
                raise
        record = json.loads(result.read_text())
        row = record["result"]
        if (not record["verified"] or record["command"] != cmd or
                tuple(row[k] for k in ("arm", "param", "seed", "stage")) != item):
            raise ValueError(f"invalid trial {key}")
        print(key, row["curve"][-1]["eval"]["correct"], row["train_us"], flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        tuning = [(a, p, 101, "tune") for a, grid in arms.items() for p in grid]
        measured = list(pool.map(trial, tuning))
        best = {arm: min((r["curve"][-1]["eval"]["loss_sum"], r["param"])
                         for r in measured if r["arm"] == arm)[1] for arm in arms}
        write("selected.json", best)
        if args.study == "scale":
            # Choose across scales before any held-out run.
            by_method = {
                rule: min(
                    (r["curve"][-1]["eval"]["loss_sum"], r["param"], r["arm"])
                    for r in measured if r["arm"].startswith(f"salt/{rule}@")
                )[2] for rule in ("cost", "master", "ste16")
            }
            write("by_method.json", by_method)
        paired = [(a, best[a], seed, "paired") for seed in SEEDS
                  for a in (list(arms) if seed % 2 else list(arms)[::-1])]
        results = list(pool.map(trial, paired))
    write("summary.json", aggregate({a: [x for x in results if x["arm"] == a] for a in arms}))


if __name__ == "__main__":
    main()
