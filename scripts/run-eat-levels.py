"""Paired joint-level versus independent-plane validation. Do not read test IDX files."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/experiments/eat-o"
N = 101632
LEVELS = ("carry", "ste", "pair", "decay", "compete")
PLANES = ("salt/cost@6", "salt/ste16@6", "salt/master@6")
RULES = LEVELS + PLANES
SHIFTS = range(8)
SPLIT_ARMS = ("pair", "carry", "ste")
RATES = range(12)
GRID = tuple((a, b) for a in RATES for b in RATES)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as out:
        print(json.dumps(data, allow_nan=False, sort_keys=True), file=out)


def tool(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, timeout=20, text=True).strip()


def controls():
    with (STUDY / "scale-20261222/curve.csv").open() as f:
        old = {
            (r["arm"], int(r["param"]), int(r["seed"]), int(r["steps"])): r
            for r in csv.DictReader(f)
            if r["arm"] in PLANES
        }
    with (STUDY / "p2-state-20261223/curve.csv").open() as f:
        exact = {
            (r["dataset"], int(r["seed"]), int(r["step"])): r
            for r in csv.DictReader(f)
            if r["arm"] == "exact"
        }
    require(len(old) == 129 and len(exact) == 50, "unexpected reference count")
    return old, exact


def verify(result, dataset, arm, shift, seed, refs, *, split=False):
    tuning = seed == 101
    old, exact = refs
    require(
        (
            (arm in SPLIT_ARMS and shift in GRID)
            if split
            else (arm in RULES and shift in SHIFTS)
        )
        and dataset in ("mnist", "fashion"),
        "design",
    )
    require((tuning and dataset == "mnist") or seed in range(1, 6), "split")
    require(result["arm"] == arm and result["seed"] == seed, "identity")
    curve = result["curve"]
    require(
        [r["at"] for r in curve] == list(range(0, 10001 if tuning else 20001, 5000)),
        "curve",
    )
    if arm in LEVELS:
        require(
            result["shift"] == (list(shift) if split else shift)
            and result["bytes"] == result["directions"] == N * 2,
            "packed geometry",
        )
    else:
        require(
            result["param"] == shift
            and result["stage"] == ("tune" if tuning else "paired"),
            "control",
        )
        require(
            result["weights"] == N and result["steps"] == curve[-1]["at"],
            "control size",
        )
        require(
            result["execution_bytes"] == 3 * N
            and result["state_bytes"] == (8 if arm == PLANES[-1] else 4) * N
            and result["instrumentation_bytes"] == 2 * N,
            "control state",
        )
    last = -1
    prev = {}
    for point in curve:
        step = point["at"]
        score = point["eval"]
        elapsed = point.get("train_us", 0)
        require(elapsed > last and bool(elapsed) == bool(step), "time")
        last = elapsed
        require(
            0 <= score["correct"] <= score["count"] == (1000 if tuning else 4000),
            "accuracy",
        )
        require(
            score["loss_sum"] >= 0 and len(bytes.fromhex(score["model"])) == 32,
            "evaluation",
        )
        if arm in LEVELS:
            require(len(bytes.fromhex(score["bank"])) == 32, "bank")
            s = point["stats"]
            require(
                all(
                    type(n) is int and n >= prev.get(k, 0) and (step or n == 0)
                    for k, n in s.items()
                ),
                "counter regression",
            )
            require(
                s["transitions"] == s["plus"] + s["minus"] <= s["signals"], "movement"
            )
            require(
                s["rounded"] <= s["signals"] and s["distance"] >= s["transitions"],
                "rounding",
            )
            require(
                s["coarse_changes"] + s["fine_changes"] == s["transitions"] + s["both"],
                "ternary moves",
            )
            for prefix in ("coarse", "fine"):
                require(
                    s[prefix + "_jumps"] <= s[prefix + "_changes"]
                    and s[prefix + "_reversals"] <= s[prefix + "_changes"],
                    "digit movement",
                )
            if split:
                require(
                    s["hidden_transitions"] + s["output_transitions"]
                    == s["transitions"],
                    "layer accounting",
                )
            if arm in ("pair", "decay", "compete"):
                require(
                    s["skips"] == s["clamps"] == s["coarse_jumps"] == 0
                    and s["distance"] == s["transitions"],
                    "illegal transition",
                )
                require(
                    s["both"] == s["coarse_changes"] == s["fine_jumps"],
                    "carry boundary",
                )
            prev = s
        else:
            if dataset == "mnist" and (arm, shift, seed, step) in old:
                ref = old[arm, shift, seed, step]
                require(
                    all(
                        str(score[k]) == ref[k]
                        for k in ("model", "correct", "loss_sum")
                    ),
                    "changed scale control",
                )
        if step == 0:
            ref = old[PLANES[0], 3, 101, 0] if tuning else exact[dataset, seed, 0]
            require(
                all(str(score[k]) == ref[k] for k in ("model", "correct", "loss_sum")),
                "initialization",
            )
        if not tuning and arm == PLANES[0] and shift == 3:
            ref = exact[dataset, seed, step]
            require(
                all(str(score[k]) == ref[k] for k in ("model", "correct", "loss_sum")),
                "exact P2 trajectory",
            )


def select(results):
    measured = {}
    for r in results:
        key = (r["arm"], r["shift"] if r["arm"] in LEVELS else r["param"])
        require(r["seed"] == 101 and key not in measured, "invalid tuning result")
        measured[key] = r["curve"][-1]["eval"]["loss_sum"]
    require(
        set(measured) == {(a, s) for a in RULES for s in SHIFTS}, "incomplete search"
    )
    return {a: min(SHIFTS, key=lambda s: (measured[a, s], s)) for a in RULES}


def split_select(results):
    scores = {}
    for r in results:
        key = (r["arm"], tuple(r["shift"]))
        require(r["seed"] == 101 and key not in scores, "invalid tuning result")
        scores[key] = r["curve"][-1]["eval"]["loss_sum"]
    require(
        set(scores) == {(a, s) for a in SPLIT_ARMS for s in GRID}, "incomplete search"
    )
    return {
        a: {
            policy: min(
                (s for s in GRID if policy == "split" or s[0] == s[1]),
                key=lambda s: (scores[a, s], s),
            )
            for policy in ("tied", "split")
        }
        for a in SPLIT_ARMS
    }


def shared_controls():
    with (STUDY / "p2-levels-20261223/curve.csv").open() as f:
        old = {
            (r["dataset"], r["arm"], int(r["shift"]), int(r["seed"]), int(r["step"])): r
            for r in csv.DictReader(f)
            if r["arm"] in SPLIT_ARMS
        }
    require(len(old) == 222, "old trajectories")
    return old


def compare_tied(result, dataset, old):
    h, o = result["shift"]
    if h == o:
        for point in result["curve"]:
            row = old.get((dataset, result["arm"], h, result["seed"], point["at"]))
            if row is None:
                require(
                    result["seed"] != 101 or h not in SHIFTS, "old tuning case missing"
                )
                continue
            for k, v in (point["eval"] | point["stats"]).items():
                if k not in ("hidden_transitions", "output_transitions"):
                    require(str(v) == row[k], f"tied control drift in {k}")


def command(exe, root, dataset, arm, shift, seed):
    data = str(root / dataset)
    if isinstance(shift, tuple):
        shift = ",".join(map(str, shift))
    if arm in LEVELS:
        return [str(exe), "--levels", data, arm, str(shift), str(seed)]
    return [
        str(exe),
        data,
        arm,
        str(shift),
        str(seed),
        "tune" if seed == 101 else "paired",
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("executable", "datasets", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument(
        "--layer-rates",
        action="store_true",
        help="compare a tied step against two step sizes at equal storage",
    )
    args = cli.parse_args()
    old = shared_controls() if args.layer_rates else {}
    exe, root, out = map(Path.resolve, (args.executable, args.datasets, args.output))
    refs = controls()
    inputs = {}
    for line in (STUDY / "transfer-20261222/input.sha256").read_text().splitlines():
        sha, name = line.split()
        if "/train-" in name:
            require(digest(root / name) == sha, "training data drift")
            inputs[name] = sha
    require(len(inputs) == 4, "missing files")
    out.mkdir()
    meta = {
        "data": inputs,
        "commit": tool("git", "rev-parse", "HEAD"),
        "status": tool("git", "status", "--porcelain"),
        "workers": args.workers,
        "executable": digest(exe),
        "runner": digest(Path(__file__)),
        "host": platform.platform(),
        "rustc": tool("rustc", "-Vv"),
        "cpu": Path("/proc/cpuinfo")
        .read_text()
        .split("model name")[1]
        .splitlines()[0]
        .strip(": \t"),
    }
    if args.layer_rates:
        meta["layer_rates"] = True
    write(out / "environment.json", meta)
    require(not meta["status"], "clean experiment checkout required")

    def trial(item):
        dataset, arm, shift, seed = item
        name = f"{dataset}-{arm.replace('/', '-')}-{shift}-{seed}"
        if args.layer_rates:
            name = f"{dataset}-{arm}-{shift[0]}-{shift[1]}-{seed}"
        cmd = command(exe, root, *item)
        entry = {
            "command": cmd,
            "dataset": dataset,
            "arm": arm,
            "shift": shift,
            "seed": seed,
            "load": os.getloadavg(),
            "start": time.time(),
        }
        write(out / (name + ".started.json"), entry)
        try:
            proc = subprocess.run(
                cmd, timeout=420, text=True, capture_output=True, check=True
            )
            entry.update(
                end=time.time(),
                end_load=os.getloadavg(),
                stderr=proc.stderr,
                result=json.loads(proc.stdout),
            )
            verify(entry["result"], *item, refs, split=args.layer_rates)
            if args.layer_rates:
                compare_tied(entry["result"], dataset, old)
            write(out / (name + ".json"), entry)
        except Exception as error:
            entry.update(error=str(error), stderr=str(getattr(error, "stderr", None)))
            write(out / (name + ".failed.json"), entry)
            raise
        print(
            name,
            entry["result"]["curve"][-1]["eval"]["correct"],
            "verified",
            flush=True,
        )
        return entry["result"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.layer_rates:
            tune = []
            for i, s in enumerate(GRID):
                k = i % len(SPLIT_ARMS)
                tune.extend(
                    ("mnist", a, s, 101) for a in SPLIT_ARMS[k:] + SPLIT_ARMS[:k]
                )
            selected = split_select(list(pool.map(trial, tune)))
            plans = list(
                dict.fromkeys((a, s) for a in SPLIT_ARMS for s in selected[a].values())
            )
        else:
            tune = [("mnist", a, s, 101) for s in SHIFTS for a in RULES[s:] + RULES[:s]]
            selected = select(list(pool.map(trial, tune)))
            plans = [(a, selected[a]) for a in RULES]
        write(out / "selected.json", selected)
        print("fixed", selected, flush=True)
        for ds in ("mnist", "fashion"):
            jobs = []
            for i in range(5):
                k = i % len(plans)
                arms = plans[k:] + plans[:k]
                jobs.extend(
                    (ds, a, s, i + 1) for a, s in (arms[::-1] if i % 2 else arms)
                )
            list(pool.map(trial, jobs))
    require(
        digest(exe) == meta["executable"] and digest(Path(__file__)) == meta["runner"],
        "source changed",
    )


if __name__ == "__main__":
    main()
