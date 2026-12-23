"""Paired P2 evidence storage ablation. No terminal test data are used."""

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
STUDIES = ROOT / "docs/experiments/eat-o"
ARMS = {
    "exact": [16, 16],
    "coarse": [16, 8],
    "fine": [8, 16],
    "linear12": [12, 12],
    "wide12": [12, 12],
    "linear8": [8, 8],
    "wide8": [8, 8],
    "tapered8": [8, 8],
}
# Leave the original suite and command order intact for reproduction.
ROUNDING = {arm: bits for arm, bits in ARMS.items() if arm != "wide12"}
ROUNDING.update({"sr-" + arm: bits for arm, bits in ROUNDING.items() if arm != "exact"})
COUNT = 101632


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def tool(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT, timeout=25).strip()


def controls():
    with (STUDIES / "compact-20261222/replay.csv").open() as f:
        exact = {(v["dataset"], int(v["seed"])): v for v in csv.DictReader(f)}
    with (STUDIES / "scale-20261222/curve.csv").open() as f:
        curve = {
            (int(v["seed"]), int(v["steps"])): v
            for v in csv.DictReader(f)
            if v["arm"] == "salt/cost@6" and v["param"] == "3" and int(v["seed"]) <= 5
        }
    if len(curve) != 25 or len(exact) != 10:
        raise ValueError("missing validation controls")
    return exact, curve


def check(row, dataset, seed, arm, references, *, arms=ARMS):
    exact, curve = references
    if (
        row["arm"] != arm
        or row["seed"] != seed
        or row["bits"] != arms[arm]
        or row["state_bytes"] != COUNT * sum(arms[arm]) // 8
        or row["direction_bytes"] != COUNT * 2
        or [r["at"] for r in row["curve"]] != list(range(0, 20001, 5000))
    ):
        raise ValueError("invalid run or memory geometry")
    last = -1
    for record in row["curve"]:
        at, score = record["at"], record["eval"]
        if (
            score["count"] != 4000
            or not 0 <= score["correct"] <= 4000
            or score["loss_sum"] < 0
            or record["train_us"] <= last
            or len(bytes.fromhex(score["bank"])) != 32
            or len(bytes.fromhex(score["model"])) != 32
        ):
            raise ValueError("missing or invalid measurement")
        last = record["train_us"]
        for key in ("coarse", "fine"):
            stats = record[key]
            if not (
                0 <= stats["reversals"] <= stats["changes"] <= stats["attempted"]
                and 0 <= stats["jumps"] <= stats["changes"]
                and 0 <= stats["rounded_away"] <= stats["approximated"] <= stats["attempted"]
                and 0 <= stats["storage_clamps"] <= stats["approximated"]
                and (arm != "exact" or stats["approximated"] == 0)
            ):
                raise ValueError("invalid transition accounting")
        if dataset == "mnist" and (arm == "exact" or at == 0):
            expected = curve[seed, at]
            if any(str(score[k]) != expected[k] for k in ("model", "correct", "loss_sum")):
                raise ValueError("changed MNIST curve")
        if arm == "exact" and at == 20000:
            expected = exact[dataset, seed]
            if any(score[k] != expected[k + "_blake3"] for k in ("bank", "model")):
                raise ValueError("changed final exact bank")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("executable", "datasets", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--rounding", action="store_true", help="paired nearest and stochastic storage")
    args = cli.parse_args()
    arms = ROUNDING if args.rounding else ARMS
    out, data, exe = (p.resolve() for p in (args.output, args.datasets, args.executable))
    refs = controls()
    inputs = {}
    for line in (STUDIES / "transfer-20261222/input.sha256").read_text().splitlines():
        sha, name = line.split()
        if Path(name).name.startswith("train-"):
            if digest(data / name) != sha:
                raise ValueError(f"wrong training input {name}")
            inputs[name] = sha
    if len(inputs) != 4:
        raise ValueError("missing training inputs")
    out.mkdir()
    write(
        out / "environment.json",
        {
            "commit": tool("git", "rev-parse", "HEAD"),
            "status": tool("git", "status", "--porcelain"),
            "binary": digest(exe),
            "runner": digest(__file__),
            "data": inputs,
            "workers": args.workers,
            "bits": arms,
            "cpu": Path("/proc/cpuinfo").read_text().split("model name")[1]
            .splitlines()[0].strip(": \t"),
            "platform": platform.platform(),
            "rust": tool("rustc", "-Vv"),
        },
    )

    def run(task):
        dataset, seed, arm = task
        name = f"{dataset}-{seed}-{arm}"
        cmd = [str(exe), "--p2-state", str(data / dataset), arm, str(seed)]
        meta = {"dataset": dataset, "command": cmd, "start": time.time(), "load": os.getloadavg()}
        write(out / f"{name}.start.json", meta)
        try:
            p = subprocess.run(cmd, text=True, timeout=450, check=True, capture_output=True)
            row = json.loads(p.stdout)
            meta.update(result=row, finish=time.time(), stderr=p.stderr, end_load=os.getloadavg())
            check(row, dataset, seed, arm, refs, arms=arms)
            write(out / f"{name}.json", meta)
        except Exception as exc:
            meta.update(error=str(exc), stderr=str(getattr(exc, "stderr", None)))
            write(out / f"{name}.failed.json", meta)
            raise
        print(name, row["curve"][-1]["eval"]["correct"], "verified", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dataset in ("mnist", "fashion"):
            tasks = []
            for i in range(5):
                order = list(arms)
                order = order[i:] + order[:i]
                tasks.extend((dataset, i + 1, arm) for arm in (order[::-1] if i % 2 else order))
            for _ in pool.map(run, tasks):
                pass


if __name__ == "__main__":
    main()
