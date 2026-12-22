"""Single terminal evaluation of the preselected discrete and continuous controls."""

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
STUDY = ROOT / "docs/experiments/eat-o/transfer-20261222"
ARMS = (
    ("salt/cost@6", 3),
    ("salt/master@12", 4),
    ("salt/ste16@wide", 5),
    ("salt/master@6", 4),
    ("salt/ste16@6", 4),
    ("float/sgd", 6),
    ("int8/shift", 3),
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tool(*args):
    return subprocess.check_output(args, text=True, timeout=18, cwd=ROOT).strip()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def validation():
    records = {}
    for folder in ("matched-20261222", "scale-20261222"):
        with (STUDY.parent / folder / "trials.csv").open() as f:
            for row in csv.DictReader(f):
                arm, rate, seed = row["arm"], int(row["param"]), int(row["seed"])
                if (arm, rate) in ARMS and 1 <= seed <= 5:
                    key = arm, rate, seed
                    if key in records:
                        raise ValueError(f"repeated control {key}")
                    records[key] = row
    if len(records) != 35:
        raise ValueError("missing frozen validation records")
    return records


def check(row, dataset, arm, param, seed, control):
    if (row["stage"], row["arm"], row["param"], row["seed"], row["steps"]) != (
        "frozen",
        arm,
        param,
        seed,
        20000,
    ):
        raise ValueError("trial identity changed")
    (final,) = row["curve"]
    score = final["eval"]
    if (
        final["at"] != 20000
        or score["count"] != 10000
        or not 0 <= score["correct"] <= 10000
    ):
        raise ValueError("wrong split or horizon")
    if row["weights"] != 101632 or row["train_us"] <= 0 or score["loss_sum"] < 0:
        raise ValueError("invalid measurement")
    if dataset == "mnist":
        if score["model"] != control.get("hash", control.get("model")):
            raise ValueError("weight identity mismatch with validation")
        for key in (
            "changes",
            "jumps",
            "reversals",
            "underflow",
            "saturated",
            "state_bytes",
            "execution_bytes",
        ):
            if row[key] != int(control[key]):
                raise ValueError(f"changed control {key}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("executable", "datasets", "output"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = cli.parse_args()
    exe, data, out = (
        p.resolve() for p in (args.executable, args.datasets, args.output)
    )
    expected = validation()
    inputs = {}
    for line in (STUDY / "input.sha256").read_text().splitlines():
        digest, name = line.split()
        if digest != sha(data / name):
            raise ValueError(f"wrong input hash {name}")
        inputs[name] = digest
    if len(inputs) != 8:
        raise ValueError("incomplete inputs")
    out.mkdir()
    write(
        out / "environment.json",
        {
            "binary": sha(exe),
            "script": sha(__file__),
            "data": inputs,
            "arms": ARMS,
            "workers": args.workers,
            "commit": tool("git", "rev-parse", "HEAD"),
            "status": tool("git", "status", "--porcelain"),
            "machine": platform.platform(),
            "rust": tool("rustc", "-Vv"),
            "cpu": Path("/proc/cpuinfo")
            .read_text()
            .split("model name")[1]
            .splitlines()[0],
        },
    )

    def run(item):
        dataset, arm, param, seed = item
        name = f"{dataset}-{arm.replace('/', '-')}-{param}-{seed}"
        cmd = list(map(str, [exe, data / dataset, arm, param, seed, "frozen"]))
        record = {
            "dataset": dataset,
            "command": cmd,
            "start": time.time(),
            "load": os.getloadavg(),
        }
        write(out / (name + ".started.json"), record)
        try:
            process = subprocess.run(
                cmd, timeout=240, check=True, capture_output=True, text=True
            )
            row = json.loads(process.stdout)
            record.update(
                result=row,
                stderr=process.stderr,
                finish=time.time(),
                end_load=os.getloadavg(),
            )
            check(row, dataset, arm, param, seed, expected[arm, param, seed])
            write(out / (name + ".json"), record)
        except Exception as error:
            record.update(
                error=str(error), failure_stderr=str(getattr(error, "stderr", None))
            )
            write(out / (name + ".failed.json"), record)
            raise
        print(name, "verified", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dataset in ("mnist", "fashion"):
            tasks = [
                (dataset, a, p, i)
                for i in range(1, 6)
                for a, p in (ARMS if i % 2 else ARMS[::-1])
            ]
            for _ in pool.map(run, tasks):
                pass


if __name__ == "__main__":
    main()
