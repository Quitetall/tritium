"""Validate the published precision ablation and reproduce paired statistics."""

import csv
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
BITS = {
    "exact": (16, 16),
    "coarse": (16, 8),
    "fine": (8, 16),
    "linear12": (12, 12),
    "wide12": (12, 12),
    "linear8": (8, 8),
    "wide8": (8, 8),
    "tapered8": (8, 8),
}
DATASETS = ("mnist", "fashion")
STEPS = range(0, 20001, 5000)
SEEDS = range(1, 6)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check():
    env = json.loads((HERE / "environment.json").read_text(encoding="utf-8"))
    inputs = {}
    for line in (HERE.parent / "transfer-20261222/input.sha256").read_text().splitlines():
        digest, file = line.split()
        if "/train-" in file:
            inputs[file] = digest
    require(len(inputs) == 4 and inputs == env["data"], "training data")
    require(env["commit"] == "8bbc90ee6886f58d9d4c466f07ab5786da224da0", "source")
    require(env["status"] == "" and env["workers"] == 2, "checkout and workers")
    require({k: tuple(v) for k, v in env["bits"].items()} == BITS, "storage plan")
    rows = read_csv(HERE / "curve.csv")
    indexed = {
        (r["dataset"], int(r["seed"]), r["arm"], int(r["step"])): r
        for r in rows
    }
    require(len(indexed) == len(rows) == 400, "incomplete trial set")
    exact = {
        (r["dataset"], int(r["seed"])): r
        for r in read_csv(HERE.parent / "compact-20261222/replay.csv")
    }
    curve = {
        (int(r["seed"]), int(r["steps"])): r
        for r in read_csv(HERE.parent / "scale-20261222/curve.csv")
        if r["arm"] == "salt/cost@6" and r["param"] == "3" and int(r["seed"]) in SEEDS
    }
    require(len(exact) == 10 and len(curve) == 25, "reference data")
    for dataset in DATASETS:
        for seed in SEEDS:
            for arm, bits in BITS.items():
                last = {}
                for step in STEPS:
                    key = (dataset, seed, arm, step)
                    row = indexed[key]
                    require(int(row["state_bytes"]) == 101632 * sum(bits) // 8, key)
                    require(int(row["direction_bytes"]) == 203264, key)
                    require(0 <= int(row["correct"]) <= int(row["count"]) == 4000, key)
                    require(int(row["loss_sum"]) > 0, key)
                    require(len(bytes.fromhex(row["model"])) == 32, key)
                    require(len(bytes.fromhex(row["bank"])) == 32, key)
                    require(
                        int(row["train_us"]) > int(last.get("train_us", -1))
                        and bool(int(row["train_us"])) == bool(step),
                        key,
                    )
                    for prefix, width in zip(("coarse_", "fine_"), bits):
                        counters = {k[len(prefix):]: int(v) for k, v in row.items() if k.startswith(prefix)}
                        for k, n in counters.items():
                            require(n >= int(last.get(prefix + k, 0)), (key, k))
                            require(step or n == 0, (key, k))
                        require(
                            counters["reversals"] <= counters["changes"] <= counters["attempted"]
                            and counters["jumps"] <= counters["changes"]
                            and counters["rounded_away"] <= counters["approximated"] <= counters["attempted"]
                            and counters["storage_clamps"] <= counters["approximated"],
                            key,
                        )
                        if width == 16:
                            require(counters["approximated"] == 0, key)
                    if step == 0:
                        ref = indexed[dataset, seed, "exact", 0]
                        require(all(row[k] == ref[k] for k in ("correct", "loss_sum", "model")), key)
                    if dataset == "mnist" and arm == "exact":
                        ref = curve[seed, step]
                        require(all(row[k] == ref[k] for k in ("correct", "loss_sum", "model")), key)
                    if step == 20000 and arm == "exact":
                        ref = exact[dataset, seed]
                        require(all(row[k] == ref[k + "_blake3"] for k in ("bank", "model")), key)
                    last = row
    return indexed


def report(rows):
    for dataset in DATASETS:
        for arm in BITS:
            cohort = [rows[dataset, seed, arm, 20000] for seed in SEEDS]
            acc = [int(r["correct"]) / 40 for r in cohort]
            differences = [
                (int(r["correct"]) - int(rows[dataset, seed, "exact", 20000]["correct"])) / 40
                for seed, r in zip(SEEDS, cohort)
            ]
            half = 2.776445105 * st.stdev(differences) / math.sqrt(5)
            delta = st.mean(differences)
            loss = st.mean(int(r["loss_sum"]) / 4000 for r in cohort)
            speed = st.median(20_000_000_000 / int(r["train_us"]) for r in cohort)

            def events(key):
                return sum(int(r[p + "_" + key]) for p in ("coarse", "fine") for r in cohort)

            changes = events("changes")
            reversals = events("reversals")
            discarded = events("rounded_away") / events("attempted")
            print(
                f"{dataset:7} {arm:9} {st.mean(acc):.3f} ± {st.stdev(acc):.3f} "
                f"{delta:+.3f} [{delta - half:+.3f}, {delta + half:+.3f}] "
                f"loss {loss:.0f} changes {changes/5:.0f} reversals {reversals/5:.0f} "
                f"discarded {discarded:.1%} clips {events('storage_clamps')/5:.0f} "
                f"rate {speed:.0f}/s"
            )


if __name__ == "__main__":
    report(check())
