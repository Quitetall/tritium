"""Check every saved measurement against the registered design and paired controls."""

import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = range(0, 20001, 5000)
DATASETS = ("mnist", "fashion")
SEEDS = range(1, 6)
NEAREST = {
    "exact": [16, 16],
    "fine": [8, 16],
    "coarse": [16, 8],
    "tapered8": [8, 8],
    "linear8": [8, 8],
    "wide8": [8, 8],
    "linear12": [12, 12],
}
BITS = {**NEAREST, **{"sr-" + k: v for k, v in NEAREST.items() if k != "exact"}}
SOURCE = "b73b4f64f08ecedfc99814f653b0e2af95e3c16f"


def require(flag, why):
    if not flag:
        raise ValueError(why)


def read(path):
    with path.open(encoding="utf-8") as f:
        table = {}
        for r in csv.DictReader(f):
            key = (r["dataset"], int(r["seed"]), r["arm"], int(r["step"]))
            require(key not in table, key)
            table[key] = r
    return table


def counts(row, plane):
    return {
        k.removeprefix(plane + "_"): int(v)
        for k, v in row.items()
        if k.startswith(plane + "_")
    }


def check():
    env = json.loads((HERE / "environment.json").read_text())
    prior = HERE.parent / "p2-state-20261223"
    control = read(prior / "curve.csv")
    old = json.loads((prior / "environment.json").read_text())
    require(
        len(control) == 400 and env["data"] == old["data"] and len(env["data"]) == 4,
        "reference corpus",
    )
    require(env["commit"] == SOURCE and env["bits"] == BITS, "source or design")
    require(env["workers"] == 2 and env["status"] == "", "execution")
    require(
        env["binary"]
        == "b6f3e4c405dc7ec263b16014cb37f443d656a4cec9f435bf2f57da0f31d17e34",
        "binary",
    )
    require(
        env["runner"]
        == "a67796808f29bcde18a6caad3c47ea8d098b2a1c2e8983822f94211affdde492",
        "runner",
    )
    rows = read(HERE / "curve.csv")
    require(len(rows) == 650, "incomplete experiment")
    matched = 0
    for dataset in DATASETS:
        for seed in SEEDS:
            for arm, bits in BITS.items():
                last = {}
                for step in STEPS:
                    key = (dataset, seed, arm, step)
                    row = rows[key]
                    ref = control[dataset, seed, arm.removeprefix("sr-"), step]
                    require(set(row) == set(ref), key)
                    require(
                        int(row["state_bytes"]) == 101632 * sum(bits) // 8
                        and int(row["direction_bytes"]) == 203264,
                        key,
                    )
                    require(0 <= int(row["correct"]) <= int(row["count"]) == 4000, key)
                    require(
                        int(row["loss_sum"]) > 0 and math.isfinite(float(row["load1"])),
                        key,
                    )
                    require(
                        int(row["train_us"]) > int(last.get("train_us", -1))
                        and bool(step) == bool(int(row["train_us"])),
                        key,
                    )
                    for name in ("bank", "model"):
                        require(len(bytes.fromhex(row[name])) == 32, key)
                    for plane, width in zip(("coarse", "fine"), bits, strict=True):
                        now = counts(row, plane)
                        prev = counts(last, plane)
                        for k, n in now.items():
                            require(n >= prev.get(k, 0) and (step or not n), (key, k))
                        require(
                            now["reversals"] <= now["changes"] <= now["attempted"], key
                        )
                        require(now["jumps"] <= now["changes"], key)
                        require(
                            now["storage_clamps"]
                            <= now["approximated"]
                            <= now["attempted"],
                            key,
                        )
                        require(now["rounded_away"] <= now["approximated"], key)
                        if width == 16:
                            require(not now["approximated"], key)
                    if not step or arm in NEAREST:
                        require(
                            all(
                                row[k] == ref[k]
                                for k in row.keys() - {"arm", "train_us", "load1"}
                            ),
                            key,
                        )
                    matched += int(arm in NEAREST)
                    last = row
    require(matched == 350, "missing nearest controls")
    return rows


def interval(a, b):
    changes = [
        (int(x["correct"]) - int(y["correct"])) / 40 for x, y in zip(a, b, strict=True)
    ]
    avg = statistics.mean(changes)
    half = 2.776445105 * statistics.stdev(changes) / math.sqrt(len(changes))
    return f"{avg:+.3f} [{avg - half:+.3f}, {avg + half:+.3f}]"


def report(rows):
    for dataset in DATASETS:
        finals = {name: [rows[dataset, i, name, 20000] for i in SEEDS] for name in BITS}
        for arm, group in finals.items():
            acc = [int(r["correct"]) / 40 for r in group]
            rate = statistics.median(20_000_000_000 / int(r["train_us"]) for r in group)
            loss = statistics.mean(int(r["loss_sum"]) / 4000 for r in group)

            def total(field, group=group):
                return sum(
                    int(r[plane + "_" + field])
                    for plane in ("coarse", "fine")
                    for r in group
                )

            rounded = total("rounded_away") / total("attempted")
            print(
                f"{dataset} {arm} {statistics.mean(acc):.3f} ± {statistics.stdev(acc):.3f} "
                f"vs nearest {interval(group, finals[arm.removeprefix('sr-')])} "
                f"vs exact {interval(group, finals['exact'])} loss {loss:.0f} "
                f"changes {total('changes') / 5:.0f} reversals {total('reversals') / 5:.0f} "
                f"jumps {total('jumps') / 5:.0f} clips {total('storage_clamps') / 5:.0f} "
                f"rounded away {rounded:.1%} rate {rate:.0f}/s"
            )


if __name__ == "__main__":
    report(check())
