"""Audit paired nine-level training independently of the training executable."""

import csv
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRECT = ("pair", "decay", "compete")
JOINT = (*DIRECT, "carry", "ste")
BASE = ("salt/cost@6", "salt/ste16@6", "salt/master@6")
ARMS = (*JOINT, *BASE)
SEEDS = range(1, 6)
HOST = "b0391f1396c1929f6f324b8cf8de52ec63fbe3ad"


def require(ok, key):
    if not ok:
        raise ValueError(key)


def load(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check():
    env = json.loads((HERE / "environment.json").read_bytes())
    require(
        env["status"] == "" and env["commit"] == HOST and env["workers"] == 2, "source"
    )
    require(
        env["runner"]
        == "1ae0a566096c7f8a4b5979b373eede2964b1b0795a654841df65da19f45ab8aa",
        "runner",
    )
    require(
        env["executable"]
        == "057ef8282c54ccab51a0eecf12591e1b580fea7c3f5d5f3e1694e76dcc7b3836",
        "executable",
    )
    wanted = {}
    for line in (
        (HERE.parent / "transfer-20261222/input.sha256").read_text().splitlines()
    ):
        digest, name = line.split()
        if "/train-" in name:
            wanted[name] = digest
    require(len(wanted) == 4 and wanted == env["data"], "training split")
    rows = load(HERE / "curve.csv")
    index = {
        (r["dataset"], r["arm"], int(r["seed"]), int(r["shift"]), int(r["step"])): r
        for r in rows
    }
    require(len(index) == len(rows) == 592, "duplicate or missing observations")
    selected = {
        a: min(
            range(8),
            key=lambda s: (int(index["mnist", a, 101, s, 10000]["loss_sum"]), s),
        )
        for a in ARMS
    }
    require(
        selected == json.loads((HERE / "selected.json").read_bytes()), "selection drift"
    )
    old = {
        (r["arm"], int(r["seed"]), int(r["param"]), int(r["steps"])): r
        for r in load(HERE.parent / "scale-20261222/curve.csv")
        if r["arm"] in BASE
    }
    exact = {
        (r["dataset"], int(r["seed"]), int(r["step"])): r
        for r in load(HERE.parent / "p2-state-20261223/curve.csv")
        if r["arm"] == "exact"
    }
    controls = 0
    required = []
    for arm in ARMS:
        required.extend(("mnist", arm, 101, k) for k in range(8))
        required.extend(
            (dataset, arm, seed, selected[arm])
            for dataset in ("mnist", "fashion")
            for seed in SEEDS
        )
    for job in required:
        ds, arm, seed, s = job
        last = None
        for step in range(0, 10001 if seed == 101 else 20001, 5000):
            key = (*job, step)
            r = index[key]
            require(
                0
                <= int(r["correct"])
                <= int(r["count"])
                == (1000 if seed == 101 else 4000),
                key,
            )
            require(
                int(r["loss_sum"]) >= 0 and len(bytes.fromhex(r["model"])) == 32, key
            )
            require(
                math.isfinite(float(r["load1"]))
                and int(r["instrumentation_bytes"]) == 203264,
                key,
            )
            require(int(r["execution_bytes"]) == (0 if arm in JOINT else 304896), key)
            size = 203264 if arm in JOINT else (813056 if arm == BASE[2] else 406528)
            require(int(r["state_bytes"]) == size, key)
            require((int(r["train_us"]) == 0) == (step == 0), key)
            if last:
                for field in ("train_us", "changes", "reversals"):
                    require(int(r[field]) >= int(last[field]), (key, field))
            require(0 <= int(r["reversals"]) <= int(r["changes"]), key)
            if arm in JOINT or step == (10000 if seed == 101 else 20000):
                for suffix in ("changes", "jumps", "reversals"):
                    total = sum(int(r[p + "_" + suffix]) for p in ("coarse", "fine"))
                    require(total == int(r[suffix]), (key, suffix))
                for plane in ("fine", "coarse"):
                    require(
                        0 <= int(r[plane + "_jumps"]) <= int(r[plane + "_changes"]), key
                    )
                    require(
                        0 <= int(r[plane + "_reversals"]) <= int(r[plane + "_changes"]),
                        key,
                    )
            if arm in JOINT:
                require(len(bytes.fromhex(r["bank"])) == 32, key)
                changes = int(r["transitions"])
                require(
                    changes == int(r["plus"]) + int(r["minus"]) <= int(r["signals"]),
                    key,
                )
                require(changes + int(r["both"]) == int(r["changes"]), key)
                require(0 <= int(r["skips"]) <= changes <= int(r["distance"]), key)
                require(0 <= int(r["rounded"]) <= int(r["signals"]), key)
                if arm in DIRECT:
                    require(
                        int(r["skips"]) == int(r["coarse_jumps"]) == 0
                        and int(r["distance"]) == changes,
                        key,
                    )
                    require(
                        int(r["fine_jumps"])
                        == int(r["both"])
                        == int(r["coarse_changes"]),
                        key,
                    )
            if step == 0:
                standard = (
                    old[BASE[0], 101, 3, 0] if seed == 101 else exact[ds, seed, 0]
                )
                require(
                    all(r[k] == standard[k] for k in ("correct", "loss_sum", "model")),
                    key,
                )
            if ds == "mnist" and (arm, seed, s, step) in old:
                ref = old[arm, seed, s, step]
                require(
                    all(r[k] == ref[k] for k in ("correct", "loss_sum", "model")), key
                )
                controls += 1
            if arm == BASE[0] and seed != 101 and s == 3:
                require(
                    all(
                        r[k] == exact[ds, seed, step][k]
                        for k in ("correct", "loss_sum", "model")
                    ),
                    key,
                )
            last = r
    require(controls >= 54, "missing controls")
    return selected, index, controls


def contrast(a, b):
    delta = [
        (int(x["correct"]) - int(y["correct"])) / 40 for x, y in zip(a, b, strict=True)
    ]
    mean = st.mean(delta)
    half = 2.776445105 * st.stdev(delta) / math.sqrt(5)
    return f"{mean:+.3f} [{mean - half:+.3f}, {mean + half:+.3f}]"


def report(selected, index, controls):
    print("control rows", controls)
    for ds in ("mnist", "fashion"):
        cohort = {
            a: [index[ds, a, i, s, 20000] for i in SEEDS] for a, s in selected.items()
        }
        for arm in ARMS:
            cases = cohort[arm]
            acc = [int(r["correct"]) / 40 for r in cases]
            loss = st.mean(int(r["loss_sum"]) / 4000 for r in cases)
            rate = st.median(2e10 / int(r["train_us"]) for r in cases)
            rev = st.mean(int(r["reversals"]) for r in cases)
            moves = st.mean(int(r["changes"]) for r in cases)
            print(
                f"{ds} {arm} shift={selected[arm]} {st.mean(acc):.3f} ± {st.stdev(acc):.3f} loss={loss:.0f} rate={rate:.0f} trit changes={moves:.0f} reversals={rev:.0f} vs finite {contrast(cases, cohort[BASE[0]])}"
            )
        for a, b in [("pair", "ste"), ("carry", "ste"), ("pair", "carry")]:
            print(ds, a, b, contrast(cohort[a], cohort[b]))


if __name__ == "__main__":
    report(*check())
