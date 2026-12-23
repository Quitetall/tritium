"""Recompute the reported BitNet medians from the recorded per-request timings."""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TEACHER = "5d30a2ddb3e811e8e8c2687171201fc754ba11b2131b054b15e0df41738e7722"
GREEDY = "ab5cf2532b451d1befc0633531e8e4953591fba5e5172fba4229ea333ccfa1cd"
ORDER = {
    "casLiveB": "grouped split split grouped",
    "fusedTimes23": "split fused grouped grouped fused",
    "pack3B": "cascade five grouped grouped five cascade",
}
CACHE = ["cold", "fresh", "hit", "default", "grouped", "broken"]


def require(value, message):
    if not value:
        raise ValueError(message)


def read(name):
    with (HERE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    v = float(value)
    require(math.isfinite(v) and v > 0, "invalid timing")
    return v


def timing(rows, runs):
    plan = {
        stem + chr(65 + i): mode
        for stem, phases in ORDER.items()
        for i, mode in enumerate(phases.split())
    }
    plan.update(
        {"cpca23" + c: "grouped" if c == "grouped" else "cascade" for c in CACHE}
    )
    require([row["run"] for row in runs] == list(plan), "unexpected run order")
    require(len(rows) == 7 * len(plan), "incomplete run")
    builds = {r["build"] for r in read("identities")}
    groups = defaultdict(list)
    for row in rows:
        key = row["run"]
        require(key in plan and int(row["rep"]) == len(groups[key]), "repeat order")
        us = number(row["decode_us"])
        prefill = number(row["prefill_us"])
        decode = number(row["decode_tps"])
        require(abs(us * decode / 255e6 - 1) < 1e-5, "decode denominator")
        groups[key].append((256e6 / (prefill + us), decode, prefill))
    for run in runs:
        key = run["run"]
        require(
            run["layout"] == plan[key] and run["build"] in builds, "build or layout"
        )
        require(
            run["teacher_sha256"] == TEACHER and run["token_sha256"] == GREEDY, "parity"
        )
        for field in ("trace_sha256", "samples_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", run[field]), field)
        require(bool(int(run["sweep"])) == (key == "cpca23fresh"), "sweep")
        require(
            bool(int(run["cache_hit"])) == (key in ("cpca23hit", "cpca23default")),
            "cache",
        )
        require(len(groups[key]) == 7, "incomplete repeats")
        warm = groups[key][1:]
        values = [median(v) for v in zip(*warm, strict=True)]
        for field, value in zip(
            ("request_tps", "decode_tps", "prefill_us"), values, strict=True
        ):
            require(abs(float(run[field]) - value) < 0.000051, f"wrong median {key}")
        request = [v[0] for v in warm]
        print(
            key,
            f"median {values[0]:.2f} range {min(request):.2f} to {max(request):.2f}",
        )


def long_context():
    groups = defaultdict(list)
    for r in read("long"):
        group = groups[r["run"], int(r["end"])]
        require(int(r["rep"]) == len(group), "long repeat order")
        group.append(number(r["decode_tps"]))
    names = ("longcontrol", "bg5plong", "casLiveBlong", "pack3BLong", "cpca23long")
    positions = (512, 1024, 2048, 4096)
    require(len(groups) == len(names) * len(positions), "long coverage")
    for name in names:
        samples = [groups[name, p] for p in positions]
        require(all(len(row) == 7 for row in samples), "long samples")
        print(name, *(round(median(row[1:]), 2) for row in samples))


def audit():
    samples = defaultdict(list)
    for row in read("retained"):
        values = samples[row["run"]]
        require(int(row["position"]) == len(values) + 6, "audit position")
        require(1 <= int(row["retained"]) <= 128256, "audit row count")
        values.append(int(row["retained"]))
    require(
        set(samples)
        == {"casLiveBaudit", "fusedTimes23Audit", "pack3BAudit", "cpca23audit"},
        "audits",
    )
    require(all(len(v) == 255 for v in samples.values()), "audit completeness")
    require(samples["pack3BAudit"] == samples["cpca23audit"], "device pack drift")
    for name, values in samples.items():
        print(name, min(values), median(values), max(values))


if __name__ == "__main__":
    timing(read("repeats"), read("runs"))
    long_context()
    audit()
