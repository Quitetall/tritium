"""Recompute the cached SALT layout results from paired observations."""

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = {"time", "plain", "memcheck", "synccheck"}
VARIANTS = ("b3", "d2", "interleaved", "b9")
KEYS = {f"{v}_p2_w{w}" for v in VARIANTS for w in (4, 8)}
CASES = {
    (layer, projection, m)
    for layer in (0, 17, 39)
    for projection in ("gate_up", "down")
    for m in (1, 2, 3, 4, 8)
}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(name):
    with (HERE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return int(row["layer"]), row["matrix"], int(row["m"])


def check():
    checks = read("checks.csv")
    require(len(checks) == 4 and {r["mode"] for r in checks} == MODES, "run set")
    for r in checks:
        mode = r["mode"]
        require(int(r["rows"]) == (30 if mode == "time" else 235), "row count")
        require(r["competing"] == "0", "competition")
        if mode != "time":
            require(r["exact_words"] == "1667380", "word count")
        if mode in {"memcheck", "synccheck"}:
            require(r["sanitizer_errors"] == "0", "sanitizer")
        for col in ("report_sha256", "samples_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", r[col]), col)
    inputs = read("inputs.csv")
    require(len(inputs) == 30 and set(map(key, inputs)) == CASES, "inputs")
    for r in inputs:
        shape = (1024, 2048) if r["matrix"] == "gate_up" else (2048, 512)
        require(shape == (int(r["n"]), int(r["k"])), "geometry")
        for col in ("slice_sha256", "header_sha256", "expected"):
            require(re.fullmatch("[0-9a-f]{64}", r[col]), col)
    groups = defaultdict(list)
    for row in read("paired.csv"):
        group = groups[key(row)]
        require(int(row["rep"]) == len(group), "unpaired or reordered trial")
        require(set(row) == KEYS | {"layer", "matrix", "m", "rep"}, "columns")
        values = {k: float(row[k]) for k in KEYS}
        require(all(math.isfinite(v) and v > 0 for v in values.values()), "duration")
        group.append(values)
    require(
        set(groups) == CASES and all(len(g) == 30 for g in groups.values()), "trials"
    )
    centers = {
        k: {v: median(row[v] for row in g) for v in KEYS} for k, g in groups.items()
    }
    winners = Counter(min(row, key=row.get) for row in centers.values())
    print("Fastest configurations by projection", winners)
    for v in sorted(KEYS):
        print(
            v, "sum of 30 medians (us)", round(sum(x[v] for x in centers.values()), 3)
        )
    for mat in ("gate_up", "down"):
        for m in (1, 2, 3, 4, 8):
            cells = [
                r for (_, kind, rows), r in centers.items() if (kind, rows) == (mat, m)
            ]
            best = [
                median(min(r[f"{v}_p2_w{w}"] for w in (4, 8)) for r in cells)
                for v in VARIANTS
            ]
            print(mat, m, *(f"{value:.3f}" for value in best))


if __name__ == "__main__":
    check()
