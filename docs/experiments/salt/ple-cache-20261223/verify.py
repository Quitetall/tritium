"""Recompute the two Qwen4 PLE comparisons from the committed records."""

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).parent
DIGEST = "6c4d89200cd6469c7d36c4999391ed2d84df43311736567043acd4ad478ed894"


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(name, a, b):
    data = read(name)
    require(len(data) == 16 * 6, name)
    by_arm = {a: [], b: []}
    for i, variant in enumerate([a, b, b, a] * 4):
        rows = data[6 * i : 6 * i + 6]
        for n, r in enumerate(rows):
            require(
                r["variant"] == variant
                and int(r["order"]) == i + 1
                and int(r["pass"]) == n
                and int(r["requests"]) == 34
                and int(r["rows"]) == 92704
                and int(r["decode_calls"]) == 2824
                and r["blake3"] == DIGEST
                and 0 < int(r["median_ns"]) <= int(r["p95_ns"])
                and int(r["decode_ns"]) > 0
                and int(r["prefill_ns"]) > 0,
                (name, i, n),
            )
        fields = ["prefill_ns", "decode_ns"]
        sample = [int(rows[0][k]) for k in fields]
        sample += [
            statistics.median(int(r[k]) for r in rows[1:])
            for k in fields + ["median_ns", "p95_ns"]
        ]
        by_arm[variant].append(sample)
    for arm, values in by_arm.items():
        medians = [statistics.median(v) for v in zip(*values)]
        print(name, arm, *[round(v / 1e6, 3) for v in medians[:4]], *medians[4:])


def fresh():
    rows = read("fresh.csv")
    require(len(rows) == 32, "fresh")
    by_arm = {}
    digests = set()
    for i, variant in enumerate(["set+table", "single", "single", "set+table"] * 4):
        first, second = rows[2 * i : 2 * i + 2]
        require(first["variant"] == variant, i)
        require({first["variant"], second["variant"]} == {"single", "set+table"}, i)
        require(first["blake3"] == second["blake3"] and len(first["blake3"]) == 64, i)
        digests.add(first["blake3"])
        for flag, row in [(1, first), (0, second)]:
            require(int(row["order"]) == i + 1 and int(row["first"]) == flag, i)
            ns = int(row["first_decode_ns"])
            require(0 < int(row["p95_ns"]) <= ns and int(row["repeat_decode_ns"]) > 0, i)
            by_arm.setdefault((row["variant"], flag), []).append(ns)
    require(len(digests) == 16, "trace reuse")
    for key, v in by_arm.items():
        print("fresh.csv", *key, round(statistics.median(v) / 1e6, 3))


if __name__ == "__main__":
    verify("passes.csv", "direct", "set+table")
    verify("reverse.csv", "set+table", "direct")
    verify("single.csv", "set+table", "single")
    verify("pair.csv", "single", "direct")
    fresh()
