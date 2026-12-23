"""Recompute the complete compact P2 hardware matrix from published observations."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
IMAGE = "eb3ac3f3f5563b1da06735b070695f5d1fbd990b4461efd2801ae620508b4c84"
RESULT = "3189f8695f51490670d20f51c5aaf20efd6963cfeee9dd0a43d8f37055b40acb"


def check(condition, context):
    if not condition:
        raise ValueError(context)


def main():
    raw = (HERE / "ada.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == RESULT, "published observations changed")
    pins = {path: digest for digest, path in (
        line.split() for line in (HERE / "snapshots.sha256").read_text().splitlines()
    )}
    required = {
        (dataset, seed, tool, start)
        for dataset in ("mnist", "fashion")
        for seed in range(1, 6)
        for tool, start in (("", 0), ("", 10000), ("memcheck", 0), ("synccheck", 0))
        if seed == 1 or not tool
    }
    groups = {0: [], 10000: []}
    for line in raw.splitlines():
        run = json.loads(line)
        h, tool = run["header"], run["tool"]
        key = (run["data"], h["seed"], tool, h["start"])
        check(key in required, key)
        required.remove(key)
        name = f"{key[0]}-{key[1]}"
        check(h["image_sha256"] == IMAGE and h["end"] == (64 if tool else 20000), key)
        for field in ("labels", "pixels"):
            check(h[field] == pins[f"{name}/{field}.bin"], key)
        points = sorted(int(p.split("/bank-")[1][:-4]) for p in pins
                        if p.startswith(name + "/bank-") and p.endswith(".bin"))
        records = run["records"]
        check(h["start"] in points and h["end"] in points, key)
        check([r["step"] for r in records] ==
              [i for i in points if h["start"] < i <= h["end"]], key)
        for r in records:
            check(r["verified_words"] == 101632 and r["mismatches"] == 0, key)
        for field in ("device_ms", "wall_seconds"):
            values = [0] + [r[field] for r in records]
            check(all(a < b and math.isfinite(b) for a, b in zip(values, values[1:])), key)
        if not tool:
            groups[h["start"]].append(records)
    check(not required, required)
    for start, group in groups.items():
        device = [rs[-1]["device_ms"] for rs in group]
        wall = median(rs[-1]["wall_seconds"] for rs in group) * 1000
        n = sum(map(len, group))
        print(f"{start} to 20000, {len(group)} runs, {n} checks, {101632*n} words, "
              f"device {median(device):.3f} ({min(device):.3f} to {max(device):.3f}) ms, "
              f"wall {wall:.3f} ms")


if __name__ == "__main__":
    main()
