"""Validate untimed FP16 rechecks against the matched greedy token trace."""
import json
import re
import statistics
import sys
from pathlib import Path

audit, reference = map(Path, sys.argv[1:])
trace = json.loads(reference.read_text().splitlines()[0])
tokens = trace["tokens"][1:]
if len(tokens) != 255 or trace["prompt"] != 6:
    raise SystemExit("unexpected reference workload")
lines = audit.read_text().splitlines()
if "Oxide bounded FP16 greedy head active" not in lines:
    raise SystemExit("screening disabled")
samples = [tuple(map(int, match.groups())) for line in lines
           if (match := re.fullmatch(r"head audit pos=(\d+) rows=(\d+) token=(\d+)", line))]
if len(samples) != 7 * len(tokens):
    raise SystemExit("incomplete head audit")
for i, (pos, count, token) in enumerate(samples):
    step = i % len(tokens)
    if pos != 6 + step or token != tokens[step] or not 1 <= count <= 128256:
        raise SystemExit(f"unexpected audit sample {i}")
rows = [count for _, count, _ in samples]
# Logical weight and scale reads only. Excludes scratch, hidden vector,
# cache effects, transactions and the extra exhaustive audit launch.
if any(line.startswith("Rust decode experiments ") and ("head: Cascade" in line or "cascade: true" in line) for line in lines):
    print("cascade decisions", len(rows), "final FP16 rows", min(rows), statistics.median(rows), statistics.mean(rows), max(rows))
    print("Intermediate survivor counts need a separate device trace")
    sys.exit(0)
full = 128256 * 2560 * 2
# The threshold launch also scores one FP16 row per warp.
grouped = any(line.startswith("Rust decode experiments ") and ("head: Grouped" in line or "head: true" in line) for line in lines)
row_bytes = 1280 + 40 * 4 if grouped else 1600 + 4
screen = 128256 * row_bytes + (16 + statistics.mean(rows)) * 2560 * 2
print("decisions", len(rows), "refined rows min/median/mean/max",
      min(rows), statistics.median(rows), statistics.mean(rows), max(rows))
print("logical head bytes/step", screen, "vs", full, "reduction %", (1 - screen / full) * 100)
