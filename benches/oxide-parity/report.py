"""Median paired GPU event times and distribution-free median intervals."""
import csv
import math
import statistics
import sys
from collections import defaultdict

rows = defaultdict(list)
with open(sys.argv[1], newline="") as f:
    for row in csv.DictReader(f):
        rows[int(row["n"])].append(row)
if set(rows) != {256,4096,65536,1048576,16777216}:
    raise SystemExit("missing or unexpected sizes")
print("elements  NVCC_us  Rust_us  paired_change_pct  median_95pct_interval  within_3pct")
for n, group in rows.items():
    count = len(group)
    if count < 10 or [int(r["pair"]) for r in group] != list(range(count)):
        raise SystemExit("expected at least ten consecutive pairs")
    a = [float(r["nvcc_us"]) for r in group]
    b = [float(r["oxide_us"]) for r in group]
    if not all(math.isfinite(t) and t > 0 for t in a + b):
        raise SystemExit("invalid time")
    diff = sorted(100*(y/x-1) for x,y in zip(a,b))
    # Invert the two-sided binomial sign test assuming independent pairs.
    tail = 0
    for k in range(count):
        tail += math.comb(count, k)
        if tail / (2**count) > 0.025:
            break
    lo, hi = diff[k], diff[-1-k]
    median = statistics.median
    print(f"{n:8} {median(a):8.3f} {median(b):8.3f} {median(diff):+8.2f} "
          f"[{lo:+.2f}, {hi:+.2f}] {lo >= -3 and hi <= 3}")
