"""Paired median time changes and streaming bandwidth from the Rust driver."""
import csv
import math
import statistics
import sys
from collections import defaultdict

groups = defaultdict(list)
with open(sys.argv[1], newline="") as f:
    rows_in = csv.DictReader(f)
    columns = set(rows_in.fieldnames or []) & {"reference_us", "nvcc_us"}
    if len(columns) != 1:
        raise SystemExit("missing or ambiguous control column")
    control = columns.pop()
    print("control field", control)
    for r in rows_in:
        groups[int(r["n"]), int(r["k"])].append(r)
if set(groups) != {(3840,2560),(13824,2560),(2560,2560),(4096,4096),(11008,4096),(4096,11008),(32768,16384)}:
    raise SystemExit("incomplete shapes")
print("N x K | Control us | Oxide us | paired delta % [95%] | read GB/s | Oxide GB/s | read %")
for (n,k), rows in groups.items():
    if len(rows)!=60 or any(int(r['pair'])!=i or int(r['first'])!=((0 if i%2==0 else 2)+(i+4)//2)%3 for i,r in enumerate(rows)):
        raise SystemExit("expected 60 balanced pairs")
    a,b,read = [[float(r[key]) for r in rows] for key in (control,"oxide_us","read_gbs")]
    if not all(math.isfinite(x) and x>0 for x in a+b+read):
        raise SystemExit("invalid sample")
    diff=sorted(100*(y/x-1) for x,y in zip(a,b))
    median=statistics.median
    gbps=n*(k//256)*66/1000/median(b)
    print(f"{n}x{k} | {median(a):.3f} | {median(b):.3f} | {median(diff):+.2f} "
          f"[{diff[21]:+.2f},{diff[-22]:+.2f}] | {median(read):.1f} | {gbps:.1f} | {100*gbps/median(read):.1f}")
