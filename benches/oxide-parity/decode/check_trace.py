"""Compare Nsight cuda_gpu_kern_sum CSV names with the BitNet PTX bundle.

Symbols can be shared by NVCC and Oxide. Check dispatch and digest separately.
"""
import csv
import re
import sys
from pathlib import Path

ptx, report = map(Path, sys.argv[1:])
entries = set(re.findall(r"\.visible\s+\.entry\s+(\w+)\(", ptx.read_text()))
with report.open(newline="") as stream:
    rows = csv.reader(stream)
    header = next((row for row in rows if "Name" in row and "Instances" in row), None)
    if header is None:
        raise SystemExit("missing Nsight kernel summary")
    names = {row[header.index("Name")] for row in rows
             if row and int(row[header.index("Instances")]) > 0}
if not entries or names != entries:
    raise SystemExit(f"missing {sorted(entries - names)}, unexpected {sorted(names - entries)}")
print(f"All {len(entries)} PTX entry names observed, no extra kernel names")
