"""Compare Nsight cuda_gpu_kern_sum CSV names with the BitNet PTX bundle.

Symbols can be shared by NVCC and Oxide. Check dispatch and digest separately.
"""
import csv
import os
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
# This check is for the target. The hybrid and drafter use the original
# TQ2 projections, which must never appear in a five-trit target trace.
if not {"packed5_gemv", "packed5_add", "attention_exact", "head_bounds", "head_threshold", "head_refine"} <= entries:
    raise SystemExit("expected a five-trit BitNet target bundle")
entries -= {"gemv", "gemv_add"}
if "greedy_feedback" in entries:
    # The original combine remains available to the full head and drafter.
    entries.discard("argmax_rows_combine_f32")
if os.environ.get("TRITIUM_FUSE_QKV") == "1":
    if "packed5_norm_qkv" not in entries:
        raise SystemExit("missing fused QKV kernel")
else:
    entries.discard("packed5_norm_qkv")
experiments = set(os.getenv("TRITIUM_DECODE_EXPERIMENTS", "").split(","))
# The setup kernel runs once in the production cascade. The capture
# includes model loading, so its absence or presence is part of the check.
if "head_pack3" in names and not experiments & {"head4", "head5"}:
    experiments.add("cascade")
for option, regular, replacement in [
    ("keys", {"rope_kv_fused_g", "attention_exact"}, {"rope_tiled", "attention_tiled", "refresh_keys"}),
    ("fuse", {"packed5_gemv"}, {"cooperative_projection"}),
    ("head4", {"head_bounds"}, {"head_bounds4"}),
    ("cascade", {"head_bounds", "head_refine"}, {"head_bounds3", "head_sign1_refine", "head_pack3"}),
]:
    if option in experiments:
        if not replacement <= entries:
            raise SystemExit(f"missing kernels for {option}")
        entries -= regular
    else:
        entries -= replacement
if names != entries:
    raise SystemExit(f"missing {sorted(entries - names)}, unexpected {sorted(names - entries)}")
print(f"All {len(entries)} target entry names observed, no extra kernel names")
