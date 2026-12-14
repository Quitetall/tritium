"""Compare the four measured graph paths and reject a silently skipped variant."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
reference = json.loads((Path(__file__).resolve().parents[3] /
                        "tools/reference/bitnet_accept.json").read_text())
baseline = None
digest = None
for mode in ("base", "dispatch", "fusion", "both"):
    runs = []
    oxide = str(mode in ("dispatch", "both")).lower()
    fusion = str(mode in ("fusion", "both")).lower()
    for suffix in ("", "-repeat"):
        name = mode + suffix
        log = (root / f"{name}.log").read_text()
        signature = (f"pilot oxide={oxide} fusion={fusion} qkv=(3840, 2560, 660, false) "
                     "gateup=(13824, 2560, 660, false) subnorm=true layers=30")
        if signature not in log:
            raise SystemExit(f"{name}: missing BitNet pilot capture")
        trace = (root / f"{name}.sha256").read_text().split()[0]
        digest = digest or trace
        if trace != digest:
            raise SystemExit(f"{name}: teacher-forced logits changed")
        rows = [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]
        if [r["rep"] for r in rows] != list(range(7)):
            raise SystemExit(f"{name}: incomplete repetitions")
        baseline = baseline or rows[0]["tokens"]
        if any(r["tokens"] != baseline or r["prompt"] != 6 or len(r["tokens"]) != 256 for r in rows):
            raise SystemExit(f"{name}: greedy sequence changed")
        runs.append(rows[1:])
    samples = runs[0] + runs[1]
    print(mode, "median decode tok/s", statistics.median(r["decode_tps"] for r in samples),
          "per sweep", [statistics.median(r["decode_tps"] for r in run) for run in runs],
          "median prefill us", statistics.median(r["prefill_us"] for r in samples))
print("All pilot variants agree. Logits SHA-256", digest)
mismatch = next((i for i, (a,b) in enumerate(zip(baseline, reference["greedy_ids"], strict=True))
                 if a != b), None)
print("First external reference mismatch (zero-based)", mismatch)
if mismatch is not None:
    sys.exit(3)
