"""Check graph selection, token traces and logits before reporting warm timings."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = json.loads((Path(__file__).resolve().parents[3] /
                       "tools/reference/bitnet_accept.json").read_text())["greedy_ids"]
tokens = digest = None
medians = {}
for mode in ("base", "both", "exhaustive", "rust"):
    samples = []
    prefill = []
    total = []
    for repeat in ("", "-repeat"):
        name = mode + repeat
        log = (root / f"{name}.log").read_text()
        marker = "Oxide BitNet decode graph and greedy argmax active"
        oxide = mode in ("rust", "exhaustive")
        flag = str(mode != "base").lower()
        if (marker in log) != oxide or f"pilot oxide={flag} fusion={flag}" not in log:
            raise SystemExit(f"{name}: wrong graph")
        if ("Oxide BitNet prefill active" in log) != oxide:
            raise SystemExit(f"{name}: incorrect prefill")
        if ("Oxide five-trit projections active" in log) != oxide:
            raise SystemExit(f"{name}: incorrect projection layout")
        if ("Oxide bounded FP16 greedy head active" in log) != (mode == "rust"):
            raise SystemExit(f"{name}: incorrect greedy head")
        if "head audit pos=" in log:
            raise SystemExit(f"{name}: audit enabled during timing")
        sha = (root / f"{name}.sha256").read_text().split()[0]
        digest = digest or sha
        if sha != digest:
            raise SystemExit(f"{name}: changed logits")
        rows = [json.loads(r) for r in (root / f"{name}.jsonl").read_text().splitlines()]
        if [r["rep"] for r in rows] != list(range(7)):
            raise SystemExit(f"{name}: incomplete run")
        tokens = tokens or rows[0]["tokens"]
        if len(tokens) != 256 or any(r["tokens"] != tokens or r["prompt"] != 6 for r in rows):
            raise SystemExit(f"{name}: changed tokens")
        prefill += [r["prefill_us"] for r in rows[1:]]
        total += [r["prefill_us"]+r["decode_us"] for r in rows[1:]]
        samples += [r["decode_tps"] for r in rows[1:]]
    medians[mode] = statistics.median(samples)
    print(mode, medians[mode], "tok/s", "range", min(samples), max(samples),
          "prefill us", statistics.median(prefill), "total us", statistics.median(total))
prefix = next((i for i,(a,b) in enumerate(zip(tokens,expected,strict=True)) if a!=b), len(tokens))
print("logits",digest,"reference prefix",prefix)
for mode in ("base","both","exhaustive"):
    print(f"Rust vs {mode}: {100*(medians['rust']/medians[mode]-1):+.2f}%")
