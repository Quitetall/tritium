#!/usr/bin/env python3
"""Summarize BitNet greedy and conditional traces. Does not issue a gate verdict."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


REFERENCE = Path(__file__).resolve().parents[3] / "tools/reference/bitnet_accept.json"


def summary(rows, reference):
    prompt, expected = reference["token_ids"], reference["greedy_ids"]
    sequence = prompt + expected
    if (len(prompt), len(expected)) != (6, 256) or sequence != reference["eval_ids"]:
        raise ValueError("unexpected reference")
    start = len(prompt)
    end = len(sequence)
    offsets = [start, start, 1]
    cases = [(mode, pos) for mode, first in enumerate(offsets) for pos in range(first, end)]
    if len(rows) != len(cases):
        raise ValueError("incomplete or extra rows")
    for r, (mode, pos) in zip(rows, cases):
        if any(type(r[k]) is not int for k in ("mode", "pos", "target", "rank", "winner")):
            raise ValueError("integer required")
        if (r["mode"], r["pos"], r["target"]) != (mode, pos, sequence[pos]):
            raise ValueError("incorrect history or ordering")
        if not all(math.isfinite(r[k]) for k in ("gap", "nll", "margin", "winning_logit")):
            raise ValueError("nonfinite score")
        if not 0 <= r["winner"] < 128256 or not 1 <= r["rank"] <= 128256:
            raise ValueError("out-of-vocabulary token or rank")
        if min(r["gap"], r["margin"], r["nll"]) < 0 or (r["gap"] == 0) != (r["rank"] == 1):
            raise ValueError("inconsistent rank or negative score")
        if r["winner"] == sequence[pos] and r["rank"] != 1:
            raise ValueError("winner below first rank")
        if r["gap"] > r["nll"] + 1e-5 or r["nll"] > r["gap"] + math.log(128256) + 1e-5:
            raise ValueError("invalid log probability")
    groups = [[r for r in rows if r["mode"] == i] for i in range(3)]
    # The last five scored prompt transitions only occur in group 2.
    structured = {}
    for name, group in zip(("free", "forced", "tokenwise"), groups):
        continuation = [r for r in group if r["pos"] >= start]
        unequal = [r for r in continuation if r["winner"] != r["target"]]
        out = dict(matches=len(expected)-len(unequal),
                   prefix=unequal[0]["pos"]-start if unequal else len(expected),
                   first_difference=unequal[0] if unequal else None,
                   top5=sum(r["rank"] <= 5 for r in continuation),
                   ties=sum(r["margin"] == 0 for r in continuation),
                   minimum_margin=min(r["margin"] for r in continuation))
        # On a divergent free trajectory the targets do not form the scored
        # history, so their losses cannot be used to calculate perplexity.
        if name != "free":
            out["continuation_ppl"] = math.exp(statistics.fmean(r["nll"] for r in continuation))
        if name == "tokenwise":
            out["sequence_ppl"] = math.exp(statistics.fmean(r["nll"] for r in group))
            out["reference_relative_delta"] = out["sequence_ppl"]/reference["perplexity"] - 1
        structured[name] = out
    prefix = structured["free"]["prefix"]
    for a, b in zip(groups[0][:prefix+1], groups[1][:prefix+1]):
        if a["winner"] != b["winner"] or abs(a["nll"] - b["nll"]) > 1e-5:
            raise ValueError("diverged on identical prefill or shared history")
    a, b = groups[1], groups[2][start-1:]
    structured["batch_vs_step"] = dict(
        equal=sum(x["winner"] == y["winner"] for x, y in zip(a, b)),
        max_nll_gap=max(abs(x["nll"] - y["nll"]) for x, y in zip(a, b)))
    return structured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_bytes())
    for path in args.trace:
        data = path.read_bytes()
        results = summary([json.loads(line) for line in data.splitlines()], reference)
        print(json.dumps(dict(file=path.name, sha256=hashlib.sha256(data).hexdigest(),
                              results=results), allow_nan=False))


if __name__ == "__main__":
    main()
