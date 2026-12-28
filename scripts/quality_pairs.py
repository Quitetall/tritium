"""Paired replay of Qwen4 MMLU shards and task-bench scored JSONL files."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def paired(rows):
    """Each row contains group, reference correct, candidate correct, answer changed."""
    if not rows:
        raise ValueError("empty comparison")
    groups = defaultdict(list)
    for group, a, b, _ in rows:
        groups[group].append(int(b) - int(a))
    n = len(rows)
    delta = sum(map(sum, groups.values())) / n
    # Cluster robust interval with subjects as the independent units.
    m = len(groups)
    ci = None
    if m > 1:
        radius = (
            1.96
            * math.sqrt(
                m
                / (m - 1)
                * sum((sum(v) - delta * len(v)) ** 2 for v in groups.values())
            )
            / n
        )
        ci = [delta - radius, delta + radius]
    return {
        "n": n,
        "accuracy": sum(b for _, _, b, _ in rows) / n,
        "reference_accuracy": sum(a for _, a, _, _ in rows) / n,
        "delta": delta,
        "cluster_normal_95": ci,
        "clusters": m,
        "wins": sum(b and not a for _, a, b, _ in rows),
        "losses": sum(a and not b for _, a, b, _ in rows),
        "changed": sum(changed for *_, changed in rows),
    }


def mmlu(shards, expected):
    first = shards[0]
    keys = (
        "revision",
        "code_sha256",
        "fit_sha256",
        "shots",
        "deterministic",
        "ternary_layers",
    )
    identity = {k: first[k] for k in keys}
    labels = set(first["per_item"]["pred"])
    seen = set()
    groups = Counter()
    rows = defaultdict(list)
    for s in shards:
        item = s["per_item"]
        pred = item["pred"]
        n = s["items"]
        if any(s[k] != identity[k] for k in keys) or set(pred) != labels or n <= 0:
            raise ValueError("incompatible shards")
        if any(
            len(v) != n
            for v in (item["id"], item["subject"], item["gold"], *pred.values())
        ):
            raise ValueError("ragged shard")
        for i, uid in enumerate(item["id"]):
            group = item["subject"][i]
            if uid in seen or not uid.startswith(f"mmlu/{group}/"):
                raise ValueError("duplicate or mismatched question")
            seen.add(uid)
            groups[group] += 1
            gold = item["gold"][i]
            ref = pred["bf16-ref"][i]
            for name, answers in pred.items():
                choice = answers[i]
                if any(type(v) is not int or v not in range(4) for v in (gold, choice)):
                    raise ValueError("invalid choice")
                rows[name].append((group, ref == gold, choice == gold, ref != choice))
    if len(seen) != expected or len(groups) != 57 or len(set(groups.values())) != 1:
        raise ValueError("incomplete or unbalanced MMLU")
    return {
        "identity": identity,
        "subjects": groups,
        "streams": {k: paired(v) for k, v in rows.items()},
    }


def tasks(left, right, expected):
    def load(data):
        out = {}
        for row in data:
            key = row["id"]
            if (
                not key
                or key in out
                or type(row["correct"]) is not bool
                or not isinstance(row["output_text"], str)
            ):
                raise ValueError("bad scored row")
            out[key] = row
        return out

    a, b = load(left), load(right)
    if a.keys() != b.keys() or len(a) != expected:
        raise ValueError("unpaired tasks")
    return paired(
        [
            (
                k,
                a[k]["correct"],
                b[k]["correct"],
                a[k]["output_text"] != b[k]["output_text"],
            )
            for k in a
        ]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["mmlu", "tasks"])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--expected", type=int, required=True)
    a = p.parse_args()
    data = [f.read_bytes() for f in a.files]
    if a.mode == "mmlu":
        result = mmlu([json.loads(d) for d in data], a.expected)
    else:
        if len(data) != 2:
            p.error("provide reference and candidate samples")
        result = tasks(
            *([json.loads(line) for line in d.splitlines()] for d in data), a.expected
        )
    print(
        json.dumps(
            {
                "scope": "descriptive replay",
                "inputs": [hashlib.sha256(d).hexdigest() for d in data],
                "result": result,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
