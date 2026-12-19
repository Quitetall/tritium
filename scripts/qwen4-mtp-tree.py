"""Chain vs one second-position sibling, from actual prefix-only top-2 drafts."""

import json
import sys
from pathlib import Path


def rounds(k, t, d, sibling):
    expected = t["tokens"][t["prompt"] + 1 :]
    i = steps = rescues = 0
    while i < len(expected):
        chain = d["chains"][i][:k]
        j = 0
        while j < len(chain) and i + j < len(expected) and chain[j] == expected[i + j]:
            j += 1
        if (
            sibling
            and j == 1
            and len(chain) > 1
            and i + 1 < len(expected)
            and d["runners_up"][i][1] == expected[i + 1]
        ):
            rescues += 1
            j += 1
        i += j + 1
        steps += 1
    return steps, rescues


def report(trace, draft):
    import hashlib

    data = json.loads(draft.read_text())
    if hashlib.sha256(trace.read_bytes()).hexdigest() != data["trace_sha256"]:
        raise ValueError("trace mismatch")
    rows = list(map(json.loads, trace.read_text().splitlines()))
    for k, sibling in [(1, False), (2, False), (3, False), (2, True)]:
        counts = {}
        for t, d in zip(rows, data["results"], strict=True):
            if t["id"] != d["id"]:
                raise ValueError("request mismatch")
            group = t["id"].split("/")[0]
            n, r = rounds(k, t, d, sibling)
            totals = counts.setdefault(group, [0, 0])
            totals[0] += n
            totals[1] += r
        print(
            json.dumps({"depth": k, "sibling": sibling, "rounds_and_rescues": counts})
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
