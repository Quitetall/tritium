"""Recompute predictive choices and validate the full paired study."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import torch
from control_results import verify_policy
from control_study import schedule
from fair_results import digest, metrics, table
from learned_data import SOURCES
from learned_memory import NAMES, VARIANTS, Study
from plasticity_results import check
from rank_bank import layout
from scale_results import check_trace
from ternary_memory import CAPS

BITS = {"two": 2, "three": 3, "both": 4, "shuffle": 4, "packed": 4}


def check_reads(d):
    check(len(d["reads"]) == len(d["read"]) == len(d["cycles"][-1]) == 8, "domains")
    for j, r in enumerate(d["reads"]):
        choices = r["choices"]
        p = r["predicted"]
        loss = r["losses"]
        check(
            choices in ([-1, 0], [-1, 0, 1])
            and len(choices) == len(p) == len(loss)
            and p[0] == 0.0,
            "choices",
        )
        check(all(math.isfinite(v) for v in [*loss, *p, r["bpb"]]), "finite scores")
        k = choices[max(range(len(p)), key=p.__getitem__)]
        direct = choices[min(range(len(loss)), key=loss.__getitem__)]
        check((k, direct) == (r["learned"], r["direct"]), "retrieval")
        scored = {}
        for choice, v in (
            (-1, d["frozen"][j]),
            (r["nearest"], d["cycles"][-1][j]),
            (direct, d["read"][j]),
            (k, r["bpb"]),
        ):
            check(
                choice in choices and scored.setdefault(choice, v) == v and v > 0,
                "read drift",
            )


def check_bank(d, variant, predictor=True):
    bf = variant in NAMES
    f, _, size = layout(
        768,
        7,
        2,
        CAPS[768],
        "bf16" if bf else "rank",
        6 if variant == "bf6" else 4 if bf else 24,
    )
    if predictor:
        size += 2048
    if variant in BITS:
        size += 2 + f * BITS[variant] // 8
    if variant == "moments":
        size += 4 * f + 7 * 32
    if variant in ("truncate", "stochastic"):
        size += 14
    if variant == "stochastic":
        size += len(torch.Generator().get_state())
    check((d["factors"], d["used"]) == (f, size) and size <= CAPS[768], "bank budget")
    acts = d["activations"]
    trace = d["trace"]
    if not bf:
        scalar = [
            {k: v for k, v in t.items() if k not in ("raw_rms", "scale", "threshold")}
            for t in trace
        ]
        check_trace({**d, "trace": scalar}, d["events"], 128, True)
    events = [{"step": 0, "slot": 0, "action": "allocate"}, *d["events"]]
    prev = None
    ages = [0, 0]
    restored = 0
    for n, (a, e) in enumerate(zip(acts, events, strict=True)):
        k = e["slot"]
        new = e["action"] in ("allocate", "evict")
        restore = not new and k != prev and (variant in BITS or variant == "moments")
        keep = not new and (prev == k or variant == "moments")
        check(
            (a["step"], a["slot"], a["previous"], a["keep"], a.get("restored", False))
            == (e["step"], k, prev, keep, restore),
            "restore identity",
        )
        restored += int(restore)
        prev = k
        if not keep:
            ages[k] = 0
        if bf:
            stop = events[n + 1]["step"] if n + 1 < len(events) else 948
            for t in trace[e["step"] : stop]:
                ages[k] += 1
                check(
                    t["age"] == ages[k]
                    and t["rate"] == 0.003 * e.get("multiplier", 1.0),
                    "Adam age",
                )
    if variant in BITS:
        check(len(d["recovered"]) == restored, "evidence returns")
    if variant != "eat" and not bf:
        for t in trace:
            rms = math.sqrt(mean(x * x for x in t["raw_rms"]))
            check(len(t["raw_rms"]) == 7, "layers")
            for x, g, h in zip(t["raw_rms"], t["scale"], t["threshold"], strict=True):
                scale = (
                    max(0.5, min(2.0, math.sqrt(rms / max(x, 1e-12))))
                    if variant in ("both", "rms", "shuffle", "two", "three")
                    else 1.0
                )
                threshold = (
                    min(64, max(40, 64 * math.sqrt(x / 3e-5)))
                    if variant in ("stochastic", "truncate")
                    else 64
                )
                check(
                    math.isclose(scale, g, rel_tol=1e-5)
                    and abs(h - threshold) <= 0.50002,
                    "evidence controls",
                )
    return restored


def verify(path, base, seed, arm):
    d = json.loads(path.read_bytes())
    check(
        (
            d["checkpoint"],
            d["seed"],
            d["variant"],
            d["name"],
            d["base"],
            d["arm"],
            d["rate"],
            d["steps"],
            d["start"],
            d["size"],
            len(d["trace"]),
        )
        == (
            base,
            seed,
            arm,
            NAMES.get(arm, "eat24"),
            Study(base, arm).checkpoint()[0],
            "continuous",
            0.003 if arm in NAMES else 128,
            948,
            0,
            64,
            948,
        ),
        "identity",
    )
    order, lengths = schedule(seed, "transfer")
    pos = 0
    for k, n, s in zip(order, lengths, d["stages"], strict=True):
        check(
            (s["domain"], s["steps"]) == (k, n) and 0 <= s["moves"] <= d["factors"] * n,
            "stage",
        )
        if arm not in NAMES:
            check(
                s["moves"] == sum(x["moves"] for x in d["trace"][pos : pos + n]),
                "moves",
            )
        pos += n
    check(len(d["cycles"]) == 3 and d["final"] == mean(d["cycles"][-1]), "endpoint")
    verify_policy(d)
    check_reads(d)
    restores = check_bank(d, arm)
    return d, {
        **metrics(d),
        "learned": mean(r["bpb"] for r in d["reads"]),
        "matches": sum(r["learned"] == r["direct"] for r in d["reads"]),
        "centroid_matches": sum(r["nearest"] == r["direct"] for r in d["reads"]),
        "restores": restores,
    }


def switches(root, ledger):
    from learned_switch import ARMS

    rows = []
    paths = set()
    stream = None
    for base in (74, 113):
        prefix = None
        for arm in ARMS:
            p = root / "switch" / f"{base}-{arm}.json"
            paths.add(p)
            d = json.loads(p.read_bytes())
            check(
                (d["checkpoint"], d["variant"], d["seed"], d["base"])
                == (base, arm, 188, Study(base, arm).checkpoint()[0]),
                "switch identity",
            )
            check(
                len(d["trace"]) == 128
                and len(d["scores"]) == 4
                and d["final"] == mean(d["scores"][2:]),
                "return endpoint",
            )
            if stream is None:
                stream = d["stream"]
            check(stream == d["stream"], "switch stream")
            sig = (d["trace"][:64], d["scores"][:2])
            if prefix is None:
                prefix = sig
            check(prefix == sig, "first visit drift")
            d["events"] = [
                {"step": i, "slot": k, "action": "allocate" if i == 32 else "reuse"}
                for i, k in [(32, 1), (64, 0), (96, 1)]
            ]
            restored = check_bank(d, arm, predictor=False)
            check(restored == (0 if arm == "rms" else 2), "return count")
            rows.append(
                {
                    "base": base,
                    "arm": arm,
                    "scores": d["scores"],
                    "bpb": d["final"],
                    "restores": restored,
                    "moves": sum(t["moves"] for t in d["trace"]),
                    "bytes": d["used"],
                }
            )
            ledger.append(
                {
                    "campaign": root.name,
                    "panel": f"switch{base}",
                    "condition": arm,
                    "seed": 188,
                    "base_sha256": d["base"],
                    "endpoint": "Bash Linux 64 windows per domain",
                    "bpb": d["final"],
                    "source": str(p.relative_to(root)),
                    "sha256": digest(p),
                }
            )
    check(set((root / "switch").glob("*.json")) == paths, "switch inventory")
    return rows


def write(root, dest):
    with (root.parent / "evidence-timescale-1230/verified/all-runs.csv").open() as f:
        ledger = list(csv.DictReader(f))
    check(len(ledger) == 1713, "previous count")
    for row in ledger:
        check(
            digest(root.parent / row["campaign"] / row["source"]) == row["sha256"],
            "old hash",
        )
    streams = {}
    frozen = {}
    paths = set()
    outcomes = []
    domains = []
    groups = {}
    study = Study(74, "eat")
    study.data(root / "data")
    for base in (74, 113):
        for seed in (186, 187):
            for arm in VARIANTS:
                path = root / "runs" / f"{base}-{seed}-{arm}.json"
                paths.add(path)
                d, m = verify(path, base, seed, arm)
                sig = (
                    d["stream"],
                    [(e["step"], e["tv"]) for e in d["events"]],
                    d["torch"],
                )
                check(
                    streams.setdefault(seed, sig) == sig
                    and d["windows"] == study.hashes
                    and frozen.setdefault(base, d["frozen"]) == d["frozen"],
                    "pairing",
                )
                key = {"base": base, "seed": seed, "arm": arm}
                outcomes.append({**key, **m})
                groups.setdefault(arm, []).append(m)
                for j, r in enumerate(d["reads"]):
                    domains.append(
                        {
                            **key,
                            "domain": SOURCES[j][0],
                            "centroid_bpb": d["cycles"][-1][j],
                            "direct_bpb": d["read"][j],
                            **r,
                        }
                    )
                ledger.append(
                    {
                        "campaign": root.name,
                        "panel": f"base{base}",
                        "condition": arm,
                        "seed": seed,
                        "base_sha256": d["base"],
                        "endpoint": "8 new domains 64 windows",
                        "bpb": d["final"],
                        "source": str(path.relative_to(root)),
                        "sha256": digest(path),
                    }
                )
    check(
        len(paths) == 48 and paths == set((root / "runs").glob("*.json")), "inventory"
    )
    returns = switches(root, ledger)
    dest.mkdir()
    table(dest / "returns.csv", returns)
    table(dest / "all-runs.csv", ledger)
    table(dest / "outcomes.csv", outcomes)
    table(dest / "domains.csv", domains)
    table(
        dest / "means.csv",
        [
            {"arm": arm, **{k: mean(r[k] for r in rows) for k in rows[0]}}
            for arm, rows in groups.items()
        ],
    )
    print(len(paths) + len(returns), len(ledger))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    write(a.root, a.dest)
