"""Check per-update traces against events, source runs and paired byte streams."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from control_results import verify_policy
from control_study import schedule
from fair_results import digest, metrics, table
from fair_reuse import LARGE
from plasticity_results import check
from rank_bank import layout
from scale_probe import ARMS, grid
from ternary_memory import BASES, CAPS


def inventory():
    for seed in (173, 174):
        for arm, study in ARMS.items():
            yield seed, arm, study.width, study.rank, study.rate, None
    for seed in (175, 176):
        for width in (208, 768):
            for rate, period in grid(width):
                yield seed, f"{width}-{rate}-{period}", width, 24, rate, period


def check_trace(d, events, rate, preserve):
    trace = d["trace"]
    acts = d["activations"]
    check(len(acts) == len(events) + 1, "activation count")
    prev = None
    current = rate
    j = 0
    for i, t in enumerate(trace):
        if i == 0 or (j < len(events) and events[j]["step"] == i):
            e = events[j] if i else {"slot": 0, "action": "allocate"}
            a = acts[j + 1 if i else 0]
            new = e["action"] in ("allocate", "evict")
            keep = preserve and prev == e["slot"] and not new
            check(
                (a["step"], a["slot"], a["previous"], a["new"], a["keep"])
                == (i, e["slot"], prev, new, keep),
                "activation",
            )
            discarded = 0 if keep or not i else trace[i - 1]["abs_state"] * d["factors"]
            check(abs(discarded - a["discarded"]) < 32, "discard")
            prev = e["slot"]
            current = rate * e.get("multiplier", 1.0)
            j += int(i != 0)
        check(t["rate"] == current, "effective rate")
        check(
            all(math.isfinite(x) and x >= 0 for x in t.values())
            and t["zero"] <= t["below"] <= 1
            and t["near"] <= 1
            and t["moves"] <= d["factors"]
            and t["abs_state"] <= 127,
            "trace",
        )
    check(j == len(events), "events")


def repeat_records(root, paths, ledger):
    rows = []
    for seed in (177, 178):
        paired = None
        order, lengths = schedule(seed, "transfer")
        for name, rate in LARGE.items():
            for keep in (True, False):
                arm = name + ("-keep" if keep else "-reset")
                path = root / "runs" / f"{seed}-{arm}.json"
                paths.add(path)
                d = json.loads(path.read_bytes())
                base, _, depth, _ = BASES[768]
                f, _, used = layout(
                    768,
                    depth,
                    2,
                    CAPS[768],
                    "bf16" if name == "bf4" else "rank",
                    4 if name == "bf4" else 24,
                )
                check(
                    (
                        d["seed"],
                        d["name"],
                        d["arm"],
                        d["base"],
                        d["rate"],
                        d["steps"],
                        d["size"],
                        d["start"],
                        d["used"],
                        d["factors"],
                    )
                    == (seed, name, "continuous", base, rate, 948, 64, 640, used, f),
                    "repeat identity",
                )
                check(
                    [s["domain"] for s in d["stages"]] == order
                    and [s["steps"] for s in d["stages"]] == lengths,
                    "repeat schedule",
                )
                sig = (
                    d["stream"],
                    d["frozen"],
                    [(e["step"], e["tv"]) for e in d["events"]],
                )
                if paired is None:
                    paired = sig
                check(paired == sig, "repeat pairing")
                verify_policy(d)
                check(
                    len(d["trace"]) == 948
                    and len(d["activations"]) == 1 + len(d["events"]),
                    "repeat trace",
                )
                if name == "eat24":
                    check_trace(d, d["events"], rate, keep)
                    check(
                        sum(t["moves"] for t in d["trace"])
                        == sum(s["moves"] for s in d["stages"]),
                        "repeat moves",
                    )
                else:
                    previous = None
                    age = 0
                    events = {e["step"]: e for e in d["events"]}
                    acts = iter(d["activations"])
                    for i, t in enumerate(d["trace"]):
                        if i == 0 or i in events:
                            e = events.get(i, {"slot": 0, "action": "allocate"})
                            preserve = (
                                keep
                                and previous == e["slot"]
                                and e["action"] in ("admit", "reuse")
                            )
                            check(
                                next(acts)
                                == {
                                    "step": i,
                                    "slot": e["slot"],
                                    "previous": previous,
                                    "keep": preserve,
                                },
                                "Adam activation",
                            )
                            if not preserve:
                                age = 0
                            previous = e["slot"]
                            current = rate * e.get("multiplier", 1.0)
                        age += 1
                        check(t["rate"] == current and t["age"] == age, "Adam age")
                check(
                    d["final"] == mean(d["cycles"][-1])
                    and all(math.isfinite(x) and x > 0 for x in d["cycles"][-1]),
                    "repeat endpoint",
                )
                rows.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "kept": sum(a["keep"] for a in d["activations"]),
                        **metrics(d),
                    }
                )
                ledger.append(
                    {
                        "campaign": root.name,
                        "panel": "repeat",
                        "condition": arm,
                        "seed": seed,
                        "base_sha256": base,
                        "endpoint": "8 domains 64 windows offset 648",
                        "bpb": d["final"],
                        "source": str(path.relative_to(root)),
                        "sha256": digest(path),
                    }
                )
    return rows


def write(root, dest):
    prior = root.parent / "fair-reuse-1230"
    with (prior / "verified/all-runs.csv").open() as f:
        ledger = list(csv.DictReader(f))
    check(len(ledger) == 1634, "ledger size")
    for row in ledger:
        check(
            digest(root.parent / row["campaign"] / row["source"]) == row["sha256"],
            "source",
        )
    paths = set()
    paired = {}
    groups = {}
    rows = []
    for seed, arm, width, rank, rate, period in inventory():
        path = root / "runs" / f"{seed}-{arm}.json"
        paths.add(path)
        d = json.loads(path.read_text())
        base, _, depth, _ = BASES[width]
        f, _, used = layout(width, depth, 2, CAPS[width], "rank", rank)
        check(
            (d["seed"], d["base"], d["rate"], d["factors"], d["used"])
            == (seed, base, rate, f, used),
            "identity",
        )
        tr = d["trace"]
        moves = sum(t["moves"] for t in tr)
        if period is None:
            panel = "routed"
            study = ARMS[arm]
            order, lengths = schedule(seed, study.mode)
            check(
                (d["name"], d["arm"], d["steps"], d["size"], d["start"])
                == (f"eat{rank}", study.policy, sum(lengths), 64, 256),
                "routed",
            )
            check(len(tr) == sum(lengths) and len(d["stages"]) == 24, "length")
            pos = 0
            for domain, n, s in zip(order, lengths, d["stages"], strict=True):
                check(
                    (s["domain"], s["steps"], s["moves"])
                    == (domain, n, sum(t["moves"] for t in tr[pos : pos + n])),
                    "stage",
                )
                pos += n
            verify_policy(d)
            check_trace(d, d["events"], rate, study.preserve)
            check(d["final"] == mean(d["cycles"][-1]), "endpoint")
            key = (seed, study.mode)
            sig = (d["stream"], [(e["step"], e["tv"]) for e in d["events"]])
            if arm == "base":
                old = json.loads(
                    (prior / "runs" / f"{seed}-eat24-128-continuous.json").read_text()
                )
                check(
                    all(old[k] == d[k] for k in old if k != "seconds"),
                    "instrumentation drift",
                )
            m = metrics(d)
            extra = {
                "read": m["read"],
                "forget": m["forget"],
                "norm": None,
                "frozen": m["frozen"],
            }
        else:
            panel = "rust"
            check((d["width"], d["period"], len(tr)) == (width, period, 128), "assay")
            check_trace(
                d,
                [{"step": i, "slot": 0, "action": "reuse"} for i in range(32, 128, 32)]
                if period
                else [],
                rate,
                False,
            )
            check(
                len(d["scores"]) == 5
                and len(d["norms"]) == 4
                and d["scores"][-1] == d["final"],
                "assay endpoint",
            )
            key = (seed, panel)
            sig = d["stream"]
            extra = {
                "read": None,
                "forget": None,
                "norm": d["norms"][-1],
                "frozen": d["scores"][0],
            }
        check(paired.setdefault(key, sig) == sig, "unpaired")
        check(math.isfinite(d["final"]) and d["final"] > 0, "score")
        fields = {
            k: mean(t[k] for t in tr)
            for k in ("rate", "rms", "ticks", "below", "zero", "abs_state", "near")
        }
        summary = {
            "bpb": d["final"],
            "moves": moves,
            "per_step": moves / len(tr),
            "pct": 100 * moves / (len(tr) * f),
            "first_rms": tr[0]["rms"],
            "first_ticks": tr[0]["ticks"],
            "kept": sum(a["keep"] for a in d["activations"]),
            "lost_per_factor": sum(a["discarded"] for a in d["activations"]) / f,
            **fields,
            **extra,
        }
        rows.append({"panel": panel, "seed": seed, "arm": arm, **summary})
        groups.setdefault((panel, arm), []).append(summary)
        if arm != "base":
            ledger.append(
                {
                    "campaign": root.name,
                    "panel": panel,
                    "condition": arm,
                    "seed": seed,
                    "base_sha256": base,
                    "endpoint": f"{panel} 64 windows",
                    "bpb": d["final"],
                    "source": str(path.relative_to(root)),
                    "sha256": digest(path),
                }
            )
    repeats = repeat_records(root, paths, ledger)
    check(
        paths == set((root / "runs").glob("*.json")) and len(paths) == 42, "inventory"
    )
    dest.mkdir()
    table(dest / "repeat.csv", repeats)
    table(dest / "all-runs.csv", ledger)
    table(dest / "outcomes.csv", rows)
    table(
        dest / "means.csv",
        [
            {
                "panel": panel,
                "arm": arm,
                **{
                    k: mean(r[k] for r in group) if v is not None else None
                    for k, v in group[0].items()
                },
            }
            for (panel, arm), group in groups.items()
        ],
    )
    print(len(rows) + len(repeats), len(ledger))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    write(a.root, a.dest)
