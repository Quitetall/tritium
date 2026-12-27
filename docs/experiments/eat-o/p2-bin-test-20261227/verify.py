"""Check the locked split, replication identities and paired outcomes offline."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALID = HERE.parent / "p2-bin-credit-20261227/curve.csv"
RATES = {"bin": (6, 7), "probe8": (7, 7), "ste": (1, 1), "carry": (1, 1)}
SETS = ("mnist", "fashion")
COHORTS = (range(1, 6), range(6, 16))
CRITICAL = {5: 2.7764451051977987, 10: 2.2621571628540993, 10000: 1.960201}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate():
    for p, h in (
        (
            HERE / "trials.csv",
            "4bc6738deda8c06e28e3bcb3a30c5e9831365d99bea62c317f7a1c80aa438d5c",
        ),
        (
            HERE / "hits.csv",
            "f0ce333d868b0350582895158aa5183ac45351361b7b9a0ac32d6ad73da441a2",
        ),
        (
            HERE / "protocol.md",
            "bb1f41cf00f54013d59c195ccfbbe78202754ded6b112fea075ccb482ad22fa3",
        ),
        (
            HERE / "environment.json",
            "dd93173d8ce88b724a36dfdd1f9329676bd38f93759f91cac1071a1beec76d9e",
        ),
        (VALID, "11e04177fb989cd4a79728ee6966438a6af7aeac0f1dc8624af186f790c03dd8"),
    ):
        check(sha(p) == h, p)
    metadata = json.loads((HERE / "environment.json").read_bytes())
    env = metadata["training"]
    assessment = metadata["scoring"]
    check(
        env["commit"] == "c389474902d82c20a065b1eb358591322f334764"
        and env["tree"] == "d5e8da035070321ae6a679646fd49901089ba505",
        "revision",
    )
    check(
        env["runner"]
        == "e1ec12da1331e7f8daa89c40cf2e3e53435b10967e3ef68c314708eb6d91f2ee"
        and env["executable"]
        == "5f423caec5ac7d5503dfc61cae5f8e6393c3262b901ff869d8aed8972d50647e"
        and env["workers"] == 2,
        "program",
    )
    check(
        env["protocol"] == sha(HERE / "protocol.md")
        and env["validation"] == sha(VALID),
        "inputs",
    )
    check(env["rates"] == {k: list(v) for k, v in RATES.items()}, "shifts")
    check(
        assessment["manifest"]
        == "5c171003692cafb43e14b0b9bd12e7a6b6e1e23e44628e8314df142f1ab7265c"
        and metadata["completed"]
        == "ebd7671a9db6d16f702a3729a3c5451801a4ca52cb228f7555a5550e4d2b5feb"
        and 0 < metadata["latest_training_end"] < metadata["earliest_scoring_start"],
        "models not frozen before scoring",
    )
    manifest = HERE.parent / "transfer-20261222/input.sha256"
    check(
        sha(manifest)
        == "429b1cb3293f50a4f11ccd4c3a3fdcb3ad6bcbbb9f9e6f2de10a7c15f3d864bd",
        "manifest",
    )
    inputs = {
        n: h for h, n in (line.split() for line in manifest.read_text().splitlines())
    }
    check(
        assessment["data"] == inputs
        and len(inputs) == 8
        and env["data"] == {n: h for n, h in inputs.items() if "/train-" in n},
        "split",
    )
    references = {}
    for r in table(VALID):
        k = (r["dataset"], r["arm"], int(r["seed"]))
        if r["step"] == "20000" and RATES.get(k[1]) == (
            int(r["hidden"]),
            int(r["output"]),
        ):
            check(k not in references, "duplicate control")
            references[k] = r
    check(len(references) == 40, "old cohort")
    trials = {}
    first = {}
    motion = (
        "transitions",
        "coarse_changes",
        "fine_changes",
        "both",
        "skips",
        "coarse_reversals",
        "fine_reversals",
        "coarse_jumps",
        "fine_jumps",
        "plus",
        "minus",
        "distance",
        "numerator_reversals",
        "clamps",
        "signals",
        "rounded",
        "opposed",
        "hidden_transitions",
        "output_transitions",
    )
    for r in table(HERE / "trials.csv"):
        arm, seed, ds = r["arm"], int(r["seed"]), r["dataset"]
        key = ds, arm, seed
        check(key not in trials, key)
        check(RATES[arm] == (int(r["hidden"]), int(r["output"])), "rates")
        check(
            (r["count"], r["steps"], r["state_bytes"]) == ("10000", "20000", "203264"),
            "geometry",
        )
        for field in ("initial", "model", "bank", "predictions_sha256"):
            check(len(bytes.fromhex(r[field])) == 32, field)
        check(0 <= int(r["correct"]) <= 10000 and int(r["loss_sum"]) >= 0, "score")
        check(int(r["train_us"]) > 0 and 0 <= float(r["load1"]) < math.inf, "timing")
        check(
            first.setdefault(seed, r["initial"]) == r["initial"],
            "changed initial model",
        )
        m = {n: int(r[n]) for n in motion}
        t = m["transitions"]
        check(
            min(m.values()) >= 0
            and m["numerator_reversals"] <= t <= m["distance"]
            and t
            == m["plus"] + m["minus"]
            == m["hidden_transitions"] + m["output_transitions"]
            and t + m["both"] == m["coarse_changes"] + m["fine_changes"],
            "movement",
        )
        for plane in ("coarse", "fine"):
            check(
                max(m[plane + "_jumps"], m[plane + "_reversals"])
                <= m[plane + "_changes"],
                "trit counters",
            )
        if arm in ("bin", "probe8"):
            check(
                m["skips"] == m["coarse_jumps"] == m["clamps"] == 0
                and t == m["distance"]
                and m["fine_jumps"] == m["both"] == m["coarse_changes"],
                "non-adjacent move",
            )
        if seed <= 5:
            old = references.pop(key)
            check(all(old[k] == r[k] for k in (*motion, "model", "bank")), key)
        trials[key] = r
    check(not references and len(set(first.values())) == 15, "replication")
    check(
        trials.keys() == {(s, a, k) for s in SETS for a in RATES for k in range(1, 16)},
        "coverage",
    )
    counts = defaultdict(dict)
    for r in table(HERE / "hits.csv"):
        key = (r["dataset"], int(r["first"]), int(r["last"]), r["other"])
        group = counts[key]
        point = int(r["bin_hits"]), int(r["other_hits"])
        check(
            min(point) >= 0
            and max(point) <= key[2] - key[1] + 1
            and point not in group
            and int(r["images"]) > 0,
            "cells",
        )
        group[point] = int(r["images"])
    check(
        set(counts)
        == {
            (ds, cohort[0], cohort[-1], a)
            for ds in SETS
            for cohort in COHORTS
            for a in RATES
            if a != "bin"
        },
        "strata",
    )
    for (ds, start, stop, arm), group in counts.items():
        check(sum(group.values()) == 10000, "image coverage")
        for idx, a in enumerate(("bin", arm)):
            actual = sum(p[idx] * n for p, n in group.items())
            check(
                actual
                == sum(
                    int(trials[ds, a, k]["correct"]) for k in range(start, stop + 1)
                ),
                "inconsistent hits",
            )
    return trials, counts


def interval(values):
    centre = statistics.mean(values)
    half = CRITICAL[len(values)] * statistics.stdev(values) / math.sqrt(len(values))
    return f"{centre:+.3f} [{centre - half:+.3f}, {centre + half:+.3f}]"


def report(trials, counts):
    print("120 final models, 40 validation replays, 1,200,000 test classifications")
    loads = [float(r["load1"]) for r in trials.values()]
    print("Training start load", min(loads), max(loads))
    for cohort in COHORTS:
        print("Seeds", cohort[0], "through", cohort[-1])
        for ds in SETS:
            values = {}
            for arm in RATES:
                final = [trials[ds, arm, n] for n in cohort]
                scores = [int(v["correct"]) / 100 for v in final]
                values[arm] = scores

                def mean(k, final=final):
                    return statistics.mean(int(v[k]) for v in final)

                speed = statistics.median(
                    20_000_000_000 / int(v["train_us"]) for v in final
                )
                print(
                    f"{ds} {arm} accuracy {statistics.mean(scores):.3f} ± {statistics.stdev(scores):.3f}"
                    f" loss {mean('loss_sum') / 10000:.1f} median examples/s {speed:.0f}"
                    f" transitions {mean('transitions'):.1f} reversals {mean('numerator_reversals'):.1f}"
                    f" trit reversals {mean('coarse_reversals') + mean('fine_reversals'):.1f}"
                )
            for arm in ("ste", "probe8", "carry"):
                delta = [
                    round(a - b, 2)
                    for a, b in zip(values["bin"], values[arm], strict=True)
                ]
                counts_by_seed = Counter((d > 0) - (d < 0) for d in delta)
                order = (counts_by_seed[1], counts_by_seed[0], counts_by_seed[-1])
                hits = counts[ds, cohort[0], cohort[-1], arm]
                by_image = [
                    100 * (b - a) / len(cohort)
                    for (b, a), n in hits.items()
                    for _ in range(n)
                ]
                check(
                    abs(statistics.mean(delta) - statistics.mean(by_image)) < 1e-9,
                    "effect",
                )
                print(
                    ds,
                    "bin minus",
                    arm,
                    "seeds",
                    interval(delta),
                    "wins/ties/losses",
                    order,
                    "images",
                    interval(by_image),
                    "paired differences",
                    delta,
                )


if __name__ == "__main__":
    report(*validate())
