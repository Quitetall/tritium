"""Recompute the fixed-budget SALT comparison from the recorded CPU runs."""

import hashlib
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "expert-cap-20261223"
BUDGETS = (32, 64, 128)
POLICIES = ("direct16", "prior16", "direct32", "prior32")
PANELS = ("calibration", "cal6", "cal7", "cal8", "eval0")
ARMS = ("p2", "p3", *(f"{a}-{n}" for a in POLICIES for n in BUDGETS))
SIGNATURES = {
    "calibration": "69044b910734810430eb6186c124104a12ed22d1404738fed5289e9016f1ecc6",
    "cal6": "ffa5472c7317d676382a1d24babcfaba49f0c59c2ef846e397325b7caaa06103",
    "cal7": "a15620ce00e00b1daac7000b615ca8337e12cfa1b300bb85e78aaeec492aca34",
    "cal8": "97b9c8e960e97a2fe24abd7efdf41503641165b8a1f4b5a1e862e73152908959",
    "eval0": "105ef205562d2a93b2dedc54d3ceb08a55babb4b54a3cf73292ad679edd08c5b",
}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def valid(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def payload(path, digest):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, path)
    return blob


def records(path, sha):
    return [json.loads(line) for line in payload(path, sha).splitlines()]


def within(a, b):
    return math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-15)


def interval(a, b):
    """Pairs are sequences. Resample the ratio of sums; keep the same indices."""
    require(len(a) == len(b) == 16 and min(a) > 0, "paired panel")
    rng = random.Random(1226)
    effects = []
    for _ in range(10000):
        idx = [rng.randrange(16) for _ in range(16)]
        effects.append(100 * (1 - sum(b[i] for i in idx) / sum(a[i] for i in idx)))
    effects.sort()
    return [effects[249], effects[9749]]


def layout(codec, budget):
    # The layer contains 256 experts with one 1024x2048 and one 2048x512
    # tensor each. Compute all wire fields separately from the writer.
    tiles = 12288 * 256
    total = tiles * 2 + 12288 * budget
    payload = total * {"b3": 52, "d2": 64}[codec]
    scales = 4 * total
    table = tiles // 4
    rank = 256 * (31 + 15) * 4
    transforms = 512 * 24
    names = [
        f"model.language_model.layers.0.mlp.experts.{i}.{f}_proj"
        for i in range(256)
        for f in ("gate_up", "down")
    ]
    header = 24 + sum(56 + len(n) for n in names)
    raw = header + transforms + table + payload + scales
    return {
        "tensors": 512,
        "tiles": tiles,
        "present_planes": total,
        "payload": payload,
        "scales": scales,
        "headers": header,
        "map": table,
        "rank": rank,
        "transform": transforms,
        "padding": -raw % 8,
        "serialized": raw + (-raw % 8),
        "resident": table + payload + scales + rank,
    }


def check_expert(row, old, index):
    require(row["expert"] == old["expert"] == index and row["kind"] == "expert", index)
    decisions = row["selection"]
    require(set(decisions) == set(ARMS[2:]), "assignments")
    require(
        set(row["metrics"]) == set(PANELS) and set(row["effective"]) == set(POLICIES),
        "expert splits",
    )
    for panel, values in row["metrics"].items():
        require(
            set(values) == set(ARMS) | {"count"}
            and type(values["count"]) is int
            and 0 <= values["count"] <= 4096,
            panel,
        )
        require(
            all(math.isfinite(v) and v >= 0 for v in values.values()), "expert loss"
        )
    cal = row["metrics"]["calibration"]
    require(cal["count"] == old["metrics"]["calibration"]["count"], "original routing")
    for name in ("p2", "p3", *(f"direct16-{b}" for b in BUDGETS)):
        require(
            cal[name]
            == old["metrics"]["calibration"][name.replace("direct16", "refit")],
            "expert replay",
        )
    for sequences, visits in (
        (16, cal["count"]),
        (32, cal["count"] + row["metrics"]["cal6"]["count"]),
    ):
        n = row["effective"][f"direct{sequences}"]
        require(
            n == row["effective"][f"prior{sequences}"]
            and 0 <= n <= visits + 1e-9
            and (n == 0 or n >= 1 - 1e-9),
            "prior sample mass",
        )
    for name, mask in decisions.items():
        budget = int(name.split("-")[1])
        gate, down = mask["gate"], mask["down"]
        require(
            type(gate) is type(down) is int and 0 <= gate <= 512 and 0 <= down <= 2048,
            "mask geometry",
        )
        require(
            16 * gate + 2 * down == 48 * budget and valid(mask["mask"]), "cap or mask"
        )
        if name.startswith("direct16"):
            require(mask == old["selection"][f"refit-{budget}"], "mask replay")
    plan = decisions["prior32-64"]
    for name, tiles, extra in [
        ("gate_up", 8192, 16 * plan["gate"]),
        ("down", 4096, 2 * plan["down"]),
    ]:
        data = row["staging"][name]
        require(
            data["tiles"] == tiles and data["planes"] == tiles * 2 + extra, "staged cap"
        )
        require(
            all(valid(data[k]) for k in ("b3", "d2", "scales", "depths")),
            "staged identities",
        )


def load():
    prior = records(
        PRIOR / "trials.jsonl",
        "88c172cf0d87deed06ee0ba75f00e32e63b922d9c5f7c2328bf3055e67532bc0",
    )
    payload(
        HERE / "protocol.md",
        "7b0f080177ea406daa4bbaf31c5668ff3ecdd296427c82238af96f671061fd41",
    )
    rows = records(
        HERE / "trials.jsonl",
        "e9d779f1addf2b832451bdbf41229600b76a2bb377ad98cdedbfeb0c0d1621f0",
    )
    physical = json.loads(
        payload(
            HERE / "physical.json",
            "58a20d0158744ab2c2dc178f3ea53582e99ac904039c7c7e777d9479f663956f",
        )
    )
    require(
        len(rows) == 333 and rows[0]["kind"] == "inputs" and rows[-1]["kind"] == "end",
        "run",
    )
    info = rows[0]
    require(
        info["panels"] == SIGNATURES
        and valid(info["prior"])
        and info["previous"]
        == "88c172cf0d87deed06ee0ba75f00e32e63b922d9c5f7c2328bf3055e67532bc0",
        "panels",
    )
    require(
        info["runner"]
        == "420d110520bf16b5c37c8423b27088bc1439affaa128cd4b8cfab642b593fc43",
        "frozen implementation",
    )
    for k in ("files", "source", "datasets", "prior_sha256", "torch"):
        require(info[k] == prior[0][k], k)
    require(
        info["tensors"]["calibration"] == prior[0]["tensors"]["calibration"]
        and set(info["tensors"]) == set(PANELS),
        "inputs",
    )
    require(
        all(len(a) == 3 and all(map(valid, a)) for a in info["tensors"].values()),
        "tensor digests",
    )
    experts = rows[1:257]
    for i, r in enumerate(experts):
        check_expert(r, prior[i + 1], i)
    end = rows[-1]
    require(
        math.isfinite(end["seconds"]) and end["seconds"] > 0 and end["rss_kib"] > 0,
        "run resources",
    )
    require(
        end["staging_bytes"] == 256 * (12288 + 27648 * 68)
        and valid(end["staging_sha256"]),
        "staging length",
    )
    require(
        valid(physical["staging_blake3"])
        and physical["b3"]["digest"] == physical["d2"]["digest"]
        and valid(physical["b3"]["digest"]),
        "codec identities",
    )
    for codec in ("d2", "b3"):
        measured = physical[codec]
        require(
            measured["codec"] == codec.upper()
            and measured["package_id"].startswith("trp1_")
            and valid(measured["package_id"][5:]),
            "package identity",
        )
        for k, v in layout(codec, 64).items():
            require(v == measured[k], (codec, k))
    old = {
        r["arm"]: r
        for r in prior
        if r["kind"] == "mixture" and r["split"] == "calibration"
    }
    traffic = {}
    mixture = {}
    for i, panel in enumerate(PANELS):
        at = 257 + i * (1 + len(ARMS))
        note = rows[at]
        require(
            note["kind"] == "traffic"
            and note["split"] == panel
            and note["serial"] == [2048] * 16,
            panel,
        )
        require(
            len(note["reuse8"]) == 16
            and all(type(n) is int and 256 <= n <= 2048 for n in note["reuse8"]),
            "reuse",
        )
        require(
            sum(r["metrics"][panel]["count"] for r in experts) == 4096 * 8,
            "router coverage",
        )
        traffic[panel] = note["reuse8"]
        result = {}
        for arm, r in zip(ARMS, rows[at + 1 : at + 1 + len(ARMS)], strict=True):
            require(
                (r["kind"], r["split"], r["arm"]) == ("mixture", panel, arm),
                "mixture order",
            )
            require(
                len(r["loss"]) == len(r["norm"]) == 16
                and r["norm"] == rows[at + 1]["norm"],
                "samples",
            )
            require(
                all(math.isfinite(x) and x >= 0 for x in r["loss"])
                and all(math.isfinite(x) and x > 0 for x in r["norm"]),
                "nonfinite",
            )
            require(within(sum(r["loss"]) / sum(r["norm"]), r["relative"]), "ratio")
            require(valid(r["output"]) and r["shared_q8_bytes"] == 3342336, "output")
            original = arm.replace("direct16", "refit")
            if panel == "calibration" and original in old:
                require(r | {"arm": original} == old[original], "calibration replay")
            result[arm] = r
        require(
            result["p2"]["relative"] > result["p3"]["relative"], "recovery denominator"
        )
        mixture[panel] = result
    return mixture, traffic, experts


def results(mixture, traffic, experts):
    panels = {}
    for name, rows in mixture.items():
        p2 = rows["p2"]["relative"]
        p3 = rows["p3"]["relative"]
        effects = {}
        for key, ref in (
            ("prior32", "direct32"),
            ("direct32", "direct16"),
            ("prior16", "direct16"),
            ("prior32", "direct16"),
        ):
            a = rows[ref + "-64"]["loss"]
            b = rows[key + "-64"]["loss"]
            effects[f"{key}/{ref}"] = {
                "reduction_pct": 100 * (1 - sum(b) / sum(a)),
                "wins": sum(y < x for x, y in zip(a, b, strict=True)),
                "ci95": interval(a, b),
            }
        panels[name] = {
            "comparisons": effects,
            "recovery_pct": {
                k: 100 * (p2 - v["relative"]) / (p2 - p3) for k, v in rows.items()
            },
            "relative": {k: v["relative"] for k, v in rows.items()},
            "ideal_reuse8_b3_per_token": statistics.mean(traffic[name])
            / 256
            * 27648
            * 56,
        }
    primary = "prior32/direct32"
    return {
        "panels": panels,
        "extra_payload_pct": 12.5,
        "serial_b3_bytes_per_token": 8 * 27648 * 56,
        "prior_worth_testing": panels["eval0"]["comparisons"][primary]["ci95"][0] > 0
        and all(
            panels[p]["comparisons"][primary]["reduction_pct"] > 0
            for p in ("cal7", "cal8")
        ),
        "missing_experts": {
            k: sum(e["effective"][k] == 0 for e in experts)
            for k in ("direct16", "direct32")
        },
        "layouts": {codec: layout(codec, 64) for codec in ("d2", "b3")},
    }


if __name__ == "__main__":
    measured = results(*load())
    require(json.loads((HERE / "summary.json").read_bytes()) == measured, "summary")
    print(
        "Verified all 256 experts, 5 panels, 14 arms, 512 matrices and both physical byte counts."
    )
    print(json.dumps(measured, indent=2, sort_keys=True))
