"""Recompute per-expert caps, controls, traffic and serialized sizes offline."""

import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGETS = (32, 64, 128)
PANELS = ("calibration", "check4", "check5")
EXPERTS = 256
TILES = 12288
ARMS = {f"{m}-{n}": n for n in BUDGETS for m in ("weight", "output", "refit")}
PRIOR = "1e48d35595b25096e63107e8941b811bad8e12278435717ea958171dcc92e592"


def require(cond, field):
    if not cond:
        raise ValueError(field)


def valid_hash(value):
    return (
        isinstance(value, str) and len(value) == 64 and len(bytes.fromhex(value)) == 32
    )


def exact_bytes(codec, n):
    # Independent closed form for 512 full-tile tensors with G128 scales.
    plane_count = EXPERTS * TILES * (2 * EXPERTS + n) // EXPERTS
    payload = plane_count * {"d2": 64, "b3": 52}[codec]
    scales = plane_count * 4
    names = [
        f"model.language_model.layers.0.mlp.experts.{i}.{field}_proj"
        for i in range(EXPERTS)
        for field in ("gate_up", "down")
    ]
    header = 24 + sum(40 + len(name) + 2 * 8 for name in names)
    transform = 24 * len(names)
    maps = EXPERTS * TILES // 4
    ranks = EXPERTS * 4 * (31 + 15)
    unpadded = header + transform + maps + payload + scales
    return {
        "present_planes": plane_count,
        "payload": payload,
        "scales": scales,
        "map": maps,
        "rank": ranks,
        "tiles": EXPERTS * TILES,
        "tensors": len(names),
        "headers": header,
        "transform": transform,
        "padding": (-unpadded) % 8,
        "serialized": unpadded + (-unpadded) % 8,
        "resident": payload + scales + maps + ranks,
    }


def validate_expert(rec, prior):
    i = rec["expert"]
    require(
        set(rec["selection"]) == set(ARMS) and set(rec["metrics"]) == set(PANELS), i
    )
    for key, n in ARMS.items():
        s = rec["selection"][key]
        g, d = s["gate"], s["down"]
        require(
            type(g) is int and type(d) is int and 0 <= g <= 512 and 0 <= d <= 2048,
            (i, key),
        )
        require(
            16 * g + 2 * d == TILES * n // EXPERTS and valid_hash(s["mask"]), (i, key)
        )
        if key == "refit-64":
            for name, tiles, extra in (
                ("gate_up", 8192, 16 * g),
                ("down", 4096, 2 * d),
            ):
                stage = rec["staging"][name]
                require(
                    stage["tiles"] == tiles and stage["planes"] == 2 * tiles + extra,
                    (i, name),
                )
                require(
                    all(valid_hash(stage[k]) for k in ("depths", "scales", "d2", "b3")),
                    (i, name),
                )
    for split in PANELS:
        scores = rec["metrics"][split]
        require(
            type(scores["count"]) is int and 0 <= scores["count"] <= 4096, (i, split)
        )
        require(set(scores) == {"p2", "p3", "count", *ARMS}, (i, split))
        require(all(math.isfinite(v) and v >= 0 for v in scores.values()), (i, split))
    cal = rec["metrics"]["calibration"]
    require(
        cal["count"] == prior["count"]
        and cal["p2"] == prior["p2_loss"]
        and cal["p3"] == prior["p3_loss"],
        i,
    )
    for n in BUDGETS:
        require(cal[f"refit-{n}"] <= cal[f"output-{n}"] + 1e-10, (i, n))
        if not cal["count"]:
            require(
                len(
                    {
                        rec["selection"][f"{m}-{n}"]["mask"]
                        for m in ("weight", "output", "refit")
                    }
                )
                == 1,
                (i, n),
            )


def read_log(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check():
    path = HERE.parent / "route-reserve-20261222/reserve.jsonl"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == PRIOR, "previous study")
    prior = read_log(path)
    for name, digest in {
        "trials.jsonl": "88c172cf0d87deed06ee0ba75f00e32e63b922d9c5f7c2328bf3055e67532bc0",
        "physical.json": "202eb24cce381d4345fc779e86a5715ebad6393c05a25723d0cee061e317c633",
    }.items():
        require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    logs = read_log(HERE / "trials.jsonl")
    require(
        len(logs) == 294 and logs[0]["kind"] == "inputs" and logs[-1]["kind"] == "end",
        "incomplete log",
    )
    info = logs[0]
    require(
        info["prior_sha256"] == PRIOR
        and info["files"] == prior[0]["files"]
        and info["datasets"] == prior[0]["datasets"],
        "sources",
    )
    require(
        info["source"]["salt_expert_cap.py"]
        == "9c844c926374d3f6d00ef6aa9e576977b93979384612d5af4f7730f8fd85dfc8",
        "experiment source",
    )
    require(
        info["tensors"]["calibration"] == prior[0]["tensors"]["calibration"],
        "calibration inputs",
    )
    require(
        info["panels"]
        == {
            "4": "bd0cb51559110e460278a9ac0c12aaa3320266eac89293ed2943e3c1ff0f62da",
            "5": "2f49f23347b0c4d1ded2f44d198a6c5f051b182d49b54e7198f96dd6c247dfd4",
        },
        "check split",
    )
    old = {r["expert"]: r["calibration"] for r in prior if r["kind"] == "expert"}
    base = {r["planes"]: r["calibration"] for r in prior if r.get("mode") == "control"}
    records = logs[1:257]
    for i, r in enumerate(records):
        require(r["kind"] == "expert" and r["expert"] == i, i)
        validate_expert(r, old[i])
    require(
        logs[-1]["staging_bytes"] == EXPERTS * (TILES + 27648 * 68),
        "wrong staging length",
    )
    physical = json.loads((HERE / "physical.json").read_bytes())
    require(
        physical["d2"]["digest"] == physical["b3"]["digest"]
        and valid_hash(physical["b3"]["digest"]),
        "semantic parity",
    )
    for codec in ("b3", "d2"):
        measured = physical[codec]
        require(measured["codec"].lower() == codec, codec)
        for k, v in exact_bytes(codec, 64).items():
            require(measured[k] == v, (codec, k, v, measured[k]))
    data = {(r["split"], r["arm"]): r for r in logs if r["kind"] == "mixture"}
    traffic = {r["split"]: r for r in logs if r["kind"] == "traffic"}
    require(len(data) == 33 and len(traffic) == 3, "incomplete panels")
    for split in PANELS:
        counts = traffic[split]
        require(
            counts["serial"] == [2048] * 16
            and sum(r["metrics"][split]["count"] for r in records) == 32768,
            split,
        )
        require(
            len(counts["reuse8"]) == 16
            and all(type(x) is int and 256 <= x <= 2048 for x in counts["reuse8"]),
            split,
        )
        for name in ("p2", "p3", *ARMS):
            r = data[split, name]
            require(
                r["shared_q8_bytes"] == 3342336 and valid_hash(r["output"]),
                (split, name),
            )
            require(r["norm"] == data[split, "p2"]["norm"], split)
            require(
                all(
                    len(r[k]) == 16 and all(math.isfinite(x) and x > 0 for x in r[k])
                    for k in ("norm", "loss")
                ),
                (split, name),
            )
            ratio = sum(r["loss"]) / sum(r["norm"])
            require(math.isclose(ratio, r["relative"], rel_tol=1e-12), (split, name))
            if split == "calibration" and name in base:
                for a, b in zip(r["loss"], base[name]["loss"], strict=True):
                    require(math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-9), name)
    return data, traffic


def report(data, traffic):
    for panel in PANELS:
        base = data[panel, "p2"]["relative"]
        full = data[panel, "p3"]["relative"]
        require(base > full, "no P2-P3 gap")
        print(panel, "p2", base, "p3", full)
        for k, n in ARMS.items():
            row = data[panel, k]
            other = data[panel, f"output-{n}"]
            improvements = [
                a - b for a, b in zip(other["loss"], row["loss"], strict=True)
            ]
            recovered = 100 * (base - row["relative"]) / (base - full)
            extra = n / (2 * EXPERTS)
            avg = statistics.mean(traffic[panel]["reuse8"]) / 256
            per_expert = (2 * TILES + TILES * n // EXPERTS) * 56
            print(
                f"{k}: {row['relative']:.9f} {recovered:.3f}% extra={extra:.2%} "
                f"wins={sum(d > 0 for d in improvements)} serial={8 * per_expert} reuse8={avg * per_expert:.1f}"
            )
    for codec in ("b3", "d2"):
        for n in (0, *BUDGETS, 256):
            v = exact_bytes(codec, n)
            print(
                codec,
                n,
                v["serialized"],
                v["resident"],
                v["serialized"] * 8 / (EXPERTS * TILES * 256),
            )


if __name__ == "__main__":
    report(*check())
