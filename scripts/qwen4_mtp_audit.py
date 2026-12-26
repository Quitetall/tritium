"""Independently replay the five-block native Qwen4 MTP calibration pilot.

Run after the monitored process exits. This is an offline development check.
It never executes a model or loads a draft.
"""

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

REQUESTS = "186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14"
TRACE = "0af36ba8ef002fd53512ff5bad6b34d944578755ef715af0c005d6050d0dc028"
BF16 = "6e08828c5ed142f46c4104793f53fd5d889b8ec8374d52733569075da1e2922f"
# Ordered (request ID, rendered prompt IDs, decisions including stop, consumed
# position) of the first serial leg of the December 14 full P2 pilot.
SERIAL = "217585db4f5f893b6a28770685784c6ee860c764fa0cb3cb266efb7d94d99210"
STOPS = (248044, 248046)
# The native monitor samples every 1.5 s. A gap of two intervals loses
# an entire observation, even if the two endpoint samples look quiet.
SAMPLE_PERIOD = 1.5


def check(ok, message):
    if not ok:
        raise ValueError(message)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    check(sha(data) == digest, f"wrong frozen input {path.name}")
    return data


def oracle(reports, traces, reference):
    check(len(reports) == len(traces) == 14, "incomplete HC oracle")
    result = Counter(dict.fromkeys(("hc_rows", "guesses", "target_hits", "stops"), 0))
    for report, trace, control in zip(reports, traces, reference, strict=True):
        check(
            report["id"] == trace["id"] and report["rows"] == len(trace["hc"]),
            "wrong HC trace",
        )
        result["hc_rows"] += report["rows"]
        expected = trace["tokens"][trace["prompt"] + 1 :]
        check(control["id"] == trace["id"], "wrong BF16 trace")
        for token, guess, chain in zip(
            expected, report["guesses"], control["chains"], strict=True
        ):
            check(
                guess is None
                or (type(guess) is int and 0 <= guess < 248320 and guess not in STOPS),
                "invalid draft token",
            )
            target = None if token in STOPS else token
            result["guesses"] += 1
            result["target_hits"] += guess == target
            result["stops"] += guess is None
            first = chain[0]
            cpu = None if first in STOPS else first
            result["bf16_cpu_hits"] += cpu == target
            result["vs_cpu_bf16"] += cpu == guess
    check(
        result["hc_rows"] == 1067 and result["guesses"] == 383,
        "wrong oracle dimensions",
    )
    return dict(result)


def check_rounds(row, cap):
    times = row["times"]
    sequence = row["rounds"]
    if not row["adaptive"]:
        check(
            sequence == [] and all(a < b for a, b in itertools.pairwise(times)),
            "invalid serial steps",
        )
        return
    cursor = 1  # First token comes from prefill.
    retired = False
    for step in sequence:
        k, proposed, accepted = (step[n] for n in ("depth", "proposed", "accepted"))
        check(
            all(type(n) is int for n in (k, proposed, accepted))
            and 0 <= accepted <= proposed <= k <= 3
            and k < cap - cursor,
            "invalid proposal accounting",
        )
        check(not retired or k == 0, "draft resumed with stale KV")
        retired = k == 0
        draft, verify, elapsed = (step[n] for n in ("draft", "verify", "seconds"))
        check(
            (draft == 0 if retired else positive(draft))
            and positive(verify)
            and positive(elapsed)
            and math.isclose(verify + draft, elapsed, abs_tol=1e-9),
            "invalid round duration",
        )
        end = cursor + accepted + 1
        check(
            end <= len(times) and times[cursor:end] == [times[cursor]] * (accepted + 1),
            "wrong round span",
        )
        check(
            times[cursor] - times[cursor - 1] + 1e-9 >= elapsed,
            "round longer than elapsed time",
        )
        cursor = end
    check(cursor == len(times), "incomplete verified steps")


def visible(row):
    return len(row["tokens"]) - (row["tokens"][-1] in STOPS)


def validate_legs(bench, prompts):
    check(len(bench) == 680 and len(prompts) == 34, "expected five full ABBA blocks")
    signatures = []
    for i, row in enumerate(bench):
        leg, pos = divmod(i, 34)
        prompt = prompts[pos]
        check(
            (row["block"], row["leg"], row["id"], row["depth"])
            == (leg // 4, leg % 4, prompt["id"], 0)
            and row["adaptive"] is (leg % 4 in (1, 2)),
            "wrong ABBA order or mode",
        )
        tokens, times, cap = row["tokens"], row["times"], prompt["max_new_tokens"]
        check(
            0 < len(tokens) == len(times) <= cap
            and (len(tokens) == cap or tokens[-1] in STOPS)
            and not any(t in STOPS for t in tokens[:-1]),
            "invalid stop or length",
        )
        check(
            row["position"] == len(row["prompt"]) + len(tokens) - 1,
            "wrong consumed position",
        )
        check(
            positive(row["seconds"])
            and all(map(positive, times))
            and times == sorted(times)
            and times[-1] <= row["seconds"],
            "invalid token timing",
        )
        signature = (row["id"], row["prompt"], tokens, row["position"])
        if not leg:
            signatures.append(signature)
        else:
            check(signature == signatures[pos], "divergence between legs")
        check_rounds(row, cap)
    check(
        sha(json.dumps(signatures, separators=(",", ":")).encode()) == SERIAL,
        "does not match frozen serial decisions",
    )
    check(
        all(
            sum(visible(r) for r in bench[i : i + 34]) == 2832
            for i in range(0, 680, 34)
        ),
        "visible token count",
    )
    check(any(s["proposed"] for r in bench for s in r["rounds"]), "no draft proposals")


def stats(values):
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    return {
        "n": n,
        "mean": statistics.mean(values),
        "p50": statistics.median(values),
        "p95": values[math.ceil(n * 0.95) - 1],
        "p99": values[math.ceil(n * 0.99) - 1],
    }


def rate(batch):
    return sum(visible(r) for r in batch) / sum(r["seconds"] for r in batch)


def totals(batch):
    times = [r["times"][: visible(r)] for r in batch if visible(r)]
    count = [
        r["times"][: visible(r)]
        for r in batch
        if r["id"].startswith("count/") and r["id"] != "count/0"
    ]
    duration = sum(r["seconds"] for r in batch)
    result = {
        "visible_tokens": sum(map(visible, batch)),
        "seconds": duration,
        "requests": len(batch),
        "tps": rate(batch),
        "var_tps": rate([r for r in batch if not r["id"].startswith("count/")]),
        "warm_tps": statistics.median((len(t) - 1) / (t[-1] - t[0]) for t in count),
        "rps": len(batch) / duration,
        "first_sample_ms": stats([t[0] * 1000 for t in times]),
        "arrival_ms": stats(
            [(b - a) * 1000 for t in times for a, b in itertools.pairwise(t)]
        ),
    }
    rounds = [s for r in batch for s in r["rounds"]]
    if rounds:
        result.update(
            rounds=len(rounds),
            proposed=sum(s["proposed"] for s in rounds),
            accepted=sum(s["accepted"] for s in rounds),
            draft_ms=stats([s["draft"] * 1000 for s in rounds]),
            verify_ms=stats([s["verify"] * 1000 for s in rounds]),
            round_ms=stats([s["seconds"] * 1000 for s in rounds]),
            hit_ms=stats(
                [
                    s["verify"] * 1000
                    for s in rounds
                    if s["proposed"] and s["accepted"] == s["proposed"]
                ]
            ),
            reject_ms=stats(
                [s["verify"] * 1000 for s in rounds if s["accepted"] < s["proposed"]]
            ),
        )
    return result


def paired(values):
    check(len(values) == 20, "need twenty legs")
    pairs = []
    for i in range(0, len(values), 4):
        a, b, c, d = values[i : i + 4]
        pairs.append([statistics.mean((a, d)), statistics.mean((b, c))])
    differences = [trial - serial for serial, trial in pairs]
    margin = 2.776445 * statistics.stdev(differences) / math.sqrt(5)
    delta = statistics.mean(differences)
    serial, trial = map(statistics.mean, zip(*pairs))
    return {
        "serial": serial,
        "trial": trial,
        "ratio": trial / serial,
        "delta": delta,
        "pairs": pairs,
        "ci95": [delta - margin, delta + margin],
    }


def telemetry(samples, log, name, seconds, binary=None):
    check(
        samples and all(s["other"] == [] for s in samples),
        "missing telemetry or GPU contention",
    )
    processes = {(p[0], p[1]) for s in samples for p in s["procs"]}
    check(
        len(processes) == 1 and all(len(s["procs"]) <= 1 for s in samples),
        "expected one measured process",
    )
    if binary is not None:
        ((_, measured),) = processes
        check(
            Path(measured).resolve(strict=True) == binary.resolve(strict=True),
            "wrong measured executable",
        )
    peak = max(sum(int(p[2]) for p in s["procs"]) for s in samples)
    check(peak > 0, "missing GPU process")
    (device,) = [line for line in log if ", GPU-" in line]
    check(device.startswith("NVIDIA GeForce RTX 4090, GPU-"), "wrong device")
    check(
        [l for l in log if l.startswith("block ")]
        == [f"block {i // 4} leg {i % 4} depth 0" for i in range(20)],
        "incomplete block log",
    )
    starts = [l for l in log if l.endswith(f" {name} starting")]
    check(
        len(starts) == 1 and log[-1].endswith(f" {name} status 0"), "incomplete process"
    )
    start, stop = [datetime.fromisoformat(l.split()[0]) for l in (starts[0], log[-1])]
    times = [datetime.fromisoformat(s["utc"]) for s in samples]
    check(
        start <= times[0] < times[-1] <= stop
        and all(a < b for a, b in itertools.pairwise(times)),
        "invalid telemetry order",
    )
    check(
        all(
            (b - a).total_seconds() < 2 * SAMPLE_PERIOD
            for a, b in itertools.pairwise([start, *times, stop])
        ),
        "missing telemetry interval",
    )
    check(
        (times[-1] - times[0]).total_seconds() >= seconds,
        "telemetry shorter than measured requests",
    )
    return {
        "samples": len(samples),
        "peak_mib": peak,
        "min_free_mib": min(int(s["gpu"].split(",")[0]) for s in samples),
        "cpu_pressure": stats(
            [float(s["cpu"].split("avg10=")[1].split()[0]) for s in samples]
        ),
    }


def audit(raw, requests, trace, bf16, *, binary=None):
    prompts = rows(pinned(requests, REQUESTS))
    traces = rows(pinned(trace, TRACE))
    cpu = json.loads(pinned(bf16, BF16))["results"]
    data = raw.read_bytes()
    samples = raw.with_suffix(".samples").read_bytes()
    log = raw.with_suffix(".log").read_text().splitlines()
    run = rows(data)
    check(
        [r["stage"] for r in run]
        == ["ready"]
        + ["oracle"] * 14
        + ["warmup"] * 9
        + ["calibration"]
        + ["bench"] * 680
        + ["complete"],
        "incomplete or reordered calibration",
    )
    check(
        run[-1] == {"stage": "complete", "requests": 34, "blocks": 5},
        "incomplete pilot",
    )
    load = run[0]
    check(
        load["depth"] == 0
        and load["adaptive"] is True
        and type(load["compact"]) is bool
        and positive(load["load"])
        and positive(load["target_load"])
        and load["target_load"] <= load["load"],
        "wrong adaptive load",
    )
    diagnostics = oracle(run[1:15], traces, cpu)
    warm = run[15:24]
    check(
        [r["depth"] for r in warm] == [1, 2, 3] * 3
        and all(positive(r["serial"]) and positive(r["trial"]) for r in warm),
        "invalid warmup",
    )
    calibration = run[24]
    check(
        len(calibration["costs"]) == 4
        and all(map(positive, calibration["costs"]))
        and calibration["initial"] == 1,
        "invalid calibration",
    )
    bench = run[25:-1]
    validate_legs(bench, prompts)
    report = telemetry(
        rows(samples), log, raw.stem, sum(r["seconds"] for r in bench), binary
    )
    legs = []
    for i in range(0, len(bench), 34):
        batch = bench[i : i + 34]
        leg = totals(batch)
        for name in ("chat", "gsm8k", "count"):
            leg[name] = rate([r for r in batch if r["id"].startswith(name + "/")])
        legs.append(leg)
    keys = ("tps", "chat", "gsm8k", "count", "warm_tps", "var_tps", "seconds", "rps")
    report.update(
        oracle=diagnostics,
        load=load,
        checked=len(bench),
        sha256=sha(data),
        telemetry_sha256=sha(samples),
        depths=dict(Counter(str(s["depth"]) for r in bench for s in r["rounds"])),
        calibration=[calibration],
        per_leg=legs,
        metrics={key: paired([leg[key] for leg in legs]) for key in keys},
        trial=totals([r for r in bench if r["adaptive"]]),
        serial=totals([r for r in bench if not r["adaptive"]]),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "requests", "trace", "bf16", "checked"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.raw, args.requests, args.trace, args.bf16)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.checked.open("x") as out:
        out.write(payload)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("checked", "depths", "oracle", "metrics", "peak_mib")
            },
            sort_keys=True,
        )
    )
