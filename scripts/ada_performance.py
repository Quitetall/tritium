"""Local RTX 4090 development measurements. See benches/oxide-parity/performance.md."""

import argparse
import itertools
import json
import math
import os
import re
import statistics as stats
import subprocess as sp
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

BLUT_DEVELOPMENT = False
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benches/oxide-parity/qwen4"))

import paired as q

BITNET = "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"
LOGITS = "5d30a2ddb3e811e8e8c2687171201fc754ba11b2131b054b15e0df41738e7722"
TOKENS = "ab5cf2532b451d1befc0633531e8e4953591fba5e5172fba4229ea333ccfa1cd"
ABBA = ("A", "B", "B", "A") * 5
check = q.require


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)


def cpu():
    data = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(data), data[3]


def observe(prev, group=None):
    other = []
    ours = []
    for pid, name, mem in q.query("compute-apps", "pid,name,used_gpu_memory"):
        if Path(name).name == "kwin_wayland":
            continue
        try:
            own = group is not None and os.getpgid(int(pid)) == group
        except ProcessLookupError:
            own = False
        # Process names can contain a full command line. Store only PID and memory.
        (ours if own else other).append([int(pid), int(mem)])
    fields = "memory.free,utilization.gpu,utilization.encoder,utilization.decoder,power.draw,temperature.gpu,clocks.sm"
    (vals,) = q.query("gpu", fields)
    free, util, enc, dec, power, temp, clock = map(float, vals)
    check(all(math.isfinite(float(x)) for x in vals), "invalid device telemetry")
    services = sp.check_output(
        [
            "systemctl",
            "--user",
            "list-units",
            "--state=active,activating,deactivating",
            "--type=service",
            "--no-legend",
            "--plain",
            "--no-pager",
            "*lamquant*",
            "*blut*",
        ],
        text=True,
        timeout=8,
    )
    stress = sp.run(
        ["pgrep", "-x", "stress-ng|stress-ng-cpu"],
        check=False,
        capture_output=True,
        timeout=4,
    )
    check(stress.returncode in (0, 1), "cannot inspect stress jobs")

    def pressure(k):
        return float(Path("/proc/pressure", k).read_text().split()[1].split("=")[1])

    avail = (
        int(
            next(
                l
                for l in Path("/proc/meminfo").read_text().splitlines()
                if l.startswith("MemAvailable:")
            ).split()[1]
        )
        // 1024
    )
    raw_services = [s.split()[0] for s in services.splitlines() if s.strip()]
    blockers = raw_services
    classification = {}
    if BLUT_DEVELOPMENT:
        from blut_admission import development_services

        blockers, classification = development_services(raw_services)
    tick = cpu()
    idle = 100 * (tick[1] - prev[1]) / max(1, tick[0] - prev[0])
    return tick, {
        "at": time.time(),
        "free": free,
        "util": util,
        "enc": enc,
        "dec": dec,
        "watts": power,
        "temp": temp,
        "mhz": clock,
        "host": avail,
        "load": os.getloadavg()[0],
        "idle": idle,
        "psi": pressure("cpu"),
        "io": pressure("io"),
        "other": other,
        "ours": ours,
        "services": blockers,
        "raw_services": raw_services,
        "service_classification": classification,
        "blut_development": BLUT_DEVELOPMENT,
        "stress": stress.returncode == 0,
    }


def allowed(s, mode, live=False):
    if any(isinstance(v, float) and not math.isfinite(v) for v in s.values()):
        return False
    bit = mode == "bitnet"
    if s["other"] or s["enc"] or s["dec"] or s["stress"]:
        return False
    if not bit and s["services"]:
        return False
    if live:
        return (
            s["free"] >= 1500
            and s["host"] >= (7800 if bit else 9800)
            and s["temp"] < 72
            and s["load"] <= 120
            and sum(m for _, m in s["ours"]) <= 19800
        )
    if (
        s["ours"]
        or s["util"] >= 20
        or s["temp"] >= 60
        or s["watts"] >= 137
        or s["io"] >= 55
    ):
        return False
    if bit:
        return s["host"] > 7800 and s["free"] >= 8000 and s["load"] < 70
    return (
        s["host"] > 21504
        and s["free"] >= (22000 if mode == "serial" else 22450)
        and s["load"] < 10
        and s["idle"] >= 85
        and s["psi"] < (2.5 if mode == "calibration" else 10)
    )


def admit(mode, path, lock):
    prev = cpu()
    start = None
    with path.open("x") as f:
        for _ in range(100):
            time.sleep(1 if mode == "bitnet" else 2)
            prev, s = observe(prev)
            print(json.dumps(s), file=f, flush=True)
            check(
                not (lock.parent / "stop-after-check").exists() and allowed(s, mode),
                f"busy at admission, see {path}",
            )
            if start is None:
                start = time.monotonic()
            if _ >= 4 and (
                mode == "bitnet" or (_ >= 9 and time.monotonic() - start >= 120)
            ):
                return prev
    raise RuntimeError("no quiet interval")


def monitor(folder, cmd, env, mode, lock, stdin=None):
    folder.mkdir()
    settings = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("TRITIUM_", "CUDA_", "GGML_"))
    }
    settings.update(
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    settings.update(env)
    args = list(map(str, cmd))
    pin = q.sha(Path(cmd[0]))
    prev = admit(mode, folder / "before.jsonl", lock)
    check(q.sha(Path(cmd[0])) == pin, "binary drift")
    write(
        folder / "command.json",
        {"argv": args, "env": env, "sha256": pin, "start": time.time()},
    )
    start = time.monotonic()
    with (
        (folder / "stdout").open("xb") as out,
        (folder / "stderr").open("xb") as err,
        (folder / "samples.jsonl").open("x") as stream,
    ):
        p = sp.Popen(
            args,
            env=settings,
            stdin=stdin or sp.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            while p.poll() is None:
                prev, s = observe(prev, p.pid)
                print(json.dumps(s), file=stream, flush=True)
                check(
                    allowed(s, mode, True)
                    and not (lock.parent / "stop-after-check").exists(),
                    "interference or pressure",
                )
                check(
                    time.monotonic() - start < (2550 if mode == "calibration" else 420),
                    "timeout",
                )
                time.sleep(0.39)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=6)
            write(
                folder / "exit.json",
                {
                    "status": p.returncode,
                    "elapsed": time.monotonic() - start,
                    "pid": p.pid,
                    "finish": time.time(),
                },
            )
    check(p.returncode == 0, "process failed")
    return verify_folder(folder, mode)


def telemetry(samples, mode, elapsed):
    check(
        len(samples) >= 2 and all(allowed(s, mode, True) for s in samples),
        "invalid samples",
    )
    times = [s["at"] for s in samples]
    check(
        all(0 < b - a < 1.5 for a, b in itertools.pairwise(times))
        and abs(times[-1] - times[0] - elapsed) < 1.5,
        "telemetry gap",
    )
    peak = max(sum(m for _, m in s["ours"]) for s in samples)
    check(peak > 0, "missing device process")
    return {
        "samples": len(samples),
        "peak_mib": peak,
        "peak_temp": max(s["temp"] for s in samples),
        "mean_board_w": stats.mean(s["watts"] for s in samples),
        "min_clock_mhz": min(s["mhz"] for s in samples),
    }


def bit_metrics(rows, log, digest, refresh=False):
    check(digest == LOGITS and len(rows) == 7, "teacher or repeat mismatch")
    for marker in (
        "Oxide BitNet decode graph and greedy argmax active",
        "Oxide five-trit projections active",
        "Oxide BitNet prefill active",
        "Oxide bounded FP16 greedy head active",
        "head: Cascade",
    ):
        check(marker in log, "wrong dispatch: " + marker)
    hit = re.findall("^decode cache hit (.+)$", log, re.MULTILINE)
    winner = re.findall("^decode winner (.+)$", log, re.MULTILINE)
    check(
        len(hit) == int(not refresh)
        and len(winner) == int(refresh)
        and "decode cache write failed" not in log,
        "wrong tuning mode",
    )
    (setup,) = re.findall(
        r"^BitNet GGUF read_us=(\d+) runner_setup_us=(\d+)$", log, re.MULTILINE
    )
    times = []
    for i, r in enumerate(rows):
        check(
            (r["rep"], r["prompt"], r["chain"], r["first_divergence"])
            == (i, 6, 64, 109),
            "wrong workload",
        )
        check(
            len(r["tokens"]) == 256 and q.canonical_hash(r["tokens"]) == TOKENS,
            "token drift",
        )
        a, b = r["prefill_us"], r["decode_us"]
        check(
            type(a) is int
            and type(b) is int
            and min(a, b) > 0
            and abs(b * r["decode_tps"] / 255e6 - 1) < 1e-5,
            "timing",
        )
        times.append(256e6 / (a + b))
    return {
        "warmup": times[0],
        "warm": times[1:],
        "median": stats.median(times[1:]),
        "prefill_us": stats.median(r["prefill_us"] for r in rows[1:]),
        "decode_tps": stats.median(r["decode_tps"] for r in rows[1:]),
        "read_us": int(setup[0]),
        "setup_us": int(setup[1]),
        "schedule": (hit or winner)[0],
    }


def bit_summary(legs):
    check(
        len(legs) == 6 and len({r["schedule"] for r in legs}) == 1,
        "missing or changed schedule",
    )
    rates = [r["median"] for r in legs[1:]]
    return {
        "process_medians": rates,
        "minimum": min(rates),
        "target": 800,
        "met": min(rates) >= 800,
    }


def long_windows(rows):
    data = [{k: v for k, v in r.items() if k != "decode_tps"} for r in rows]
    check(
        q.canonical_hash(data)
        == "d96150b9b4e0931197d4d371d149dbe57369e6705795f09a6257d3591d5432a6",
        "long token drift",
    )
    windows = {}
    for r in rows:
        if "end" in r:
            rate = r["decode_tps"]
            check(math.isfinite(rate) and rate > 0, "long timing")
            windows.setdefault(str(r["end"]), []).append(rate)
    check(
        len(windows) == 4 and all(len(v) == 7 for v in windows.values()),
        "missing window",
    )
    return {k: stats.median(v[1:]) for k, v in windows.items()}


def controls(args, schedule):
    for mode in ("long", "audit"):
        folder = args.output / mode
        env = {
            "XDG_CACHE_HOME": str(args.output / "cache"),
            "RAYON_NUM_THREADS": "2",
            "TRITIUM_GENERATE_CHUNK": "64" if mode == "long" else "1",
            "TRITIUM_DECODE_TUNE": "load" if mode == "long" else "off",
        }
        env["TRITIUM_LONG_DECODE" if mode == "long" else "TRITIUM_AUDIT_HEAD"] = "1"
        monitor(folder, [args.binary, args.model], env, "bitnet", args.lock)
    return check_controls(args.output, schedule)


def check_controls(root, schedule):
    result = {}
    for mode in ("long", "audit"):
        folder = root / mode
        log = (folder / "stderr").read_text()
        rows = q.rows(folder / "stdout")
        check(
            "Oxide bounded FP16 greedy head active" in log and "head: Cascade" in log,
            "unexpected head",
        )
        if mode == "long":
            check(
                re.findall("^decode cache hit (.+)$", log, re.MULTILINE) == [schedule],
                "long cache",
            )
            result["windows"] = long_windows(rows)
        else:
            check(
                len(rows) == 7
                and all(
                    r["rep"] == i
                    and r["chain"] == 1
                    and r["prompt"] == 6
                    and q.canonical_hash(r["tokens"]) == TOKENS
                    for i, r in enumerate(rows)
                ),
                "audit output",
            )
            text = sp.check_output(
                [
                    sys.executable,
                    "-B",
                    ROOT / "benches/oxide-parity/decode/audit_head.py",
                    folder / "stderr",
                    folder / "stdout",
                ],
                text=True,
                timeout=45,
            )
            check("cascade decisions 1785" in text, "incomplete head decisions")
            result["audit"] = text
    return result


def verify_folder(folder, mode):
    before = q.rows(folder / "before.jsonl")
    check(
        len(before) >= (5 if mode == "bitnet" else 10)
        and all(allowed(s, mode) for s in before),
        "admission",
    )
    check(
        all(0 < b["at"] - a["at"] < 4 for a, b in itertools.pairwise(before)),
        "missing admission samples",
    )
    if mode != "bitnet":
        check(before[-1]["at"] - before[0]["at"] >= 120, "short admission")
    command = json.loads((folder / "command.json").read_bytes())
    end = json.loads((folder / "exit.json").read_bytes())
    check(
        end["status"] == 0
        and 0 < end["elapsed"] < (2550 if mode == "calibration" else 420),
        "incomplete process",
    )
    samples = q.rows(folder / "samples.jsonl")
    stats0 = telemetry(samples, mode, end["elapsed"])
    check(
        0 <= command["start"] - before[-1]["at"] < 2
        and 0 <= samples[0]["at"] - command["start"] < 1.5
        and 0 <= end["finish"] - samples[-1]["at"] < 1.5,
        "sample coverage",
    )
    check(
        all(pid == end["pid"] for s in samples for pid, _ in s["ours"]),
        "unexpected compute PID",
    )
    return stats0


def replay(root):
    check(not (root / "excluded.json").exists(), "excluded run")
    summary = json.loads((root / "summary.json").read_bytes())
    check(not any(p.is_symlink() for p in root.rglob("*")), "linked evidence")
    paths = {
        str(p.relative_to(root)): q.sha(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "summary.json"
    }
    check(paths == summary["files"], "changed or missing evidence")
    inputs = json.loads((root / "inputs.json").read_bytes())
    check(
        inputs["device"][0] == "NVIDIA GeForce RTX 4090"
        and inputs["device"][2] == "8.9",
        "wrong GPU",
    )
    check(
        not inputs.get("blut_development") or BLUT_DEVELOPMENT,
        "development evidence requires explicit replay mode",
    )
    if inputs["mode"] == "bitnet":
        check(inputs["model"] == BITNET, "different model")
        legs = []
        for i in range(6):
            folder = root / str(i)
            trace = verify_folder(folder, "bitnet")
            command = json.loads((folder / "command.json").read_bytes())
            check(
                command["sha256"] == inputs["binary"]
                and command["env"].get("TRITIUM_DECODE_TUNE")
                == ("refresh" if not i else None),
                "binary or tuning drift",
            )
            actual = json.loads((folder / "result.json").read_bytes())
            metrics = bit_metrics(
                q.rows(folder / "stdout"),
                (folder / "stderr").read_text(),
                actual["teacher"],
                not i,
            )
            check(
                trace == actual["telemetry"] and metrics == actual["metrics"],
                "wrong BitNet result",
            )
            legs.append(metrics)
        check(
            bit_summary(legs) == summary["report"]["sustained"],
            "changed sustained verdict",
        )
        for name in ("audit", "long"):
            verify_folder(root / name, "bitnet")
        check(
            check_controls(root, legs[0]["schedule"]) == summary["report"]["controls"],
            "wrong bitnet control",
        )
    else:
        check(inputs["mode"] == "qwen4", "unknown mode")
        verify_folder(root / "calibration", "calibration")
        checked = json.loads((root / "calibration/checked.json").read_bytes())
        check(
            checked["checked"] == 680
            and checked["sha256"] == q.sha(root / "calibration/p2auto.jsonl")
            and checked["telemetry_sha256"]
            == q.sha(root / "calibration/p2auto.samples"),
            "changed calibration",
        )
        calibration_gate(checked)
        check(
            json.loads((root / "calibration/command.json").read_bytes())["sha256"]
            == inputs["native"],
            "native drift",
        )
        frozen = root / "reference.jsonl"
        check(q.sha(frozen) == q.REFERENCE, "wrong reference")
        reference = q.rows(frozen)[1:]
        for baseline in ("historical", "serial"):
            legs = []
            for i, role in enumerate(ABBA):
                arm = baseline if role == "A" else "adaptive"
                folder = root / f"{baseline}-{i:02}"
                trace = verify_folder(folder, arm)
                command = json.loads((folder / "command.json").read_bytes())
                check(
                    command["sha256"]
                    == (q.BASELINE if arm == "historical" else inputs["binary"]),
                    "binary drift",
                )
                actual = json.loads((folder / "result.json").read_bytes())
                metrics = qwen_leg(
                    q.rows(folder / "stdout"),
                    (folder / "stderr").read_text(),
                    reference,
                    json.loads((root / "expected.json").read_bytes()),
                    arm,
                )
                check(
                    metrics == actual["metrics"] and trace == actual["telemetry"],
                    "wrong Qwen leg",
                )
                legs.append(metrics)
            check(
                qwen_summary(legs, baseline) == summary["report"][baseline],
                "wrong paired verdict",
            )
    return summary["report"]


def bitnet(args):
    check(q.sha(args.model) == BITNET, "wrong I2_S GGUF")
    stamps = {f: q.stamp(f) for f in [args.model, args.binary]}
    legs = []
    for i in range(6):
        folder = args.output / str(i)
        env = {
            "XDG_CACHE_HOME": str(args.output / "cache"),
            "TRITIUM_GENERATE_CHUNK": "64",
            "RAYON_NUM_THREADS": "2",
        }
        if not i:
            env["TRITIUM_DECODE_TUNE"] = "refresh"
        q.verify_unchanged(stamps)
        with tempfile.TemporaryDirectory() as tmp:
            logits = Path(tmp) / "teacher.bin"
            stats0 = monitor(
                folder, [args.binary, args.model, logits], env, "bitnet", args.lock
            )
            check(logits.stat().st_size == 256 * 128256 * 4, "bad logits size")
            digest = q.sha(logits)
        q.verify_unchanged(stamps)
        data = bit_metrics(
            q.rows(folder / "stdout"), (folder / "stderr").read_text(), digest, i == 0
        )
        legs.append(data)
        write(
            folder / "result.json",
            {"metrics": data, "telemetry": stats0, "teacher": digest},
        )
    extra = controls(args, legs[0]["schedule"])
    q.verify_unchanged(stamps)
    return {"sustained": bit_summary(legs), "controls": extra}


def qwen_leg(rows, log, reference, expected, arm):
    ready, *records = rows
    q.verify_ready(ready, expected)
    check(len(records) == 68, "incomplete Qwen4 leg")
    native = "Qwen4 Oxide resident active; uniform expert layers 40/40"
    draft = "Qwen4 Oxide MTP active; packed=true"
    check(
        log.count(native) == int(arm != "historical")
        and log.count(draft) == int(arm == "adaptive"),
        "wrong dispatch",
    )
    check("greedy BF16 screen active" not in log, "unexpected screen")
    if arm == "adaptive":
        (costs,) = re.findall(r"^Qwen4 local MTP seconds=(.+)$", log, re.MULTILINE)
        values = json.loads(costs)
        check(
            len(values) == 4
            and all(
                type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values
            ),
            "local calibration",
        )
    if arm == "historical":
        check("Qwen4 Oxide" not in log, "wrong comparator")
    if arm == "serial":
        check(
            "MTP active" not in log and "Qwen4 local MTP seconds=" not in log,
            "draft in serial",
        )
        lines = re.findall(
            r"^Qwen4 rounds=\[(\d+), 0, 0, 0\] proposed=0 accepted=0 tokens=([0-9a-f]{64})$",
            log,
            re.MULTILINE,
        )
        check(len(lines) == 68 and log.count("Qwen4 rounds=") == 68, "serial trace")
        for (count, _), r in zip(lines, records, strict=True):
            result = r["result"]
            check(
                int(count) + 1
                == result["completion_tokens"] + int(result["finish_reason"] == "stop"),
                "serial count",
            )
        trace = {"tokens": [h for _, h in lines], "proposed": 0, "accepted": 0}
    else:
        trace = q.trace(log, records)
        check(log.count("Qwen4 rounds=") == 68, "extra traces")
    q.verify_tokens(trace["tokens"])

    def metrics(batch):
        rates = q.metrics(batch, reference)
        ttft = []
        for r in batch:
            first = r["result"]["first_token_seconds"]
            check(
                0
                < first
                <= r["first_visible_seconds"]
                <= r["result"]["elapsed_seconds"],
                "token timing",
            )
            ttft.append(first)
        return dict(
            **rates,
            median_ttft=stats.median(ttft),
            median_visible=stats.median(r["first_visible_seconds"] for r in batch),
        )

    return {
        "arm": arm,
        "load": ready["load_seconds"],
        "first": metrics(records[:34]),
        "warm": metrics(records[34:]),
        "mtp": trace,
    }


def qwen_summary(legs, baseline):
    check(
        [r["arm"] for r in legs]
        == [baseline if arm == "A" else "adaptive" for arm in ABBA],
        "wrong order",
    )
    metrics = q.summarize(legs)
    change = all(
        metrics[k]["ci95"][0] > 0 and metrics[k]["change"] > 0.025
        for k in ("mixed", "chat")
    )
    blocks = [
        stats.mean(r["warm"]["mixed"] for r in legs[i + 1 : i + 3])
        for i in range(0, 20, 4)
    ]
    return {
        "metrics": metrics,
        "block_rates": blocks,
        "met": stats.mean(blocks) >= 150,
        "target": 150,
        "paired_improvement": change,
        "baseline": baseline,
    }


def calibration_gate(result):
    def wins(key):
        m = result["metrics"][key]
        return m["ci95"][0] > 0 and m["ratio"] > 1.025

    check(
        wins("tps") and (wins("chat") or wins("gsm8k")),
        "calibration did not clear threshold",
    )


def calibration(args):
    """Produce an audited, content-addressed profile from this exact binary and pack."""
    import shlex

    import blake3
    from qwen4_mtp_audit import BF16, TRACE, audit

    paths = [
        args.native,
        args.draft,
        args.compact,
        args.requests,
        args.trace,
        args.bf16,
        args.prepack / "index.json",
        args.checkpoint / "tritium-ternary.json",
    ]
    pins = {str(p): q.sha(p) for p in paths}
    check(
        pins[str(args.bf16)] == BF16
        and pins[str(args.trace)] == TRACE
        and pins[str(args.requests)] == q.REQUESTS,
        "wrong pilot",
    )
    for path, digest in [
        (args.draft, q.DRAFT),
        (args.compact, q.COMPACT),
        (args.prepack / "index.json", args.prepack.name),
    ]:
        check(
            blake3.blake3().update_mmap(path).hexdigest() == digest,
            "wrong draft or prepack",
        )
    cmd = [
        args.native,
        args.checkpoint,
        args.draft,
        args.compact,
        args.trace,
        args.requests,
        "5",
        "auto",
    ]
    env = {
        "TRITIUM_QWEN4_VERIFY": "1",
        "TRITIUM_QWEN4_PREPACK": str(args.prepack),
        "TRITIUM_QWEN4_PREPACK_OVERLAP": "1",
        "RAYON_NUM_THREADS": "8",
    }
    folder = args.output / "calibration"
    stats0 = monitor(folder, cmd, env, "calibration", args.lock)
    check(all(q.sha(p) == pins[str(p)] for p in paths), "calibration drift")
    record_calibration(folder, cmd)
    raw = folder / "p2auto.jsonl"
    (folder / "stdout").rename(raw)
    command = shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *map(str, cmd)])
    inputs = folder / "inputs.json"
    write(inputs, {"commands": {"p2auto": command}, "sha256": pins})
    result = audit(raw, args.requests, args.trace, args.bf16, binary=args.native)
    checked = folder / "checked.json"
    write(checked, result)

    calibration_gate(result)
    dest = folder / "profile"
    dest.mkdir()
    sp.run(
        [
            sys.executable,
            "-B",
            ROOT / "scripts/qwen4-mtp-profile.py",
            raw,
            checked,
            args.requests,
            args.prepack,
            args.draft,
            dest,
            inputs,
            "--compact",
            args.compact,
        ],
        timeout=320,
        check=True,
    )
    (profile,) = dest.iterdir()
    return profile, stats0


def freeze(args):
    # Verify model bytes and the remount-aware index before running calibration.
    ready, *_reference = q.rows(args.reference)
    location = ready["info"]["location"]
    root = args.checkpoint
    check(
        root == Path(location["path"]).resolve()
        and {p.name for p in root.iterdir()} == set(q.CHECKPOINT_FILES),
        "wrong checkpoint",
    )
    files = {"checkpoint/" + n: root / n for n in q.CHECKPOINT_FILES}
    files.update(
        {"source/" + n: Path(location["source"]).resolve() / n for n in q.SOURCE_FILES}
    )
    stamps = {
        p: q.stamp(p)
        for p in [
            *files.values(),
            args.requests,
            args.reference,
            args.baseline,
            args.oxide,
            args.native,
            args.prepack / "experts.b3",
            args.prepack / "index.json",
            args.draft,
            args.compact,
            args.trace,
            args.bf16,
        ]
    }
    check(
        q.sha(args.baseline) == q.BASELINE
        and q.sha(args.prepack / "experts.b3") == q.PACK,
        "model control",
    )
    q.check_model(files, q.MODEL)
    q.check_pack(
        json.loads((args.prepack / "index.json").read_bytes()),
        {n: stamps[root / n] for n in q.LAYERS},
    )
    q.verify_unchanged(stamps)
    return stamps


def record_calibration(folder, cmd):
    """Translate the actual device samples into the native audit's wire format."""
    start = json.loads((folder / "command.json").read_bytes())["start"]
    status = json.loads((folder / "exit.json").read_bytes())
    samples = q.rows(folder / "samples.jsonl")

    def iso(t):
        return datetime.fromtimestamp(t, UTC).isoformat()

    with (folder / "p2auto.samples").open("x") as out:
        for s in samples:
            check(
                all(pid == status["pid"] for pid, _ in s["ours"]),
                "unexpected subprocess",
            )
            row = {
                "utc": iso(s["at"]),
                "gpu": ",".join(
                    str(int(s[k])) for k in ("free", "util", "watts", "mhz", "temp")
                ),
                "cpu": f"some avg10={s['psi']}",
                "procs": [[str(pid), str(cmd[0]), str(mem)] for pid, mem in s["ours"]],
                "other": s["other"],
            }
            print(json.dumps(row), file=out)
    with (folder / "p2auto.log").open("x") as log:
        print(", ".join(device()), file=log)
        print(iso(start), "p2auto starting", file=log)
        print((folder / "stderr").read_text(), file=log)
        print(iso(status["finish"]), "p2auto status", status["status"], file=log)


def qwen(args):
    check(
        q.sha(args.requests) == q.REQUESTS and q.sha(args.reference) == q.REFERENCE,
        "unrecognized pilot",
    )
    ready, *reference = q.rows(args.reference)
    check(
        len(reference) == 34
        and [r["id"] for r in reference] == [r["id"] for r in q.rows(args.requests)],
        "pilot order",
    )
    before = freeze(args)
    args.profile, admission = calibration(args)
    q.verify_unchanged(before)
    expected, stamps, identity = q.freeze_inputs(args, ready)
    (args.output / "reference.jsonl").write_bytes(args.reference.read_bytes())
    write(args.output / "expected.json", expected)
    identity.update(calibration=admission, profile=args.profile.name)
    write(args.output / "model.json", identity)
    # Use the same reference, timestamps, two passes and ABBA order as paired.py.
    payload = (args.requests.read_bytes().rstrip() + b"\n") * 2
    reports = {}
    for baseline in ("historical", "serial"):
        legs = []
        for i, role in enumerate(ABBA):
            arm = baseline if role == "A" else "adaptive"
            folder = args.output / f"{baseline}-{i:02}"
            exe = args.baseline if arm == "historical" else args.oxide
            env = {
                "TRITIUM_QWEN4_VERIFY": "1",
                "TRITIUM_QWEN4_PREPACK": str(args.prepack),
                "TRITIUM_QWEN4_PREPACK_OVERLAP": "1",
                "TRITIUM_QWEN4_SCREEN": "0",
                "TRITIUM_QWEN4_TRACE_MTP": "1",
                "RAYON_NUM_THREADS": "8",
            }
            if arm != "serial":
                env["TRITIUM_QWEN4_MTP_PROFILE"] = str(args.profile)
            q.verify_unchanged(stamps)
            with tempfile.TemporaryFile() as f:
                f.write(payload)
                f.seek(0)
                trace = monitor(folder, [exe, args.checkpoint], env, arm, args.lock, f)
            q.verify_unchanged(stamps)
            leg = qwen_leg(
                q.rows(folder / "stdout"),
                (folder / "stderr").read_text(),
                reference,
                expected,
                arm,
            )
            write(folder / "result.json", {"metrics": leg, "telemetry": trace})
            legs.append(leg)
        reports[baseline] = qwen_summary(legs, baseline)
        write(args.output / (baseline + ".json"), reports[baseline])
    return reports


def device():
    (info,) = q.query("gpu", "name,uuid,compute_cap,driver_version")
    check(
        info[0] == "NVIDIA GeForce RTX 4090" and info[2] == "8.9", "expected RTX 4090"
    )
    return info


def images(exe, bundle):
    import blake3

    pins = dict(
        line.split()
        for line in (ROOT / "crates/tritium-cuda-kernels/sm_89.b3")
        .read_text()
        .splitlines()
    )
    data = exe.read_bytes()
    embedded = {}
    for key, digest in pins.items():
        module = (bundle / key / "ptx" / (key + ".ptx")).read_bytes()
        check(blake3.blake3(module).hexdigest() == digest, "image mismatch: " + key)
        if module in data:
            embedded[key] = digest
    required = {
        "deltanet",
        "dflash",
        "general",
        "imma",
        "qwen35_decode",
        "qwen4_moe",
        "salt",
        "salt_mma",
        "semantic",
        "tq",
        "train",
    }
    if exe.name != "qwen4_mtp_native":
        required.add("decode")
    if exe.name != "gemv_decode":
        required.update(("qwen4", "qwen4_resident"))
    check(len(pins) == 17 and required == embedded.keys(), "wrong image set")
    return embedded


def git(*args):
    return sp.check_output(["git", "-C", ROOT, *args], text=True, timeout=20).strip()


def main(args):
    global BLUT_DEVELOPMENT
    BLUT_DEVELOPMENT = getattr(args, "blut_development", False)
    if args.mode == "replay":
        print(json.dumps(replay(args.output), indent=2))
        return
    info = device()
    if args.mode == "probe":
        prev = cpu()
        time.sleep(2)
        _, s = observe(prev)
        print(
            json.dumps(
                {
                    "device": info,
                    "sample": s,
                    "eligible": {
                        m: allowed(s, m)
                        for m in ("bitnet", "serial", "adaptive", "calibration")
                    },
                },
                indent=2,
            )
        )
        return
    check(not git("status", "--porcelain"), "clean checkout required")
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "0",
        "explicit device visibility required",
    )
    check(not args.output.is_relative_to(ROOT), "keep evidence outside the checkout")
    check(args.lock.is_file() and not args.lock.is_symlink(), "shared lock missing")
    exe = args.binary if args.mode == "bitnet" else args.oxide
    check(
        exe.name == ("gemv_decode" if args.mode == "bitnet" else "qwen4_pilot"),
        "wrong executable",
    )
    import fcntl

    with args.lock.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(mode=0o700)
        try:
            pin = {
                "mode": args.mode,
                "blut_development": BLUT_DEVELOPMENT,
                "device": info,
                "revision": git("rev-parse", "HEAD"),
                "tree": git("rev-parse", "HEAD^{tree}"),
                "binary": q.sha(exe),
                "images": images(exe, args.images),
                "command": sys.argv,
                "started": datetime.now(UTC).isoformat(),
            }
            if args.mode == "qwen4":
                check(
                    args.native.name == "qwen4_mtp_native", "native calibration binary"
                )
                pin.update(
                    native_images=images(args.native, args.images),
                    native=q.sha(args.native),
                )
            if args.mode == "bitnet":
                pin["model"] = BITNET
            write(args.output / "inputs.json", pin)
            prev = cpu()
            time.sleep(2)
            _, sample = observe(prev)
            write(args.output / "probe.json", sample)
            check(
                allowed(sample, "bitnet" if args.mode == "bitnet" else "calibration")
                and not (args.lock.parent / "stop-after-check").exists(),
                "busy before model validation",
            )
            report = (bitnet if args.mode == "bitnet" else qwen)(args)
            check(
                device() == info
                and git("rev-parse", "HEAD") == pin["revision"]
                and not git("status", "--porcelain")
                and q.sha(exe) == pin["binary"],
                "input drift",
            )
            files = {
                str(p.relative_to(args.output)): q.sha(p)
                for p in args.output.rglob("*")
                if p.is_file()
            }
            write(
                args.output / "summary.json",
                {"files": files, "report": report, "release_qualified": False},
            )
            print(json.dumps(report, indent=2))
        except BaseException as exc:
            write(args.output / "excluded.json", {"error": str(exc)})
            raise


def absolute(name):
    return Path(name).resolve()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("probe").add_argument("--blut-development", action="store_true")
    replay_cli = sub.add_parser("replay")
    replay_cli.add_argument("output", type=absolute)
    replay_cli.add_argument("--blut-development", action="store_true")
    for mode, opts in [
        ("bitnet", "model binary"),
        (
            "qwen4",
            "baseline oxide native prepack checkpoint requests reference draft compact trace bf16",
        ),
    ]:
        cmd = sub.add_parser(mode)
        cmd.add_argument("--blut-development", action="store_true")
        for k in ("images lock output " + opts).split():
            cmd.add_argument(
                "--" + k, required=True, type=Path if k == "lock" else absolute
            )
    main(cli.parse_args())
