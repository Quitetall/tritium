"""Matched Qwen4 direct serving ABBA: each process runs the frozen pilot twice."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import mean, stdev

REQUESTS = "186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14"
REFERENCE = "d763971db2b981b4f7d61ac67fb3217cd37981b9aa4eaa5b31918fc0933d0e67"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def query(kind, fields):
    p = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            "0",
            f"--query-{kind}={fields}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=6,
    )
    return [line.split(", ") for line in p.stdout.splitlines()]


def sample(pid=None):
    apps = [
        row
        for row in query("compute-apps", "pid,name,used_gpu_memory")
        if Path(row[1]).name != "kwin_wayland"
    ]
    free, util = query("gpu", "memory.free,utilization.gpu")[0]
    return {
        "time": time.time(),
        "free": int(free),
        "util": int(util),
        "other": [r for r in apps if r[0] != str(pid)],
        "ours": sum(int(r[2]) for r in apps if r[0] == str(pid)),
    }


def admit():
    quiet = 0
    for _ in range(60):
        s = sample()
        available = int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        if (
            not s["other"]
            and s["free"] >= 22000
            and s["util"] < 30
            and available > 21 * 1024**2
        ):
            quiet += 1
            if quiet == 5:
                return
        else:
            quiet = 0
        time.sleep(2)
    raise RuntimeError("GPU or host busy; no eviction")


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def metrics(batch, reference):
    require(len(batch) == 34, "incomplete leg")
    for r, ref in zip(batch, reference, strict=True):
        require(r["event"] == "response" and r["id"] == ref["id"], "wrong order")
        for key in ("text", "prompt_tokens", "completion_tokens", "finish_reason"):
            require(r["result"][key] == ref["result"][key], f"{r['id']}: changed {key}")
        duration = r["result"]["elapsed_seconds"]
        require(math.isfinite(duration) and duration > 0, "invalid timing")

    def rate(prefix):
        rr = [r["result"] for r in batch if r["id"].startswith(prefix)]
        return sum(r["completion_tokens"] for r in rr) / sum(
            r["elapsed_seconds"] for r in rr
        )

    return {
        "mixed": rate(""),
        "chat": rate("chat/"),
        "math": rate("gsm8k/"),
        "count": rate("count/"),
        "first_visible": batch[0]["first_visible_seconds"],
    }


def trace(text, responses):
    counts = re.findall(
        r"^Qwen4 rounds=\[(\d+), (\d+), (\d+), (\d+)\] proposed=(\d+) accepted=(\d+) tokens=([a-f0-9]{64})$",
        text,
        re.MULTILINE,
    )
    require(len(counts) == len(responses), "missing MTP trace")
    totals = [0] * 6
    for row, response in zip(counts, responses):
        values = list(map(int, row[:6]))
        serial, one, two, three, proposed, accepted = values
        require(
            accepted <= proposed <= one + 2 * two + 3 * three, "invalid draft counts"
        )
        # The serving API omits the final stop ID from completion_tokens.
        result = response["result"]
        decisions = result["completion_tokens"] + int(result["finish_reason"] == "stop")
        require(
            1 + serial + one + two + three + accepted == decisions,
            "inconsistent token counts",
        )
        totals = [x + y for x, y in zip(totals, values)]
    require(totals[4] > 0, "serial-only fallback")
    return {
        "rounds": totals[:4],
        "proposed": totals[4],
        "accepted": totals[5],
        "tokens": [row[-1] for row in counts],
    }


def run(args, name, trial, reference):
    exe = args.oxide if trial else args.baseline
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        RAYON_NUM_THREADS="8",
        TRITIUM_QWEN4_VERIFY="1",
        TRITIUM_QWEN4_TRACE_MTP="1",
        TRITIUM_QWEN4_MTP_PROFILE=str(args.profile),
        TRITIUM_QWEN4_PREPACK=str(args.prepack),
        TRITIUM_QWEN4_PREPACK_OVERLAP="1",
        TRITIUM_QWEN4_SCREEN=str(int(trial and args.screen)),
    )
    raw = args.output / (name + ".jsonl")
    log = raw.with_suffix(".log")
    admit()
    import tempfile

    with (
        tempfile.TemporaryFile() as f,
        raw.open("xb") as stdout,
        log.open("xb") as stderr,
        raw.with_suffix(".samples").open("x") as telemetry,
    ):
        f.write((args.requests.read_bytes().rstrip() + b"\n") * 2)
        f.seek(0)
        process = subprocess.Popen(
            [exe, args.checkpoint], env=env, stdin=f, stdout=stdout, stderr=stderr
        )
        peak = 0
        try:
            start = time.monotonic()
            while process.poll() is None:
                s = sample(process.pid)
                print(json.dumps(s), file=telemetry, flush=True)
                require(not s["other"], "competing compute; discard this trial")
                require(time.monotonic() - start < 420, "trial timeout")
                peak = max(peak, s["ours"])
                time.sleep(0.75)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    require(process.returncode == 0, f"{name}: failed; inspect {log}")
    text = log.read_text()
    if trial:
        require(
            "Qwen4 Oxide resident active; uniform expert layers 40/40" in text,
            "wrong target",
        )
        require("Qwen4 Oxide MTP active; packed=true" in text, "wrong draft")
    else:
        require("Qwen4 Oxide" not in text, "Oxide on baseline")
    require(
        ("greedy BF16 screen active" in text) == (trial and args.screen), "wrong head"
    )
    ready, *rr = rows(raw)
    require(
        ready["event"] == "ready"
        and ready["device"] == {"Cuda": 0}
        and ready["context"] == 2048
        and ready["info"]["local_id"] == reference[0]["info"]["local_id"],
        "wrong target identity",
    )
    result = {
        "name": name,
        "load": ready["load_seconds"],
        "peak_mib": peak,
        "sha256": sha(raw),
        "first": metrics(rr[:34], reference[1:]),
        "warm": metrics(rr[34:], reference[1:]),
        "mtp": trace(text, rr),
    }
    print(json.dumps(result), flush=True)
    return result


def summarize(legs):
    require(len(legs) == 20, "five complete blocks required")
    summary = {}
    for key in ("mixed", "chat", "math", "count"):
        values = [r["warm"][key] for r in legs]
        a = [mean((values[i], values[i + 3])) for i in range(0, 20, 4)]
        b = [mean(values[i + 1 : i + 3]) for i in range(0, 20, 4)]
        delta = [y - x for x, y in zip(a, b)]
        margin = 2.776445 * stdev(delta) / math.sqrt(5)
        summary[key] = {
            "baseline": mean(a),
            "candidate": mean(b),
            "change": mean(b) / mean(a) - 1,
            "ci95": [mean(delta) - margin, mean(delta) + margin],
        }
    return summary


def main(args):
    require(sha(args.requests) == REQUESTS, "wrong frozen pilot")
    require(sha(args.reference) == REFERENCE, "wrong serial reference")
    require(sha(args.oxide) != sha(args.baseline), "identical binaries")
    reference = rows(args.reference)
    require(
        len(reference) == 35 and reference[0]["event"] == "ready", "incomplete oracle"
    )
    require(
        [r["id"] for r in rows(args.requests)] == [r["id"] for r in reference[1:]],
        "wrong reference",
    )
    (device,) = query("gpu", "name,uuid,driver_version")
    require(device[0] == "NVIDIA GeForce RTX 4090", "expected RTX 4090")
    inputs = {
        k: sha(getattr(args, k))
        for k in ("baseline", "oxide", "profile", "requests", "reference")
    }
    inputs["manifest"] = sha(args.checkpoint / "tritium-ternary.json")
    inputs["prepack_index"] = sha(args.prepack / "index.json")
    args.output.mkdir(mode=0o700)
    with (args.output / "inputs.json").open("x") as f:
        json.dump(
            {"device": device, "screen": args.screen, "sha256": inputs}, f, indent=2
        )
    legs = []
    for i in range(args.blocks):
        for j, trial in enumerate((False, True, True, False)):
            leg = run(args, f"b{i}-l{j}", trial, reference)
            tokens = leg["mtp"]["tokens"]
            require(tokens[:34] == tokens[34:], "warm token drift")
            if legs:
                require(tokens == legs[0]["mtp"]["tokens"], "changed token IDs")
            legs.append(leg)
    report = {"legs": legs}
    if args.blocks == 5:
        report["metrics"] = summarize(legs)
    with (args.output / "results.json").open("x") as f:
        json.dump(report, f, indent=2)
    if args.blocks == 5:
        for k in ("mixed", "chat"):
            r = report["metrics"][k]
            require(
                r["ci95"][0] > 0 and r["change"] > 0.025,
                f"{k} did not clear promotion threshold",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "baseline",
        "oxide",
        "profile",
        "prepack",
        "checkpoint",
        "requests",
        "reference",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--blocks", type=int, choices=(1, 5), default=5)
    p.add_argument("--screen", action="store_true")
    main(p.parse_args())
