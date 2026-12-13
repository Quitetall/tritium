#!/usr/bin/env python3
"""Plan 0060: bounded, local, non-qualifying Qwen4 inference pilot."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_bench as qb

ROOT = Path(__file__).resolve().parents[1]
CHAT = ROOT / "scripts/data/qwen4-chat-sanity.jsonl"
PILOT = "tritium.qwen4-foundation-pilot.v1"
PROMPT = "Count from 1 to 200 in decimal, one number per line. No other text."
DIGESTS = {
    "chat": "7f1b438e25d9cb614bd3fc642d7c275da7e939d3105a5cffb90aa5c437c746e0",
    "gsm8k": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
PLE_BLAKE3 = "aeb37f8e59eecd37f77e4cc7268d60376eea602a476b5bd105e679f6e510af7e"
MANIFESTS = {
    "3ac4de7fbcae1fe26431ff55bc0c4e1decfd38d365fe210bb8d96153e80b48b8": "P2 + Q8",
    "85c92060939d393c5921bd8db9317a37af6f8697cc289d0b179e39482e46c85c": "P2",
}
ASSETS = {
    "ple-int8.json": "9ce8aa9b2fcce6c53b08001d783565e5f3c1661bd997688deb4492272ad87109",
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
}


def tasks(data):
    for name, path in (("gsm8k", data / "gsm8k/test.parquet"), ("chat", CHAT)):
        if qb.sha256_file(path) != DIGESTS[name]:
            raise ValueError(f"{name} differs from pilot v1")
    rows = [dict(id=f"count/{i}", messages=[dict(role="user", content=PROMPT)],
                 max_new_tokens=128) for i in range(6)]
    rows.extend(qb.chat_tasks(CHAT))
    rows.extend(qb.gsm8k_tasks(data, limit=8, max_new_tokens=512))
    if len(rows) != 34 or len({row["id"] for row in rows}) != 34:
        raise ValueError("unexpected pilot task inventory")
    return rows


def summarize(requests, rows):
    if len(rows) != len(requests):
        raise ValueError("incomplete response inventory")
    scores = {"chat": [], "gsm8k": []}
    repeats = []
    for req, row in zip(requests, rows):
        if row.get("event") != "response" or row["id"] != req["id"]:
            raise ValueError(f"request mismatch at {req['id']}")
        result = row["result"]
        n = result["completion_tokens"]
        elapsed, first = result["elapsed_seconds"], result["first_token_seconds"]
        visible = row["first_visible_seconds"]
        finish = result["finish_reason"]
        if (type(n) is not int or type(result["prompt_tokens"]) is not int
                or not isinstance(result["text"], str) or (n == 0 and result["text"])
                or not 0 <= n <= req["max_new_tokens"]
                or not 0 < result["prompt_tokens"] <= 2048 - req["max_new_tokens"]
                or finish not in ("stop", "length")
                or (finish == "length" and n != req["max_new_tokens"])
                or not math.isfinite(elapsed) or elapsed <= 0
                or (first is None) != (n == 0)
                or (first is not None and not 0 <= first <= elapsed)
                or (visible is None) != (not result["text"])
                or (visible is not None and not 0 <= visible <= elapsed + 0.01)):
            raise ValueError(f"invalid timing, usage or finish at {req['id']}")
        kind = row["id"].split("/")[0]
        if kind == "count":
            if n < 2 or not result["text"] or elapsed <= first:
                raise ValueError("insufficient tokens for throughput")
            signature = (result["text"], n, result["prompt_tokens"], finish)
            if repeats and signature != repeats[0][0]:
                raise ValueError("greedy repeat diverged")
            repeats.append((signature, dict(ttft_s=first, visible_s=visible, elapsed_s=elapsed,
                                             post_first_tok_s=(n - 1) / (elapsed - first))))
        else:
            score = qb.SCORERS[kind](req, dict(output_text=result["text"], finish=finish))
            scores[kind].append(dict(id=req["id"], finish=finish, **score))
    if len(repeats) != 6:
        raise ValueError("expected first request and five warm repeats")
    (text, tokens, prompt_tokens, finish), cold = repeats[0]
    warm = {k: statistics.median(row[k] for _, row in repeats[1:]) for k in cold}
    return dict(first=cold, warm_median=warm, prompt_tokens=prompt_tokens,
                completion_tokens=tokens, finish=finish, tasks={
                    key: dict(correct=sum(bool(s["correct"]) for s in samples),
                              n=len(samples), truncated=sum(s["finish"] == "length" for s in samples),
                              samples=samples) for key, samples in scores.items()})


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=10).strip()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def gpu():
    return command("nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free",
                   "--format=csv,noheader,nounits")


def export_prompts(data, tokenizer_dir, path):
    """Generate an offline HF oracle for the exact developer pilot inventory."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    rows = tasks(data)
    requests = qb.to_generation_requests(tokenizer, rows, reasoning_effort="off")
    with path.open("x") as f:
        for task, request in zip(rows, requests, strict=True):
            f.write(json.dumps(dict(request, messages=task["messages"])) + "\n")


def comparison_key(run, ready):
    """Require the same machine, GPU, execution settings and table, not free VRAM."""
    if (run["schema"] != PILOT or run["qualification"] is not False
            or run["dataset_sha256"] != DIGESTS or run["source_metadata_revision"] != REVISION
            or run["pre_read"] is not True or ready["device"] != {"Cuda": 0}
            or ready["context"] != 2048 or ready["event"] != "ready"):
        raise ValueError("not a pre-read development pilot")
    table = ready["pre_read"]
    if (table["bytes"] != 20800466144 or table["blake3"] != PLE_BLAKE3
            or not 0 < table["seconds"] < math.inf):
        raise ValueError("invalid table observation")
    if len(run["gpu_csv"].splitlines()) != 1:
        raise ValueError("pilot comparison requires one physical GPU")
    return (run["revision"], run["binary_sha256"], run["machine"], run["kernel"],
            run["cuda_visible"], run["rayon"], run["gpu_csv"].rsplit(",", 1)[0], table["blake3"])


def replay(directory, requests):
    """Recompute results from raw rows, checking the original summary bindings."""
    report = json.loads((directory / "summary.json").read_text())
    for name, suffix in (("run", "json"), ("requests", "jsonl"), ("raw", "jsonl")):
        if report[name + "_sha256"] != qb.sha256_file(directory / f"{name}.{suffix}"):
            raise ValueError(f"changed pilot input or output: {name}")
    run = json.loads((directory / "run.json").read_text())
    ready, *responses = [json.loads(line) for line in (directory / "raw.jsonl").read_text().splitlines()]
    key = comparison_key(run, ready)
    info = ready["info"]
    if run["argv"][2] != info["location"]["ple_int8"]:
        raise ValueError("recorded table location mismatch")
    assets = {Path(path).name: digest for path, digest in run["asset_sha256"].items()}
    if MANIFESTS.get(assets.pop("tritium-ternary.json")) != info["format"] or assets != ASSETS:
        raise ValueError("pilot asset or profile mismatch")
    expected = [{k: row[k] for k in ("id", "messages", "max_new_tokens")} for row in requests]
    if [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()] != expected:
        raise ValueError("pilot prompts differ")
    result = summarize(requests, responses)
    if (report["ready"] != ready or report["qualification"] is not False
            or report["schema"] != PILOT or any(report[k] != v for k, v in result.items())):
        raise ValueError("summary disagrees with replay")
    return key, report, responses


def compare(directories, data):
    requests = tasks(data)
    records = [replay(path, requests) for path in directories]
    if records[0][0] != records[1][0]:
        raise ValueError("mismatched binary, source, machine, GPU, settings or table")
    tables = {r["ready"]["info"]["location"]["ple_int8"] for _, r, _ in records}
    if len(tables) != 1:
        raise ValueError("mismatched table location")
    if [row["result"]["prompt_tokens"] for row in records[0][2]] != [
            row["result"]["prompt_tokens"] for row in records[1][2]]:
        raise ValueError("prompt token counts differ")
    output = {}
    for _, report, responses in records:
        ready = report["ready"]
        profile = ready["info"]["format"]
        if profile in output:
            raise ValueError("expected both P2 and P2 + Q8")
        # Include end-of-sequence checks and all real requests, even truncated ones.
        actual = [r["result"] for r in responses[6:]]
        generation_time = sum(r["elapsed_seconds"] for r in actual)
        output[profile] = {
            "load_s": ready["load_seconds"], "table_pass_s": ready["pre_read"]["seconds"],
            "start_to_visible_s": ready["inspect_seconds"] + ready["load_seconds"]
                + ready["pre_read"]["seconds"] + report["first"]["visible_s"],
            "warm_repeat": report["warm_median"],
            "task_output_tokens_per_request_second": sum(r["completion_tokens"] for r in actual) / generation_time,
            "task_request_seconds": generation_time,
            "gpu_mib_sampled_peak": report["process_gpu_mib_sampled_peak"],
            "rss_kib_sampled_hwm": report["process_rss_kib_sampled_hwm"],
            "tasks": {k: {field: score[field] for field in ("correct", "n", "truncated")}
                      for k, score in report["tasks"].items()},
        }
    return {"schema": PILOT, "qualification": False, "profiles": output}


def run(args):
    requests = tasks(args.data)
    paths = [args.binary.resolve(), args.checkpoint.resolve(), args.ple_int8.resolve()]
    binary, checkpoint, table = paths
    source = Path(json.loads((checkpoint / "tritium-ternary.json").read_text())["source"]).resolve()
    assets = [checkpoint / "tritium-ternary.json", table / "ple-int8.json",
              source / "config.json", source / "generation_config.json",
              *(source / "tokenizer-compat" / name for name in
                ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"))]
    metadata = source / ".cache/huggingface/download"
    revisions = [p.read_text().splitlines()[0] for p in sorted(metadata.glob("model-*.safetensors.metadata"))]
    if revisions != [REVISION] * 33:
        raise ValueError("expected original Qwen4 source revision metadata for 33 shards")
    if command("git", "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("run from a clean checkout")
    out = args.out
    inputs = {str(p): qb.sha256_file(p) for p in assets}
    profile = MANIFESTS.get(inputs[str(assets[0])])
    if not profile or any(inputs[str(p)] != ASSETS[p.name] for p in assets[1:]):
        raise ValueError("checkpoint manifest or source assets differ from pilot v1")
    out.mkdir(parents=True, exist_ok=False)
    run_info = dict(schema=PILOT, qualification=False, pre_read=args.pre_read, started=datetime.datetime.now(
        datetime.timezone.utc).isoformat(), revision=command("git", "rev-parse", "HEAD"),
        source_metadata_revision=REVISION, binary_sha256=qb.sha256_file(binary),
        machine=platform.node(), kernel=platform.release(), gpu_csv=gpu(),
        asset_sha256=inputs, dataset_sha256=DIGESTS, argv=list(map(str, paths)),
        rayon=os.environ.get("RAYON_NUM_THREADS"), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    write(out / "run.json", run_info)
    with (out / "requests.jsonl").open("x") as f:
        for task in requests:
            f.write(json.dumps({k: task[k] for k in ("id", "messages", "max_new_tokens")}) + "\n")
    print(f"{out}: loading {checkpoint.name}", flush=True)
    peak_gpu = peak_rss = None
    start = time.monotonic()
    with (out / "requests.jsonl").open() as stdin, (out / "raw.jsonl").open("x") as stdout, (
            out / "stderr.log").open("x") as stderr, (out / "memory.csv").open("x") as samples:
        samples.write("elapsed_s,process_gpu_mib\n")
        env = os.environ.copy()
        env.pop("TRITIUM_PILOT_PRE_READ", None)
        if args.pre_read:
            env["TRITIUM_PILOT_PRE_READ"] = PLE_BLAKE3
        child = subprocess.Popen(paths, stdin=stdin, stdout=stdout, stderr=stderr, env=env)
        try:
            while child.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= 540:
                    write(out / "timeout.json", dict(qualification=False, elapsed_s=elapsed,
                                                     process_rss_kib_sampled_hwm=peak_rss,
                                                     process_gpu_mib_sampled_peak=peak_gpu))
                    raise TimeoutError("pilot exceeded 540 seconds")
                try:
                    for line in Path(f"/proc/{child.pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            peak_rss = max(peak_rss or 0, int(line.split()[1]))
                except FileNotFoundError:
                    pass
                snapshot = command("nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits")
                for line in snapshot.splitlines():
                    pid, mib = line.split(",", 1)
                    if pid.strip() == str(child.pid) and mib.strip().isdigit():
                        peak_gpu = max(peak_gpu or 0, int(mib))
                        samples.write(f"{elapsed:.3f},{int(mib)}\n")
                        samples.flush()
                time.sleep(0.5)
            if child.returncode:
                raise RuntimeError(f"probe exited {child.returncode}; see {out / 'stderr.log'}")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
    if {str(p): qb.sha256_file(p) for p in assets} != inputs:
        raise ValueError("asset identity changed during run")
    ready, *responses = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    info = ready["info"]
    if bool(ready.get("pre_read")) != args.pre_read:
        raise ValueError("unexpected table cache regime")
    if args.pre_read:
        comparison_key(run_info, ready)
    if (ready["event"] != "ready" or ready["device"] != {"Cuda": 0} or ready["context"] != 2048
            or info["format"] != profile
            or info["location"] != dict(path=str(checkpoint), source=str(source), ple_int8=str(table))
            or set(info["stop_ids"]) != set(qb.STOP_IDS)):
        raise ValueError("probe did not load the requested model profile")
    report = summarize(requests, responses)
    report.update(schema=PILOT, qualification=False, ready=ready, process_gpu_mib_sampled_peak=peak_gpu,
                  process_rss_kib_sampled_hwm=peak_rss, requests_sha256=qb.sha256_file(out / "requests.jsonl"),
                  raw_sha256=qb.sha256_file(out / "raw.jsonl"), run_sha256=qb.sha256_file(out / "run.json"))
    write(out / "summary.json", report)
    print(json.dumps({k: report[k] for k in ("first", "warm_median", "completion_tokens")}))
    for name, scores in report["tasks"].items():
        print(f"{name}: {scores['correct']}/{scores['n']} ({scores['truncated']} truncated)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=qb.DATA_DIR)
    if sys.argv[1:2] == ["compare"]:
        parser.add_argument("directories", type=Path, nargs=2)
        parser.add_argument("--out", type=Path)
        args = parser.parse_args(sys.argv[2:])
        comparison = compare(args.directories, args.data)
        if args.out:
            write(args.out, comparison)
        print(json.dumps(comparison, indent=2, allow_nan=False))
        sys.exit(0)
    if sys.argv[1:2] == ["prompts"]:
        parser.add_argument("--tokenizer", type=Path, default=qb.TOKENIZER_DIR)
        parser.add_argument("--out", required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        export_prompts(args.data, args.tokenizer, args.out)
        sys.exit(0)
    for option in ("binary", "checkpoint", "ple-int8", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--pre-read", action="store_true", help="time an explicit table pass before inference")
    run(parser.parse_args())
