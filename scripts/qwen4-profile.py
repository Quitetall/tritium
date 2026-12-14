#!/usr/bin/env python3
"""Replay the T2 chat pilot or collect one bounded resident phase profile (plan 0061)."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import time

READER = "dfe58ed9b3afbce37ef8252c8c043718c38cba86"
LENGTHS = (16, 128, 512, 2048)
ROOT = Path(__file__).resolve().parents[1]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def pct(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def read_json(path):
    return json.loads(path.read_text())


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def t2(info):
    check(info["architecture"] == "Qwen4-35B-A3B" and info["format"] == "P2 + Q8 + T2"
          and info["embedding_bytes"] == 10880243712 and info["layers"] == 40
          and info["location"]["ple_int8"] is None and info["context_limit"] == 2048
          and set(info["stop_ids"]) == {248044, 248046}, "not the T2 candidate")


def replay(pilot, requests):
    """Use the original JSONL, not the printed aggregate, for every timing."""
    report = read_json(pilot / "pilot.json")
    raw = pilot / "raw.jsonl"
    launch = read_json(pilot / "launch.json")
    check(launch["revision"] == READER and launch["pilot"] == digest(pilot / "bin/qwen4_pilot"),
          "pilot binary or reader changed")
    check(digest(raw) == report["raw_sha256"], "pilot log changed")
    check(digest(requests) == report["requests_sha256"] ==
          "186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14", "prompt set changed")
    ready, *responses = lines(raw)
    info = read_json(pilot / "show.json")
    t2(info)
    check(ready["info"] == info and ready == report["ready"] and ready["device"] == {"Cuda": 0}
          and ready["context"] == 2048 and ready["pre_read"] is None, "wrong pilot or table mode")
    check(len(responses) == 34, "incomplete pilot")
    for req, row in zip(lines(requests), responses, strict=True):
        r = row["result"]
        check(row["event"] == "response" and row["id"] == req["id"]
              and 0 < r["completion_tokens"] <= req["max_new_tokens"]
              and 0 < r["prompt_tokens"] <= 2048 - req["max_new_tokens"]
              and r["text"] and r["finish_reason"] in ("stop", "length")
              and (r["finish_reason"] != "length" or r["completion_tokens"] == req["max_new_tokens"])
              and positive(r["elapsed_seconds"]) and positive(r["first_token_seconds"])
              and positive(row["first_visible_seconds"])
              and r["first_token_seconds"] <= r["elapsed_seconds"]
              and row["first_visible_seconds"] <= r["elapsed_seconds"] + 0.01, row["id"])
    example = responses[0]["result"]["text"]
    for row in responses[:6]:
        r = row["result"]
        check((r["prompt_tokens"], r["completion_tokens"], r["text"], r["finish_reason"]) ==
              (44, 128, example, "length"), "counting drift")

    def stats(rows):
        results = [row["result"] for row in rows]
        seconds = sum(r["elapsed_seconds"] for r in results)
        tokens = sum(r["completion_tokens"] for r in results)
        first = sum(r["first_token_seconds"] for r in results)
        visible = [row["first_visible_seconds"] for row in rows]
        return dict(n=len(rows), tokens=tokens, request_s=seconds, first_token_sum_s=first,
                    output_tok_s=tokens / seconds, visible_median_s=median(visible),
                    visible_p95_s=pct(visible, .95), visible_max_s=max(visible),
                    capped=[row["id"] for row in rows if row["result"]["finish_reason"] == "length"])

    chat = responses[6:26]
    warm = [r["result"] for r in responses[1:6]]
    summary = dict(scope="development: 0060 replay, shared device, no cache flush",
                   local_id=info["local_id"], raw_sha256=digest(raw), requests_sha256=digest(requests),
                   binary_sha256=launch["pilot"], reader=READER,
                   load_s=ready["load_seconds"], inspect_s=ready["inspect_seconds"],
                   request_s=stats(responses)["request_s"], first_visible_s=responses[0]["first_visible_seconds"],
                   warm_post_first_tok_s=median(127 / (r["elapsed_seconds"] - r["first_token_seconds"]) for r in warm),
                   varied=stats(responses[6:]), chat=stats(chat), gsm8k=stats(responses[26:]),
                   short_chat=stats([r for r in chat if r["result"]["prompt_tokens"] < 100]),
                   longer_chat=stats([r for r in chat if r["result"]["prompt_tokens"] >= 100]))
    check(math.isclose(summary["warm_post_first_tok_s"], report["warm_median"]["post_first_tok_s"])
          and math.isclose(summary["varied"]["output_tok_s"], report["varied_tps"]), "reported rate mismatch")
    return summary


def summarize(rows, info, expected_text):
    """Check the complete event sequence before reducing measurements."""
    t2(info)
    events = iter(rows)

    def take(event_type, **fields):
        row = next(events, {})
        check(row.get("event") == event_type and all(row.get(k) == v for k, v in fields.items()),
              f"expected {event_type} {fields.keys()}")
        return row

    start = take("start", info=info)
    check(len(start["prompt"]) == 44, "prompt length")
    loaded = take("loaded", batched=True)
    check(positive(loaded["load_s"]) and positive(loaded["ops"]), "load")
    steps, rates = [], []
    for trial in range(6):
        d = take("decode", trial=trial)
        check(len(d["ids"]) == 128 and len(d["step_us"]) == 127 and all(map(positive, d["step_us"]))
              and positive(d["first_s"]) and positive(d["decode_s"])
              and not set(info["stop_ids"]).intersection(d["ids"]), "decode")
        if trial == 0:
            first = d
            take("text", text=expected_text)
        else:
            check(d["ids"] == first["ids"], "greedy drift")
            rates.append(127 / d["decode_s"])
            steps.extend(d["step_us"])
    sweep = {}
    for length in LENGTHS:
        records = [take("prefill", trial=i, tokens=length) for i in range(4)]
        check(len({r["next"] for r in records}) == 1 and all(positive(r["gather_s"]) and
              positive(r["executor_s"]) for r in records), "prefill")
        sweep[length] = {k: median(r[k] for r in records[1:]) for k in ("gather_s", "executor_s")}
    costs = {"decode": {}, "prefill": {}}
    for trial in range(5):
        for kind, n in [("decode", 1), ("prefill", 256)]:
            event = take("eager", trial=trial, kind=kind, tokens=n)
            parts = event["phases"]
            keys = {p["phase"] for p in parts}
            check(len(keys) == len(parts) and {"Experts", "HyperConnection", "DeltaNetProjection"} <= keys
                  and ("Head" in keys) == (kind == "decode")
                  and (not trial or keys == costs[kind].keys()), "phase coverage")
            check(all(positive(p["ms"]) and positive(p["ops"]) for p in parts)
                  and math.isclose(sum(p["ms"] for p in parts), event["total_ms"], rel_tol=.01), "phase sum")
            if kind == "decode":
                check(sum(p["ops"] for p in parts) == loaded["ops"], "launch count")
            for p in parts:
                item = costs[kind].setdefault(p["phase"], dict(ops=p["ops"], samples_ms=[]))
                check(item["ops"] == p["ops"], "phase count changed")
                item["samples_ms"].append(p["ms"])
    take("complete")
    check(not list(events), "unexpected trailing rows")
    for phases in costs.values():
        for item in phases.values():
            item["median_ms"] = median(item.pop("samples_ms"))
    return dict(scope="development only, eager timings are not graph wall time",
                local_id=info["local_id"], load_s=loaded["load_s"], warm_tok_s=median(rates),
                step_p50_us=median(steps), step_p95_us=pct(steps, .95), prefill=sweep, eager=costs)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=12).strip()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def device():
    state = command("nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits").splitlines()
    check(len(state) == 1, "requires exactly one visible physical device")
    apps = command("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
    return dict(gpu=state[0], processes=apps.splitlines())


def capacity(state):
    free, util = map(int, state["gpu"].split(",")[-2:])
    host = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:"))
    return free >= 20500 and util < 30 and host >= 22 * 1024 ** 2


def compare_locations(original, staged):
    """Changing placement is allowed only for the same bytes and execution policy."""
    t2(staged)
    check(staged["local_id"] != original["local_id"], "expected a distinct storage location")
    check({k: v for k, v in staged.items() if k not in ("local_id", "location")} ==
          {k: v for k, v in original.items() if k not in ("local_id", "location")}, "model mismatch")
    check(staged["location"]["source"] == original["location"]["source"], "source mismatch")
    src, dst = (Path(m["location"]["path"]) for m in (original, staged))
    check((src / "ple-t2.safetensors").samefile(dst / "ple-t2.safetensors"), "table mismatch")
    hashes = {}
    for name in ["tritium-ternary.json", "preserved.safetensors", *(f"layer-{i:02d}.safetensors" for i in range(40))]:
        hashes[name] = digest(src / name)
        check(hashes[name] == digest(dst / name), f"changed staged file {name}")
    return hashes


def collect(args, baseline):
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "0", "set CUDA_VISIBLE_DEVICES=0")
    info = read_json(args.pilot / "show.json")
    before = device()
    check(capacity(before), "device busy or insufficient memory; leave active clients alone")
    hashes = None
    if args.staged_info:
        staged = read_json(args.staged_info)
        hashes = compare_locations(info, staged)
        info = staged
        before = device()
        check(capacity(before), "device became busy during storage verification")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    cmd = [str(args.binary.resolve(strict=True)), info["location"]["path"], info["local_id"]]
    record = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  kernel=platform.release(), host=platform.node(), before=before, argv=cmd,
                  revision=command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                  changes=command("git", "-C", str(ROOT), "status", "--porcelain"),
                  binary_sha256=digest(args.binary), pilot_reader=READER,
                  staged_sha256=hashes, checkpoint_preread=hashes is not None,
                  probe_sha256=digest(ROOT / "crates/tritium-ai/examples/qwen4_profile.rs"),
                  script_sha256=digest(Path(__file__)), baseline=baseline, rayon=os.getenv("RAYON_NUM_THREADS"))
    write(root / "run.json", record)
    raw = root / "events.jsonl"
    tick = time.monotonic()
    with raw.open("xb") as out, (root / "stderr.log").open("xb") as err, (root / "samples.jsonl").open("x") as samples:
        with subprocess.Popen(cmd, stdout=out, stderr=err) as proc:
            try:
                while proc.poll() is None:
                    elapsed = time.monotonic() - tick
                    if elapsed > 1050:
                        raise TimeoutError("resident profile timed out")
                    try:
                        hwm = next(int(s.split()[1]) for s in Path(f"/proc/{proc.pid}/status").read_text().splitlines()
                                   if s.startswith("VmHWM:"))
                    except (FileNotFoundError, ProcessLookupError, StopIteration):
                        hwm = None
                    print(json.dumps(dict(wall_s=elapsed, pid=proc.pid, rss_hwm_kib=hwm, **device())),
                          file=samples, flush=True)
                    time.sleep(1)
                check(proc.returncode == 0, f"profile failed; see {err.name}")
            finally:
                if proc.poll() is None:
                    proc.kill()
    check(digest(args.binary) == record["binary_sha256"] and baseline == replay(args.pilot, args.requests),
          "binary or baseline changed")
    expected = lines(args.pilot / "raw.jsonl")[1]["result"]["text"]
    result = summarize(lines(raw), info, expected)
    result.update(after=device(), run_sha256=digest(root / "run.json"), raw_sha256=digest(raw),
                  samples_sha256=digest(root / "samples.jsonl"))
    write(root / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--staged-info", type=Path, help="verify and pre-read a staged copy (tritium show JSON)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.staged_info and not args.binary:
        parser.error("--staged-info requires --binary")
    baseline = replay(args.pilot, args.requests)
    if args.binary:
        result = collect(args, baseline)
    else:
        result = baseline
        write(args.out, baseline)
    print(json.dumps(result, indent=2, allow_nan=False))
