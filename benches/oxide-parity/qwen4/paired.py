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


# The December 19 pilot froze the comparator, prompts, responses, and
# a Linux file stamp. A mount change invalidates the stamp even if every
# byte is identical. Authenticate the bytes separately, then require the
# exact current stamp from both executables on every leg.
BASELINE = "403d07bd3c8941e2039fd2e8bb890d0e551e7ed262b3cc65a2fc85beecfe72e0"
MODEL = "1de1ab3451bcdc2efb791bdb0f1c7deb6798f623116af4f2df92d8bac78e1b42"
PACK = "389655816e664097017aedcb06674109ed4bd1be5665406ba36752ce990be650"
LAYOUT = "c66be53379960a02fa0b55ab7ed6fedbed049496f1017eaa5fbcf514c899351c"
TOKENS = "92d88c0bdf9d3fa927f77d61b6decac4e33d6a959815a81e389528cbb07266a8"
DRAFT = "8649b6757d6ec4b390df1f04ae5fdf68111599cda27daceebb31640d7e3858e0"
COMPACT = "1d9b0df2e3a6f1954d3f0c100644c3fc6edb7d0ad880d46c6339ea8c4e0d0d22"
LAYERS = tuple(f"layer-{i:02}.safetensors" for i in range(40))
SOURCE_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/chat_template.jinja",
)
CHECKPOINT_FILES = (
    "tritium-ternary.json",
    "preserved.safetensors",
    "ple-t2.safetensors",
    *LAYERS,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical_hash(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def stamp(path):
    stat = path.stat()
    require(path.is_file(), f"not a regular file: {path.name}")
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_ctime_ns


def local_id(files):
    # Match tritium-ai/src/artifact.rs on Linux. The paths use the resolved
    # parent directory, while individual layer links keep their own name.
    import blake3

    digest = blake3.blake3(derive_key_context="tritium local model file stamp v1")
    for path, (size, modified, dev, inode, changed) in sorted(files.items()):
        digest.update(json.dumps(str(path), ensure_ascii=False).encode())
        digest.update(size.to_bytes(8, "little"))
        digest.update(modified.to_bytes(16, "little"))
        for value in (dev, inode, *divmod(changed, 10**9)):
            digest.update(value.to_bytes(8, "little"))
    return digest.hexdigest()


def check_model(files, expected):
    hashes = {k: sha(p) for k, p in files.items()}
    require(
        canonical_hash(hashes) == expected, "changed checkpoint, tokenizer or source"
    )


def check_pack(index, files):
    # Bind all 80 expert records and the original layout. Validate the
    # machine-specific fields against current files instead of omitting them.
    layers = index["source"]["layers"]
    require(len(layers) == len(LAYERS), "incomplete expert pack")
    for name, row in zip(LAYERS, layers, strict=True):
        size, modified, dev, inode, changed = files[name]
        require(
            row
            == {
                "bytes": size,
                "local": [
                    dev,
                    inode,
                    *divmod(changed, 10**9),
                    *divmod(modified, 10**9),
                ],
            },
            "stale expert pack",
        )
    source = index["source"] | {"layers": [{"bytes": row["bytes"]} for row in layers]}
    require(
        canonical_hash(index | {"source": source}) == LAYOUT,
        "changed expert layout or records",
    )


def freeze_inputs(args, reference):
    import blake3

    checkpoint = args.checkpoint.resolve(strict=True)
    location = reference["info"]["location"]
    source = Path(location["source"]).resolve(strict=True)
    require(
        checkpoint == Path(location["path"]).resolve(strict=True),
        "wrong checkpoint location",
    )
    require(
        location["ple_int8"] is None and reference["pre_read"] is None,
        "unexpected table mode",
    )
    require(
        {p.name for p in checkpoint.iterdir()} == set(CHECKPOINT_FILES),
        "wrong checkpoint inventory",
    )
    model = {f"checkpoint/{n}": checkpoint / n for n in CHECKPOINT_FILES}
    model.update({f"source/{n}": source / n for n in SOURCE_FILES})
    index = args.prepack / "index.json"
    payload = args.prepack / "experts.b3"
    require(args.profile.stat().st_size <= 64 * 1024, "oversized profile")
    require(index.stat().st_size <= 4 * 1024 * 1024, "oversized pack index")
    profile_raw = args.profile.read_bytes()
    require(
        blake3.blake3(profile_raw).hexdigest() == args.profile.name,
        "invalid profile pin",
    )
    profile = json.loads(profile_raw)
    require(
        profile["version"] == 1 and profile["device"] == "NVIDIA GeForce RTX 4090",
        "wrong draft profile",
    )
    paths = [
        args.baseline,
        args.oxide,
        args.requests,
        args.reference,
        args.profile,
        index,
        payload,
        *model.values(),
    ]
    for field, digest in (("draft", DRAFT), ("compact", COMPACT)):
        require(profile[field + "_hash"] == digest, "wrong MTP child")
        paths.append(Path(profile[field]))
    require(all(p.is_absolute() for p in paths), "expect absolute input paths")
    before = {p: stamp(p) for p in paths}
    require(sha(args.baseline) == BASELINE, "wrong frozen comparator")
    require(sha(args.oxide) != BASELINE, "identical binaries")
    require(reference == rows(args.reference)[0], "stale reference header")
    require(
        sha(args.requests) == REQUESTS and sha(args.reference) == REFERENCE,
        "changed oracle files",
    )
    require(
        profile_raw == args.profile.read_bytes(), "profile changed during preflight"
    )
    for field in ("draft", "compact"):
        require(
            blake3.blake3().update_mmap(profile[field]).hexdigest()
            == profile[field + "_hash"],
            "changed MTP child",
        )
    index_raw = index.read_bytes()
    require(
        profile["prepack"] == args.prepack.name == blake3.blake3(index_raw).hexdigest(),
        "wrong prepack pin",
    )
    values = {p: before[p] for p in model.values()}
    check_pack(json.loads(index_raw), {n: values[checkpoint / n] for n in LAYERS})
    check_model(model, MODEL)
    require(sha(payload) == PACK, "changed expert payload")
    verify_unchanged(before)
    expected = reference["info"] | {
        "location": location | {"path": str(checkpoint), "source": str(source)},
        "local_id": local_id(values),
    }
    report = {
        "model": MODEL,
        "expert_payload": PACK,
        "expert_layout": LAYOUT,
        "draft": DRAFT,
        "compact": COMPACT,
        "oracle_local_id": reference["info"]["local_id"],
        "active_local_id": expected["local_id"],
    }
    return expected, before, report


def verify_unchanged(identities):
    for path, expected in identities.items():
        require(
            stamp(path) == expected, f"input changed during comparison: {path.name}"
        )


def verify_ready(ready, expected):
    require(
        ready["event"] == "ready"
        and ready["device"] == {"Cuda": 0}
        and ready["context"] == 2048
        and ready["pre_read"] is None
        and ready["info"] == expected,
        "wrong target identity",
    )


def verify_tokens(tokens):
    require(len(tokens) == 68 and tokens[:34] == tokens[34:], "warm token drift")
    require(
        hashlib.sha256("".join(tokens).encode()).hexdigest() == TOKENS,
        "reference token drift",
    )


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


def run(args, name, trial, reference, expected, identities):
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
    verify_unchanged(identities)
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
    verify_unchanged(identities)
    verify_ready(ready, expected)
    result = {
        "name": name,
        "load": ready["load_seconds"],
        "peak_mib": peak,
        "local_id": ready["info"]["local_id"],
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
    require(
        args.checkpoint.is_absolute() and args.output.is_absolute(),
        "expect absolute paths",
    )
    require(sha(args.requests) == REQUESTS, "wrong frozen pilot")
    require(sha(args.reference) == REFERENCE, "wrong serial reference")
    reference = rows(args.reference)
    require(
        len(reference) == 35 and reference[0]["event"] == "ready", "incomplete oracle"
    )
    require(
        [r["id"] for r in rows(args.requests)] == [r["id"] for r in reference[1:]],
        "wrong reference",
    )
    expected, identities, model = freeze_inputs(args, reference[0])
    require(reference == rows(args.reference), "reference changed during preflight")
    (device,) = query("gpu", "name,uuid,driver_version")
    require(device[0] == "NVIDIA GeForce RTX 4090", "expected RTX 4090")
    inputs = {
        k: sha(getattr(args, k))
        for k in ("baseline", "oxide", "profile", "requests", "reference")
    }
    inputs["manifest"] = sha(args.checkpoint / "tritium-ternary.json")
    inputs["prepack_index"] = sha(args.prepack / "index.json")
    verify_unchanged(identities)
    args.output.mkdir(mode=0o700)
    with (args.output / "inputs.json").open("x") as f:
        json.dump(
            {
                "device": device,
                "screen": args.screen,
                "sha256": inputs,
                "identity": model,
            },
            f,
            indent=2,
        )
    legs = []
    for i in range(args.blocks):
        for j, trial in enumerate((False, True, True, False)):
            leg = run(args, f"b{i}-l{j}", trial, reference, expected, identities)
            tokens = leg["mtp"]["tokens"]
            verify_tokens(tokens)
            if legs:
                require(tokens == legs[0]["mtp"]["tokens"], "changed token IDs")
            legs.append(leg)
    verify_unchanged(identities)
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
