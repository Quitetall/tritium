"""Trace an audited subset of real CUDA execution, without compiler fallback."""

import argparse
import ast
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Keep this list explicit. An empty match or a skipped hardware test fails.
CASES = (
    "cuda::tests::act_quant_tiled_bit_matches_host",
    "cuda::tests::attn_split_kv_matches_direct_attention",
    "cuda::tests::cuda_graph_raw_launch_replay_bit_identical",
    "cuda::tests::packed_training_salt_grouped_tile_tails",
    "cuda::tests::residual_embed_lmhead_bit_match_host",
    "cuda::tests::rmsnorm_quant_bit_matches_host",
    "cuda::tests::rope_bit_matches_host",
    "cuda::tests::salt_v2_cuda_gathers_repeated_rows_without_dense_shadow",
    "cuda::tests::train_backward_matches_cpu_vjp",
    "train::eat::tests::resident_eat_matches_host_and_resumes",
    "train::eat::tests::resident_eat_trains_from_device_tape",
)
CALL = re.compile(r"^(execveat|execve|openat2|openat|open)\(")
PATH = re.compile(r'"(?:[^"\\]|\\.)*"')
DRIVER = re.compile(r"libcuda\.so(?:\.[0-9]+)*$")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def executable(lines):
    candidates = []
    for line in lines:
        msg = json.loads(line)
        if (
            msg["reason"] == "compiler-artifact"
            and msg["target"]["name"] == "tritium_cuda"
            and "lib" in msg["target"]["kind"]
            and msg["profile"]["test"]
            and msg.get("executable")
        ):
            features = set(msg["features"])
            require(
                "cuda" in features and "device-loss-qualification" not in features,
                "unexpected cargo features",
            )
            candidates.append(Path(msg["executable"]))
    require(len(candidates) == 1, "expected one CUDA unit-test binary")
    return candidates[0].resolve(strict=True)


def tests_passed(text):
    require("skipping" not in text.lower(), "device test skipped")
    names = re.findall(r"^test ([a-zA-Z_0-9:]+) \.\.\. ok$", text, re.M)
    require(
        collections.Counter(names) == collections.Counter(CASES),
        "missing or duplicate CUDA test results",
    )
    require(
        len(re.findall(r"^test result:", text, re.M)) == 1
        and f"test result: ok. {len(CASES)} passed; 0 failed; 0 ignored;" in text,
        "failed or incomplete CUDA test run",
    )


def classify(path):
    leaf = Path(path.removesuffix(" (deleted)")).name.lower()
    require(leaf not in {"nvcc", "nvcc.exe"}, "CUDA C++ compiler invoked")
    require(not leaf.startswith("libnvrtc"), "runtime compiler library opened")
    require(not leaf.endswith((".cu", ".cuh")), "CUDA C++ source opened")
    return bool(DRIVER.fullmatch(leaf))


def trace_execution(lines, binary):
    driver = False
    launched = 0
    for line in lines:
        call = CALL.match(line)
        require(call is not None, "unexpected or incomplete strace record")
        match = PATH.search(line)
        require(
            match is not None and not line.startswith("...", match.end()),
            "missing or truncated traced path",
        )
        name = ast.literal_eval(match[0])
        if call[1].startswith("exec"):
            classify(name)
            # This gate directly executes one Rust binary. No shell,
            # helper, execveat-by-fd or second image is expected.
            require(call[1] == "execve" and name == str(binary), "unexpected execution")
            require(re.search(r"\)\s+= 0\s*$", line), "unsuccessful execution")
            launched += 1
            continue
        if re.search(r"\)\s+= -1 ", line):
            continue
        opened = re.search(r"\)\s+= [0-9]+<(.+)>\s*$", line)
        require(opened is not None, "missing resolved path for opened file")
        # Check both the filename requested by the loader and the actual
        # file descriptor. A versioned library can be reached through a link.
        classify(name)
        driver |= classify(opened[1])
    require(launched == 1, "expected exactly one CUDA test binary execution")
    require(driver, "no CUDA driver library opened")


def records(directory):
    for path in directory.glob("syscalls.*"):
        with path.open(encoding="utf-8", errors="surrogateescape") as stream:
            yield from stream


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--build-only", action="store_true", help="prepare the binary without running tests"
    )
    args = cli.parse_args()
    require(os.getenv("TRITIUM_CHECK_ONLY", "0") == "0", "check-only is ineligible")
    env = dict(os.environ, TRITIUM_NVCC_FREE="rust")
    with tempfile.TemporaryDirectory(prefix="tritium-runtime-") as tmp:
        work = Path(tmp)
        with (work / "cargo.jsonl").open("w+", encoding="utf-8") as stream:
            subprocess.run(
                [
                    "cargo", "test", "--release", "--locked", "-p", "tritium-cuda",
                    "--features", "cuda", "--lib", "--no-run",
                    "--message-format=json-render-diagnostics",
                ],
                cwd=ROOT, timeout=540, check=True, stdout=stream, env=env,
            )
            stream.seek(0)
            binary = executable(stream)
        digest = fingerprint(binary)
        print("CUDA test binary SHA-256", digest, flush=True)
        if args.build_only:
            print("Build only. No runtime check performed.")
            return
        result = subprocess.run(
            [
                "strace", "-ff", "-qq", "-y", "-s", "4096", "-e", "signal=none",
                "-e", "trace=execve,execveat,open,openat,openat2", "-o", str(work / "syscalls"),
                str(binary), "--exact", "--test-threads=1", "--show-output", "--format=pretty",
                "--color=never", *CASES,
            ],
            cwd=ROOT, env=env, timeout=240, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False,
        )
        print(result.stdout, end="")
        result.check_returncode()
        tests_passed(result.stdout)
        trace_execution(records(work), binary)
        require(fingerprint(binary) == digest, "CUDA test binary changed during execution")
    print(f"Rust CUDA runtime trace passed for {len(CASES)} tests")


if __name__ == "__main__":
    main()
