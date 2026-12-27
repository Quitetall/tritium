"""Verify Rust-only CUDA builds and an audited subset of device execution."""

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Keep this list explicit. An empty match or a skipped hardware test fails.
CASES = (
    "cuda::tests::act_quant_tiled_bit_matches_host",
    "cuda::tests::attn_split_kv_matches_direct_attention",
    "cuda::tests::cuda_graph_raw_launch_replay_bit_identical",
    "cuda::tests::packed_training_salt_grouped_tile_tails",
    "cuda::tests::production_images_match_pins_and_resolve_on_device",
    "cuda::tests::residual_embed_lmhead_bit_match_host",
    "cuda::tests::rmsnorm_quant_bit_matches_host",
    "cuda::tests::rope_bit_matches_host",
    "cuda::tests::salt_v2_cuda_gathers_repeated_rows_without_dense_shadow",
    "cuda::tests::train_backward_matches_cpu_vjp",
    "train::eat::tests::resident_eat_matches_host_and_resumes",
    "train::eat::tests::resident_eat_trains_from_device_tape",
)
# These small tritium-nn tests exposed divergent block barriers at hidden
# width 256 and an invalid ordinal passed to the driver. The tritium-cuda
# suite alone did not catch them. No downloaded checkpoints are needed.
REGRESSIONS = {
    "qwen4_resident": (
        "q8_mixers_lowrank_resident_matches_the_host_reference_per_layer_and_per_token",
        "q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token",
        "resident_matches_the_host_reference_per_layer_and_per_token",
        "rotated_batched_prefill_is_bit_identical_to_token_by_token",
    ),
    "training_adapter": (
        "hestia_device_forward_matches_cpu_oracle_and_master_gradients",
        "packed_forward_uses_appended_untied_head",
        "recovery_session_rejects_missing_or_mismatched_plan_before_loading_checkpoint_state",
        "recovery_session_resumes_hestia_soft_to_packed_hard_bit_identically",
        "resident_forward_borrows_canonical_leaves_and_backpropagates_tied_model",
        "resident_forward_rejects_invalid_inputs_and_parameter_lengths",
        "resident_forward_uses_appended_untied_head",
        "resident_qwen_attention_constants_match_cpu_and_packed_path_runs",
    ),
}
CALL = re.compile(r"^(execveat|execve|openat2|openat|open)\(")
PATH = re.compile(r'"(?:[^"\\]|\\.)*"')
FAILED = re.compile(r"\)\s+= -1 [A-Z0-9_]+(?: \(.*\))?\s*$")
DRIVER = re.compile(r"libcuda\.so(?:\.[0-9]+)*$")
CUDA_LANGUAGE = re.compile(
    r'"(?:-x(?:cuda|",\s*"cuda)|--cuda-(?:device-only|host-only|gpu-arch(?:=[^"]*)?))"'
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def executable(lines, name="tritium_cuda", kind="lib"):
    candidates = []
    for line in lines:
        msg = json.loads(line)
        if (
            msg["reason"] == "compiler-artifact"
            and msg["target"]["name"] == name
            and kind in msg["target"]["kind"]
            and msg["profile"]["test"]
            and msg.get("executable")
        ):
            features = set(msg["features"])
            require(
                "cuda" in features and "device-loss-qualification" not in features,
                "unexpected cargo features",
            )
            candidates.append(Path(msg["executable"]))
    require(len(candidates) == 1, f"expected one CUDA test binary for {name}")
    return candidates[0].resolve(strict=True)


def tests_passed(text, cases=CASES):
    require(
        not re.search(r"\bskip(?:ping|ped|\s*:)", text, re.IGNORECASE),
        "device test skipped",
    )
    results = re.findall(r"^test (?!result:)(.*)$", text, re.MULTILINE)
    require(
        collections.Counter(results) == collections.Counter(f"{n} ... ok" for n in cases),
        "missing, duplicate or unsuccessful CUDA test results",
    )
    summaries = re.findall(r"^test result:(.*)$", text, re.MULTILINE)
    require(
        len(summaries) == 1
        and re.fullmatch(
            rf" ok\. {len(cases)} passed; 0 failed; 0 ignored; 0 measured"
            r"(?:; \d+ filtered out; finished in \d+(?:\.\d+)?s)?",
            summaries[0],
        ),
        "failed or incomplete CUDA test run",
    )


def runtime_images(text, requested):
    """Bind the device's resolution report to the source inventory and image pins."""
    reports = re.findall(r"^TRITIUM_IMAGES (.+)$", text, re.MULTILINE)
    require(len(reports) == 1, "expected one CUDA image report")
    report = json.loads(reports[0])
    require(isinstance(report, dict), "malformed CUDA image report")
    target = report.get("target")
    require(target in ("sm_75", "sm_80", "sm_89"), "unknown embedded target")
    require(requested is None or target == requested, "wrong embedded target")
    device = report.get("device")
    require(
        isinstance(device, str)
        and re.fullmatch(
            r"cuda:0:GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", device
        ),
        "missing physical device identity",
    )
    cap = report.get("capability")
    require(
        isinstance(cap, list)
        and len(cap) == 2
        and all(type(v) is int for v in cap)
        and 0 <= cap[1] < 10
        and cap[0] * 10 + cap[1] >= int(target[3:]),
        "physical device below image floor or unknown",
    )
    driver = report.get("driver")
    require(type(driver) is int and driver > 0, "unknown CUDA driver")
    crate = ROOT / "crates/tritium-cuda-kernels"
    counts = collections.Counter(
        row.split()[0] for row in (crate / "launches.txt").read_text().splitlines()
    )
    pins = [row.split() for row in (crate / f"{target}.b3").read_text().splitlines()]
    expected = [
        [name, digest, counts[name]] for name, digest in pins if name != "qualification"
    ]
    require(
        len(expected) == 16 and sum(r[2] for r in expected) == 422,
        "incomplete inventory",
    )
    modules = report.get("modules")
    require(
        modules == expected and all(type(row[2]) is int for row in modules),
        "runtime image or entry mismatch",
    )
    return report


def classify(path):
    leaf = Path(path.removesuffix(" (deleted)")).name.lower()
    require(
        leaf.removesuffix(".exe") not in {"nvcc", "cicc", "cudafe++"},
        "CUDA C++ compiler invoked",
    )
    require(not leaf.startswith("libnvrtc"), "runtime compiler library opened")
    require(not leaf.endswith((".cu", ".cuh")), "CUDA C++ source opened")
    return bool(DRIVER.fullmatch(leaf))


def event(line):
    """Parse one complete record from a per-thread strace -ff -y trace."""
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
        # A host compiler or wrapper can be asked to compile CUDA. Inspect
        # the traced arguments too, including the two-argument language flag.
        require(
            not CUDA_LANGUAGE.search(line, match.end()),
            "CUDA C++ compiler arguments",
        )
        if call[1] == "execveat":
            # Reject fd-only execution. No such call is needed to compile the
            # consumer, and the descriptor need not have a resolved filename.
            require(bool(name), "unidentified execveat input")
        if os.path.isabs(name):
            classify(os.path.realpath(name))
        if FAILED.search(line):
            return None
        require(re.search(r"\)\s+= 0\s*$", line), "unsuccessful execution")
        return call[1], name, None
    opened = re.search(r"\)\s+= [0-9]+<(.+)>\s*$", line)
    if opened is None and FAILED.search(line):
        return None
    require(opened is not None, "missing resolved path for opened file")
    # A loader may reach a compiler library or a source via a link.
    classify(name)
    classify(opened[1])
    return call[1], name, opened[1]


def trace_execution(lines, binary):
    driver = False
    launched = 0
    for line in lines:
        parsed = event(line)
        if parsed is None:
            # Only a failed file probe may be ignored by the runtime gate.
            require(not line.startswith("exec"), "unsuccessful execution")
            continue
        call, name, resolved = parsed
        if call.startswith("exec"):
            require(call == "execve" and name == str(binary), "unexpected execution")
            launched += 1
        else:
            driver |= classify(resolved)
    require(launched == 1, "expected exactly one CUDA test binary execution")
    require(driver, "no CUDA driver library opened")


def cuda_builder(lines):
    """Cargo reports a custom build as a filename, even when executable is null."""
    crate = ROOT / "crates/tritium-cuda"
    candidates = []
    finished = False
    for line in lines:
        require(not finished, "messages after the build finished")
        msg = json.loads(line)
        if msg["reason"] == "build-finished":
            require(msg["success"] is True, "failed CUDA build")
            finished = True
        elif (
            msg["reason"] == "compiler-artifact"
            and msg["manifest_path"] == str(crate / "Cargo.toml")
            and msg["target"]["kind"] == ["custom-build"]
            and msg["target"]["src_path"] == str(crate / "build.rs")
        ):
            features = msg["features"]
            require(
                isinstance(features, list)
                and "cuda" in features
                and "device-loss-qualification" not in features,
                "unexpected CUDA build features",
            )
            paths = msg["filenames"]
            require(
                isinstance(paths, list) and len(paths) == 1 and Path(paths[0]).is_absolute(),
                "ambiguous CUDA builder",
            )
            candidates.append(paths[0])
    require(finished and len(candidates) == 1, "expected one CUDA build-script artifact")
    return candidates[0]


def trace_build(directory):
    """Check every process and attribute the image reads to the CUDA build script."""
    with (directory / "cargo.jsonl").open(encoding="utf-8") as stream:
        builder = cuda_builder(stream)
    manifest = ROOT / "crates/tritium-cuda-kernels/modules.txt"
    modules = {line.split()[0] for line in manifest.read_text().splitlines()}
    modules.remove("qualification")
    require(bool(modules), "no expected Rust modules")
    builders = 0
    loaded = set()
    roots = set()
    for path in directory.glob("syscalls.*"):
        in_build = False
        with path.open(encoding="utf-8", errors="surrogateescape") as stream:
            for line in stream:
                parsed = event(line)
                if parsed is None:
                    continue
                call, name, _ = parsed
                if call.startswith("exec"):
                    in_build = name == builder
                    builders += int(in_build)
                    continue
                if not in_build or not re.search(r"(?:, |flags=)O_RDONLY(?:[|,)])", line):
                    continue
                source = Path(name)
                if source.suffix != ".ptx":
                    continue
                module = source.stem
                require(
                    module in modules
                    and source.parts[-3:] == (module, "ptx", source.name),
                    "unexpected CUDA build input",
                )
                loaded.add(module)
                roots.add(source.parents[2])
    require(builders == 1, "expected one CUDA build-script execution")
    require(loaded == modules, f"missing Rust image reads {sorted(modules - loaded)}")
    require(len(roots) == 1, "mixed image roots")
    return len(loaded)


def records(directory):
    for path in directory.glob("syscalls.*"):
        with path.open(encoding="utf-8", errors="surrogateescape") as stream:
            yield from stream


def build_test(env, target=None):
    package = "tritium-nn" if target else "tritium-cuda"
    selector = ["--test", target] if target else ["--lib"]
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stream:
        subprocess.run(
            [
                "cargo", "test", "--release", "--locked", "-p", package,
                "--features", "cuda", *selector, "--no-run",
                "--message-format=json-render-diagnostics",
            ],
            cwd=ROOT, timeout=1800 if target else 540, check=True, stdout=stream, env=env,
        )
        stream.seek(0)
        return executable(stream, target, "test") if target else executable(stream)


def sanitizer_passed(target, text):
    require(
        len(re.findall(r"^========= COMPUTE-SANITIZER$", text, re.MULTILINE)) == 1
        and re.findall(r"^========= ERROR SUMMARY:(.*)$", text, re.MULTILINE) == [" 0 errors"],
        f"missing or unsuccessful sanitizer summary for {target}",
    )
    tests_passed(text, REGRESSIONS[target])
    if target == "qwen4_resident":
        require(
            "Qwen4 Oxide resident active" in text
            and text.count("greedy agreement 20/20") == 3
            and "bit-identical to token-by-token" in text,
            "missing Qwen4 resident execution or comparison",
        )


def sanitizer_regressions(env):
    env = dict(env, TRITIUM_QWEN4_VERIFY="1", TRITIUM_REQUIRE_CUDA="1")
    for target, cases in REGRESSIONS.items():
        binary = build_test(env, target)
        digest = fingerprint(binary)
        print(target, "SHA-256", digest, flush=True)
        for tool in ("memcheck", "synccheck"):
            print(target, tool, flush=True)
            result = subprocess.run(
                [
                    "compute-sanitizer", "--target-processes", "all", "--tool", tool,
                    "--error-exitcode", "42", str(binary), "--exact", "--include-ignored",
                    "--test-threads=1",
                    "--color=never", "--format=pretty", "--show-output", *cases,
                ],
                cwd=ROOT, env=env, timeout=600, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=False,
            )
            print(result.stdout, end="")
            result.check_returncode()
            sanitizer_passed(target, result.stdout)
            require(fingerprint(binary) == digest, "CUDA test binary changed during execution")
    print("CUDA consumer sanitizer regressions passed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--verify-build-trace", type=Path,
        help="check per-process strace files from tools/nvcc_free.sh",
    )
    modes.add_argument(
        "--build-only", action="store_true", help="prepare the binary without running tests"
    )
    modes.add_argument(
        "--sanitizer-regressions", action="store_true",
        help="check small Qwen4 and training adapter cases with Compute Sanitizer",
    )
    args = cli.parse_args()
    require(os.getenv("TRITIUM_CHECK_ONLY", "0") == "0", "check-only is ineligible")
    if args.verify_build_trace is not None:
        n = trace_build(args.verify_build_trace)
        print(f"Verified CUDA build execution and {n} Rust image reads")
        return
    env = dict(os.environ, TRITIUM_NVCC_FREE="rust")
    if args.sanitizer_regressions:
        sanitizer_regressions(env)
        return
    with tempfile.TemporaryDirectory(prefix="tritium-runtime-") as tmp:
        work = Path(tmp)
        binary = build_test(env)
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
        runtime_images(result.stdout, env.get("TRITIUM_OXIDE_TARGET"))
        trace_execution(records(work), binary)
        require(fingerprint(binary) == digest, "CUDA test binary changed during execution")
    print(f"Rust CUDA runtime trace passed for {len(CASES)} tests")


if __name__ == "__main__":
    main()
