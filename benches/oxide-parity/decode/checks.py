"""Run Rust references and two-image differentials on an admitted CUDA device.

Both bundles must come from trusted, independently identified producers.
A checksum detects replacement, it does not establish trust.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "crates/tritium-cuda-kernels"))
import launch_abi

ARCHIVE = {
    "general": "decode",
    "deltanet": "qwen35_deltanet",
    "train": "train_grad",
    "semantic": "semantic_additive",
}


def image(root, module):
    return root / module / "ptx" / (module + ".ptx")


def check_hash(path, manifest, relative):
    rows = [line[:64] for line in manifest.read_text().splitlines()
            if line[64:] == "  " + relative]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if rows != [actual]:
        raise ValueError(f"missing, duplicate or stale checksum: {path}")
    print(actual, path, flush=True)


def read_bundle(root, target):
    files = {}
    for module in (*ARCHIVE, "decode"):
        p = image(root, module)
        check_hash(p, root / "SHA256SUMS", p.relative_to(root).as_posix())
        launch_abi.verify_module(module, p.read_text(), target)
        files[module] = p
    return files


def read_archive(root, target):
    # Historical PTX represents a pointer as .u64 without the Rust .ptr
    # qualifier. Only use this relaxation for explicitly archived controls.
    files = {}
    for module, old in ARCHIVE.items():
        p = root / "ref" / f"{old}.ptx"
        check_hash(p, root / "manifest.sha256", "ref/" + p.name)
        actual = launch_abi.image_entries(p.read_text(), target)
        wanted = {
            name: ["u64" if "*" in kind else launch_abi.SCALARS[kind] for _, kind in args]
            for name, args in launch_abi.signatures(module).items()
        }
        if actual != wanted:
            raise ValueError(f"archive launch contract mismatch: {module}")
        files[module] = p
    return files


def commands(binary, ref, candidate, *, correctness_only=False):
    # The archive lacks packed decode. Its replacement pairs the split
    # normalization and GEMV with the fused algorithms in one module.
    packed = ref.get("decode", candidate["decode"])

    def cmd(mode, left, right, *opts):
        return [binary, "check", mode, ref[left], candidate[right], *opts]

    general = [sys.executable, "-B", HERE / "general_check.py", "--oracle", binary, ref["general"], candidate["general"]]
    head = cmd("head", "general", "decode")
    if correctness_only:
        head.append("check")
    return [
        ("delta", cmd("delta", "deltanet", "deltanet")),
        ("external", cmd("external", "train", "train")),
        ("semantic", cmd("semantic", "semantic", "semantic")),
        ("attention", cmd("attention", "general", "decode")),
        ("tiled", cmd("attention", "general", "decode", "tiled")),
        ("qkv", [binary, "check", "qkv", packed, candidate["decode"]]),
        ("coop", [binary, "check", "qkv", packed, candidate["decode"], "coop"]),
        ("head", head),
        ("general", general),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("candidate", type=Path)
    controls = parser.add_mutually_exclusive_group(required=True)
    controls.add_argument("--control", type=Path)
    controls.add_argument("--archive", type=Path)
    parser.add_argument("--target", default="sm_89")
    parser.add_argument("--control-target", required=True)
    parser.add_argument("--tool", choices=("memcheck", "synccheck"))
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument(
        "--correctness-only", action="store_true",
        help="check both FP16 head widths against the CPU without timing launches",
    )
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    print(hashlib.sha256(binary.read_bytes()).hexdigest(), binary, flush=True)
    launch_abi.verify_source()
    candidate = read_bundle(args.candidate, args.target)
    if args.archive:
        ref = read_archive(args.archive, args.control_target)
    else:
        ref = read_bundle(args.control, args.control_target)
    for module in candidate.keys() & ref.keys():
        if ref[module].read_bytes() == candidate[module].read_bytes():
            raise ValueError(f"identical differential inputs: {module}")
    cases = commands(binary, ref, candidate, correctness_only=args.correctness_only)
    if set(args.only) - {name for name, _ in cases}:
        parser.error("unknown check")
    for name, argv in cases:
        if args.only and name not in args.only:
            continue
        if args.tool:
            argv = ["compute-sanitizer", "--tool", args.tool, "--error-exitcode", "42", *argv]
        print(name, *argv, flush=True)
        if not args.preflight:
            subprocess.run(argv, check=True, timeout=900)
    print("preflight only" if args.preflight else "selected checks passed", flush=True)


if __name__ == "__main__":
    main()
