"""Offline Cargo regression for switching CUDA image pins on a warm build.

Run in a build slot with the workspace's locked dependencies already fetched.
No GPU, PTX, application build or device toolchain is needed.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = Path("crates/tritium-cuda-kernels")


def checkout(root):
    # Keep the kernel sources, Cargo config and locked blake3 version.
    # Only the host library and the tiny consumer are built.
    for path in [".cargo/config.toml", "Cargo.lock"]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, root / path)
    for path in (
        "src/lib.rs",
        "device/general.rs",
        "modules.txt",
        "sm_75.b3",
        "sm_80.b3",
        "sm_89.b3",
    ):
        (root / KERNEL / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / KERNEL / path, root / KERNEL / path)
    (root / "Cargo.toml").write_text(
        '[workspace]\nresolver = "3"\nmembers = ["crates/*"]\n'
    )
    (root / KERNEL / "Cargo.toml").write_text(
        '[package]\nname = "tritium-cuda-kernels"\nversion = "0.0.0"\nedition = "2024"\n'
        '[dependencies]\nblake3 = "1"\n'
    )
    probe = root / "crates/probe"
    probe.mkdir()
    (probe / "Cargo.toml").write_text(
        '[package]\nname = "probe"\nversion = "0.0.0"\nedition = "2024"\n'
        '[[bin]]\nname = "probe"\npath = "main.rs"\n'
        '[build-dependencies]\ntritium-cuda-kernels = { path = "../tritium-cuda-kernels" }\n'
    )
    (probe / "main.rs").write_text("fn main() {}\n")
    # Always reread the local file, even if the *executable* was reused.
    (probe / "build.rs").write_text(
        "fn main() {\n"
        '    println!("cargo:rerun-if-env-changed=PROBE_RUN");\n'
        '    let pins = std::fs::read_to_string("../tritium-cuda-kernels/sm_89.b3").unwrap();\n'
        '    assert!(pins == tritium_cuda_kernels::SM89_PINS, "stale kernel pins");\n'
        "}\n"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="tritium-pin-check-") as directory:
        root = Path(directory)
        a, b = root / "a", root / "b"
        checkout(a)
        checkout(b)
        original = (a / KERNEL / "sm_89.b3").read_bytes()
        different = (b / KERNEL / "sm_80.b3").read_bytes()
        if different == original:
            raise ValueError("fixture needs distinct pin tables")
        env = dict(
            os.environ,
            CARGO_BUILD_BUILD_DIR=str(root / "build"),
            CARGO_TARGET_DIR=str(root / "target"),
            CARGO_INCREMENTAL="0",
            CUDA_VISIBLE_DEVICES="",
            RUSTC_WRAPPER="",
        )
        env.pop("TRITIUM_SOURCE_ID", None)
        cases = [
            (a, original, None),
            (b, different, None),
            (a, original, None),
            (a, original, "one"),
            (a, different, "two"),
            (a, original, "one"),
        ]
        for i, (place, pins, release) in enumerate(cases):
            pin = place / KERNEL / "sm_89.b3"
            pin.write_bytes(pins)
            # Cache outputs are newer than both worktrees' inputs.
            os.utime(pin, (1_600_000_000, 1_600_000_000))
            if release:
                env["TRITIUM_SOURCE_ID"] = f"fixture-{release}"
            subprocess.run(
                ["cargo", "check", "--quiet", "--offline", "-p", "probe"],
                cwd=place,
                env=env | {"PROBE_RUN": str(i)},
                check=True,
                timeout=120,
            )
    print("CUDA pin checks passed across worktrees and fixed-path releases")


if __name__ == "__main__":
    main()
