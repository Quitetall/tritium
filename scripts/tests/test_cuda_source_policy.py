"""Static CUDA migration checks supplement the traced build and execution gates."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "crates/tritium-cuda"
DEVICE = ROOT / "crates/tritium-cuda-kernels"
ARCHIVE = HOST / "kernels"
INVENTORY = Path(__file__).with_name("legacy_cuda.sha256")

# Only the Ptx type of the compiler feature is needed by the cudarc loader.
FORBIDDEN = re.compile(
    r"\b(?:compile_ptx\w*|nvrtc(?:Compile|Create|Get|Destroy)\w*|__global__|__device__)\b"
    r"|\bnvrtc\s*::\s*(?!Ptx\b)\S"
    r"""|["'](?:[^"'\n]*/)?(?:nvcc(?:\.exe)?|libnvrtc[^"']*|[^"'\n]+\.cuh?)["']"""
    r"|^\s*(?:exec\s+)?nvcc(?:\s|$)",
    flags=re.MULTILINE,
)


def archived_sources(root):
    # Include untracked files, symlinks and nested helpers. Nothing new
    # belongs in this package exclusion, even under a different extension.
    directory = root / ARCHIVE.relative_to(ROOT)
    if directory.is_symlink():
        return {directory.relative_to(root).as_posix(): "archive symlink"}
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if not path.is_symlink() and path.is_file()
            else "non-regular file"
        )
        for path in directory.rglob("*")
        if path.is_symlink() or not path.is_dir()
    }


# Complement the filename policy with checks for kernel declarations,
# launch expressions and source compiler calls inside generators and data.
# Exclude the two HIP kernels and the negative fixtures by exact path.
EMBEDDED = re.compile(
    rb"\b(?:__global__|__device__|__CUDACC__|__launch_bounds__)\b"
    rb"|\b__shared__\s+\w+\s+\w+\s*\["
    rb"|\b(?:nvrtc(?:Create|Compile)Program|compile_ptx(?:_with_opts)?)\s*\("
    rb"|#\s*include\s*[\"<]cuda(?:_runtime(?:_api)?|_fp16|_bf16)?\.h"
    rb"|<<<[^<>\n]+>>>\s*\("
    rb"""|\b(?:Command::new|subprocess\.(?:run|call|Popen|check_call))\s*\(\s*\[?\s*["'](?:[^"'\n]*/)?nvcc(?:\.exe)?["']"""
)
NVCC_COMMAND = re.compile(rb"^[ \t]*(?:exec[ \t]+)?nvcc(?:[ \t]|$)", re.MULTILINE)
NON_CUDA = {
    "crates/tritium-rocm/kernels/tq2_0_add.hip",
    "crates/tritium-rocm/kernels/gqa_attention_v3.hip",
    "scripts/tests/test_cuda_source_policy.py",
}


def embedded_sources(root, names):
    bad = set()
    for name in names:
        if not name:
            continue
        path = root / name
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError):
                bad.add(name)
                continue
            if (
                not target.is_relative_to(root)
                or not target.is_file()
                or target.name.lower().endswith((".cu", ".cuh"))
            ):
                bad.add(name)
                continue
        if name in NON_CUDA or not path.is_file():
            continue
        data = path.read_bytes()
        if path.suffix.lower() == ".md":
            # Historical ADRs quote diagnostics and declaration fragments inline.
            # Keep code blocks, including unlabeled examples, in the scan.
            data = re.sub(
                rb"`(?:Invalid __global__ read|__global__|__global__ void \.\.\. \w+\()`",
                b"",
                data,
            )
        elif b"nvcc" in data and NVCC_COMMAND.search(data):
            bad.add(name)
        if any(
            tag in data
            for tag in (b"__", b"cuda", b"nvrtc", b"compile_ptx", b"<<<", b"nvcc")
        ) and EMBEDDED.search(data):
            bad.add(name)
    return bad


def require_source_free(root):
    """Milestone A has no historical source exemption, even for pinned files."""
    if not (root / ".git").exists():
        raise ValueError("source retirement requires a Git checkout")
    # Inspect both HEAD and the worktree. A staged deletion alone cannot
    # qualify a revision that still ships a CUDA C++ file.
    names = set()
    for args in (
        ["ls-tree", "-r", "-z", "--name-only", "HEAD"],
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    ):
        raw = subprocess.check_output(["git", *args], cwd=root, timeout=15)
        names.update(raw.decode(errors="surrogateescape").split("\0"))
    remaining = {n for n in names if n.lower().endswith((".cu", ".cuh"))}
    remaining.update(archived_sources(root))
    prefix = ARCHIVE.relative_to(ROOT).as_posix() + "/"
    remaining.update(n for n in names if n.startswith(prefix))
    if remaining:
        raise ValueError(
            "CUDA C++ sources or archive files remain:\n" + "\n".join(sorted(remaining))
        )
    inventory = root / INVENTORY.relative_to(ROOT)
    if (
        inventory.exists()
        or inventory.is_symlink()
        or INVENTORY.relative_to(ROOT).as_posix() in names
    ):
        raise ValueError("retire the historical CUDA source inventory")
    embedded = embedded_sources(root, names)
    if embedded:
        raise ValueError("embedded CUDA C++ in " + ", ".join(sorted(embedded)))
    # Do not allow a locally edited or staged file to mask a committed
    # implementation. Report source paths above before ordinary dirt.
    if subprocess.check_output(
        ["git", "status", "--porcelain", "-z", "--untracked-files=all"],
        cwd=root,
        timeout=15,
    ):
        raise ValueError("source retirement requires a clean checkout")


class CudaSourcePolicy(unittest.TestCase):
    def test_completion_requires_a_checkout_and_zero_sources(self):
        # Do not inherit a caller's Git index or working directory.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, env, clear=True),
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Git checkout"):
                require_source_free(root)

            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, timeout=10)

            git("init", "-q")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("commit", "--allow-empty", "-qm", "clean fixture")
            require_source_free(root)
            archive = root / ARCHIVE.relative_to(ROOT)
            archive.mkdir(parents=True)
            old = archive / "prior.cu"
            old.write_bytes(b"previous")
            inventory = root / INVENTORY.relative_to(ROOT)
            inventory.parent.mkdir(parents=True)
            inventory.write_text(
                f"{hashlib.sha256(old.read_bytes()).hexdigest()}  {old.relative_to(root)}\n"
            )
            with self.assertRaisesRegex(ValueError, "prior.cu"):
                require_source_free(root)
            old.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                require_source_free(root)
            inventory.unlink()
            helper = archive / "extra.py"
            helper.touch()
            with self.assertRaisesRegex(ValueError, "extra.py"):
                require_source_free(root)
            helper.unlink()
            extra = root / "example.CuH"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("add", "-f", "--", extra.name)
            extra.unlink()
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("commit", "-qm", "tracked source")
            git("rm", "--cached", "-q", "--", extra.name)
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("commit", "-qm", "retire fixture")
            require_source_free(root)

            generator = root / "build.rs"
            generator.write_text('let kernel = "__device__ int f()";')
            git("add", "--", generator.name)
            git("commit", "-qm", "renamed source")
            with self.assertRaisesRegex(ValueError, "embedded CUDA"):
                require_source_free(root)
            generator.write_text("// cleaned up locally")
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                require_source_free(root)
            git("add", "--", generator.name)
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                require_source_free(root)
            git("commit", "-qm", "retire embedded source")
            require_source_free(root)

    def test_embedded_symlink_to_external_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            root.mkdir()
            data = root.parent / "hidden.inc"
            data.write_text("__global__ void k() {}")
            try:
                (root / "link.md").symlink_to(data)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            self.assertEqual(embedded_sources(root, ["link.md"]), {"link.md"})

    def test_scan_distinguishes_renamed_kernels_from_rust_ptx_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                ("example.md", b"```cuda\n__global__ void kernel() {}\n```"),
                ("kernel.cu.in", b"__shared__ float table[32];"),
                ("inline.md", b"`__global__ void embedded() {}`"),
                ("helper.sh", b"  exec nvcc -ptx generated"),
                ("tool.py", b'subprocess.run(["/usr/bin/nvcc", src])'),
                ("build.rs", b'Command::new("nvcc")'),
                ("kernel.inc", b"__global__ void surprise(int* v) {}"),
                (
                    "nested/run.rs",
                    b'let source = r#"__device__ float hidden(float v)"#;',
                ),
                ("embedded.dat", b"\0# include <cuda_runtime.h>\n"),
                ("generated.py", b'write("f<<<1, 2>>>(buf)")'),
                ("compile.rs", b"sys::nvrtcCreateProgram(src)"),
                ("loader.rs", b"let ptx = compile_ptx_with_opts(src, opts);"),
            ]
            for name, body in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
            allowed = root / "load.rs"
            allowed.write_bytes(b"use cudarc::nvrtc::Ptx;")
            candidates = [name for name, _ in files]
            self.assertEqual(
                embedded_sources(root, [*candidates, allowed.name]), set(candidates)
            )

    def test_no_embedded_implementations(self):
        if (ROOT / ".git").exists():
            names = (
                subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, timeout=15)
                .decode(errors="surrogateescape")
                .split("\0")
            )
            outside = [
                name
                for name in names
                if name and not name.startswith("crates/tritium-cuda/kernels/")
            ]
            self.assertEqual(embedded_sources(ROOT, outside), set())

    def test_only_pinned_historical_controls_remain(self):
        entries = [line.split() for line in INVENTORY.read_text().splitlines()]
        expected = {name: digest for digest, name in entries}
        self.assertEqual(len(expected), len(entries))
        for name, digest in expected.items():
            self.assertEqual((ROOT / name).parent, ARCHIVE)
            self.assertIn(Path(name).suffix, (".cu", ".cuh"))
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(archived_sources(ROOT), expected)
        # In a checkout also check tracked sources outside the two crates,
        # including renamed or case-varied files in examples and tooling.
        if (ROOT / ".git").exists():
            names = (
                subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, timeout=15)
                .decode()
                .split("\0")
            )
            self.assertEqual(
                {
                    name
                    for name in names
                    if Path(name).suffix.lower() in (".cu", ".cuh")
                },
                set(expected),
            )

    def test_archive_rejects_edits_extra_files_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / ARCHIVE.relative_to(ROOT)
            archive.mkdir(parents=True)
            old = archive / "prior.cu"
            old.write_bytes(b"previous")
            baseline = archived_sources(root)
            old.write_bytes(b"modified")
            self.assertNotEqual(archived_sources(root), baseline)
            old.write_bytes(b"previous")
            self.assertEqual(archived_sources(root), baseline)
            nested = archive / "extra"
            nested.mkdir()
            for name in ("kernel.CUH", "build.rs", "compile.py"):
                extra = nested / name
                extra.touch()
                self.assertNotEqual(archived_sources(root), baseline)
                extra.unlink()
            copy = root / "other"
            old.rename(copy)
            try:
                old.symlink_to(copy)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            self.assertNotEqual(archived_sources(root), baseline)

    def test_runtime_and_producer_have_no_source_compiler(self):
        for root in (HOST, DEVICE):
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                with self.subTest(path=path.relative_to(ROOT)):
                    if path.suffix.lower() in (".cu", ".cuh"):
                        self.assertEqual(path.parent, ARCHIVE)
                    if path.suffix.lower() in (".rs", ".sh", ".py"):
                        self.assertIsNone(FORBIDDEN.search(path.read_text()))
        self.assertIn('exclude = ["/kernels/**"]', (HOST / "Cargo.toml").read_text())

    def test_regression_examples(self):
        for text in [
            'Command::new("/opt/cuda/bin/nvcc")',
            "nvcc -ptx foo.cu",
            'include_str!("any/foos.cuh")',
            "let ptx = compile_ptx_with_opts(source, opts);",
            "use cudarc::nvrtc::{compile_ptx, Ptx};",
            "sys::nvrtcCompileProgram(handle)",
            'dlopen("libnvrtc.so.13");',
            "__global__ void kernel() {}",
        ]:
            self.assertIsNotNone(FORBIDDEN.search(text), text)
        self.assertIsNone(FORBIDDEN.search("use cudarc::nvrtc::Ptx;"))

    def test_all_target_digests_cover_the_same_ordered_inventory(self):
        inventory = [
            row.split()[0] for row in (DEVICE / "modules.txt").read_text().splitlines()
        ]
        self.assertEqual(len(set(inventory)), 17)
        for target in ("sm_75", "sm_80", "sm_89"):
            rows = [
                row.split()
                for row in (DEVICE / f"{target}.b3").read_text().splitlines()
            ]
            self.assertEqual([name for name, _ in rows], inventory)
            for _, digest in rows:
                self.assertRegex(digest, r"^[a-f0-9]{64}$")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-free"]:
        try:
            require_source_free(ROOT)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print("No CUDA C++ source files or historical inventory remain")
    else:
        unittest.main()
