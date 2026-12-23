"""Static CUDA migration checks supplement the traced build and execution gates."""

import hashlib
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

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


class CudaSourcePolicy(unittest.TestCase):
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
    unittest.main()
