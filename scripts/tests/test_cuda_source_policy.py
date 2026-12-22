"""Static CUDA migration checks supplement the traced build and execution gates."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "crates/tritium-cuda"
DEVICE = ROOT / "crates/tritium-cuda-kernels"

# Only the Ptx type of the compiler feature is needed by the cudarc loader.
FORBIDDEN = re.compile(
    r"\b(?:compile_ptx\w*|nvrtc(?:Compile|Create|Get|Destroy)\w*|__global__|__device__)\b"
    r"|\bnvrtc\s*::\s*(?!Ptx\b)\S"
    r"""|["'](?:[^"'\n]*/)?(?:nvcc(?:\.exe)?|libnvrtc[^"']*|[^"'\n]+\.cuh?)["']"""
    r"|^\s*(?:exec\s+)?nvcc(?:\s|$)",
    flags=re.MULTILINE,
)


class CudaSourcePolicy(unittest.TestCase):
    def test_runtime_and_producer_have_no_source_compiler(self):
        for root in (HOST, DEVICE):
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                with self.subTest(path=path.relative_to(ROOT)):
                    # Historical oracles remain only for the external parity
                    # harness until their independent replacements are cleared.
                    if path.is_relative_to(HOST / "kernels"):
                        continue
                    self.assertNotIn(path.suffix.lower(), {".cu", ".cuh"})
                    if path.suffix in (".rs", ".sh"):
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
            '__global__ void kernel() {}',
        ]:
            self.assertIsNotNone(FORBIDDEN.search(text), text)
        self.assertIsNone(FORBIDDEN.search("use cudarc::nvrtc::Ptx;"))

    def test_all_target_digests_cover_the_same_ordered_inventory(self):
        inventory = [row.split()[0] for row in (DEVICE / "modules.txt").read_text().splitlines()]
        self.assertEqual(len(set(inventory)), 17)
        for target in ("sm_75", "sm_80", "sm_89"):
            rows = [row.split() for row in (DEVICE / f"{target}.b3").read_text().splitlines()]
            self.assertEqual([name for name, _ in rows], inventory)
            for _, digest in rows:
                self.assertRegex(digest, r"^[a-f0-9]{64}$")


if __name__ == "__main__":
    unittest.main()
