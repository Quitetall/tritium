"""Host-only negative tests for the two-build CUDA Rust comparison."""

import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "crates/tritium-cuda-kernels"
CHECK = runpy.run_path(ROOT / "reproduce.py")


class Reproduce(unittest.TestCase):
    def test_assembled_architecture_and_global_entries(self):
        check = CHECK["check_exports"]
        header = "64-bit ELF: type=ET_EXEC, ABI=8, sm=89, toolkit=13.5, flags=0x0"
        symbols = (
            "FUNC GLOBAL DEFAULT ENTRY forward\n"
            "FUNC LOCAL DEFAULT - builtin\n"
            "FUNC GLOBAL DEFAULT ENTRY backward\n"
        )
        expected = {"forward", "backward"}
        check("sm_89", expected, header, symbols)
        for arch, raw in (
            ("sm_80", symbols),
            ("sm_89", symbols + symbols),
            ("sm_89", symbols.replace("backward", "other")),
            ("sm_89", symbols.replace("ENTRY backward", "- backward")),
            ("sm_89", ""),
        ):
            with self.subTest(arch=arch, raw=raw), self.assertRaises(ValueError):
                check(arch, expected, header, raw)

    def test_assembly_preserves_the_inventory_options(self):
        def assemble(cmd, **kwargs):
            self.assertEqual(cmd[:3], ["ptxas", "-v", "-arch=sm_80"])
            self.assertTrue(kwargs["check"])
            Path(cmd[-1]).write_bytes(b"result")

        with (
            patch("subprocess.run", side_effect=assemble),
            patch(
                "subprocess.check_output",
                side_effect=[
                    "64-bit ELF: type=ET_EXEC, ABI=8, sm=80, toolkit=13.5, flags=0x0",
                    "FUNC GLOBAL DEFAULT ENTRY example",
                ],
            ),
        ):
            self.assertEqual(
                CHECK["assemble"](Path("demo.ptx"), "sm_80", {"example"}), b"result"
            )

    def test_rejects_reused_build_paths(self):
        compare = CHECK["pair"]
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            a, b = base / "a", base / "b"
            a.write_bytes(b"first")
            b.write_bytes(b"first")
            self.assertEqual(compare(a, b), b"first")
            b.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "differ"):
                compare(a, b)
            with self.assertRaisesRegex(ValueError, "reused"):
                compare(a, a)
            b.unlink()
            b.hardlink_to(a)
            with self.assertRaisesRegex(ValueError, "reused"):
                compare(a, b)

    def test_packaged_bytes_and_source_pins_both_matter(self):
        # Exercise the production comparison with one tiny module. The fake
        # hash and assembler are injected only in this host-only unit test.
        test = CHECK["compare"]
        env = test.__globals__
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = "sm_89"
            (root / "modules.txt").write_text("test KEY\n")
            src = b".target sm_89\n// test\n"
            pin = hashlib.sha256(src).hexdigest()
            (root / "sm_89.b3").write_text(f"test {pin}\n")
            a, b = root / "a", root / "b"
            member = "images/test/ptx/test.ptx"
            archive = "tritium-sm_89.tar"
            with (
                patch.dict(
                    env,
                    ROOT=root,
                    verify_source=lambda: 1,
                    verify_module=lambda *args: 1,
                    signatures=lambda name: {"f": []},
                    blake3_hex=lambda data: hashlib.sha256(data).hexdigest(),
                ),
                patch.dict(env["package"].__globals__, INVENTORY=root / "modules.txt"),
                patch.dict(env, assemble=lambda *args: b"cubin"),
            ):
                for folder in (a, b):
                    path = folder / member
                    path.parent.mkdir(parents=True)
                    path.write_bytes(src)
                    env["package"](folder / "images", folder / archive, target)
                expected = test(a, b, target)
                self.assertEqual(len(expected), 1)
                self.assertEqual(expected[0]["ptx_blake3"], pin)
                self.assertEqual(expected[0]["cubin_bytes"], 5)
                with (
                    patch.dict(
                        env,
                        assemble=lambda path, *_: (
                            path.read_bytes() + str(path).encode()
                        ),
                    ),
                    self.assertRaisesRegex(ValueError, "assembly"),
                ):
                    test(a, b, target)
                for folder in (a, b):
                    (folder / archive).write_bytes(b"matching but stale archives")
                with self.assertRaisesRegex(ValueError, "archive"):
                    test(a, b, target)
                for folder in (a, b):
                    (folder / member).write_bytes(src + b"// changed\n")
                with self.assertRaisesRegex(ValueError, "pin"):
                    test(a, b, target)
                (root / "sm_89.b3").write_text(f"test {pin}\ntest {pin}\n")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    test(a, b, target)
