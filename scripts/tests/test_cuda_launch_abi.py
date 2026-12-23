"""Fail closed on incomplete Rust declarations and ill-typed driver arguments."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2] / "crates/tritium-cuda-kernels"
SPEC = importlib.util.spec_from_file_location("launch_abi", ROOT / "launch_abi.py")
abi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(abi)

PTX = """.version 7.8
.target sm_89
.address_size 64
.visible .entry demo(
 .param .u64 .ptr .align 1 a,
 .param .u64 len,
 .param .u32 group,
 .param .f32 scale,
 .param .f64 lr
) {}
.visible .entry optional() {}
"""


class LaunchAbi(unittest.TestCase):
    def test_all_423_exports_are_bound(self):
        self.assertEqual(abi.verify_source(), 423)
        self.assertEqual(len(abi.signatures("qwen4")), 49)
        self.assertEqual(len(abi.signatures("general")), 110)
        decode = abi.signatures("decode")
        self.assertEqual(len(decode), 35)
        self.assertEqual(decode["gemv"], decode["gemv_batch"])
        self.assertEqual(decode["gemv_add"][4], ("residual", "*const f32"))

    def test_declarations_fail_closed(self):
        source = "#[kernel]\npub unsafe fn a(x: *const f32, n: usize,) {}"
        self.assertEqual(abi.declarations(source), {"a": [("x", "*const f32"), ("n", "usize")]})
        for text in ["", source * 2, source.replace("usize", "u16"),
                     source.replace("n:", "x:"), source.replace("unsafe ", ""),
                     source.replace("f32", "unknown"), "// " + source]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                abi.declarations(text)

    def test_pointer_and_scalar_u64_are_distinct(self):
        expected = {"demo": ["ptr", "u64", "u32", "f32", "f64"], "optional": []}
        self.assertEqual(abi.image_entries(PTX, "sm_89"), expected)
        for change in [(".ptr .align 1 ", ""), ("u64 len", "u32 len"),
                       ("f32 scale", "u32 scale"), ("optional", "extra")]:
            self.assertNotEqual(abi.image_entries(PTX.replace(*change), "sm_89"), expected)

    def test_wrong_arch_duplicate_and_unsupported_parameter_rejected(self):
        for text in [PTX.replace("sm_89", "sm_80"), PTX.replace("size 64", "size 32"),
                     PTX.replace("optional", "demo"), PTX.replace(".align 1", ".align 2"),
                     PTX.replace(".u32", ".b8"), PTX.replace(".visible ", ""),
                     PTX.replace(".u64 .ptr", ".u32 .ptr"), PTX + ".entry unparsed("]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                abi.image_entries(text, "sm_89")

    def test_qualification_checks_without_loading_or_launching(self):
        name = "tritium_qualification_poison_context"
        text = f".target sm_80\n.address_size 64\n.visible .entry {name}() {{}}"
        self.assertEqual(abi.verify_module("qualification", text, "sm_80"), 1)
        for bad in [text.replace(name, "wrong"), text.replace("()", "(.param .u32 value)")]:
            with self.assertRaises(ValueError):
                abi.verify_module("qualification", bad, "sm_80")
