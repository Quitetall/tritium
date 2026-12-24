"""Offline checks for the developer-only Qwen4 serving comparison."""

import copy
import importlib.util
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "benches/oxide-parity/qwen4"


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paired = module("paired")
abi = module("check_abi")


class TestOxide(unittest.TestCase):
    def test_bad_device_image(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mock.ptx"
            entry = ".visible .entry test(.param .u64 ptr, .param .u32 size)"
            path.write_text(entry)
            self.assertEqual(abi.entries(path), {"test": ("u64", "u32")})
            path.write_text(entry * 2)
            with self.assertRaises(ValueError):
                abi.entries(path)

    def test_qwen4_references_must_use_the_requested_target(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.ptx"
            template = ".target {}\n.address_size 64\n.visible .entry k(.param .u64 .ptr .align 1 x)"
            for sm in ("sm_75", "sm_80", "sm_89"):
                path.write_text(template.format(sm))
                self.assertEqual(abi.typed_entries(path, sm), {"k": ["ptr"]})
                with self.assertRaises(ValueError):
                    abi.typed_entries(path, "sm_89" if sm != "sm_89" else "sm_80")
            for extra in [
                "\n.target sm_80",
                "\n.visible .entry k()",
                "\n.entry unparsed",
            ]:
                path.write_text(template.format("sm_89") + extra)
                with self.assertRaises(ValueError):
                    abi.typed_entries(path, "sm_89")

    def test_projection_compatibility_keeps_the_ada_timing_gate(self):
        self.assertTrue(abi.include_tile("sm_89", check=False))
        self.assertTrue(abi.include_tile("sm_89", check=True))
        for sm in ("sm_75", "sm_80"):
            self.assertFalse(abi.include_tile(sm, check=True))
            with self.assertRaises(ValueError):
                abi.include_tile(sm, check=False)
        with self.assertRaises(ValueError):
            abi.include_tile("sm_90", check=True)

    def test_rounds_count_stop_not_visible_length(self):
        line = "Qwen4 rounds=[0, 1, 0, 0] proposed=1 accepted=1 tokens=" + "a" * 64
        rows = [{"result": {"completion_tokens": 2, "finish_reason": "stop"}}]
        self.assertEqual(paired.trace(line, rows)["accepted"], 1)
        rows[0]["result"]["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            paired.trace(line, rows)
        with self.assertRaisesRegex(ValueError, "missing"):
            paired.trace("", rows)

    def test_serial_only_fails_closed(self):
        line = "Qwen4 rounds=[1, 0, 0, 0] proposed=0 accepted=0 tokens=" + "b" * 64
        rows = [{"result": {"completion_tokens": 2, "finish_reason": "length"}}]
        with self.assertRaisesRegex(ValueError, "serial-only"):
            paired.trace(line, rows)

    def test_output_drift_or_invalid_timing(self):
        ref = [
            {
                "event": "response",
                "id": f"{('chat', 'count', 'gsm8k')[i % 3]}/{i}",
                "first_visible_seconds": 0.1,
                "result": {
                    "text": "a",
                    "prompt_tokens": 2,
                    "completion_tokens": 4,
                    "finish_reason": "length",
                    "elapsed_seconds": 2,
                },
            }
            for i in range(34)
        ]
        self.assertEqual(paired.metrics(ref, ref)["mixed"], 2)
        for key, value in [
            ("text", "b"),
            ("completion_tokens", 5),
            ("elapsed_seconds", math.nan),
            ("finish_reason", "stop"),
        ]:
            batch = copy.deepcopy(ref)
            batch[-1]["result"][key] = value
            with self.assertRaises(ValueError):
                paired.metrics(batch, ref)

    def test_balanced_blocks_only(self):
        legs = [
            {"warm": dict.fromkeys(("mixed", "chat", "math", "count"), v)}
            for v in [100, 109, 111, 100] * 5
        ]
        with self.assertRaises(ValueError):
            paired.summarize(legs[:-1])
        result = paired.summarize(legs)["mixed"]
        self.assertAlmostEqual(result["change"], 0.1)
        self.assertEqual(result["ci95"], [10, 10])

    def test_contention_is_not_evicted_or_accepted(self):
        busy = {"free": 23000, "util": 0, "other": [["123", "server", "100"]]}
        with (
            patch.object(paired, "sample", return_value=busy),
            patch.object(paired.time, "sleep"),
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            paired.admit()


if __name__ == "__main__":
    unittest.main()
