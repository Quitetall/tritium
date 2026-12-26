"""Coverage of historical launch slots from the Rust declarations alone."""

import csv
import hashlib
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "launch_abi", ROOT / "crates/tritium-cuda-kernels/launch_abi.py"
)
abi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(abi)
EVIDENCE = ROOT / "docs/experiments/cuda/ada-replacements-20261224"


def check_replacements(launches, signatures):
    # Preserve pointer slots even where a pointer and an integer are both 64 bits.
    for row in launches:
        module = row["module"]
        name = row["entry"]
        args = signatures.get(module, {}).get(name)
        if args is None:
            raise ValueError(f"missing replacement {module}::{name}")
        actual = [
            "ptr" if kind.startswith("*") else abi.SCALARS[kind] for _, kind in args
        ]
        if actual != row["arguments"].split():
            raise ValueError(f"changed launch slots for {module}::{name}")


class CudaReplacements(unittest.TestCase):
    def test_every_historical_declaration_has_a_rust_replacement(self):
        data = (EVIDENCE / "launches.csv").read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256(data.encode()).hexdigest(),
            "3cb89a6dccaa86bdeadf38b25dc5cc3e4c4ff37c8b7f2999cea113e6093cf79d",
        )
        rows = list(csv.DictReader(data.splitlines()))
        self.assertEqual(len(rows), 334)
        self.assertEqual(len({row["source"] for row in rows}), 14)
        self.assertEqual(len({row["entry"] for row in rows}), 333)
        self.assertEqual(sum(len(row["arguments"].split()) for row in rows), 2793)
        self.assertEqual(
            [r["entry"] for r in rows if r["variant"] != "1"], ["rmsnorm_quant_i8"]
        )
        modules = {row["module"] for row in rows}
        check_replacements(rows, {name: abi.signatures(name) for name in modules})

    def test_absence_width_order_and_pointer_substitution_are_rejected(self):
        row = {"module": "demo", "entry": "op", "arguments": "ptr u64 u32 f32"}
        args = [("data", "*const f32"), ("offset", "usize"), ("n", "i32"), ("a", "f32")]
        check_replacements([row], {"demo": {"op": args, "new": []}})
        for bad in [
            {},
            {"op": []},
            {"op": [("data", "u64"), *args[1:]]},
            {"op": [*args[:2], ("n", "u64"), args[3]]},
            {"op": [*args[:2], args[3], args[2]]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_replacements([row], {"demo": bad})
