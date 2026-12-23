"""Resident ABI and differential checks runnable without libcuda."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


if np is not None:
    directory = Path(__file__).resolve().parents[2] / "benches/oxide-parity/resident"
    with patch.dict(sys.modules), patch.object(sys, "path", [str(directory), *sys.path]):
        sys.modules.pop("compare", None)
        import rust_check as resident


@unittest.skipIf(np is None, "requires numpy")
class Resident(unittest.TestCase):
    def test_inventory_includes_tails_and_mutable_outputs(self):
        calls = []
        for name, factory, count in [("dflash", resident.fixture.dflash, 13),
                                     ("qwen35_decode", resident.fixture.qwen35, 17)]:
            fields = resident.abi.signatures(name)
            seen = set()

            def check(op, grid, args, outputs, threads=256, shared=0, *, dense=None, exact=True):
                calls.append((op, grid, args, outputs, dense))
                seen.add(op)
                signature = fields[op]
                self.assertEqual(len(args), len(signature))
                if op.startswith("dflash_w4_block"):
                    self.assertEqual(outputs, [3 if grid[1] == 1 else 4])
                else:
                    self.assertEqual(
                        outputs, [i for i, (_, ty) in enumerate(signature) if ty.startswith("*mut")
                                  and args[i] is not None])
                self.assertGreaterEqual(threads, 32)
                if dense:
                    for i, expected in zip(outputs, dense, strict=True):
                        self.assertEqual(expected.shape, args[i].shape)
                        self.assertEqual(expected.dtype, args[i].dtype)
                        self.assertTrue(np.isfinite(expected).all())

            factory(check)
            resident.boundary(check, name)
            self.assertEqual(seen, set(fields))
            self.assertEqual(len(seen), count)
        self.assertEqual(len(calls), 71)
        self.assertIn(("dflash_grouped_conv", [5]), [(c[0], c[3]) for c in calls])
        for op, grid, args, _, dense in calls:
            if op.startswith("dflash_w4_block") and dense is not None:
                n, k, m, stride = args[5:]
                if grid[1] > 1:
                    rows = dense[0].reshape(grid[1], m, n)
                    np.testing.assert_array_equal(rows[:-1, 0], 0)
                    self.assertTrue((rows[-1, 0] > 0).all())
                else:
                    rows = dense[0].reshape(m, stride)
                    self.assertTrue((rows[0, :n] > 0).all())
                    np.testing.assert_array_equal(rows[:, n:], -999)
                self.assertEqual(k % 64, 0)
        self.assertIsNone(resident.fixture.lib)

    def test_output_canaries_and_integer_equality(self):
        source = np.arange(16, dtype=np.float32)
        for value in [np.nan, np.inf, 0., -0.5]:
            bad = source.copy()
            bad[-1] = value
            with self.assertRaises((AssertionError, ValueError)):
                resident.check("float", [bad], [source])
        with self.assertRaises(AssertionError):
            resident.check("exact", [source+1e-6], [source], exact=True)
        with self.assertRaises(AssertionError):
            resident.check("id", [np.array([4], np.uint32)], [np.array([5], np.uint32)])
        for changed in [source[:-1], source.astype(np.float64)]:
            with self.assertRaises(ValueError):
                resident.check("shape", [changed], [source])

    def test_old_conv_input_cannot_be_checked_as_output(self):
        def run(op, grid, args, outputs, threads=256, shared=0):
            if op == "dflash_grouped_conv":
                fields = resident.abi.signatures("dflash")[op]
                with self.assertRaisesRegex(ValueError, "read-only"):
                    resident.reference(None, op, fields, grid, threads, args, [4])
                with self.assertRaisesRegex(ValueError, "bad arguments"):
                    resident.reference(None, op, fields, grid, threads, args[:-1], outputs)
                with self.assertRaisesRegex(ValueError, "invalid x array"):
                    resident.reference(None, op, fields, grid, threads, [args[0].astype(np.float64),
                                                                       *args[1:]], outputs)
        resident.fixture.dflash(run)


if __name__ == "__main__":
    unittest.main()
