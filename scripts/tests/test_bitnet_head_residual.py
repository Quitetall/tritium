"""CPU controls for compact output-head ranking."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

SOURCE = Path(__file__).resolve().parents[2] / "benches/oxide-parity/decode"
if np is not None:
    with patch.object(sys, "path", [str(SOURCE), *sys.path]):
        import head_residual as probe


@unittest.skipIf(np is None, "requires numpy")
class Screening(unittest.TestCase):
    def test_finite_grid_and_costs(self):
        layouts = [(b, g, f, s) for b, g, f, spans in probe.plans() for s in spans]
        self.assertEqual(len(set(layouts)), 62)
        for b, g, fit, span in layouts:
            raw = probe.storage(b, g, span, 2560, fit)
            self.assertEqual(raw, 320 * b + (4 if fit == "affine" else 2) * (2560 // g)
                             + 4 * (2560 // span))
        for args in [(2, 32, 64, 256), (3, 64, 17, 256), (4, 32, 16, 256)]:
            with self.assertRaises(ValueError):
                probe.storage(*args, "peak")

    def test_row_bound_with_ties_constants_and_partial_cutoff_block(self):
        rng = np.random.default_rng(214)
        w = rng.normal(size=(527, 128)).astype(np.float16)
        w[0] = w[-1] = 1.
        w[1] = 0.
        w[2, 0] = 2048.
        h = rng.normal(size=(7, 128)).astype(np.float32)
        h[0] = 0.
        h[-1] = 1.
        plans = [(4, 32, fit, [32, 128]) for fit in ("affine", "peak", "least", "offset")]
        rows = list(probe.simulate(w, h, plans))
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertEqual(r["agreement"], len(h))
            self.assertEqual(r["retained"][0], len(w))
            self.assertEqual(r["bound_misses"], 0)
        w[2, 0] = np.nan
        with self.assertRaises(ValueError):
            list(probe.simulate(w, h, plans))

    def test_damaged_bound_fails_closed(self):
        w = np.ones((519, 128), np.float16)
        h = np.ones((1, 128), np.float32)
        with patch.object(probe, "residual_bound", return_value=-np.ones((519, 1))):
            with self.assertRaisesRegex(ValueError, "unsafe bound"):
                list(probe.simulate(w, h, [(4, 64, "affine", [128])]))
