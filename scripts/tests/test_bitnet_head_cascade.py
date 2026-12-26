"""Independent accounting and failure checks for conditional vocabulary reads."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[2]
if np is not None:
    with patch.object(sys, "path", [str(ROOT / "benches/oxide-parity/decode"), *sys.path]):
        import head_cascade as study


@unittest.skipIf(np is None, "requires numpy")
class Cascade(unittest.TestCase):
    def test_sign_code_is_mean_absolute_error_with_zero_ties(self):
        x = np.array([[-2., 4., -3., 0., 6., -1., -4., -4.]], np.float32)
        a = study.fit_residual(x, 1, 8)
        np.testing.assert_array_equal(a, [[-3., 3., -3., 3., 3., -3., -3., -3.]])
        self.assertEqual(study.bytes_per_row(2560, 1, 128), 364)
        for args in [(2560, 1, 192), (2560, 3, 0), (512, 0, 128)]:
            with self.assertRaises(ValueError):
                study.bytes_per_row(*args)

    def test_two_intersections_keep_largest_tied_id(self):
        self.assertEqual(len(list(study.plans())), 5)
        self.assertEqual(sum(len(items) for _, _, items in study.plans()), 20)
        x = np.array([[0., 1.], [0., 2.], [0., 2.]])
        np.testing.assert_array_equal(study.decision(x), [2, 2])
        rng = np.random.default_rng(725)
        w = rng.normal(size=(521, 128)).astype(np.float16)
        h = rng.normal(size=(7, 128)).astype(np.float32)
        h[0] = 0
        w[-1] = w[0]
        h[1] = w[0]
        plans = [(bits, 32, [(1, 32), (2, 128)]) for bits in (3, 4)]
        for row in study.simulate(w, h, plans):
            self.assertEqual(row["agreement"], len(h))
            self.assertEqual(row["bound_misses"], 0)
            self.assertEqual(row["first_kept"][0], 521)
            self.assertEqual(row["final_kept"][0], 521)
            sizes = []
            for a, b in zip(row["first_kept"], row["final_kept"]):
                self.assertTrue(0 < b <= a <= len(w))
                sizes.append(521*(16*row["bits"]+12) +
                             a*(16*row["correction"]+2*(128//row["correction_group"])+4) +
                             256*(16+b))
            self.assertAlmostEqual(sum(sizes)/len(sizes), row["logical_bytes"])
        with patch.object(study, "residual_radius", return_value=np.full(521, -1000.)):
            with self.assertRaisesRegex(ValueError, "unsafe upper"):
                list(study.simulate(w, h, plans))
        for bad in [w[:1], w.astype(np.float32)*np.nan]:
            with self.assertRaises(ValueError):
                list(study.simulate(bad, h, plans))


if __name__ == "__main__":
    unittest.main()
