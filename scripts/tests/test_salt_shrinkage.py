"""Pure CPU checks for fixed-budget SALT shrinkage."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import safetensors  # noqa: F401
    import torch
except ImportError:
    torch = None

if torch is not None:
    scripts = Path(__file__).resolve().parents[1]
    with patch.dict(sys.modules), patch.object(sys, "path", [str(scripts), *sys.path]):
        import salt_shrinkage as shrink


@unittest.skipIf(torch is None, "requires torch and safetensors")
class Shrinkage(unittest.TestCase):
    def test_prior_has_the_declared_mass_for_skewed_routes(self):
        weights = torch.tensor([[0.1], [0.1], [0.1], [0.9]])
        q = weights.double().square().flatten()
        x = torch.arange(16).reshape(4, 4).float()
        prior = torch.arange(32).reshape(8, 4).float()
        rows, w, n = shrink.augment(x, weights, prior)
        self.assertAlmostEqual(n, float(q.sum() ** 2 / (q @ q)))
        torch.testing.assert_close(rows, torch.cat((x, prior)))
        self.assertAlmostEqual(
            float(w[4:].square().sum() / w.square().sum()), 64 / (64 + n), places=6
        )
        torch.testing.assert_close(w[:4], weights)
        _, scaled, m = shrink.augment(x, weights * 0.5, prior)
        self.assertAlmostEqual(m, n)
        torch.testing.assert_close(scaled, w * 0.5)

    def test_prior_fallback_without_observations(self):
        prior = torch.eye(4)
        for count in (0, 4):
            x, w, n = shrink.augment(
                torch.zeros(count, 4), torch.zeros(count, 1), prior
            )
            self.assertEqual(n, 0)
            torch.testing.assert_close(x, prior)
            torch.testing.assert_close(w, torch.ones(4, 1))

    def test_bad_rows_and_weights(self):
        x = torch.eye(2)
        for bad in (
            torch.ones(2),
            torch.ones(3, 1),
            -torch.ones(2, 1),
            torch.full((2, 1), float("nan")),
        ):
            with self.assertRaises(ValueError):
                shrink.augment(x, bad, x)
        for bad in (x[:0], torch.ones(2, 3)):
            with self.assertRaises(ValueError):
                shrink.augment(x, torch.ones(2, 1), bad)

    def test_only_the_calibration_panels_participate(self):
        x = torch.arange(4096).float()[:, None]
        p = shrink.background(x)
        self.assertEqual(len(p), 256)
        self.assertEqual(p.flatten().tolist(), list(range(8, 4096, 16)))
        with self.assertRaises(ValueError):
            shrink.background(x[:-1])
        one = (torch.tensor([[1.0], [2.0]]), torch.ones(2, 1))
        two = (torch.tensor([[3.0]]), torch.ones(1, 1))
        fits = {tag: (a, w, n) for tag, a, w, n in shrink.fits(one, two, p)}
        for tag, (rows, weights, n) in fits.items():
            expected = 2 if tag.endswith("16") else 3
            self.assertEqual(n, expected)
            self.assertEqual(len(rows), expected + 256 * tag.startswith("prior"))
            self.assertEqual(len(rows), len(weights))
            self.assertEqual(
                rows.flatten().tolist()[:expected], list(range(1, expected + 1))
            )
            if tag.startswith("prior"):
                torch.testing.assert_close(rows[expected:], p)

    def test_plans_keep_the_cap_and_the_direct_control(self):
        rng = torch.Generator().manual_seed(21)

        def make(n, m):
            return torch.randn(n, m, generator=rng) / 5

        weights = make(16, 32), make(32, 8)
        gate = make(16, 32), make(16, 32)
        down = make(32, 8), make(32, 8)
        first = make(5, 32), torch.ones(5, 1)
        second = make(7, 32), torch.ones(7, 1)
        prior = make(16, 32)
        with patch.object(shrink.cap, "BASE", 192):
            plans, counts = shrink.plan(weights, gate, down, first, second, prior)
        self.assertEqual(
            counts, {"direct16": 5, "prior16": 5, "direct32": 12, "prior32": 12}
        )
        self.assertEqual(len(plans), 12)
        for key, (g, d) in plans.items():
            units = int(key.split("-")[1]) * 192 // 256
            self.assertEqual(16 * len(g) + 2 * len(d), units)
            mask, output = shrink.cap.depth_masks(g, d, 32)
            self.assertEqual(int(mask.sum()), len(g) * 2)
            self.assertEqual(int(output.sum()), len(d))
        for tag, budget, (g, d) in shrink.cap.fit_options(weights, gate, down, *first):
            if tag == "refit":
                other = plans[f"direct16-{budget}"]
                torch.testing.assert_close(g, other[0])
                torch.testing.assert_close(d, other[1])

    def test_scoring_matches_explicit_expert_and_keeps_the_shared_branch(self):
        gen = torch.Generator().manual_seed(23)

        def w(n, m):
            return torch.randn(n, m, generator=gen)

        data = (
            w(4, 16),
            torch.tensor([[0, 1], [2, 3], [3, 0], [1, 0]]),
            torch.tensor([[0.3, 0.7], [0.8, 0.2], [0.5, 0.5], [0.1, 0.9]]),
        )
        gate = (w(8, 16), w(8, 16))
        down = (w(16, 4), w(16, 4))
        src = (w(8, 16), w(16, 4))
        shared = w(4, 16)
        buffers = {n: shared.clone() for n in ("reference", "p2", "p3", "test")}
        choice = torch.tensor([1]), torch.tensor([2, 4, 7])
        with patch.object(shrink.moe, "HIDDEN", 16):
            scores = shrink.score(
                0, "example", buffers, data, {"test": choice}, src, gate, down
            )
        self.assertEqual(scores["count"], 3)
        a, b = shrink.cap.depth_masks(*choice, 16)
        dense = (
            shrink.cap.select_matrices(*gate, a),
            shrink.cap.select_matrices(*down, b),
        )
        explicit = shared.clone()
        for i, r in enumerate((0.3, 0.0, 0.5, 0.9)):
            explicit[i] += shrink.moe.output(data[0][i : i + 1], *dense)[0][0] * r
        torch.testing.assert_close(buffers["test"], explicit)
