"""Numerical checks for row selection, calldata and packed payloads."""

import itertools
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

try:
    import safetensors  # noqa: F401
    import torch
except ImportError:
    torch = None

if torch is not None:
    scripts = Path(__file__).resolve().parents[1]
    source = scripts.parent / "crates/tritium-py/python/tritium"
    with patch.dict(sys.modules), patch.object(sys, "path", [str(scripts), *sys.path]):
        for key in list(sys.modules):
            if key == "tritium" or key.startswith("tritium."):
                del sys.modules[key]
        for key, directory in (
            ("tritium", source),
            ("tritium.torch", source / "torch"),
        ):
            mod = ModuleType(key)
            mod.__path__ = [str(directory)]
            sys.modules[key] = mod
        import salt_expert_cap as cap


@unittest.skipIf(torch is None, "requires torch and safetensors")
class ExpertCap(unittest.TestCase):
    def test_exact_weighted_prefix(self):
        gate = torch.tensor([-3.0, 1.0, 6.0])
        down = torch.tensor([4.0, -2.0, -4.0, 4.0, 3.0, 1.0, 1.0, 2.0, 2.0])
        best = {}
        for mask in itertools.product((0, 1), repeat=len(gate) + len(down)):
            units = sum(mask[:3]) * 8 + sum(mask[3:])
            score = sum(
                v * i
                for v, i in zip([*gate.tolist(), *down.tolist()], mask, strict=True)
            )
            best[units] = max(score, best.get(units, float("-inf")))
        for units, expected in best.items():
            gi, di = cap.allocate(gate, down, units)
            self.assertEqual(8 * len(gi) + len(di), units)
            self.assertEqual(float(gate[gi].sum() + down[di].sum()), expected)
        gi, di = cap.allocate(torch.zeros(2), torch.zeros(10), 8)
        self.assertEqual(gi.tolist(), [])
        self.assertEqual(di.tolist(), list(range(8)))

    def test_invalid_budget_and_masks(self):
        for units in (-1, True, 2, 10):
            with self.assertRaises(ValueError):
                cap.allocate(torch.ones(1), torch.ones(1), units)
        for values in ([0, 0], [-1], [4], [1.5]):
            with self.assertRaises(ValueError):
                cap.selection(4, torch.tensor(values))
        with self.assertRaises(ValueError):
            cap.ordered(torch.tensor([float("inf")]))

    def test_prefix_refit_and_untouched_rows(self):
        gen = torch.Generator().manual_seed(145)

        def fixture(n, m):
            return torch.randn(n, m, generator=gen) / 5

        base = fixture(8, 16), fixture(16, 4)
        full = fixture(8, 16), fixture(16, 4)
        source = fixture(8, 16), fixture(16, 4)
        x = fixture(31, 16)
        w = torch.rand(len(x), 1, generator=gen)
        ref, _ = cap.moe.output(x, *source)
        losses = {}
        for key, n, (g, d) in cap.fit_options(
            source, (base[0], full[0]), (base[1], full[1]), x, w
        ):
            self.assertEqual(8 * len(g) + len(d), 48 * n // 256)
            gate, down = cap.depth_masks(g, d, 16)
            self.assertTrue(torch.equal(gate[:4], gate[4:]))
            mixed = (
                cap.select_matrices(base[0], full[0], gate),
                cap.select_matrices(base[1], full[1], down),
            )
            y, _ = cap.moe.output(x, *mixed)
            losses[key, n] = cap.moe.energy((ref - y) * w)
        for n in cap.BUDGETS:
            self.assertLessEqual(losses["refit", n], losses["output", n] + 1e-9)
        with self.assertRaises(ValueError):
            list(cap.fit_options(source, (base[0], full[0]), (base[1], full[1]), x, -w))

    def test_down_rank_matches_full_projected_loss(self):
        gen = torch.Generator().manual_seed(288)
        ref, a, b = torch.randn(3, 9, 7, generator=gen)
        weights = torch.rand(9, 1, generator=gen)
        gains = cap.score_down(ref, a, b, weights)
        for k in range(7):
            test = a.clone()
            test[:, k] = b[:, k]
            want = cap.moe.energy((ref - a) * weights) - cap.moe.energy(
                (ref - test) * weights
            )
            self.assertAlmostEqual(float(gains[k]), want, places=11)

    def test_unrouted_expert_never_uses_other_panel(self):
        gate = torch.ones(8, 16)
        down = torch.ones(16, 4)
        choices = list(
            cap.fit_options(
                (gate, down),
                (gate, gate * 2),
                (down, down * 2),
                torch.empty(0, 16),
                torch.empty(0, 1),
            )
        )
        for n in cap.BUDGETS:
            opts = [(g.tolist(), d.tolist()) for _, k, (g, d) in choices if k == n]
            self.assertEqual(len(opts), 3)
            self.assertEqual(len(set(map(str, opts))), 1)

    def test_staging_is_tile_major_and_preserves_the_base(self):
        trits = torch.randint(
            -1,
            2,
            (3, 4, 512),
            dtype=torch.int8,
            generator=torch.Generator().manual_seed(154),
        )
        scales = torch.arange(1, 49, dtype=torch.float16).view(3, 4, 4)
        mask = torch.tensor([True, False, False, True])
        counts, codes, s = cap.record_planes((trits, scales), mask)
        self.assertEqual(counts.tolist(), [3, 3, 2, 2, 2, 2, 3, 3])
        unpacked = cap.moe.unpack_trits_d2(codes)
        pos = 0
        for row in range(4):
            for tile in range(2):
                for p in range(2 + int(mask[row])):
                    self.assertTrue(
                        torch.equal(
                            unpacked[pos], trits[p, row, tile * 256 : tile * 256 + 256]
                        )
                    )
                    self.assertTrue(
                        torch.equal(s[pos], scales[p, row, tile * 2 : tile * 2 + 2])
                    )
                    pos += 1
        self.assertEqual(pos, len(codes))
        scales[1, 1, 0] = 0
        with self.assertRaises(ValueError):
            cap.record_planes((trits, scales), mask)
        scales[1, 1, 0] = float("inf")
        with self.assertRaises(ValueError):
            cap.record_planes((trits, scales), mask)


if __name__ == "__main__":
    unittest.main()
