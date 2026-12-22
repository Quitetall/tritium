"""Independent scalar checks for the CPU SALT research harness."""

from pathlib import Path
import sys
import unittest

try:
    import torch
    import safetensors  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    # Keep the CLI's source-only package resolution out of other tests.
    from types import ModuleType
    from unittest.mock import patch

    scripts = Path(__file__).resolve().parents[1]
    source = scripts.parent / "crates/tritium-py/python/tritium"
    # Installed wheels can predate the checkout's research modules.
    with patch.dict(sys.modules), patch.object(sys, "path", [str(scripts), *sys.path]):
        for key in list(sys.modules):
            if key == "tritium" or key.startswith("tritium."):
                del sys.modules[key]
        for key, directory in (("tritium", source), ("tritium.torch", source / "torch")):
            module = ModuleType(key)
            module.__path__ = [str(directory)]
            sys.modules[key] = module
        import salt_frontier as probe


@unittest.skipIf(torch is None, "requires torch and safetensors")
class Frontier(unittest.TestCase):
    def test_canonical_b3_tiles_and_dense_payload(self):
        values = torch.tensor([1, 0, -1, 1] * 128, dtype=torch.int8)
        data = probe.b3_tile_bytes(values)
        self.assertEqual(data.shape, (2, 52))
        for tile, raw in zip(values.reshape(-1, 256), data.tolist()):
            digits = [v + 1 for v in tile.tolist()] + [1] * 4
            self.assertEqual(raw, [sum(digits[i + j] * 3**j for j in range(5))
                                   for i in range(0, 260, 5)])
        self.assertEqual(probe.payload(values[None, :], torch.ones(1, 4).half()), (136,112))
        with self.assertRaises(ValueError):
            probe.b3_tile_bytes(values + 1)

    def test_constant_and_zero_groups(self):
        for p in range(1,5):
            w = torch.tensor([[0.0] * 128 + [1.] * 128])
            t,s = probe.geometric(w, torch.ones(256), p)
            self.assertTrue(((t >= -1) & (t <= 1)).all())
            self.assertTrue(torch.allclose(probe.dequantize_planes(t, s), w, atol=0.001))

    def test_budget_and_nonconcave_ties(self):
        # Refining tile zero twice helps more than its first change.
        gains = torch.tensor([[1.,3.,2.],[9.,2.,1.]])
        self.assertEqual(probe.choose(gains,5).tolist(),[3,1,1])
        for b in range(3,10):
            a = probe.choose(gains,b)
            self.assertTrue(((1<=a) & (a<=3)).all())
            self.assertEqual(a.sum(),b)
        for b in (0,10):
            with self.assertRaises(ValueError):
                probe.choose(gains,b)

    def test_selection_and_routing_use_only_calibration_ids(self):
        ids = torch.arange(40).repeat(33,1)
        experts = probe.select_experts(ids)
        self.assertEqual(experts[0], 0)
        self.assertEqual(experts[-1],39)
        self.assertEqual(len(set(experts)),8)
        weights = ids * .01
        x, scores = probe.samples((ids,ids,weights),12)
        self.assertEqual(x.shape, ids.shape)
        self.assertTrue(torch.equal(weights[:,12],scores))

    def test_whole_row_budget_matches_exhaustive_projection(self):
        torch.set_num_threads(2)
        gen = torch.Generator().manual_seed(43)
        x = torch.randn(15, 768, generator=gen, dtype=torch.float64)
        weight, base, extra = [torch.randn(2, 768, dtype=torch.float64, generator=gen)
                               for _ in range(3)]
        loss, flags = probe.row_costs(weight, base, extra, x)
        best, select = probe.optimal_rows(loss, flags)
        brute = torch.full_like(best, torch.inf)
        for f in flags:
            for g in flags:
                mask = torch.stack([f,g]).bool()
                approx = torch.where(mask.repeat_interleave(256, dim=1), extra, base)
                cost = ((weight-approx) @ x.T).square().sum()
                k = int(mask.sum())
                brute[k] = min(brute[k], cost)
        torch.testing.assert_close(best,brute)
        for k in range(7):
            mask = select(k)
            self.assertEqual(int(mask.sum()), k)
            approx = torch.where(mask.repeat_interleave(256, dim=1), extra, base)
            torch.testing.assert_close(((weight-approx) @ x.T).square().sum(), brute[k])
        with self.assertRaises(ValueError):
            select(7)

    def test_anchor_and_mixed_budget(self):
        torch.set_num_threads(2)
        gen = torch.Generator().manual_seed(166)
        w = torch.randn(16,512,generator=gen)
        x, y = [torch.randn(n,512,generator=gen) for n in (8,31)]
        stored = probe.geometric(w,torch.ones(512),2)
        r = probe.evaluate(w, stored, x, y, torch.ones(len(y)), "fixture", "anchored")
        trials = {t["method"]:t for t in r["records"]}
        self.assertEqual(len(trials),21)
        control = trials["stored-gptq"]
        for prior in [32,128,512,2048]:
            item = trials[f"anchor-{prior}"]
            self.assertLessEqual(item["relative_weight"],control["relative_weight"]*1.010001)
            self.assertLessEqual(item["calibration"], control["calibration"] + 1e-10)
        for k in (1,2,4,6,7):
            opt = trials[f"upgrade-row-{k}"]
            self.assertEqual(opt["b3_bpw"], (2 + k/8)*1.75 + 1/256)
            self.assertEqual(opt["tiles"], [0,32-4*k,4*k])
            for metric in ("weight", "output"):
                self.assertLessEqual(opt["calibration"], trials[f"upgrade-{metric}-{k}"]["calibration"] + 1e-10)

    def test_full_grid_and_refit(self):
        torch.set_num_threads(2)
        gen = torch.Generator().manual_seed(321)
        x, y = [torch.randn(n, 256, generator=gen) for n in (44, 33)]
        w = torch.randn(16, 256, generator=gen)
        stored = probe.geometric(w, torch.ones(256), 2)
        records = probe.evaluate(w, stored, x, y, torch.ones(len(y)), "fixture")["records"]
        r = {v["method"]:v for v in records}
        self.assertEqual(len(records), 28)
        self.assertEqual(len(r),len(records))
        self.assertLessEqual(r["stored-refit"]["calibration"],r["stored-gptq"]["calibration"])
        self.assertEqual(r["geometric-p2"]["b3_bpw"],3.5)
        self.assertEqual(r["geometric-p2"]["d2_bpw"],4.25)
        for v in records:
            self.assertEqual(v["held"],v["held_route"])
            if "tiles" in v:
                self.assertEqual(sum(v["tiles"]),16)
                self.assertAlmostEqual(v["b3_bpw"],1.75*int(v["method"].split("-")[-1])/4 + 2/256)


if __name__ == "__main__":
    unittest.main()
