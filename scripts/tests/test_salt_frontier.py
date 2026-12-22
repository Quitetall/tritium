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
        import salt_moe_output as moe
        import salt_route_budget as route


@unittest.skipIf(torch is None, "requires torch and safetensors")
class Frontier(unittest.TestCase):
    def test_allocation_bounds_against_full_enumeration(self):
        from itertools import product
        import numpy as np

        rng = np.random.default_rng(7251)
        for _ in range(10):
            gain = rng.integers(-3, 9, size=(5, 4))
            gain[:, 0] = 0
            hits = rng.integers(0, 6, size=5)
            for whole in (False, True):
                options = (0, 3) if whole else range(4)
                for space, limit in [(0, 0), (3, 0), (5, 13), (6, 99), (15, 99)]:
                    best = max(sum(gain[i, x] for i, x in enumerate(p))
                               for p in product(options, repeat=5)
                               if sum(p) <= space and hits @ p <= limit)
                    row = route.solve(gain, hits, space, limit, whole=whole)
                    plan = row["plan"]
                    self.assertTrue(all(x in options for x in plan))
                    self.assertLessEqual(sum(plan), space)
                    self.assertLessEqual(hits @ plan, limit)
                    self.assertEqual(row["gain"], sum(gain[i, x] for i, x in enumerate(plan)))
                    self.assertLessEqual(row["gain"], best)
                    self.assertGreaterEqual(row["upper"]+1e-8, best)
                    if limit == 99:
                        self.assertEqual(row["gain"], best)
        for bad in [np.zeros((5, 3)), np.ones((5, 4)), np.full((5, 4), np.nan)]:
            with self.assertRaises(ValueError):
                route.solve(bad, hits, 2, 99)

    def test_reserve_limits_and_zero_reserve_control(self):
        from unittest.mock import patch
        import numpy as np

        cal = [dict(p2_loss=10., p3_loss=2.*i, gate_loss=4.+i, down_loss=5.-i)
               for i in range(4)]
        counts = dict(serial=np.asarray([21, 9, 5, 2]), reuse8=np.asarray([9, 8, 4, 2]))
        with patch.object(route, "BUDGETS", (1, 2)):
            plain = list(route.policies(cal, counts))
            checks = list(route.policies(cal, counts, reserve=True))
        self.assertEqual(len(checks), 12)
        for row in checks:
            self.assertEqual(row["planes"], "matrix")
            n = row["budget"]
            mode = row["mode"]
            self.assertIn(mode, counts)
            nominal = 3*counts[mode].sum()*n//4
            self.assertEqual(row["nominal"], nominal)
            self.assertEqual(row["limit"], nominal*(100-row["reserve"])//100)
            self.assertLessEqual(row["reads"], row["limit"])
            if row["reserve"] == 0:
                control = next(x for x in plain if x["planes"] == "matrix"
                               and x["mode"] == mode and x["budget"] == n)
                for k, v in control.items():
                    self.assertEqual(row[k], v)

    def test_matrix_cost_and_selective_composition(self):
        ids = torch.tensor([[1, 0], [2, 3]]*4)
        frequency = route.frequencies(ids, 4)
        self.assertEqual(frequency["serial"].tolist(), [4]*4)
        self.assertEqual(frequency["reuse8"].tolist(), [1]*4)
        for plan, maps in [([0]*4, 0), ([3]*4, 0), ([3, 0, 0, 3], 1), ([0, 1, 2, 3], 2)]:
            sizes = route.cost(plan, frequency)
            for key, block in (("b3", 56), ("d2", 68)):
                size = sizes[key]
                table = sum(6+x for x in plan)*block*4096
                self.assertEqual(size["bytes"], table+maps*16)
                self.assertEqual(size["serial"], 4*table)
                self.assertEqual(size["reuse8"], table)
        buf = dict(base=torch.zeros(8, 2))
        for i, name in enumerate(("down_delta", "gate_delta", "changes")):
            buf[name] = torch.full((8, 2, 2), 2.**i)
        pred = route.compose(buf, ids, [0, 1, 2, 3])
        self.assertEqual(pred.tolist(), [[1., 1.], [6., 6.]]*4)
        for bad in [ids[:7], torch.zeros_like(ids), ids+1, ids-1]:
            with self.assertRaises(ValueError):
                route.frequencies(bad, 4)

    def test_complete_mixture_objective_includes_cross_terms(self):
        ids = torch.tensor([[0, 1], [1, 2], [2, 0], [1, 0]])
        generator = torch.Generator().manual_seed(692)
        delta = torch.randn(4, 2, 7, generator=generator, dtype=torch.float64)
        error = torch.randn(4, 7, generator=generator, dtype=torch.float64)
        gain, gram = moe.interactions(error, delta, ids, 3)
        order = moe.greedy(gain, gram)
        current = error.clone()
        remaining = list(range(3))
        for choice in order:
            loss = {i: moe.energy(current - (delta * (ids == i)[..., None]).sum(1))
                    for i in remaining}
            self.assertEqual(choice, min(remaining, key=loss.get))
            current -= (delta * (ids == choice)[..., None]).sum(1)
            remaining.remove(choice)
        self.assertEqual(moe.greedy(torch.zeros(3), torch.zeros(3, 3)), [0, 1, 2])
        with self.assertRaises(ValueError):
            moe.greedy(gain, torch.full((3, 3), float("nan")))

    def test_full_moe_ranking_independent_of_evaluation(self):
        ids = torch.tensor([[0, 2], [1, 2], [1, 0], [0, 1]])
        generator = torch.Generator().manual_seed(939)
        buf = dict(reference=torch.randn(4, 9, generator=generator), base=torch.zeros(4, 9),
                   changes=torch.randn(4, 2, 9, generator=generator))
        rows = [dict(calibration=dict(count=3, route_energy=2-i, p2_loss=i, p3_loss=0.),
                     evaluation=dict(count=i, p2_loss=i)) for i in range(3)]
        before = moe.policies(rows, buf, ids)
        for row in rows:
            del row["evaluation"]
        self.assertEqual(before, moe.policies(rows, buf, ids))
        self.assertEqual(before["hits"], [0, 1, 2])
        self.assertEqual(before["gain"], [2, 1, 0])

    def test_mixed_slot_bytes_and_reuse(self):
        ids = torch.tensor([[1, 2]] * 8)
        for chosen in ([], [0], [1], [0, 1, 2]):
            sizes = moe.storage(ids, chosen, 3)
            for codec, scale in (("b3", 56), ("d2", 68)):
                size = sizes[codec]
                per_plane = moe.WEIGHTS // 256 * scale
                expected = per_plane * (6 + len(chosen)) + (12 if len(chosen) == 1 else 0)
                self.assertEqual(size["bytes"], expected)
                self.assertEqual(size["per_token"], (4 + (1 in chosen) + (2 in chosen))*per_plane)
                self.assertEqual(size["per_token"], 8*size["reuse8"])
        with self.assertRaises(ValueError):
            moe.storage(ids, [1, 1], 3)
        with self.assertRaises(ValueError):
            moe.storage(ids[:7], [], 3)

    def test_zero_sample_expert_and_nonlinear_attribution(self):
        torch.manual_seed(993)
        w, x = torch.randn(32, 256), torch.randn(0, 256)
        t, s = moe.fit_extra(w, torch.zeros_like(w), x)
        self.assertEqual(tuple(t.shape), (1, 32, 256))
        self.assertTrue(torch.isfinite(s).all())
        x = torch.randn(6, 256)
        down = torch.randn(256, 16)
        actual, mid = moe.output(x, w, down)
        a, b = w.chunk(2, dim=0)
        expect = torch.nn.functional.silu(x @ a.T) * (x @ b.T)
        torch.testing.assert_close(mid, expect)
        torch.testing.assert_close(actual, expect @ down.T)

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
