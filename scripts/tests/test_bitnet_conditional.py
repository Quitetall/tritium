"""BitNet conditional trace checks independent of any GPU or weights."""

import importlib.util
import math
from pathlib import Path
import unittest


root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "conditional", root / "benches/oxide-parity/gemv/conditional.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class Conditional(unittest.TestCase):
    def setUp(self):
        self.ref = dict(token_ids=[1]*6, greedy_ids=[1]*256, eval_ids=[1]*262, perplexity=4.)
        self.rows = [dict(mode=m, pos=i, target=1, winner=1, rank=1, margin=0.5, gap=0.,
                          winning_logit=1., nll=math.log(2 if i < 6 else 4))
                     for m, start in enumerate([6, 6, 1]) for i in range(start, 262)]

    def test_prefix_and_conditioning(self):
        for i in (17, 273):
            self.rows[i].update(winner=3, gap=1., rank=2)
        self.rows[19].update(winner=2, gap=0.5, rank=8)
        row = probe.summary(self.rows, self.ref)
        self.assertEqual(row["free"]["prefix"], 17)
        self.assertEqual(row["free"]["matches"], 254)
        self.assertEqual(row["forced"]["matches"], 255)
        self.assertEqual(row["batch_vs_step"]["equal"], 255)
        self.assertEqual(row["tokenwise"]["prefix"], 256)
        self.assertAlmostEqual(row["forced"]["continuation_ppl"], 4.0)
        self.assertAlmostEqual(row["tokenwise"]["sequence_ppl"], 2**(517/261))
        self.assertNotIn("continuation_ppl", row["free"])

    def test_malformed_or_incomplete_trace(self):
        for rows in [self.rows[1:], self.rows[::-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                probe.summary(rows, self.ref)
        for patch in [dict(target=7), dict(pos=7), dict(rank=2), dict(rank=True),
                      dict(winner=-1), dict(mode=3), dict(winning_logit=math.inf),
                      dict(nll=math.nan), dict(gap=-0.1), dict(nll=25.), dict(margin=-1),
                      dict(rank=2, winner=2, gap=1.), dict(nll=2.)]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                probe.summary([dict(self.rows[0], **patch), *self.rows[1:]], self.ref)


if __name__ == "__main__":
    unittest.main()
