"""Boundaries of the direct two-plane training experiment. No dataset needed."""

import runpy
import unittest
from pathlib import Path

study = runpy.run_path(Path(__file__).resolve().parents[1] / "run-eat-probes.py")


def row(arm, h):
    return {
        "arm": arm,
        "seed": 101,
        "shift": [h, 7],
        "curve": [{"eval": {"loss_sum": abs(h - 6) + abs(h - 7)}}],
    }


class FiniteProbes(unittest.TestCase):
    def setUp(self):
        self.grid = [row(arm, h) for arm in study["ARMS"] for h in range(12)]

    def test_freeze_ties_and_do_not_duplicate_fixed_rates(self):
        choices = study["selection"](self.grid)
        self.assertEqual(set(choices.values()), {(6, 7)})
        schedule = list(study["jobs"](choices))
        self.assertEqual(len(schedule), 100)
        self.assertEqual(len(set(schedule)), len(schedule))
        choices.update(probe3=(7, 7), probe8=(7, 7))
        self.assertEqual(len(set(study["jobs"](choices))), 80)
        self.assertEqual({key[3] for key in schedule}, set(range(1, 6)))

    def test_refuse_bad_grid_and_nonmatching_reference(self):
        for grid in (
            self.grid[:-1],
            self.grid + self.grid[:1],
            self.grid + [row("probe4", 7)],
        ):
            with self.assertRaises(ValueError):
                study["selection"](grid)
        self.grid[0]["curve"][0]["eval"]["loss_sum"] = 0
        with self.assertRaisesRegex(ValueError, "adjacent rate"):
            study["selection"](self.grid)

    def test_replay_checks_bank_diagnostics_and_numerator(self):
        sample = {
            "at": 0,
            "eval": {"bank": "a"},
            "stats": {"changes": 3},
            "probes": {"retained": [1]},
            "numerator_reversals": 3,
            "train_us": 4,
        }

        def report(**fields):
            return {"arm": "probe1", "curve": [sample | fields]}

        study["compare"](report(), report(train_us=150))
        for change in (
            {"numerator_reversals": 1},
            {"probes": {}},
            {"eval": {"bank": "b"}},
            {"stats": {"changes": 1}},
        ):
            with self.assertRaises(ValueError):
                study["compare"](report(), report(**change))
