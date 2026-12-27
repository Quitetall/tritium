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

    def test_bin_credit_grid_requires_previous_probe8_selection(self):
        arms = study["BIN_ARMS"]
        grid = [row(arm, h) for arm in arms for h in range(12)]
        with self.assertRaisesRegex(ValueError, "probe8 rate"):
            study["selection"](grid, arms)
        grid[7]["curve"][0]["eval"]["loss_sum"] = 0
        selected = study["selection"](grid, arms)
        self.assertEqual(selected["probe8"], (7, 7))
        plan = list(study["jobs"](selected, arms))
        self.assertEqual(len(plan), len(set(plan)))
        self.assertEqual(len(plan), 90)
        with self.assertRaisesRegex(ValueError, "incomplete grid"):
            study["selection"](grid[:-1], arms)
        with self.assertRaisesRegex(ValueError, "repeated tuning input"):
            study["selection"](grid + grid[:1], arms)

    def test_check_retention_against_new_transitions(self):
        def check(n, value, transitions):
            p = {
                "stats": {"transitions": transitions},
                "seeded": n,
                "excess_kept": value,
            }
            return study["retained"]("bin_keep", p, (2, 60, 4))

        self.assertEqual(check(4, 124, 7), (4, 124, 7))
        self.assertEqual(check(2, 60, 4), (2, 60, 4))
        for bad in ((3, 60, 5), (1, 61, 5), (3, 93, 6), (4, 64, 5), (3, 61, 4)):
            with self.assertRaises(ValueError):
                check(*bad)
        with self.assertRaises(ValueError):
            study["retained"]("probe8_keep", {}, (0, 0, 0))
        with self.assertRaises(ValueError):
            study["retained"]("bin", {"seeded": 0}, (0, 0, 0))

    def test_previous_bank_and_all_probe_histograms_must_match(self):
        ref = {"bank": "b", "numerator_reversals": "2", "negative": "0 1", "skips": "0"}
        sample = {
            "eval": {"bank": "b"},
            "stats": {"skips": 0},
            "numerator_reversals": 2,
            "probes": {"negative": [0, 1]},
        }
        study["match_probe"](ref, sample)
        for previous in (None, ref | {"bank": "c"}, ref | {"negative": "1 0"}):
            with self.assertRaisesRegex(ValueError, "control drift"):
                study["match_probe"](previous, sample)
