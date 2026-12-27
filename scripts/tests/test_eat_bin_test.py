"""The training manifest must stand alone without a test folder."""

import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

runner = runpy.run_path(Path(__file__).resolve().parents[1] / "run-eat-bin-test.py")


class LockedEvaluation(unittest.TestCase):
    def test_distinct_training_and_reference_cohorts(self):
        jobs = list(runner["order"]())
        self.assertEqual(len(jobs), 120)
        self.assertEqual(len(set(jobs)), 120)
        by_name = {runner["key"](job) for job in jobs}
        self.assertEqual(len(by_name), 120)
        self.assertEqual(set(runner["references"]()), {j for j in jobs if j[-1] <= 5})
        self.assertEqual(
            runner["RATES"],
            {"bin": [6, 7], "probe8": [7, 7], "carry": [1, 1], "ste": [1, 1]},
        )

    def test_training_never_reads_a_test_file(self):
        fn = runner["identities"]
        records = {
            n: h
            for h, n in (l.split() for l in runner["MANIFEST"].read_text().splitlines())
        }
        original = runner["sha"]

        def sha(path):
            if path == runner["MANIFEST"]:
                return original(path)
            self.assertIn("/train-", str(path))
            return records[str(path)]

        with patch.dict(fn.__globals__, {"sha": sha}):
            self.assertEqual(len(fn(Path("."), False)), 4)
            with self.assertRaises(AssertionError):
                fn(Path("."), True)

    def test_missing_training_job_invalidates_snapshot(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp, self.assertRaises(FileNotFoundError):
            runner["snapshot"](Path(temp), runner["references"]())
