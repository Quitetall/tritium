"""Model-free controls for the Qwen4 development pilot."""

import runpy
import unittest
from pathlib import Path

PILOT = runpy.run_path(Path(__file__).resolve().parents[1] / "qwen4-foundation-bench.py")


class Qwen4PilotTests(unittest.TestCase):
    def setUp(self):
        self.requests = [dict(id=f"count/{i}", max_new_tokens=3) for i in range(6)]
        self.rows = [dict(event="response", id=r["id"], first_visible_seconds=1,
                          result=dict(text="123", finish_reason="length", completion_tokens=3,
                                      prompt_tokens=10, first_token_seconds=1, elapsed_seconds=2))
                     for r in self.requests]

    def report(self):
        return PILOT["summarize"](self.requests, self.rows)

    def test_first_request_is_not_a_warm_measurement(self):
        self.rows[0]["result"]["elapsed_seconds"] = 5
        report = self.report()
        self.assertEqual(report["first"]["post_first_tok_s"], 0.5)
        self.assertEqual(report["warm_median"]["post_first_tok_s"], 2)

    def test_greedy_drift_and_bad_counts_fail_closed(self):
        for field, value in (("text", "321"), ("completion_tokens", 2), ("elapsed_seconds", 0),
                             ("first_token_seconds", 3), ("finish_reason", "error")):
            with self.subTest(field=field):
                result = self.rows[-1]["result"]
                old = result[field]
                result[field] = value
                with self.assertRaises(ValueError):
                    self.report()
                result[field] = old

    def test_missing_duplicate_or_reordered_outputs_are_rejected(self):
        for bad in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1],
                    [self.rows[1], *self.rows[1:]]):
            with self.assertRaises(ValueError):
                PILOT["summarize"](self.requests, bad)

    def test_truncated_chat_is_not_a_pass(self):
        self.requests.append(dict(id="chat/test", max_new_tokens=3, meta={"checks": {}}))
        self.rows.append(dict(self.rows[0], id="chat/test"))
        scores = self.report()["tasks"]["chat"]
        self.assertEqual((scores["truncated"], scores["correct"], scores["n"]), (1, 0, 1))
