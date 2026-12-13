"""Model-free controls for the Qwen4 development pilot."""

import runpy
import tempfile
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

    def test_pair_requires_shared_inputs_not_identical_free_vram(self):
        key = PILOT["comparison_key"]
        run = dict(schema=PILOT["PILOT"], qualification=False, dataset_sha256=PILOT["DIGESTS"],
                   source_metadata_revision=PILOT["REVISION"], pre_read=True, revision="commit",
                   binary_sha256="binary", machine="fixture", kernel="kernel",
                   cuda_visible="0", rayon="8", gpu_csv="gpu,uuid,driver,total,22000")
        table = dict(bytes=20800466144, seconds=110, blake3=PILOT["PLE_BLAKE3"])
        ready = dict(device={"Cuda": 0}, context=2048, event="ready", pre_read=table)
        expected = key(run, ready)
        self.assertEqual(expected, key(dict(run, gpu_csv="gpu,uuid,driver,total,21999"), ready))
        self.assertNotEqual(expected, key(dict(run, binary_sha256="different"), ready))
        with self.assertRaisesRegex(ValueError, "invalid table"):
            key(run, dict(ready, pre_read=dict(table, blake3="1" * 64)))
        with self.assertRaises(ValueError):
            key(dict(run, pre_read=False), ready)

    def test_missing_or_unbound_summary_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                PILOT["replay"](directory, self.requests)
            PILOT["write"](directory / "summary.json", {"run_sha256": "unbound"})
            PILOT["write"](directory / "run.json", {})
            with self.assertRaisesRegex(ValueError, "changed pilot"):
                PILOT["replay"](directory, self.requests)
            with self.assertRaises(FileExistsError):
                PILOT["write"](directory / "run.json", {"replaced": True})
