"""Check the external inference report with no GPU, torch or model files."""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ms_gpu", ROOT / "benches/oxide-parity/gemv/ms_gpu.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class BitnetGpuReport(unittest.TestCase):
    def setUp(self):
        prompt, answer = probe.reference()
        self.ids = answer.copy()
        self.ids[2] += 1
        self.runs = [
            {
                "rep": i,
                "tokens": self.ids.copy(),
                "first_diff": 2,
                "seconds": s,
                "end_to_end": 256 / s,
                "decode": 255 / (s - 0.02),
                "prefill_ms": 10,
                "peak_mib": 123.0,
            }
            for i, s in enumerate((20, 1, 2, 3, 4, 5, 6))
        ]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "records.jsonl"

        def labels(seq):
            return [
                {
                    "pos": i,
                    "target": t,
                    "winner": t,
                    "rank": 1,
                    "gap": 0.0,
                    "margin": 0.5,
                    "nll": math.log(2),
                }
                for i, t in enumerate((prompt + seq)[1:], 1)
            ]

        self.arms = [
            {"label": key, "rows": labels(seq)}
            for key, seq in (("self", self.ids), ("teacher", answer), ("dense", answer))
        ]
        self.arms[1]["rows"][len(prompt) + 1].update(
            winner=self.ids[2], gap=0.5, rank=2
        )

    def save(self):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.runs))
        return self.path

    def test_one_warmup_and_different_histories(self):
        trace = self.save()
        replay = trace.with_suffix(".json")
        replay.write_text(json.dumps(self.arms))
        out = probe.report(trace, replay)
        self.assertAlmostEqual(out["end_to_end"], (256 / 3 + 256 / 4) / 2)
        self.assertEqual(out["warm_range"], [256 / 6, 256])
        self.assertEqual(out["prefix"], 2)
        teacher = out["histories"]["teacher"]
        self.assertEqual(
            (teacher["matches"], teacher["top5"], teacher["prefix"]), (255, 256, 2)
        )
        self.assertAlmostEqual(teacher["ppl"], 2)
        self.assertEqual(out["histories"]["dense"]["matches"], 256)
        self.assertNotIn("self", out["histories"])

    def test_incomplete_or_reordered(self):
        self.runs.reverse()
        with self.assertRaises(ValueError):
            probe.report(self.save())
        self.runs.pop()
        with self.assertRaises(ValueError):
            probe.report(self.save())

    def test_inconsistent_values(self):
        for key, bad in [
            ("seconds", 0),
            ("decode", float("nan")),
            ("tokens", self.ids[:-1]),
            ("tokens", [True] + self.ids[1:]),
            ("rep", True),
            ("tokens", [0] * 256),
            ("peak_mib", float("inf")),
            ("first_diff", 1),
            ("prefill_ms", 5000),
            ("end_to_end", 999),
        ]:
            with self.subTest(key=key):
                old = self.runs[1][key]
                self.runs[1][key] = bad
                with self.assertRaises(ValueError):
                    probe.report(self.save())
                self.runs[1][key] = old

    def test_malformed_history(self):
        for arm, idx, change in [
            (0, 10, {"winner": 1, "rank": 2, "gap": 0.5}),
            (1, 0, {"margin": 1.0}),
            (1, 7, {"winner": 2, "gap": 0.1}),
            (1, 7, {"winner": 2}),
            (1, 7, {"winner": 2, "gap": 0.0, "rank": 1, "margin": 0.0}),
            (1, 10, {"rank": False}),
            (1, 7, {"pos": 9}),
            (1, 10, {"target": -1}),
            (2, 11, {"nll": float("nan")}),
            (2, 12, {"margin": -1}),
            (2, 8, {"gap": 42.0, "rank": 2}),
        ]:
            with self.subTest(arm=arm, index=idx, change=change):
                rows = self.arms[arm]["rows"]
                old = rows[idx]
                rows[idx] = dict(old, **change)
                with self.assertRaises(ValueError):
                    probe.replay_scores(self.arms, self.ids)
                rows[idx] = old
        self.arms[-1]["rows"].pop()
        with self.assertRaises(ValueError):
            probe.replay_scores(self.arms, self.ids)
        with self.assertRaises(ValueError):
            probe.replay_scores(self.arms[:2], self.ids)


if __name__ == "__main__":
    unittest.main()
