"""CPU-only regression cases for the local Ada harness."""

import tempfile
import unittest
from pathlib import Path

from scripts import ada_performance as h


def idle():
    return {
        "other": [],
        "enc": 0,
        "dec": 0,
        "stress": False,
        "ours": [],
        "services": [],
        "util": 1,
        "temp": 35,
        "watts": 31,
        "mhz": 1800,
        "io": 0,
        "host": 32000,
        "free": 22450,
        "load": 2,
        "psi": 0,
        "idle": 96,
    }


class Performance(unittest.TestCase):
    def test_admission(self):
        s = idle()
        for mode in ("serial", "adaptive", "bitnet", "calibration"):
            self.assertTrue(h.allowed(s, mode))
            for k, v in [
                ("other", [[123, 1]]),
                ("enc", 1),
                ("dec", 1),
                ("stress", True),
                ("temp", 60),
                ("mhz", float("nan")),
                ("watts", 137),
                ("io", 55),
                ("util", 20),
                ("load", 70),
                ("free", 7999),
            ]:
                self.assertFalse(h.allowed(s | {k: v}, mode))
        self.assertTrue(h.allowed(s | {"free": 22000}, "serial"))
        self.assertFalse(h.allowed(s | {"free": 22449}, "adaptive"))
        self.assertFalse(h.allowed(s | {"psi": 2.5}, "calibration"))
        self.assertFalse(h.allowed(s | {"services": ["busy"]}, "serial"))

    def test_bad_telemetry(self):
        s = idle() | {"ours": [[1, 15000]], "at": 1}
        self.assertEqual(
            h.telemetry([s, s | {"at": 2}], "adaptive", 1)["peak_mib"], 15000
        )
        for k, v in [
            ("other", [[2, 1]]),
            ("at", 1),
            ("at", 4),
            ("enc", 1),
            ("free", 1499),
            ("load", 121),
            ("temp", 72),
            ("ours", [[1, 19801]]),
        ]:
            with self.assertRaises(ValueError):
                h.telemetry([s, s | {"at": 2, k: v}], "adaptive", 1)

    def test_sustained(self):
        legs = [{"median": 1, "schedule": "selected"}] + [
            {"median": 800, "schedule": "selected"} for _ in range(5)
        ]
        self.assertTrue(h.bit_summary(legs)["met"])
        legs[-1]["median"] = 799.99
        self.assertFalse(h.bit_summary(legs)["met"])
        with self.assertRaises(ValueError):
            h.bit_summary(legs[:5])
        legs[0]["schedule"] = "other"
        with self.assertRaises(ValueError):
            h.bit_summary(legs)

    def test_calibration_decision(self):
        good = {"ci95": [1, 4], "ratio": 1.04}
        bad = {"ci95": [0, 4], "ratio": 1.06}
        data = {"tps": good, "chat": good, "gsm8k": bad}
        h.calibration_gate({"metrics": data})
        for key in ("chat", "tps"):
            with self.assertRaises(ValueError):
                h.calibration_gate({"metrics": data | {key: bad}})
        with self.assertRaises(ValueError):
            h.calibration_gate({"metrics": data | {"tps": good | {"ratio": 1.025}}})

    def test_paired_and_absolute_are_separate(self):
        def legs(a, b):
            return [
                {
                    "arm": "serial" if role == "A" else "adaptive",
                    "warm": dict.fromkeys(
                        ("mixed", "chat", "math", "count"), a if role == "A" else b
                    ),
                }
                for role in h.ABBA
            ]

        absolute = h.qwen_summary(legs(149, 150), "serial")
        self.assertTrue(absolute["met"])
        self.assertFalse(absolute["paired_improvement"])
        paired = h.qwen_summary(legs(100, 110), "serial")
        self.assertFalse(paired["met"])
        self.assertTrue(paired["paired_improvement"])
        for invalid in (legs(100, 110)[:-1], list(reversed(legs(100, 110)[1:]))):
            with self.assertRaises(ValueError):
                h.qwen_summary(invalid, "serial")
        wrong = legs(100, 110)
        wrong[1], wrong[0] = wrong[0], wrong[1]
        with self.assertRaises(ValueError):
            h.qwen_summary(wrong, "serial")

    def test_replay_refuses_partial_or_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            h.write(path / "summary.json", {"files": {}})
            (path / "extra").touch()
            with self.assertRaisesRegex(ValueError, "changed"):
                h.replay(path)
            (path / "excluded.json").touch()
            with self.assertRaisesRegex(ValueError, "excluded"):
                h.replay(path)

    def test_monitor_refuses_busy_before_launch(self):
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(h.time, "sleep"),
            patch.object(h, "observe", return_value=((1, 1), idle() | {"enc": 1})),
            patch.object(h.sp, "Popen") as launch,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "busy"):
                h.monitor(root / "job", [Path(__file__)], {}, "bitnet", root / "lock")
            launch.assert_not_called()

    def test_bitnet_denominator_and_drift(self):
        from unittest.mock import patch

        log = """Oxide BitNet decode graph and greedy argmax active
Oxide five-trit projections active
Oxide BitNet prefill active
Oxide bounded FP16 greedy head active
head: Cascade
decode cache hit schedule
BitNet GGUF read_us=120 runner_setup_us=456"""
        tokens = list(range(256))
        rows = [
            {
                "tokens": tokens.copy(),
                "chain": 64,
                "first_divergence": 109,
                "prompt": 6,
                "rep": i,
                "prefill_us": 20000 if i else 200000,
                "decode_us": 300000,
                "decode_tps": 850,
            }
            for i in range(7)
        ]
        with patch.object(h, "TOKENS", h.q.canonical_hash(tokens)):
            result = h.bit_metrics(rows, log, h.LOGITS)
            self.assertEqual(result["median"], 800)
            self.assertEqual(result["decode_tps"], 850)
            for field, value in [
                ("chain", 1),
                ("prompt", 1),
                ("rep", 0),
                ("first_divergence", 108),
                ("prefill_us", 0),
                ("decode_tps", 900),
                ("tokens", [1] * 256),
            ]:
                with self.assertRaises(ValueError):
                    h.bit_metrics(
                        [*rows[:-1], rows[-1] | {field: value}], log, h.LOGITS
                    )
            with self.assertRaises(ValueError):
                h.bit_metrics(rows, log, "wrong")
            with self.assertRaises(ValueError):
                h.bit_metrics(rows, log, h.LOGITS, True)

    def test_nonpositive_lower_bound_rejected(self):
        legs = []
        for i, role in enumerate(h.ABBA):
            rate = 100 if role == "A" else (200 if i < 4 else 99)
            legs.append(
                {
                    "arm": "serial" if role == "A" else "adaptive",
                    "warm": dict.fromkeys(("mixed", "chat", "math", "count"), rate),
                }
            )
        out = h.qwen_summary(legs, "serial")
        self.assertGreater(out["metrics"]["mixed"]["change"], 0.025)
        self.assertFalse(out["paired_improvement"])

    def test_recorded_process(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def series(name, rows):
                (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

            before = [idle() | {"at": i} for i in range(5)]
            series("before.jsonl", before)
            h.write(folder / "command.json", {"start": 4.2})
            h.write(
                folder / "exit.json",
                {"pid": 15, "status": 0, "finish": 5.4, "elapsed": 1.2},
            )
            live = [idle() | {"at": t, "ours": [[15, 900]]} for t in (4.5, 5)]
            series("samples.jsonl", live)
            self.assertEqual(h.verify_folder(folder, "bitnet")["peak_mib"], 900)
            for change in ({"ours": [[25, 100]]}, {"other": [[25, 100]]}, {"at": 7}):
                series("samples.jsonl", [live[0], live[1] | change])
                with self.assertRaises(ValueError):
                    h.verify_folder(folder, "bitnet")
            series("samples.jsonl", live)
            series("before.jsonl", [*before[:-1], before[-1] | {"stress": True}])
            with self.assertRaises(ValueError):
                h.verify_folder(folder, "bitnet")
