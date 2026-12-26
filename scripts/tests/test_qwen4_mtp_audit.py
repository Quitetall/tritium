"""CPU fixtures for the native Qwen4 calibration evidence."""

import copy
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import qwen4_mtp_audit as audit


def step(depth, accepted, proposed=None):
    return {
        "depth": depth,
        "accepted": accepted,
        "proposed": depth if proposed is None else proposed,
        "draft": 0.25 if depth else 0.0,
        "verify": 0.5,
        "seconds": 0.75 if depth else 0.5,
    }


def request(i, leg, limit):
    trial = leg % 4 in (1, 2)
    # One verified pair, then irreversible retirement.
    times = list(range(1, limit + 1))
    if trial:
        times[2] = times[1]
    return {
        "stage": "bench",
        "id": i,
        "adaptive": trial,
        "block": leg // 4,
        "leg": leg % 4,
        "depth": 0,
        "prompt": [9, 10],
        "tokens": [7] * limit,
        "position": limit + 1,
        "times": times,
        "rounds": [step(1, 1)] + [step(0, 0)] * (limit - 3) if trial else [],
        "seconds": limit + 1,
    }


class CalibrationTests(unittest.TestCase):
    def test_verified_prefix_and_irreversible_retirement(self):
        row = request("a", 1, 5)
        audit.check_rounds(row, 5)
        row["rounds"][1] = step(1, 0, 0)  # Draft predicts a stop.
        audit.check_rounds(row, 5)
        row["rounds"] = [step(0, 0), step(1, 1), step(0, 0)]
        row["times"] = [1, 2, 3, 3, 4]
        with self.assertRaisesRegex(ValueError, "stale KV"):
            audit.check_rounds(row, 5)

    def test_rejects_bad_rounds(self):
        for change in [
            {"accepted": 2},
            {"accepted": True},
            {"proposed": 0},
            {"depth": 3},
            {"seconds": float("nan")},
            {"draft": -1},
            {"verify": 0.1},
            {"draft": 1, "seconds": 1.5},
        ]:
            row = request("a", 1, 4)
            row["rounds"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_rounds(row, 4)
        row = request("a", 1, 5)
        row["rounds"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.check_rounds(row, 5)
        row = request("a", 1, 5)
        row["times"][2] = 2.2
        with self.assertRaisesRegex(ValueError, "span"):
            audit.check_rounds(row, 5)

    def test_rejects_correctly_repeated_wrong_history(self):
        # The 34 answers total 2,832 visible tokens. Only the signature is synthetic.
        prompts = [{"id": i, "max_new_tokens": 83 + (i < 10)} for i in range(34)]
        rows = [
            request(p["id"], leg, p["max_new_tokens"])
            for leg in range(20)
            for p in prompts
        ]
        ids = [(r["id"], r["prompt"], r["tokens"], r["position"]) for r in rows[:34]]
        pin = audit.sha(json.dumps(ids, separators=(",", ":")).encode())
        with patch.object(audit, "SERIAL", pin):
            audit.validate_legs(rows, prompts)
            for field, value in (
                ("adaptive", True),
                ("id", 7),
                ("seconds", math.inf),
                ("position", 1),
                ("leg", 1),
                ("rounds", [step(0, 0)]),
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    audit.validate_legs([rows[0] | {field: value}, *rows[1:]], prompts)
            rows[0]["tokens"][1] = 248044
            with self.assertRaisesRegex(ValueError, "stop"):
                audit.validate_legs(rows, prompts)
            rows[0]["tokens"][1] = 1
            with self.assertRaisesRegex(ValueError, "divergence"):
                audit.validate_legs(rows, prompts)
            for r in rows[::34]:
                r["tokens"][1] = 1
            with self.assertRaisesRegex(ValueError, "frozen serial"):
                audit.validate_legs(rows, prompts)
            with self.assertRaisesRegex(ValueError, "five full"):
                audit.validate_legs(rows[:-34], prompts)

    def test_bootstrap_predictions_compare_to_cpu_and_target_separately(self):
        # 14 sequences, 1,067 HC rows, 383 draft sites.
        traces = []
        controls = []
        guesses = []
        for i in range(14):
            n = 27 + int(i < 5)
            size = 76 + int(i < 3)
            traces.append(
                {
                    "id": i,
                    "tokens": [7] * size + [248046],
                    "prompt": size - n,
                    "hc": [0] * size,
                }
            )
            controls.append({"id": i, "chains": [[7]] * (n - 1) + [[248044]]})
            guesses.append({"id": i, "rows": size, "guesses": [7] * (n - 1) + [None]})
        self.assertEqual(audit.oracle(guesses, traces, controls)["stops"], 14)
        guesses[0]["guesses"][0] = 8
        report = audit.oracle(guesses, traces, controls)
        self.assertEqual(
            (report["target_hits"], report["bf16_cpu_hits"], report["vs_cpu_bf16"]),
            (382, 383, 382),
        )
        guesses[0]["guesses"].pop()
        with self.assertRaises(ValueError):
            audit.oracle(guesses, traces, controls)
        with self.assertRaises(ValueError):
            audit.oracle(guesses[::-1], traces, controls)

    def test_paired_unit_is_a_block(self):
        result = audit.paired([10, 12, 14, 12] * 5)
        self.assertEqual(result["pairs"], [[11, 13]] * 5)
        self.assertEqual(result["ci95"], [2, 2])
        values = [v for k in range(5) for v in (10, 10 + k, 10 + k, 10)]
        self.assertAlmostEqual(
            audit.paired(values)["ci95"][0], 2 - 2.776445 / math.sqrt(2)
        )
        with self.assertRaises(ValueError):
            audit.paired(values[:4])

    def test_telemetry_must_cover_the_same_process_and_run(self):
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / "target"
            binary.touch()

            def stamp(t):
                return f"2026-12-19T14:00:{t:02}+00:00"

            logs = [
                "NVIDIA GeForce RTX 4090, GPU-abc, driver",
                f"{stamp(0)} a starting",
                *[f"block {j // 4} leg {j % 4} depth 0" for j in range(20)],
                f"{stamp(9)} a status 0",
            ]
            rows = [
                {
                    "utc": stamp(t),
                    "gpu": "4299, 30, 100, 1500, 49",
                    "cpu": "some avg10=1.0 avg60=0.00",
                    "procs": [["12", str(binary), "18000"]],
                    "other": [],
                }
                for t in range(1, 9)
            ]
            self.assertEqual(
                audit.telemetry(rows, logs, "a", 6, binary)["peak_mib"], 18000
            )
            with self.assertRaisesRegex(ValueError, "missing telemetry interval"):
                audit.telemetry([rows[0], *rows[3:]], logs, "a", 6, binary)
            for change in [
                {"other": [1]},
                {"utc": stamp(9)},
                {"procs": [["24", str(binary), "128"]]},
            ]:
                bad = copy.deepcopy(rows)
                bad[3].update(change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.telemetry(bad, logs, "a", 6, binary)
            for s, l in (
                (rows[:3], logs),
                (rows, logs[:-1]),
                (rows, logs[1:]),
                (rows, logs[:3] + logs[4:]),
            ):
                with self.assertRaises(ValueError):
                    audit.telemetry(s, l, "a", 6, binary)
            with self.assertRaisesRegex(ValueError, "executable"):
                audit.telemetry(rows, logs, "a", 6, Path(tmp))

    def test_aggregate_excludes_stops_from_output_accounting(self):
        rows = [
            request(name, 1, 5) for name in ("count/0", "count/1", "gsm8k/0", "chat/0")
        ]
        rows[-1]["tokens"][-1] = 248046
        metrics = audit.totals(rows)
        self.assertEqual(metrics["visible_tokens"], 19)
        self.assertEqual(metrics["requests"], 4)
        self.assertEqual(metrics["tps"], 19 / 24)
        self.assertEqual(metrics["arrival_ms"]["n"], 15)
        self.assertEqual(metrics["proposed"], 4)
        self.assertEqual(metrics["accepted"], 4)
        self.assertIsNone(metrics["reject_ms"])

    def test_rejects_unpinned_input_before_reading_launches(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "wrong"
            file.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "wrong frozen input"):
                audit.audit(file, file, file, file)
