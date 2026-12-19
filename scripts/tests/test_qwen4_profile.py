"""Control the offline event replay without using a GPU or checkpoint."""
from pathlib import Path
import runpy
import tempfile
import unittest

PROBE = runpy.run_path(Path(__file__).resolve().parents[1] / "qwen4-profile.py")


class ResidentProfileTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(local_id="candidate", architecture="Qwen4-35B-A3B", format="P2 + Q8 + T2",
                         embedding_bytes=10880243712, layers=40, location={"ple_int8": None},
                         stop_ids=[248044, 248046], context_limit=2048)
        self.rows = [dict(event="start", info=self.info, prompt=[1]*44),
                     dict(event="loaded", batched=True, load_s=9, ops=4)]
        for trial in range(6):
            self.rows.append(dict(event="decode", trial=trial, ids=[42]*128, first_s=0.5,
                                  decode_s=127 if trial else 254, step_us=[1e6 if trial else 2e6]*127))
            if trial == 0:
                self.rows.append(dict(event="text", text="expected"))
        for length in (16, 128, 512, 2048):
            for trial in range(4):
                self.rows.append(dict(event="prefill", trial=trial, tokens=length, gather_s=trial or 90,
                                      executor_s=1, next=2))
        for trial in range(5):
            for kind in ("decode", "prefill"):
                names = ["Experts", "HyperConnection", "DeltaNetProjection"]
                if kind == "decode":
                    names.append("Head")
                self.rows.append(dict(event="eager", trial=trial, kind=kind, tokens=1 if kind=="decode" else 256,
                                      total_ms=len(names), phases=[dict(phase=n, ms=1, ops=1) for n in names]))
        self.rows.append(dict(event="complete"))

    def summary(self):
        return PROBE["summarize"](self.rows, self.info, "expected")

    def test_warm_excludes_first_and_prefill_excludes_cold_gather(self):
        result = self.summary()
        self.assertEqual(result["warm_tok_s"], 1)
        self.assertEqual(result["prefill"][2048]["gather_s"], 2)
        self.assertEqual(result["eager"]["decode"]["Head"], dict(ops=1, median_ms=1))

    def test_rejects_missing_duplicate_and_out_of_order_events(self):
        for rows in (self.rows[:-1], self.rows + self.rows[-1:], self.rows[::-1]):
            with self.assertRaises(ValueError):
                PROBE["summarize"](rows, self.info, "expected")

    def test_greedy_drift_and_wrong_artifact(self):
        self.rows[4]["ids"][1] = 43
        with self.assertRaises(ValueError):
            self.summary()
        self.rows[4]["ids"][1] = 42
        self.info["format"] = "P2 + Q8"
        with self.assertRaises(ValueError):
            self.summary()

    def test_rejects_invalid_timing_or_phase_counts(self):
        for value in (float("nan"), -1, 1.5):
            with self.assertRaises(ValueError):
                self.rows[-2]["phases"][0]["ms"] = value
                self.summary()

    def test_storage_control_requires_identical_shards_and_shared_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "hdd", Path(tmp) / "ssd"
            for folder in (a, b):
                folder.mkdir()
                for name in ("tritium-ternary.json", "preserved.safetensors",
                             *(f"layer-{i:02d}.safetensors" for i in range(40))):
                    (folder / name).write_bytes(name.encode())
            (a / "ple-t2.safetensors").write_bytes(b"same table")
            (b / "ple-t2.safetensors").hardlink_to(a / "ple-t2.safetensors")
            self.info["location"].update(source="source", path=str(a))
            other = dict(self.info, local_id="b", location=dict(self.info["location"], path=str(b)))
            self.assertEqual(len(PROBE["compare_locations"](self.info, other)), 42)
            (b / "layer-39.safetensors").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "layer-39"):
                PROBE["compare_locations"](self.info, other)
