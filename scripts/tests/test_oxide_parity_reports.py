"""Check reporting for current Rust controls and separate archived compiler trials."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / "benches/oxide-parity"
SIZES = [256, 4096, 65536, 1048576, 16777216]
SHAPES = [(3840, 2560), (13824, 2560), (2560, 2560), (4096, 4096),
          (11008, 4096), (4096, 11008), (32768, 16384)]


class ParityReports(unittest.TestCase):
    def report(self, control, shapes, fault=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["n", "k", "first", "pair", control, "oxide_us", "read_gbs"])
                for n, k in (SHAPES if shapes else [(n, 1) for n in SIZES]):
                    for i in range(60):
                        order = ((0 if i % 2 == 0 else 2) + (i + 4) // 2) % 3
                        first = order if shapes else i % 2
                        if fault == "order" and not i:
                            first = 1 - first
                        if fault == "missing" and not i:
                            continue
                        value = "nan" if fault == "nan" else 1.0
                        writer.writerow([n, k, first, i, 1.0, value, 1.0])
            return subprocess.run(
                [sys.executable, "-B", ROOT / ("gemv/report.py" if shapes else "report.py"), path],
                text=True, capture_output=True, timeout=15, check=False,
            )

    def test_current_and_archived_controls_are_labeled(self):
        for control in ["reference_us", "nvcc_us"]:
            for gemv in [True, False]:
                with self.subTest(control=control, gemv=gemv):
                    out = self.report(control, gemv)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn(f"control field {control}", out.stdout)

    def test_refuses_invalid_or_unpaired_samples(self):
        for gemv in [True, False]:
            for fault in ["nan", "missing", "order"]:
                with self.subTest(gemv=gemv, fault=fault):
                    out = self.report("reference_us", gemv, fault)
                    self.assertNotEqual(out.returncode, 0, out.stdout)
                    self.assertNotIn("Traceback", out.stderr)
