"""The wheel and NCCL preflights share a read-only driver check."""

import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts/cuda_driver_version.py"
driver_version = runpy.run_path(CHECK)["driver_version"]
OLD = "| NVIDIA-SMI 610.43.03  Driver Version: 610.43.03  CUDA Version: 13.1 |"
NEW = "| NVIDIA-SMI 620.85.02  KMD Version: 620.85.02  CUDA UMD Version: 13.5 |"


class CudaDriverVersion(unittest.TestCase):
    def test_driver_labels_and_zero_patch(self):
        for line, expected in (
            (OLD, "13.1"),
            (NEW, "13.5"),
            (NEW.replace(" 13.5 ", "  13.5.0"), "13.5"),
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    driver_version(f"date\n+---+\n{line}\n+---+"), expected
                )

    def test_unavailable_ambiguous_and_malformed_are_not_capabilities(self):
        for text in (
            "",
            "CUDA Version: 13.5",
            NEW.replace("CUDA UMD", "CUDA Toolkit"),
            NEW + "\n" + OLD,
            OLD + "\n" + OLD,
            NEW.replace("13.5", "13.5 CUDA Version: 13.5"),
            *(
                NEW.replace("13.5", bad)
                for bad in (
                    "",
                    "N/A",
                    "13",
                    "13.",
                    "13.a",
                    "0.1",
                    "13.100",
                    "13.1.1",
                    "13.1.0.0",
                    "13.5suffix",
                    "13.5 extra",
                )
            ),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "CUDA"):
                driver_version(text)

    @unittest.skipUnless(os.name == "posix", "Linux CUDA preflights")
    def test_cli_checks_command_status_and_required_major(self):
        with tempfile.TemporaryDirectory() as raw:
            command = Path(raw) / "nvidia-smi"
            command.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$SUMMARY"\nexit "$STATUS"\n',
                encoding="utf-8",
            )
            command.chmod(0o755)

            def probe(text, *args, status=0):
                return subprocess.run(
                    [sys.executable, "-B", str(CHECK), *args],
                    env=dict(os.environ, PATH=raw, SUMMARY=text, STATUS=str(status)),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )

            run = probe(NEW, "--require-major", "13")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout, "13.5\n")
            for version in ("12.9", "14.0"):
                with self.subTest(version=version):
                    line = NEW.replace("13.5", version)
                    self.assertEqual(probe(line).stdout, version + "\n")
                    run = probe(line, "--require-major", "13")
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(version, run.stderr)
                    self.assertEqual(run.stdout, "")
            for run in (probe(NEW, status=1), probe("N/A")):
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertIn("nvidia-smi", run.stderr)

    def test_major_is_mandatory_for_the_wheel(self):
        workflow = (ROOT / ".github/workflows/wheels.yml").read_text()
        runner = workflow.split("  cuda-wheel-smoke:\n", 1)[1]
        self.assertIn(
            "python3 -B scripts/cuda_driver_version.py --require-major 13\n", runner
        )
        session = (ROOT / "scripts/gpu_session.sh").read_text()
        self.assertIn(
            'CUDA_VER="$(python3 -B scripts/cuda_driver_version.py)" || fail', session
        )
        self.assertIn('if [ "$CUDA_MAJOR" != "13" ]', session)
