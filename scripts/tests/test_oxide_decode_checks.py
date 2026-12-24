"""Offline tests for the independent decoder comparison driver."""

import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benches/oxide-parity/decode/checks.py"
SPEC = importlib.util.spec_from_file_location("oxide_decode_checks", SOURCE)
probe = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", sys.path.copy()):
    SPEC.loader.exec_module(probe)


class DecodeChecks(unittest.TestCase):
    def test_unique_and_correct_manifest_entry_required(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            blob, manifest = base / "test.ptx", base / "SHA256SUMS"
            blob.write_bytes(b"trusted fixture")
            line = hashlib.sha256(blob.read_bytes()).hexdigest() + "  test.ptx\n"
            manifest.write_text(line)
            with contextlib.redirect_stdout(io.StringIO()):
                probe.check_hash(blob, manifest, blob.name)
            for text in ("", line + line, line.replace("test.", "wrong."), "0" * 64 + line[64:]):
                manifest.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    probe.check_hash(blob, manifest, blob.name)
            manifest.write_text(line)
            blob.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                probe.check_hash(blob, manifest, blob.name)

    def test_matrix_preserves_distinct_launches(self):
        candidate = {key: "new-" + key for key in (*probe.ARCHIVE, "decode")}
        for archive in [False, True]:
            ref = {key: "prior-" + key for key in candidate if key != "decode" or not archive}
            cases = dict(probe.commands("driver", ref, candidate))
            self.assertEqual(set(cases), {"delta", "semantic", "external", "attention",
                                          "tiled", "coop", "qkv", "head", "general"})
            self.assertEqual(cases["tiled"], [*cases["attention"], "tiled"])
            self.assertEqual(cases["coop"], [*cases["qkv"], "coop"])
            self.assertEqual(cases["qkv"][3], "new-decode" if archive else "prior-decode")
            self.assertEqual(cases["head"][3:], ["prior-general", "new-decode"])
            self.assertEqual(cases["general"][-4:-2], ["--oracle", "driver"])
            self.assertEqual(cases["general"][-2:], ["prior-general", "new-general"])

    def test_untimed_mode_preserves_both_images_and_every_group(self):
        candidate = {key: "new-" + key for key in (*probe.ARCHIVE, "decode")}
        ref = {key: "prior-" + key for key in candidate}
        original = dict(probe.commands("driver", ref, candidate))
        untimed = dict(probe.commands("driver", ref, candidate, correctness_only=True))
        self.assertEqual(untimed.pop("head"), [*original.pop("head"), "check"])
        self.assertEqual(untimed, original)

    def test_preflight_never_executes_and_duplicate_image_fails_closed(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            blob = Path(td) / "driver"
            blob.write_bytes(b"no execution")
            other = Path(td) / "control"
            other.write_bytes(b"other")
            argv = ["checks", str(blob), "new", "--control", "old",
                    "--control-target", "sm_80", "--preflight"]
            one = {key: blob for key in (*probe.ARCHIVE, "decode")}
            two = {key: other for key in one}
            with (patch.object(sys, "argv", argv),
                  patch.object(probe.subprocess, "run") as run,
                  patch.object(probe, "read_bundle", side_effect=[one, two, one, one])):
                probe.main()
                with self.assertRaisesRegex(ValueError, "identical"):
                    probe.main()
                run.assert_not_called()
