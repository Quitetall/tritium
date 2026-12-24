"""Exercise CUDA installation and rollback without running a device or a compiler."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("sha256sum"), "Linux installer"
)
class InstallCuda(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.images = root / "images"
        self.active = root / "data/tritium/sm_89"
        self.active.parent.mkdir(parents=True)
        self.active.symlink_to("prior")
        self.marker = root / "compiled"
        self.env = {
            "XDG_DATA_HOME": str(root / "data"),
            "PATH": str(root) + os.pathsep + os.environ["PATH"],
            "MARKER": str(self.marker),
        }
        # These tests exercise the shipping installer. Replace just the
        # ABI reader and Cargo, whose own contracts have separate gates.
        for name, body in (
            ("python3", 'test "$1" = -B && test "$4" = --target && test "$5" = sm_89'),
            (
                "cargo",
                """set -e
test "$1" = build
test "$TRITIUM_CUDA_BACKEND" = rust
test -s "$TRITIUM_CUDA_IMAGES/qualification/ptx/qualification.ptx"
test "$6" = --features
test "$7" = device-loss-qualification
touch "$MARKER"
test -z "$REJECT"
""",
            ),
        ):
            path = root / name
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o700)
        for line in (
            (ROOT / "crates/tritium-cuda-kernels/modules.txt").read_text().splitlines()
        ):
            name = line.split()[0]
            path = self.images / name / "ptx" / f"{name}.ptx"
            path.parent.mkdir(parents=True)
            path.write_text(name)

    def install(self, success=False, **settings):
        proc = subprocess.run(
            ["bash", "tools/install_ada.sh", str(self.images)],
            env=self.env | settings,
            check=False,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode == 0, success, proc.stdout + proc.stderr)
        self.assertEqual(list(self.active.parent.glob(".install.*")), [])

    def test_rejected_overrides_never_switch_the_link(self):
        for option in (
            {"TRITIUM_CUDA_BACKEND": "nvcc"},
            {"TRITIUM_CUDA_BACKEND": ""},
            {"TRITIUM_CUDA_BACKEND": "unsupported"},
            {"TRITIUM_OXIDE_TARGET": ""},
            {"TRITIUM_OXIDE_TARGET": "sm_81"},
            {"TRITIUM_CHECK_ONLY": "1"},
            {"TRITIUM_EAT_OXIDE_PTX": "partial"},
        ):
            with self.subTest(option=option):
                self.install(**option)
                self.assertEqual(os.readlink(self.active), "prior")
                self.assertFalse(self.marker.exists())

    def test_validation_failure_and_missing_image_leave_prior_installation(self):
        self.install(REJECT="1")
        self.assertTrue(self.marker.exists())
        self.assertEqual(os.readlink(self.active), "prior")
        self.marker.unlink()
        (self.images / "qualification/ptx/qualification.ptx").unlink()
        self.install()
        self.assertEqual(os.readlink(self.active), "prior")
        self.assertFalse(self.marker.exists())

    def test_retry_and_damaged_content_directory(self):
        self.install(success=True, TRITIUM_CUDA_BACKEND="auto")
        directory = self.active.resolve(strict=True)
        self.assertRegex(directory.name, "^[a-f0-9]{64}$")
        self.install(success=True)
        self.assertEqual(self.active.resolve(strict=True), directory)
        self.active.unlink()
        self.active.symlink_to("prior")
        (directory / "eat/ptx/eat.ptx").write_text("changed")
        self.install()
        self.assertEqual(os.readlink(self.active), "prior")

    def test_refuse_content_directory_and_image_symlinks(self):
        self.install(success=True)
        directory = self.active.resolve(strict=True)
        self.active.unlink()
        self.active.symlink_to("prior")
        saved = directory.with_name("external")
        directory.rename(saved)
        directory.symlink_to(saved, target_is_directory=True)
        self.install()
        self.assertEqual(os.readlink(self.active), "prior")
        directory.unlink()
        saved.rename(directory)
        image = directory / "eat/ptx/eat.ptx"
        image.unlink()
        image.symlink_to(self.images / "eat/ptx/eat.ptx")
        self.install()
        self.assertEqual(os.readlink(self.active), "prior")

    def test_never_replace_a_file_at_the_digest_path(self):
        self.install(success=True)
        directory = self.active.resolve(strict=True)
        self.active.unlink()
        self.active.symlink_to("prior")
        directory.rename(directory.with_name("previous"))
        directory.write_text("unrelated file")
        self.install()
        self.assertEqual(directory.read_text(), "unrelated file")
        self.assertEqual(os.readlink(self.active), "prior")

    def test_never_clobber_an_existing_target_directory(self):
        self.active.unlink()
        self.active.mkdir()
        marker = self.active / "owned"
        marker.write_text("untouched")
        self.install()
        self.assertFalse(self.active.is_symlink())
        self.assertEqual(marker.read_text(), "untouched")
