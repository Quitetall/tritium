"""Host-only checks for deterministic, relocatable device artifacts."""

import hashlib
import importlib.util
from pathlib import Path
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / "crates" / "tritium-cuda-kernels"
SPEC = importlib.util.spec_from_file_location("bundle", ROOT / "bundle.py")
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


class TestBundle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = []
        for line in bundle.INVENTORY.read_text().splitlines():
            name = line.split()[0]
            path = self.root / name / "ptx" / f"{name}.ptx"
            path.parent.mkdir(parents=True)
            path.write_text(f".target sm_89\n// {name}\n")
            self.paths.append(path)
        (self.root / "env.sh").write_text("ignored absolute build path")

    def test_portable_archive(self):
        a, b = self.root / "one.tar", self.root / "two.tar"
        bundle.package(self.root, a)
        self.paths[0].chmod(0o600)
        self.paths[1].touch()
        bundle.package(self.root, b)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        with tarfile.open(a) as tar:
            files = sorted(p.relative_to(self.root).as_posix() for p in self.paths)
            self.assertEqual(tar.getnames(), files + ["SHA256SUMS"])
            expected = "".join(
                f"{hashlib.sha256((self.root / f).read_bytes()).hexdigest()}  {f}\n"
                for f in files
            )
            self.assertEqual(tar.extractfile("SHA256SUMS").read().decode(), expected)
        with self.assertRaises(FileExistsError):
            bundle.package(self.root, a)

    def test_explicit_portable_target(self):
        output = self.root / "sm_80.tar"
        for path in self.paths:
            path.write_bytes(b".target sm_80\n")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            bundle.package(self.root, output, "sm_81")
        with self.assertRaisesRegex(ValueError, "sm_89"):
            bundle.package(self.root, output)
        bundle.package(self.root, output, "sm_80")
        self.assertTrue(output.is_file())

    def test_turing_and_ampere_bundles_cannot_mix(self):
        out = self.root / "turing.tar"
        for path in self.paths:
            path.write_bytes(b".target sm_75\n")
        with self.assertRaisesRegex(ValueError, "sm_80"):
            bundle.package(self.root, out, "sm_80")
        bundle.package(self.root, out, "sm_75")
        self.assertTrue(out.is_file())

    def test_incomplete_or_wrong_target_never_publishes(self):
        output = self.root / "bad.tar"
        self.paths[-1].write_bytes(b".target sm_80\n")
        with self.assertRaisesRegex(ValueError, "sm_89"):
            bundle.package(self.root, output)
        self.assertFalse(output.exists())
        self.paths[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            bundle.package(self.root, output)
        self.assertFalse(output.exists())
