"""Host-only checks for deterministic, relocatable device artifacts."""

import hashlib
import importlib.util
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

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

    @unittest.skipUnless(os.name == "posix", "device builds require a Unix shell")
    def test_device_profile_does_not_depend_on_parent_build(self):
        # Capture the actual cargo invocation without a toolkit or GPU.
        tools = self.root / "bin"
        tools.mkdir()
        (self.root / "cuda-oxide").mkdir()
        git = tools / "git"
        git.write_text("#!/bin/sh\necho 6450374d9b346a46c0de11f283ebd4d8db036622\n")
        cargo = tools / "cargo"
        cargo.write_text(
            "#!/bin/sh\n"
            'test "$1" = rustc && test "$2" = --locked || exit 1\n'
            'echo "$CARGO_INCREMENTAL $CARGO_PROFILE_RELEASE_CODEGEN_UNITS $CARGO_PROFILE_RELEASE_LTO"\n'
            "printf '%s\\n' \"$CARGO_ENCODED_RUSTFLAGS\"\n"
        )
        for stub in (git, cargo):
            stub.chmod(0o700)
        for parent in ("0", "1"):
            for name, mode in (("decode", "1"), ("general", "0"), ("eat", "0")):
                with self.subTest(parent=parent, module=name):
                    out = self.root / f"{name}-{parent}"
                    out.mkdir()
                    result = subprocess.run(
                        ["bash", ROOT / "device.sh", self.root, out, name],
                        check=True,
                        capture_output=True,
                        timeout=10,
                        text=True,
                        env={
                            "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                            "CUDA_OXIDE_BACKEND": str(cargo),
                            "CARGO_INCREMENTAL": parent,
                            "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1",
                            "CARGO_PROFILE_RELEASE_LTO": "fat",
                            "RUSTFLAGS": "-D warnings",
                            "CARGO_ENCODED_RUSTFLAGS": "-Zmir-enable-passes=+JumpThreading",
                        },
                    )
                    profile, flags = result.stdout.splitlines()
                    self.assertEqual(profile, f"{mode} 16 false")
                    # Without the first flag rustc duplicates block barriers.
                    self.assertEqual(
                        flags.split("\x1f"),
                        ["-Zmir-enable-passes=-JumpThreading", "-Zalways-encode-mir"],
                    )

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
