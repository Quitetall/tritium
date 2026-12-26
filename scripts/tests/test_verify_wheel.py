import base64
import csv
import hashlib
import importlib.util
import io
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).parents[1] / "verify-wheel.py"
SPEC = importlib.util.spec_from_file_location("verify_wheel", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

# The fixture version is DERIVED, not written down. These wheels are fed to
# MODULE.main(), which reads [workspace.package] version from Cargo.toml and rejects
# a filename that disagrees -- so a literal here stops testing what it claims the
# moment the workspace is bumped. At 1.1.0-rc.2 it produced
# "wheel filename version '1.1.0rc1' != '1.1.0rc2'", masking the platform-tag
# assertion this file exists to make.
# NOTE: MODULE._workspace_version already applies the PEP 440 conversion, so it is
# NOT the Cargo spelling. Read the raw value for consumers that need `1.1.0-rc.2`.
CARGO_VERSION = tomllib.loads(
    (Path(__file__).resolve().parents[2] / "Cargo.toml").read_text(encoding="utf-8")
)["workspace"]["package"]["version"]
VERSION = MODULE._pep440_version(CARGO_VERSION)  # 1.1.0-rc.2 -> 1.1.0rc2
DIST = f"pytritium-{VERSION}"


def digest(payload, algorithm="sha256"):
    value = hashlib.new(algorithm, payload).digest()
    return algorithm + "=" + base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def build_wheel(
    path,
    *,
    corrupt_record=False,
    hash_algorithm="sha256",
    native_name="tritium/_tritium.abi3.so",
    platform_tag="linux_x86_64",
    extra=None,
):
    files = {
        "tritium/__init__.py": b"from . import _tritium\n",
        native_name: b"native-placeholder",
        f"{DIST}.dist-info/METADATA": (
            f"Metadata-Version: 2.3\nName: pytritium\nVersion: {VERSION}\n".encode()
        ),
        f"{DIST}.dist-info/WHEEL": (
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp39-abi3-{platform_tag}\n".encode()
        ),
    }
    if extra:
        files.update(extra)
    record_name = f"{DIST}.dist-info/RECORD"
    rows = []
    for name, payload in files.items():
        encoded = digest(payload, hash_algorithm)
        if corrupt_record and name == "tritium/__init__.py":
            encoded = "sha256=" + "A" * 43
        rows.append((name, encoded, str(len(payload))))
    rows.append((record_name, "", ""))
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(rows)
    files[record_name] = stream.getvalue().encode("utf-8")
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)


class VerifyWheelTests(unittest.TestCase):
    def test_valid_abi3_wheel_passes(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            result = MODULE.inspect_wheel(wheel, VERSION)
            self.assertEqual(result["platform_tag"], "linux_x86_64")
            self.assertEqual(result["sha256"], hashlib.sha256(wheel.read_bytes()).hexdigest())

    def test_record_corruption_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, corrupt_record=True)
            with self.assertRaisesRegex(MODULE.WheelError, "RECORD hash mismatch"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_source_residue_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, extra={"src/lib.rs": b"fn main() {}"})
            with self.assertRaisesRegex(MODULE.WheelError, "source/build residue"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_cuda_sources_in_wheel_are_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            for name in ("tritium/src/legacy.cu", "tritium/extra/KERNEL.CuH"):
                with self.subTest(name=name):
                    build_wheel(wheel, extra={name: b"unexpected source"})
                    with self.assertRaisesRegex(MODULE.WheelError, "source/build residue"):
                        MODULE.inspect_wheel(wheel, VERSION)

    def test_embedded_source_in_wheel_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            for name in ("tritium/extra/renamed.bin", "tritium/extra/generator.py"):
                with self.subTest(name=name):
                    payload = b"\0__" + b"device__ float f() {}"
                    build_wheel(wheel, extra={name: payload})
                    with self.assertRaisesRegex(MODULE.WheelError, "CUDA C[+][+]"):
                        MODULE.inspect_wheel(wheel, VERSION)

    def test_wheel_helper_cannot_run_a_cuda_source_compiler(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            payload = b"#!/bin/sh\n/opt/cuda/bin/" + b"nvcc --ptx generated"
            build_wheel(wheel, extra={"tritium/helper.sh": payload})
            with self.assertRaisesRegex(MODULE.WheelError, "CUDA C[+][+]"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_parent_traversal_member_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, extra={"../escape": b"payload"})
            with self.assertRaisesRegex(MODULE.WheelError, "unsafe wheel member"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_absolute_member_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, extra={"/escape": b"payload"})
            with self.assertRaisesRegex(MODULE.WheelError, "unsafe wheel member"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_symlink_member_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            link = zipfile.ZipInfo("tritium/link")
            link.create_system = 3
            link.external_attr = 0o120777 << 16
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr(link, "target")
            with self.assertRaisesRegex(MODULE.WheelError, "must not be a symlink"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_weak_record_hash_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, hash_algorithm="md5")
            with self.assertRaisesRegex(MODULE.WheelError, "SHA-256 or stronger"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_split_dist_info_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel, extra={"other-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\n"})
            with self.assertRaisesRegex(MODULE.WheelError, "only canonical dist-info"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_windows_plain_pyd_is_accepted(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-win_amd64.whl"
            build_wheel(
                wheel,
                native_name="tritium/_tritium.pyd",
                platform_tag="win_amd64",
            )
            result = MODULE.inspect_wheel(wheel, VERSION)
            self.assertEqual(result["platform_tag"], "win_amd64")

    def test_filename_version_must_match(self):
        with tempfile.TemporaryDirectory() as raw:
            # Deliberate mismatch: rc0-named file vs the rc1 expectation.
            wheel = Path(raw) / "pytritium-1.1.0rc0-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            with self.assertRaisesRegex(MODULE.WheelError, "filename version"):
                MODULE.inspect_wheel(wheel, VERSION)

    def test_directory_requires_exactly_one_wheel(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaisesRegex(MODULE.WheelError, "exactly one wheel"):
                MODULE.resolve_wheel(root)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux target binding")
    def test_target_binding_rejects_wrong_wheel_platform(self):
        with self.assertRaisesRegex(MODULE.WheelError, "does not match"):
            MODULE.qualify_target("linux-x86_64-cpu", "win_amd64")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux target binding")
    def test_target_binding_rejects_nonportable_linux_wheel(self):
        with self.assertRaisesRegex(MODULE.WheelError, "does not match"):
            MODULE.qualify_target("linux-x86_64-cpu", "linux_x86_64")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux target binding")
    def test_cuda_target_binding_accepts_manylinux_x86_64(self):
        host = MODULE.qualify_target(
            "linux-x86_64-cuda13-sm89", "manylinux_2_28_x86_64"
        )
        self.assertEqual(host["host_os"], sys.platform)

    def test_target_binding_rejects_unknown_receipt_cell(self):
        with self.assertRaisesRegex(MODULE.WheelError, "unsupported compatibility target"):
            MODULE.qualify_target("linux-aarch64-cpu", "manylinux_2_28_aarch64")

    def test_same_wheel_tag_does_not_make_cpu_and_cuda_interchangeable(self):
        source = "a" * 40
        cpu = {"backends": ["cpu"], "source": "source-git:" + source}
        cuda = {**cpu, "backends": ["cpu", "cuda"]}
        for target in ("linux-x86_64-cpu", "macos-arm64-cpu", "windows-x86_64-cpu"):
            MODULE.check_install(cpu, target, source)
            with self.assertRaisesRegex(MODULE.WheelError, "backend"):
                MODULE.check_install(cuda, target, source)
        target = "linux-x86_64-cuda13-sm89"
        MODULE.check_install(cuda, target, source)
        for backends in (["cpu"], ["cuda"], ["cpu", "cuda", "cuda"], "cpu,cuda", None):
            with (
                self.subTest(backends=backends),
                self.assertRaisesRegex(MODULE.WheelError, "backend"),
            ):
                MODULE.check_install({**cuda, "backends": backends}, target, source)
        for identity in (
            None,
            source,
            "source-git:" + "b" * 40,
            cuda["source"] + "+dirty",
        ):
            with (
                self.subTest(identity=identity),
                self.assertRaisesRegex(MODULE.WheelError, "source"),
            ):
                MODULE.check_install({**cuda, "source": identity}, target, source)

    def test_target_checks_use_the_native_extension_and_reject_mixed_ptx(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            native = "tritium/_tritium.abi3.so"
            header = b"\n.version 7.8\n.target sm_89\n.address_size 64\n"
            build_wheel(wheel, extra={native: header * 2})
            MODULE.check_image_target(wheel, MODULE.CUDA_TARGET)
            with self.assertRaisesRegex(MODULE.WheelError, "CPU wheel"):
                MODULE.check_image_target(wheel, "linux-x86_64-cpu")
            for payload in (
                b"",
                b"\n.target sm_89\n",
                header.replace(b"64", b"32"),
                header.replace(b"89", b"75"),
                header + header.replace(b"89", b"80"),
                header + header.replace(b".target sm_89", b".target"),
            ):
                with self.subTest(payload=payload):
                    build_wheel(wheel, extra={native: payload, "extra.dat": header})
                    with self.assertRaisesRegex(MODULE.WheelError, "sm_89 PTX"):
                        MODULE.check_image_target(wheel, MODULE.CUDA_TARGET)

    def test_wheel_refuses_qualification_entry_and_replaced_archive(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            result = MODULE.inspect_wheel(wheel, VERSION)
            build_wheel(
                wheel, extra={"extra.dat": b"tritium_qualification_poison_context"}
            )
            with self.assertRaisesRegex(MODULE.WheelError, "qualification entry"):
                MODULE.inspect_wheel(wheel, VERSION)
            with (
                mock.patch.object(MODULE.venv, "EnvBuilder") as create,
                self.assertRaisesRegex(MODULE.WheelError, "wheel changed"),
            ):
                MODULE.clean_install_smoke(wheel, Path(raw), result["sha256"], None)
            create.assert_not_called()

    def test_wheel_changed_during_inspection_or_install_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            with (
                mock.patch.object(MODULE, "_sha256", side_effect=["a", "b"]),
                self.assertRaisesRegex(MODULE.WheelError, "changed during inspection"),
            ):
                MODULE.inspect_wheel(wheel, VERSION)

            def replace(*_args):
                build_wheel(wheel, extra={"extra.dat": b"changed"})
                return {"source": "source-git:" + "a" * 40, "backends": ["cpu"]}

            argv = ["verify-wheel.py", str(wheel), "--install-smoke"]
            stderr = io.StringIO()
            with (
                mock.patch.object(MODULE, "clean_install_smoke", side_effect=replace),
                mock.patch.object(sys, "argv", argv),
                mock.patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                MODULE.main()
            self.assertIn("changed during installation", stderr.getvalue())

    def test_mismatched_install_never_writes_compatibility_or_smoke_evidence(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            platform_tag = "manylinux_2_28_x86_64"
            wheel = root / f"{DIST}-cp39-abi3-{platform_tag}.whl"
            build_wheel(wheel, platform_tag=platform_tag)
            output = root / "unexpected.json"
            installed = {
                "backends": ["cpu", "cuda"],
                "source": "source-git:" + "a" * 40,
            }
            for flag, target, revision, diagnostic in (
                ("--receipt", "linux-x86_64-cpu", "a" * 40, "backend"),
                ("--smoke-evidence", "linux-x86_64-cuda13-sm89", "b" * 40, "source"),
            ):
                argv = [
                    "verify-wheel.py",
                    str(wheel),
                    "--install-smoke",
                    "--target-id",
                    target,
                    "--source-revision",
                    revision,
                    flag,
                    str(output),
                ]
                stderr = io.StringIO()
                with (
                    self.subTest(flag=flag),
                    mock.patch.object(
                        MODULE, "clean_install_smoke", return_value=installed
                    ),
                    mock.patch.object(MODULE, "qualify_target", return_value={}),
                    mock.patch.object(sys, "argv", argv),
                    mock.patch("sys.stderr", stderr),
                    self.assertRaises(SystemExit),
                ):
                    MODULE.main()
                self.assertIn(diagnostic, stderr.getvalue())
                self.assertFalse(output.exists())

    def test_cuda_workflow_checks_the_installed_backend_and_revision(self):
        workflow = (SCRIPT.parents[1] / ".github/workflows/wheels.yml").read_text()
        job = workflow.split("  cuda-wheel-smoke:\n", 1)[1]
        step = job.split("python scripts/verify-wheel.py dist-cuda", 1)[1].split(
            "      - name:", 1
        )[0]
        self.assertIn("--install-smoke", step)
        self.assertIn("--target-id linux-x86_64-cuda13-sm89", step)
        self.assertIn('--source-revision "$TRITIUM_SOURCE_REVISION"', step)

    def test_evidence_modes_fail_before_wheel_io(self):
        stderr = io.StringIO()
        with mock.patch.object(
            sys,
            "argv",
            [
                "verify-wheel.py",
                "missing.whl",
                "--receipt",
                "receipt.json",
                "--smoke-evidence",
                "smoke.json",
            ],
        ), mock.patch("sys.stderr", stderr), self.assertRaises(SystemExit):
            MODULE.main()
        self.assertIn("choose either --receipt or --smoke-evidence", stderr.getvalue())

    def test_required_platform_tag_fails_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / f"{DIST}-cp39-abi3-linux_x86_64.whl"
            build_wheel(wheel)
            stderr = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "verify-wheel.py",
                    str(wheel),
                    "--require-platform-tag",
                    "manylinux_2_28_x86_64",
                ],
            ), mock.patch("sys.stderr", stderr), self.assertRaises(SystemExit):
                MODULE.main()
            self.assertIn("!= required", stderr.getvalue())

    def test_runtime_cell_id_is_derived_from_interpreter(self):
        self.assertEqual(
            MODULE.runtime_cell_id("linux-x86_64-cpu", "CPython", (3, 14)),
            "linux-x86_64-cpu-cp3.14",
        )
        with self.assertRaisesRegex(MODULE.WheelError, "requires CPython"):
            MODULE.runtime_cell_id("linux-x86_64-cpu", "PyPy", (3, 11))
        with self.assertRaisesRegex(MODULE.WheelError, r"3.9\+"):
            MODULE.runtime_cell_id("linux-x86_64-cpu", "CPython", (3, 8))


if __name__ == "__main__":
    unittest.main()
