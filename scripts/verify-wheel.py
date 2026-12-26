#!/usr/bin/env python3
"""Verify and optionally clean-install one Tritium abi3 wheel.

This dependency-free verifier checks structure and RECORD integrity. With
--install-smoke it also checks the installed extension outside the checkout.
Supply --target-id and --source-revision to bind the backend and build identity.
The smoke test uses CPU arithmetic and does not qualify device execution.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

has_cuda_source = runpy.run_path(Path(__file__).with_name("_cuda_source.py"))["has_cuda_source"]
CUDA_TARGET = "linux-x86_64-cuda13-sm89"
DIST_NAME = "pytritium"
WHEEL_DIST_NAME = "pytritium"
FORBIDDEN_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".pyc", ".rs")
FORBIDDEN_PARTS = {".git", "__pycache__", "target"}
NATIVE_RE = re.compile(r"^tritium/_tritium(?:\.abi3\.(?:so|dylib|pyd)|\.pyd)$")
FILENAME_RE = re.compile(
    r"^pytritium-(?P<version>[^-]+)-cp39-abi3-(?P<platform>[^-]+)\.whl$"
)


class WheelError(ValueError):
    """The candidate wheel is malformed or violates the release contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _pep440_version(cargo_version: str) -> str:
    match = re.fullmatch(r"(\d+\.\d+\.\d+)-rc\.(\d+)", cargo_version)
    return f"{match.group(1)}rc{match.group(2)}" if match else cargo_version


def _workspace_version(root: Path) -> str:
    document = (root / "Cargo.toml").read_text(encoding="utf-8")
    section = re.search(
        r"(?ms)^\[workspace\.package\]\s*$\n(?P<body>.*?)(?=^\[|\Z)", document
    )
    if section is None:
        raise WheelError("Cargo.toml is missing [workspace.package]")
    version = re.search(
        r'(?m)^version\s*=\s*"(?P<value>[^"]+)"', section.group("body")
    )
    if version is None:
        raise WheelError("workspace package version must be a non-empty string")
    return _pep440_version(version.group("value"))


def _safe_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        name = info.filename
        logical = PurePosixPath(name)
        if (
            not name
            or logical.is_absolute()
            or ".." in logical.parts
            or "\\" in name
            or any(part in FORBIDDEN_PARTS for part in logical.parts)
        ):
            raise WheelError(f"unsafe wheel member {name!r}")
        if name in members:
            raise WheelError(f"duplicate wheel member {name!r}")
        # Unix symlinks have file type 0120000 in the high mode bits.
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise WheelError(f"wheel member must not be a symlink: {name!r}")
        if not info.is_dir() and name.lower().endswith(FORBIDDEN_SUFFIXES):
            raise WheelError(f"source/build residue is forbidden in wheel: {name!r}")
        members[name] = info
    return members


def _metadata(
    archive: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo], name: str
):
    if name not in members or members[name].is_dir():
        raise WheelError(f"wheel is missing canonical metadata file {name!r}")
    return Parser().parsestr(archive.read(name).decode("utf-8"))


def _urlsafe_digest(algorithm: str, payload: bytes) -> str:
    if algorithm not in {"sha256", "sha384", "sha512"}:
        raise WheelError(f"RECORD hash algorithm must be SHA-256 or stronger, got {algorithm!r}")
    try:
        digest = hashlib.new(algorithm, payload).digest()
    except ValueError as error:
        raise WheelError(f"unsupported RECORD hash algorithm {algorithm!r}") from error
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _verify_record(
    archive: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    record_name: str,
) -> None:
    if record_name not in members or members[record_name].is_dir():
        raise WheelError(f"wheel is missing canonical RECORD {record_name!r}")
    rows = list(csv.reader(archive.read(record_name).decode("utf-8").splitlines()))
    recorded: set[str] = set()
    for row in rows:
        if len(row) != 3:
            raise WheelError("every RECORD row must contain path, hash and size")
        name, encoded_hash, encoded_size = row
        if name in recorded:
            raise WheelError(f"duplicate RECORD path {name!r}")
        recorded.add(name)
        if name not in members or members[name].is_dir():
            raise WheelError(f"RECORD names missing/non-file member {name!r}")
        if name == record_name:
            if encoded_hash or encoded_size:
                raise WheelError("RECORD must leave its own hash and size empty")
            continue
        if not encoded_hash or not encoded_size:
            raise WheelError(f"RECORD entry lacks integrity data: {name!r}")
        try:
            algorithm, expected = encoded_hash.split("=", 1)
            size = int(encoded_size)
        except (ValueError, TypeError) as error:
            raise WheelError(f"invalid RECORD integrity data for {name!r}") from error
        payload = archive.read(name)
        if size != len(payload):
            raise WheelError(f"RECORD size mismatch for {name!r}")
        if _urlsafe_digest(algorithm, payload) != expected:
            raise WheelError(f"RECORD hash mismatch for {name!r}")
        if has_cuda_source(payload):
            raise WheelError(f"embedded CUDA C++ source in wheel: {name!r}")
        if b"tritium_qualification_poison_context" in payload:
            raise WheelError(f"isolated CUDA qualification entry in wheel: {name!r}")
    files = {name for name, info in members.items() if not info.is_dir()}
    if recorded != files:
        missing = sorted(files - recorded)
        extra = sorted(recorded - files)
        raise WheelError(f"RECORD coverage mismatch; missing={missing}, extra={extra}")


def inspect_wheel(path: Path, expected_version: str) -> dict[str, object]:
    match = FILENAME_RE.fullmatch(path.name)
    if match is None:
        raise WheelError("wheel filename must be pytritium-VERSION-cp39-abi3-PLATFORM.whl")
    if match.group("version") != expected_version:
        raise WheelError(
            f"wheel filename version {match.group('version')!r} != {expected_version!r}"
        )
    digest = _sha256(path)
    try:
        with zipfile.ZipFile(path) as archive:
            members = _safe_members(archive)
            dist_info = f"{WHEEL_DIST_NAME}-{expected_version}.dist-info"
            dist_info_dirs = {
                PurePosixPath(name).parts[0]
                for name in members
                if PurePosixPath(name).parts
                and PurePosixPath(name).parts[0].endswith(".dist-info")
            }
            if dist_info_dirs != {dist_info}:
                raise WheelError(
                    f"wheel must contain only canonical dist-info {dist_info!r}; "
                    f"found {sorted(dist_info_dirs)}"
                )
            metadata = _metadata(archive, members, f"{dist_info}/METADATA")
            wheel = _metadata(archive, members, f"{dist_info}/WHEEL")
            if metadata.get("Name") != DIST_NAME:
                raise WheelError(f"METADATA Name must equal {DIST_NAME!r}")
            if metadata.get("Version") != expected_version:
                raise WheelError("METADATA Version does not match candidate version")
            if wheel.get("Root-Is-Purelib", "").lower() != "false":
                raise WheelError("native wheel must declare Root-Is-Purelib: false")
            tags = wheel.get_all("Tag", [])
            expected_tag = f"cp39-abi3-{match.group('platform')}"
            if expected_tag not in tags:
                raise WheelError(f"WHEEL is missing filename tag {expected_tag!r}")
            native = [name for name in members if NATIVE_RE.fullmatch(name)]
            if len(native) != 1:
                raise WheelError(f"wheel must contain one abi3 native extension; found {native}")
            if "tritium/__init__.py" not in members:
                raise WheelError("wheel is missing tritium/__init__.py")
            _verify_record(archive, members, f"{dist_info}/RECORD")
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as error:
        raise WheelError(f"cannot read wheel: {error}") from error
    if _sha256(path) != digest:
        raise WheelError("wheel changed during inspection")
    return {
        "wheel": path.name,
        "sha256": digest,
        "bytes": path.stat().st_size,
        "version": expected_version,
        "platform_tag": match.group("platform"),
    }


def resolve_wheel(path: Path) -> Path:
    if not path.is_dir():
        return path
    candidates = sorted(path.glob("*.whl"))
    if len(candidates) != 1:
        raise WheelError(
            f"wheel directory must contain exactly one wheel; found {len(candidates)}"
        )
    return candidates[0]


def qualify_target(target_id: str, platform_tag: str) -> dict[str, str]:
    host_os = sys.platform
    host_arch = platform.machine().lower()
    contracts = {
        "linux-x86_64-cpu": (
            host_os.startswith("linux") and host_arch in {"amd64", "x86_64"},
            re.fullmatch(r"(?:manylinux|musllinux).*_x86_64", platform_tag) is not None,
        ),
        # CPU and CUDA wheels share the platform tag. Check the native
        # backend and image target separately during installation.
        CUDA_TARGET: (
            host_os.startswith("linux") and host_arch in {"amd64", "x86_64"},
            re.fullmatch(r"(?:manylinux|musllinux).*_x86_64", platform_tag) is not None,
        ),
        "macos-arm64-cpu": (
            host_os == "darwin" and host_arch in {"aarch64", "arm64"},
            platform_tag.endswith(("_arm64", "_universal2")),
        ),
        "windows-x86_64-cpu": (
            host_os == "win32" and host_arch in {"amd64", "x86_64"},
            platform_tag == "win_amd64",
        ),
    }
    if target_id not in contracts:
        raise WheelError(f"unsupported compatibility target id {target_id!r}")
    host_matches, wheel_matches = contracts[target_id]
    if not host_matches:
        raise WheelError(
            f"host {host_os}/{host_arch} cannot qualify compatibility target {target_id!r}"
        )
    if not wheel_matches:
        raise WheelError(
            f"wheel platform {platform_tag!r} does not match compatibility target {target_id!r}"
        )
    return {"host_os": host_os, "host_arch": host_arch}


def check_image_target(wheel: Path, target: str) -> None:
    """Check the linked PTX floor without importing the extension or opening a GPU."""
    with zipfile.ZipFile(wheel) as archive:
        (native,) = (name for name in archive.namelist() if NATIVE_RE.fullmatch(name))
        data = archive.read(native)
    # Linked Rust modules retain their PTX headers. Identical modules can
    # occur more than once, depending on the linker and build profile.
    targets = re.findall(rb"(?m)^[ \t]*\.target\b", data)
    headers = re.findall(
        rb"(?m)^[ \t]*\.version[ \t]+[0-9]+\.[0-9]+[ \t]*\r?\n"
        rb"[ \t]*\.target[ \t]+sm_89[ \t]*\r?\n"
        rb"[ \t]*\.address_size[ \t]+64[ \t]*\r?$",
        data,
    )
    if target == CUDA_TARGET:
        if not targets or len(headers) != len(targets):
            raise WheelError("CUDA wheel requires embedded 64-bit sm_89 PTX only")
    elif targets:
        raise WheelError("CPU wheel contains CUDA PTX")


def runtime_cell_id(
    target_id: str,
    implementation: str,
    version_info: tuple[int, int],
) -> str:
    if implementation != "CPython":
        raise WheelError(f"abi3 evidence requires CPython, got {implementation!r}")
    major, minor = version_info
    if major != 3 or minor < 9:
        raise WheelError(f"abi3 evidence requires CPython 3.9+, got {major}.{minor}")
    return f"{target_id}-cp{major}.{minor}"


def check_install(
    installed: dict[str, object], target: str | None, revision: str | None
) -> None:
    """Compare requested identities with the installed extension, even without a receipt."""
    if not isinstance(installed, dict):
        raise WheelError("missing installed wheel identity")
    if target is not None:
        expected = ["cpu", "cuda"] if target == CUDA_TARGET else ["cpu"]
        if installed.get("backends") != expected:
            raise WheelError(
                f"installed wheel backend mismatch for {target}: expected {expected}, "
                f"got {installed.get('backends')!r}"
            )
    if revision is not None and installed.get("source") != f"source-git:{revision}":
        raise WheelError(
            f"installed wheel source mismatch: expected source-git:{revision}, "
            f"got {installed.get('source')!r}"
        )


def clean_install_smoke(
    path: Path, forbidden_root: Path, digest: str, target: str | None
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="tritium-wheel-smoke-") as raw:
        root = Path(raw)
        # CPU and CUDA wheels have identical filenames. Install a private copy
        # bound to the bytes inspected before creating the environment.
        wheel = root / path.name
        shutil.copyfile(path, wheel)
        if _sha256(wheel) != digest:
            raise WheelError("wheel changed before installation")
        if target is not None:
            check_image_target(wheel, target)
        environment = root / "venv"
        venv.EnvBuilder(with_pip=True, clear=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "--isolated",
                "install",
                "--disable-pip-version-check",
                "--no-index",
                "--no-deps",
                "--only-binary=:all:",
                str(wheel.resolve()),
            ],
            cwd=root,
            check=True,
            timeout=180,
        )
        smoke = """
import json
import os
import pathlib
import sys
import tritium
module = pathlib.Path(tritium.__file__).resolve()
native = pathlib.Path(tritium._tritium.__file__).resolve()
source = pathlib.Path(os.environ['TRITIUM_FORBIDDEN_ROOT']).resolve()
for path in (module, native):
    if source == path or source in path.parents or pathlib.Path(sys.prefix).resolve() not in path.parents:
        raise SystemExit(f"unexpected installed path: {path}")
if native.name != '_tritium.pyd' and not native.name.startswith('_tritium.abi3.'):
    raise SystemExit(f"unexpected native module: {native}")
out = tritium.ternary_matmul([[1.0, 2.0]], [[1, -1]], 1.0)
if not (len(out) == 1 and len(out[0]) == 1 and out[0][0] < 0.0):
    raise SystemExit(f"incorrect ternary result: {out}")
print(json.dumps({"source": tritium._tritium.source_identity(),
                  "backends": tritium._tritium.compiled_backends()}))
"""
        smoke_path = root / "smoke.py"
        smoke_path.write_text(smoke, encoding="utf-8")
        environment_vars = os.environ.copy()
        environment_vars.update(
            {
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": "",
                "TRITIUM_FORBIDDEN_ROOT": str(forbidden_root.resolve()),
            }
        )
        output = subprocess.check_output(
            [str(python), "-I", str(smoke_path)],
            cwd=root,
            env=environment_vars,
            timeout=60,
        )
        try:
            return json.loads(output)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise WheelError("invalid installed wheel identity") from error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--install-smoke", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--smoke-evidence", type=Path)
    parser.add_argument("--target-id")
    parser.add_argument("--source-revision")
    parser.add_argument("--require-platform-tag")
    args = parser.parse_args()
    try:
        if args.receipt and args.smoke_evidence:
            raise WheelError("choose either --receipt or --smoke-evidence")
        wheel = resolve_wheel(args.wheel)
        result = inspect_wheel(wheel, _workspace_version(args.workspace))
        if (
            args.require_platform_tag
            and result["platform_tag"] != args.require_platform_tag
        ):
            raise WheelError(
                f"wheel platform {result['platform_tag']!r} != required "
                f"{args.require_platform_tag!r}"
            )
        if (args.receipt or args.smoke_evidence) and not (
            args.target_id and args.source_revision
        ):
            raise WheelError("wheel evidence requires --target-id and --source-revision")
        if not args.install_smoke and (
            args.target_id is not None or args.source_revision is not None
        ):
            raise WheelError("checking backend or source requires --install-smoke")
        if args.source_revision is not None and not re.fullmatch(
            "[0-9a-f]{40}", args.source_revision
        ):
            raise WheelError("expected a full lowercase --source-revision")
        if args.target_id is not None:
            host = qualify_target(args.target_id, str(result["platform_tag"]))
        if args.install_smoke:
            installed = clean_install_smoke(
                wheel, args.workspace, str(result["sha256"]), args.target_id
            )
            check_install(installed, args.target_id, args.source_revision)
            if _sha256(wheel) != result["sha256"]:
                raise WheelError("wheel changed during installation")
        if args.receipt:
            receipt = {
                "schema": "tritium.compatibility-receipt.v1",
                "target_id": args.target_id,
                "source_revision": args.source_revision,
                "passed": True,
                "install_smoke": args.install_smoke,
                **host,
                **result,
            }
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if args.smoke_evidence:
            implementation = platform.python_implementation()
            cell_id = runtime_cell_id(
                args.target_id, implementation, (sys.version_info.major, sys.version_info.minor)
            )
            evidence = {
                "schema": "tritium.wheel-smoke.v1",
                "cell_id": cell_id,
                "target_id": args.target_id,
                "source_revision": args.source_revision,
                "passed": True,
                "python_implementation": implementation,
                "python_version": platform.python_version(),
                **host,
                **result,
            }
            args.smoke_evidence.parent.mkdir(parents=True, exist_ok=True)
            args.smoke_evidence.write_text(
                json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps({"passed": True, "install_smoke": args.install_smoke, **result}))
    except (KeyError, OSError, subprocess.SubprocessError, WheelError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
