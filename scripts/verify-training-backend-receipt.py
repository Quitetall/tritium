#!/usr/bin/env python3
"""Validate complete TrainingOpManifestV2 backend release evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import runpy
from typing import Any


SCOPE = runpy.run_path(str(Path(__file__).with_name("_release_scope.py")))
# Schema v2 is current: it records the release scope it was produced under (ADR 0178,
# amendment 1) and proves exactly the declared families. Schema v1 keeps its original,
# frozen meaning: all seven families, in order. A v1 receipt still verifies as it did
# and, proving a superset, still satisfies any declared scope.
SCHEMA = "tritium.training-backend-qualification.v2"
SCHEMA_V1 = "tritium.training-backend-qualification.v1"
V1_FAMILIES = ("cpu", "cuda", "rocm", "metal", "wgpu", "wasi", "mcu")
MANIFEST_BLAKE3 = "9093a1a7f9a3422c399943782aadf4df6b11833cf2253db0db56ff2d9dedb098"
VECTOR_BLAKE3 = "38b17f4c76c1d2f85cb35c713652a3d77627d02ba47933d2c8f31a88e0c594a7"
MANIFEST_SHA256 = "05c70f733e28069879a651e5e6465b04ab559b5f5b0e3162692b67cc2236db2d"
VECTOR_SHA256 = "eae8fab4778ad00f32a5ee0984ae6620960751029118dd9d7b97ffd36a502d0d"
# Release policy comes from scripts/_release_scope.py, not from this file. Deferred
# families keep their identity rules below, so a returning backend needs no change here.
FAMILIES = SCOPE["DECLARED_FAMILIES"]
DEFERRED_FAMILIES = SCOPE["DEFERRED_FAMILIES"]
scope_record = SCOPE["scope_record"]
BACKEND_PREFIXES = {
    "cpu": "cpu.reference.v1",
    "cuda": "cuda.portable.v1:",
    "rocm": "rocm.portable.v1:",
    "metal": "metal.portable.v1:",
    "wgpu": "wgpu.portable.v1:",
    "wasi": "wasm.portable.v1",
    "mcu": "mcu.portable.v1:",
}
FIELDS_V1 = {
    "schema", "receipt_id", "result", "release", "source_revision", "run_id",
    "candidate_manifest_sha256", "manifest_sha256", "vectors_sha256", "bundles",
}
FIELDS = FIELDS_V1 | {"scope"}
BUNDLE_FIELDS = {"family", "artifact"}
ARTIFACT_FIELDS = {"id", "kind", "name", "bytes", "sha256", "blake3"}
WIRE_FIELDS = {
    "schema_id", "schema_version", "backend_id", "backend_build", "physical_device",
    "manifest_digest", "vector_digest", "supported_operations", "dtypes", "limits",
    "device_resident", "cases",
}
LIMIT_FIELDS = {"max_rank", "max_elements", "max_bytes"}
CASE_FIELDS = {"case_id", "receipt"}
CASE_RECEIPT_FIELDS = {
    "operation", "execution", "dtype", "input_digest", "output_digest",
    "peak_resident_bytes", "scratch_bytes", "host_transfers", "device_resident",
}
MAX_RECEIPT_BYTES = 32 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
FORBIDDEN_PHYSICAL = ("emulat", "simulat", "llvmpipe", "software", "fallback")


class TrainingBackendReceiptError(ValueError):
    """Portable backend evidence is partial, stale, emulated, or drifted."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def object_(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise TrainingBackendReceiptError(f"{label} fields do not match frozen schema")
    return value


def string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise TrainingBackendReceiptError(f"{label} must be non-empty")
    return value


def hex_(value: Any, label: str) -> str:
    text = string(value, label)
    if re.fullmatch(r"[0-9a-f]{64}", text) is None:
        raise TrainingBackendReceiptError(f"{label} must be 64 lowercase hexadecimal")
    return text


def nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TrainingBackendReceiptError(f"{label} must be a nonnegative integer")
    return value


def contained(root: Path, value: Any, label: str) -> Path:
    text = string(value, label)
    logical = PurePosixPath(text)
    if logical.is_absolute() or ".." in logical.parts or "\\" in text:
        raise TrainingBackendReceiptError(f"{label} is unsafe")
    cursor = root.resolve(strict=True)
    for part in logical.parts:
        cursor /= part
        if cursor.is_symlink():
            raise TrainingBackendReceiptError(f"{label} traverses a symlink")
    path = cursor.resolve(strict=True)
    try:
        path.relative_to(root.resolve(strict=True))
    except ValueError as error:
        raise TrainingBackendReceiptError(f"{label} escapes root") from error
    if path.is_symlink() or not path.is_file():
        raise TrainingBackendReceiptError(f"{label} must be an ordinary file")
    return path


def source_contract(repo: Path) -> tuple[list[str], list[dict[str, Any]]]:
    manifest_path = repo / "spec/training/v2/manifest.json"
    vectors_path = repo / "spec/training/v2/vectors/v2.json"
    if sha256(manifest_path) != MANIFEST_SHA256 or sha256(vectors_path) != VECTOR_SHA256:
        raise TrainingBackendReceiptError("frozen manifest or vector bytes drifted")
    try:
        manifest = json.loads(manifest_path.read_bytes())
        vectors = json.loads(vectors_path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingBackendReceiptError("frozen training corpus is malformed") from error
    operations = manifest.get("operations") if isinstance(manifest, dict) else None
    cases = vectors.get("cases") if isinstance(vectors, dict) else None
    if not isinstance(operations, list) or not isinstance(cases, list):
        raise TrainingBackendReceiptError("frozen training corpus inventory is malformed")
    operation_ids = [item.get("id") for item in operations if isinstance(item, dict)]
    if len(operation_ids) != 36 or len(cases) != 117 or len(set(operation_ids)) != 36:
        raise TrainingBackendReceiptError("frozen operation/case counts drifted")
    if vectors.get("manifest_digest") != MANIFEST_BLAKE3:
        raise TrainingBackendReceiptError("vector manifest identity drifted")
    return operation_ids, cases


def candidate_inventory(candidate: Path) -> dict[str, tuple[tuple[Any, ...], Path, str]]:
    if candidate.is_symlink() or not candidate.is_file():
        raise TrainingBackendReceiptError("candidate manifest must be ordinary")
    try:
        document = json.loads(candidate.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingBackendReceiptError("candidate manifest is malformed") from error
    values = document.get("artifacts") if isinstance(document, dict) else None
    if not isinstance(values, list):
        raise TrainingBackendReceiptError("candidate artifact inventory is malformed")
    result = {}
    for ordinal, value in enumerate(values):
        if not isinstance(value, dict) or not isinstance(value.get("identity"), dict):
            raise TrainingBackendReceiptError(f"candidate artifact {ordinal} is malformed")
        artifact_id = string(value.get("id"), "candidate artifact id")
        path = contained(candidate.parent, value.get("path"), "candidate artifact path")
        identity = value["identity"]
        actual = (
            artifact_id, value.get("kind"), path.name, path.stat().st_size,
            sha256(path), identity.get("blake3"),
        )
        declared = (
            artifact_id, value.get("kind"), path.name, identity.get("bytes"),
            identity.get("sha256"), identity.get("blake3"),
        )
        if artifact_id in result or actual != declared:
            raise TrainingBackendReceiptError("candidate artifact identity is duplicate or drifted")
        result[artifact_id] = (actual, path, value.get("kind"))
    return result


def validate_bundle(
    family: str,
    path: Path,
    revision: str,
    operations: list[str],
    vectors: list[dict[str, Any]],
) -> tuple[str, str]:
    if path.stat().st_size > MAX_BUNDLE_BYTES:
        raise TrainingBackendReceiptError("training bundle exceeds size limit")
    try:
        wire = object_(json.loads(path.read_bytes()), WIRE_FIELDS, f"{family} bundle")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingBackendReceiptError(f"{family} bundle is not UTF-8 JSON") from error
    backend = string(wire["backend_id"], "backend id")
    prefix = BACKEND_PREFIXES[family]
    if (prefix.endswith(":") and not backend.startswith(prefix)) or (
        not prefix.endswith(":") and backend != prefix
    ):
        raise TrainingBackendReceiptError(f"{family} backend identity differs from policy")
    build = string(wire["backend_build"], "backend build")
    if not build.endswith(f"+source-git:{revision}") or "+dirty-" in build:
        raise TrainingBackendReceiptError("backend build is not the clean candidate revision")
    physical = string(wire["physical_device"], "physical device")
    if family in {"cuda", "rocm", "metal", "wgpu", "mcu"} and any(
        marker in physical.casefold() for marker in FORBIDDEN_PHYSICAL
    ):
        raise TrainingBackendReceiptError(f"{family} evidence is emulated or fallback")
    if (
        wire["schema_id"] != "tritium.training_receipts"
        or wire["schema_version"] != 1
        or wire["manifest_digest"] != MANIFEST_BLAKE3
        or wire["vector_digest"] != VECTOR_BLAKE3
        or wire["supported_operations"] != operations
        or not isinstance(wire["dtypes"], list)
        or "f32" not in wire["dtypes"]
        or len(set(wire["dtypes"])) != len(wire["dtypes"])
        or any(dtype not in {"f32", "u32", "bytes"} for dtype in wire["dtypes"])
        or wire["device_resident"] is not True
    ):
        raise TrainingBackendReceiptError(f"{family} capability declaration is incomplete")
    limits = object_(wire["limits"], LIMIT_FIELDS, "limits")
    if any(nonnegative_integer(limits[field], f"limits.{field}") == 0 for field in LIMIT_FIELDS):
        raise TrainingBackendReceiptError("backend limits must be positive")
    cases = wire["cases"]
    if not isinstance(cases, list) or len(cases) != len(vectors):
        raise TrainingBackendReceiptError(f"{family} case coverage is incomplete")
    for ordinal, expected in enumerate(vectors):
        case = object_(cases[ordinal], CASE_FIELDS, f"{family} cases[{ordinal}]")
        if case["case_id"] != expected.get("case_id"):
            raise TrainingBackendReceiptError(f"{family} case order differs")
        success = expected.get("expected", {}).get("kind") == "success"
        if not success:
            if case["receipt"] is not None:
                raise TrainingBackendReceiptError("error case unexpectedly produced a receipt")
            continue
        receipt = object_(case["receipt"], CASE_RECEIPT_FIELDS, "case receipt")
        if (
            receipt["operation"] != expected.get("operation")
            or receipt["execution"] != expected.get("execution")
            or receipt["dtype"] not in wire["dtypes"]
            or hex_(receipt["input_digest"], "input digest") == ""
            or hex_(receipt["output_digest"], "output digest") == ""
            or nonnegative_integer(receipt["peak_resident_bytes"], "peak resident") == 0
            or nonnegative_integer(receipt["scratch_bytes"], "scratch bytes")
            > expected["expected"]["scratch_bytes_max"]
            or receipt["host_transfers"] != 0
            or receipt["device_resident"] is not True
        ):
            raise TrainingBackendReceiptError(f"{family} case receipt differs")
    return backend, physical


def receipt_families(value: Any) -> tuple[str, ...]:
    """Check the receipt's frozen field set; return the families its schema requires."""

    schema = value.get("schema") if isinstance(value, dict) else None
    receipt = object_(value, FIELDS_V1 if schema == SCHEMA_V1 else FIELDS, "receipt")
    if schema == SCHEMA_V1:
        return V1_FAMILIES
    if schema != SCHEMA:
        raise TrainingBackendReceiptError("receipt schema or result mismatch")
    if receipt["scope"] != scope_record():
        raise TrainingBackendReceiptError(
            "receipt scope differs from the declared release scope "
            f"({SCOPE['DECISION']}: {', '.join(FAMILIES)})"
        )
    return FAMILIES


def validate(
    receipt_path: Path, revision: str, release: str, candidate: Path, repo: Path
) -> dict[str, Any]:
    if (
        receipt_path.is_symlink()
        or not receipt_path.is_file()
        or receipt_path.stat().st_size > MAX_RECEIPT_BYTES
    ):
        raise TrainingBackendReceiptError("receipt must be a bounded ordinary file")
    try:
        receipt = json.loads(receipt_path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingBackendReceiptError("receipt must contain UTF-8 JSON") from error
    families = receipt_families(receipt)
    if receipt["result"] != "pass":
        raise TrainingBackendReceiptError("receipt schema or result mismatch")
    if receipt["source_revision"] != revision or receipt["release"] != release:
        raise TrainingBackendReceiptError("receipt source or release is stale")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise TrainingBackendReceiptError("expected revision is malformed")
    string(receipt["run_id"], "receipt.run_id")
    if receipt["candidate_manifest_sha256"] != sha256(candidate):
        raise TrainingBackendReceiptError("receipt does not bind candidate manifest")
    if receipt["manifest_sha256"] != MANIFEST_SHA256 or receipt["vectors_sha256"] != VECTOR_SHA256:
        raise TrainingBackendReceiptError("receipt training corpus identity differs")
    operations, vectors = source_contract(repo)
    inventory = candidate_inventory(candidate)
    bundles = receipt["bundles"]
    if not isinstance(bundles, list) or len(bundles) != len(families):
        raise TrainingBackendReceiptError(
            f"every declared backend bundle is required: {', '.join(families)}"
        )
    identities = set()
    for ordinal, family in enumerate(families):
        bundle = object_(bundles[ordinal], BUNDLE_FIELDS, f"bundles[{ordinal}]")
        if bundle["family"] != family:
            raise TrainingBackendReceiptError("backend family order differs from policy")
        artifact = object_(bundle["artifact"], ARTIFACT_FIELDS, "bundle artifact")
        candidate_entry = inventory.get(artifact["id"])
        declared = (
            artifact["id"], artifact["kind"], artifact["name"], artifact["bytes"],
            artifact["sha256"], artifact["blake3"],
        )
        if (
            artifact["kind"] != "training-receipt-bundle"
            or candidate_entry is None
            or candidate_entry[0] != declared
        ):
            raise TrainingBackendReceiptError("backend bundle does not bind candidate bytes")
        identity = validate_bundle(
            family, candidate_entry[1], revision, operations, vectors
        )
        if identity in identities:
            raise TrainingBackendReceiptError("backend/device identity is duplicated")
        identities.add(identity)
    unsigned = dict(receipt)
    receipt_id = unsigned.pop("receipt_id")
    expected_id = "sha256:" + hashlib.sha256(canonical(unsigned)).hexdigest()
    if receipt_id != expected_id:
        raise TrainingBackendReceiptError("receipt identity mismatch")
    return receipt
