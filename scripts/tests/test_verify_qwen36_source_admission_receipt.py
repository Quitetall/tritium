from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import runpy

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "verify-qwen36-source-admission-receipt.py"
SPEC = importlib.util.spec_from_file_location("qwen36_source_admission_verify", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def record() -> dict:
    receipt = {
        "proof_id": "tsc1_" + "1" * 64,
        "manifest_content_id": "tsc1_" + "2" * 64,
        "source_model_id": "3" * 64,
        "repository": "Qwen/Qwen3.6-27B",
        "revision": MODULE.PINNED_REVISION,
        "identity_status": "measured-awaiting-official-registration",
        "official_payload_authenticated": False,
        "proof_bytes": 10,
        "payload_bytes": 100,
        "work_dir": "/tmp/work",
        "proof_path": "/tmp/work/ingest.tq36",
        "total_tensors": 12,
        "total_coefficients": 120,
        "language_tensors": 8,
        "language_coefficients": 80,
        "mtp_tensors": 2,
        "mtp_coefficients": 20,
        "vision_tensors": 2,
        "vision_coefficients": 20,
        "additive_tensors": 6,
        "additive_coefficients": 60,
        "preserved_tensors": 4,
        "preserved_coefficients": 40,
        "excluded_vision_tensors": 2,
        "excluded_vision_coefficients": 20,
    }
    value = {
        "schema": MODULE.SCHEMA,
        "result": "pass",
        "receipt": receipt,
        "proof_sha256": "4" * 64,
    }
    return value


def write(path: Path, value: dict) -> None:
    path.write_bytes(canonical(value) + b"\n")


def test_validates_inventory_and_returns_registry_identity(tmp_path: Path):
    path = tmp_path / "receipt.json"
    value = record()
    write(path, value)
    result = MODULE.validate(path, MODULE.PINNED_REVISION, "1.1.0-rc.1", path)
    assert result["receipt_id"] == "sha256:" + hashlib.sha256(canonical(value)).hexdigest()
    assert result["run_id"] == "qwen36-source-admission-" + value["receipt"]["proof_id"]


@pytest.mark.parametrize(
    "field, replacement, message",
    [
        ("revision", "a" * 40, "pinned Qwen revision"),
        ("official_payload_authenticated", True, "official authentication"),
        ("vision_tensors", 3, "partition totals"),
        ("proof_bytes", 0, "proof and payload"),
    ],
)
def test_rejects_stale_or_inconsistent_receipt(
    tmp_path: Path, field: str, replacement: object, message: str
):
    value = record()
    value["receipt"][field] = replacement
    path = tmp_path / "receipt.json"
    write(path, value)
    with pytest.raises(MODULE.SourceAdmissionError, match=message):
        MODULE.validate(path, MODULE.PINNED_REVISION, "1.1.0-rc.1", path)


def test_rejects_duplicate_json_fields(tmp_path: Path):
    path = tmp_path / "receipt.json"
    path.write_text('{"schema":"x","schema":"y"}')
    with pytest.raises(MODULE.SourceAdmissionError, match="strict UTF-8 JSON"):
        MODULE.validate(path, MODULE.PINNED_REVISION, "1.1.0-rc.1", path)


def test_source_admission_is_a_distinct_release_gate():
    release_module = runpy.run_path(
        Path(__file__).resolve().parents[1] / "release-evidence-status.py"
    )
    assert (
        "qwen-source-admission",
        ("source-admission", "official-source-identity"),
    ) in release_module["GATES"]


def test_release_evaluator_accepts_exact_official_identity_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    release_module = runpy.run_path(
        Path(__file__).resolve().parents[1] / "release-evidence-status.py"
    )
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    artifact = candidate_root / "qwen-source.json"
    candidate_source = record()
    artifact.write_bytes(canonical(candidate_source) + b"\n")
    candidate_document = {
        "schema": "tritium.release-candidate.v1",
        "release": "1.1.0-rc.1",
        "source_revision": MODULE.PINNED_REVISION,
        "artifacts": [{
            "id": "qwen-source",
            "kind": "source-admission",
            "path": artifact.name,
            "identity": {},
            "sbom": {},
            "provenance": {},
        }],
    }
    candidate = candidate_root / "manifest.json"
    write(candidate, candidate_document)
    evidence_root = tmp_path / "evidence"
    evidence_root.mkdir()
    receipt = record()
    receipt_path = evidence_root / "source.json"
    write(receipt_path, receipt)
    validated = MODULE.validate(
        receipt_path, MODULE.PINNED_REVISION, "1.1.0-rc.1", candidate
    )
    identity = {
        "receipt_id": "sha256:" + "5" * 64,
        "source_admission_receipt_id": validated["receipt_id"],
        "repository": "Qwen/Qwen3.6-27B",
        "revision": MODULE.PINNED_REVISION,
        "source_model_id": receipt["receipt"]["source_model_id"],
        "manifest_content_id": receipt["receipt"]["manifest_content_id"],
        "source_proof_id": receipt["receipt"]["proof_id"],
    }
    monkeypatch.setitem(
        release_module["evaluate"].__globals__,
        "validate_official_source_identity",
        lambda _path: identity,
    )
    identity_path = evidence_root / "official-identity.json"
    identity_path.write_text("{}\n")
    registry = {
        "schema": "tritium.release-evidence-registry.v1",
        "release": candidate_document["release"],
        "source_revision": candidate_document["source_revision"],
        "candidate_manifest_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "receipts": [
            {
                "id": validated["receipt_id"],
                "kind": "source-admission",
                "path": receipt_path.name,
                "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                "artifact_id": "qwen-source",
                "parents": [],
            },
            {
                "id": identity["receipt_id"],
                "kind": "official-source-identity",
                "path": identity_path.name,
                "sha256": hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                "artifact_id": "qwen-source",
                "parents": [validated["receipt_id"]],
            },
        ],
    }
    registry_path = evidence_root / "registry.json"
    write(registry_path, registry)
    with pytest.raises(release_module["EvidenceError"], match="requires flagship Qwen/Qwen4-35B-A3B"):
        release_module["evaluate"](registry_path, candidate, candidate_document)
    # Replay the original gate under its historical target only.
    monkeypatch.setitem(release_module["evaluate"].__globals__, "FLAGSHIP_MODEL", identity["repository"])
    report = release_module["evaluate"](
        registry_path, candidate, candidate_document
    )
    source_gate = next(row for row in report["rows"] if row["id"] == "qwen-source-admission")
    assert source_gate["status"] == "PASS"
    registry["receipts"] = registry["receipts"][:1]
    write(registry_path, registry)
    report = release_module["evaluate"](
        registry_path, candidate, candidate_document
    )
    source_gate = next(row for row in report["rows"] if row["id"] == "qwen-source-admission")
    assert source_gate["status"] == "MISSING"


def test_release_evaluator_rejects_identity_receipt_bound_to_different_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    release_module = runpy.run_path(
        Path(__file__).resolve().parents[1] / "release-evidence-status.py"
    )
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    artifact = candidate_root / "qwen-source.json"
    candidate_source = record()
    artifact.write_bytes(canonical(candidate_source) + b"\n")
    candidate_document = {
        "schema": "tritium.release-candidate.v1",
        "release": "1.1.0-rc.1",
        "source_revision": MODULE.PINNED_REVISION,
        "artifacts": [{
            "id": "qwen-source",
            "kind": "source-admission",
            "path": artifact.name,
            "identity": {},
            "sbom": {},
            "provenance": {},
        }],
    }
    candidate = candidate_root / "manifest.json"
    write(candidate, candidate_document)
    evidence_root = tmp_path / "evidence"
    evidence_root.mkdir()
    receipt_path = evidence_root / "source.json"
    write(receipt_path, candidate_source)
    admission = MODULE.validate(
        receipt_path, MODULE.PINNED_REVISION, "1.1.0-rc.1", candidate
    )
    identity = {
        "receipt_id": "sha256:" + "5" * 64,
        "source_admission_receipt_id": "sha256:" + "0" * 64,
        "repository": "Qwen/Qwen3.6-27B",
        "revision": MODULE.PINNED_REVISION,
        "source_model_id": candidate_source["receipt"]["source_model_id"],
        "manifest_content_id": candidate_source["receipt"]["manifest_content_id"],
        "source_proof_id": candidate_source["receipt"]["proof_id"],
    }
    monkeypatch.setitem(
        release_module["evaluate"].__globals__,
        "validate_official_source_identity",
        lambda _path: identity,
    )
    identity_path = evidence_root / "official-identity.json"
    identity_path.write_text("{}\n")
    registry = {
        "schema": "tritium.release-evidence-registry.v1",
        "release": candidate_document["release"],
        "source_revision": candidate_document["source_revision"],
        "candidate_manifest_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "receipts": [
            {
                "id": admission["receipt_id"],
                "kind": "source-admission",
                "path": receipt_path.name,
                "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                "artifact_id": "qwen-source",
                "parents": [],
            },
            {
                "id": identity["receipt_id"],
                "kind": "official-source-identity",
                "path": identity_path.name,
                "sha256": hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                "artifact_id": "qwen-source",
                "parents": [admission["receipt_id"]],
            },
        ],
    }
    registry_path = evidence_root / "registry.json"
    write(registry_path, registry)
    with pytest.raises(release_module["EvidenceError"], match="exact source-admission parent"):
        release_module["evaluate"](registry_path, candidate, candidate_document)
