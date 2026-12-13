from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
MODULE = runpy.run_path(ROOT / "scripts" / "release-evidence-status.py")
EvidenceError = MODULE["EvidenceError"]
contained_file = MODULE["_contained_file"]
evaluate = MODULE["evaluate"]
render = MODULE["render"]
gate_row = MODULE["_gate_row"]
check_ancestry = MODULE["_check_ancestry"]
STATUS_MODULE = runpy.run_path(ROOT / "scripts" / "release-status")
status_main = STATUS_MODULE["main"]
WHEEL_MODULE = runpy.run_path(ROOT / "scripts" / "wheel-functional-smoke.py")
MATRIX_MODULE = runpy.run_path(ROOT / "scripts" / "aggregate-wheel-smoke.py")
CRATE_MODULE = runpy.run_path(ROOT / "scripts" / "qualify-crate-archives.py")
NPM_MODULE = runpy.run_path(ROOT / "scripts" / "verify-npm-archive-receipt.py")
OCI_RUNTIME_MODULE = runpy.run_path(ROOT / "scripts" / "qualify-oci-runtime.py")
OCI_SECURITY_MODULE = runpy.run_path(ROOT / "scripts" / "qualify-oci-security.py")
TUTORIAL_RECEIPT_MODULE = runpy.run_path(
    ROOT / "crates/tritium-py/python/tritium/torch/tutorial_receipt.py"
)
OBSERVABILITY_RECEIPT_MODULE = runpy.run_path(
    ROOT / "crates/tritium-py/python/tritium/torch/observability_receipt.py"
)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_fixture(root: Path) -> tuple[Path, dict, Path, Path]:
    candidate_root = root / "candidate"
    candidate_root.mkdir()
    artifact = candidate_root / "candidate.whl"
    artifact.write_bytes(b"qualified wheel bytes")
    candidate = candidate_root / "manifest.json"
    document = {
        "schema": "tritium.release-candidate.v1",
        "release": "1.1.0-rc.0",
        "source_revision": "a" * 40,
        "artifacts": [
            {
                "id": "cuda-wheel",
                "kind": "python-wheel",
                "path": artifact.name,
                "identity": {},
                "sbom": {},
                "provenance": {},
            }
        ],
    }
    candidate.write_bytes(canonical(document) + b"\n")
    evidence_root = root / "evidence"
    evidence_root.mkdir()
    return candidate, document, artifact, evidence_root


def cuda_receipt(path: Path, artifact: Path, *, run_id: str = "run-17") -> dict:
    value = {
        "schema": "tritium.cuda-training-qualification.v1",
        "source_revision": "a" * 40,
        "release": "1.1.0-rc.0",
        "run_id": run_id,
        "started_at_utc": "2026-07-21T12:00:00Z",
        "duration_ms": 4000.0,
        "command": ["python", "hf_cuda_worker.py"],
        "artifact": {
            "kind": "python-wheel",
            "name": artifact.name,
            "bytes": artifact.stat().st_size,
            "sha256": sha256(artifact),
        },
        "machine": {
            "machine_id": "sha256:" + "b" * 64,
            "system": "Linux",
            "architecture": "x86_64",
        },
        "environment": {
            "python_version": "3.13.5",
            "torch_version": "2.11.0",
            "transformers_version": "5.5.3",
            "accelerate_version": "1.10.0",
            "cuda_runtime": "13.0",
            "cuda_driver": "610.43.03",
        },
        "device": {
            "index": 0,
            "uuid": "GPU-physical",
            "name": "NVIDIA GeForce RTX 4090",
            "compute_capability": "8.9",
            "total_memory_bytes": 25_000_000_000,
        },
        "workload": {
            "seed": 401,
            "mixed_precision": "fp16",
            "steps": 5,
            "batch_size": 1,
            "sequence_length": 8,
            "model_config_sha256": "c" * 64,
        },
        "measurements": {"elapsed_ms": 250.0, "steps_per_second": 20.0},
        "invariants": {
            "ternary_operator_host_transfers": 0,
            "ternary_operator_dtype": "torch.float16",
            "checkpoint_exact": True,
        },
        "result": "pass",
    }
    value["receipt_id"] = "sha256:" + hashlib.sha256(canonical(value)).hexdigest()
    path.write_bytes(canonical(value) + b"\n")
    return value


def oci_runtime_receipt(path: Path, artifact: Path, *, flavor: str = "cpu") -> dict:
    startup = {
        "schema_version": 1,
        "artifact_kind": "qwen3.6-language-mtp-salt-v2-hf-bundle",
        "server_source_revision": "a" * 40,
        "server_build_id": "tritium-serve:1.1.0-rc.0:" + "a" * 40,
        "model_source_revision": "b" * 40,
        "manifest_package_id": "c" * 64,
        "salt_package_id": "trp1_" + "d" * 64,
        "preserved_package_id": "trp1_" + "e" * 64,
        "config_package_id": "trp1_" + "f" * 64,
        "profile": "compact-v1",
        "codec": "b3",
        "backend_policy": flavor,
        "effective_backend": flavor,
        "physical_device_id": "cpu" if flavor == "cpu" else "cuda:0:GPU-physical",
        "loaded_bundle_bytes": 100,
        "resident_bytes": 80,
        "self_test_digest": "1" * 64,
    }
    startup_sha256 = hashlib.sha256(
        OCI_RUNTIME_MODULE["canonical"](startup)
    ).hexdigest()
    value = {
        "schema": OCI_RUNTIME_MODULE["SCHEMA"], "release": "1.1.0-rc.0",
        "source_revision": "a" * 40, "run_id": f"oci-{flavor}-1", "flavor": flavor,
        "image": "registry.example/tritium@sha256:" + "2" * 64,
        "image_id": "sha256:" + "3" * 64,
        "image_manifest_digest": "sha256:" + "2" * 64,
        "artifact": {"kind": "oci-image", "name": artifact.name,
                     "bytes": artifact.stat().st_size, "sha256": sha256(artifact)},
        "manifest": {"schema": "tritium.file-identity.v1", "bytes": 42,
                     "sha256": "4" * 64, "blake3": "c" * 64},
        "profile": "compact-v1", "startup_receipt": startup,
        "faults": {
            "unauthenticated_status": 401, "wrong_token_status": 401,
            "malformed_json_status": 400, "rate_limited_status": 429,
            "retry_after_seconds": 60, "rate_rejections_before": 0,
            "rate_rejections_after": 1, "replacement_principal_status": 400,
            "queue_flood_clients": 3, "slow_reader_tokens": 32,
            "queue_rejections_before": 0, "queue_rejections_after": 1,
            "disconnects_before": 0, "disconnects_after": 1,
            "accepted_streams": 2, "rejected_streams": 1,
            "settled_queue_depth": 0, "worker_alive": 1,
            "queue_capacity": 1, "saturated_queue_depth": 1, "slow_hold_ms": 1000,
            "tokens_out_before_hold": 0, "tokens_out_after_hold": 1,
            "recovery_status": 200, "recovery_ms": 1,
            "recovery_timeout_ms": 60000,
        },
        "shutdown_scenarios": [
            {"phase": "queue", "observed_worker_phase": "decode", "queue_depth": 1,
             "signal": "SIGTERM", "container_id": "1" * 64,
             "image_id": "sha256:" + "3" * 64,
             "startup_receipt_sha256": startup_sha256, "prompt_sha256": "4" * 64,
             "prompt_bytes": 4, "prompt_repetitions": 1, "max_tokens": 32,
             "observation_to_signal_ms": 5, "observation_budget_ms": 2000,
             "exit_code": 0, "shutdown_ms": 10, "budget_ms": 35000},
            {"phase": "prefill", "observed_worker_phase": "prefill", "queue_depth": 0,
             "signal": "SIGTERM", "container_id": "2" * 64,
             "image_id": "sha256:" + "3" * 64,
             "startup_receipt_sha256": startup_sha256, "prompt_sha256": "5" * 64,
             "prompt_bytes": 40, "prompt_repetitions": 256, "max_tokens": 1,
             "observation_to_signal_ms": 5, "observation_budget_ms": 2000,
             "exit_code": 0, "shutdown_ms": 20, "budget_ms": 35000},
            {"phase": "decode", "observed_worker_phase": "decode", "queue_depth": 0,
             "signal": "SIGTERM", "container_id": "3" * 64,
             "image_id": "sha256:" + "3" * 64,
             "startup_receipt_sha256": startup_sha256, "prompt_sha256": "4" * 64,
             "prompt_bytes": 4, "prompt_repetitions": 1, "max_tokens": 32,
             "observation_to_signal_ms": 5, "observation_budget_ms": 2000,
             "exit_code": 0, "shutdown_ms": 10, "budget_ms": 35000},
        ],
        "checks": list(OCI_RUNTIME_MODULE["CHECKS"]),
        "started_at_utc": "2026-07-21T12:00:00+00:00",
        "timing": {"startup_ms": 100.0, "shutdown_ms": 20},
        "machine": {"id": "sha256:" + "5" * 64, "system": "Linux",
                    "architecture": "x86_64", "docker_server": "28.0.0",
                    "gpu": None if flavor == "cpu" else {
                        "uuid": "GPU-physical", "name": "RTX 4090",
                        "driver_version": "610.43.03",
                    }},
        "result": "pass",
    }
    value["receipt_id"] = "sha256:" + hashlib.sha256(
        OCI_RUNTIME_MODULE["canonical"](value)
    ).hexdigest()
    path.write_bytes(OCI_RUNTIME_MODULE["canonical"](value))
    return value


def oci_security_receipt(path: Path, artifact: Path, *, flavor: str = "cpu") -> dict:
    common = [
        "/usr/bin/trivy", "--cache-dir", "/cache", "image", "--input",
        "<layout>", "--format", "json", "--offline-scan",
        "--skip-db-update", "--skip-java-db-update", "--skip-check-update",
    ]
    value = {
        "schema": OCI_SECURITY_MODULE["SCHEMA"], "release": "1.1.0-rc.0",
        "source_revision": "a" * 40, "run_id": f"security-{flavor}-1",
        "flavor": flavor, "started_at_utc": "2026-07-21T12:00:00+00:00",
        "duration_ms": 100.0,
        "artifact": {"kind": "oci-image", "name": artifact.name,
                     "bytes": artifact.stat().st_size, "sha256": sha256(artifact)},
        "scanner": {"name": "trivy", "version": "0.69.1",
                    "executable_sha256": "6" * 64,
                    "commands": [
                        common + ["--scanners", "vuln", "--severity", "HIGH,CRITICAL",
                                  "--output", "/tmp/vulnerability.json"],
                        common + ["--scanners", "secret", "--output", "/tmp/secret.json"],
                    ]},
        "database": {"updated_at": "2026-07-21T06:00:00Z",
                     "downloaded_at": "2026-07-21T06:01:00Z",
                     "next_update": "2026-07-21T12:00:01Z",
                     "trivy_db_sha256": "7" * 64, "metadata_sha256": "8" * 64,
                     "max_age_hours": 24.0},
        "findings": {"high_or_critical_vulnerabilities": 0, "secret_findings": 0},
        "result": "pass",
    }
    value["receipt_id"] = "sha256:" + hashlib.sha256(
        OCI_SECURITY_MODULE["canonical"](value)
    ).hexdigest()
    path.write_bytes(OCI_SECURITY_MODULE["canonical"](value))
    return value


def registry(
    path: Path, candidate: Path, receipts: list[dict]
) -> None:
    path.write_bytes(
        canonical(
            {
                "schema": "tritium.release-evidence-registry.v1",
                "release": "1.1.0-rc.0",
                "source_revision": "a" * 40,
                "candidate_manifest_sha256": sha256(candidate),
                "receipts": receipts,
            }
        )
        + b"\n"
    )


def entry(
    receipt_path: Path, receipt: dict, *, kind: str = "cuda-training",
    parents: list[str] | None = None,
) -> dict:
    return {
        "id": receipt["receipt_id"],
        "kind": kind,
        "path": receipt_path.name,
        "sha256": sha256(receipt_path),
        "artifact_id": "cuda-wheel",
        "parents": parents or [],
    }


class ReleaseEvidenceStatusTests(unittest.TestCase):
    def test_ancestry_accepts_deep_chain_without_recursion(self):
        entries = {
            f"r{index}": {
                "parents": [] if index == 0 else [f"r{index - 1}"],
            }
            for index in range(2500)
        }
        check_ancestry(entries)

    def test_ancestry_rejects_cycle_iteratively(self):
        entries = {
            "root": {"parents": ["middle"]},
            "middle": {"parents": ["leaf"]},
            "leaf": {"parents": ["middle"]},
        }
        with self.assertRaisesRegex(EvidenceError, "cycle"):
            check_ancestry(entries)

    def test_candidate_artifact_path_must_be_contained(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            outside = root / "outside.model"
            outside.write_bytes(b"outside")
            with self.assertRaisesRegex(EvidenceError, "contained"):
                contained_file(root, "../outside.model", "candidate artifact path")

    def test_estimator_refinement_ablation_requires_exact_lineage(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            wheel = old_artifact
            parent_model = candidate.parent / "near-ptq.salt"
            s34_model = candidate.parent / "s34.salt"
            parent_model.write_bytes(b"near PTQ")
            s34_model.write_bytes(b"S34 child")
            document["artifacts"] = [
                {
                    "id": "wheel", "kind": "python-wheel", "path": wheel.name,
                    "identity": {"sha256": sha256(wheel), "bytes": wheel.stat().st_size},
                    "sbom": {}, "provenance": {},
                },
                {
                    "id": "near", "kind": "model-bundle", "path": parent_model.name,
                    "identity": {
                        "sha256": sha256(parent_model), "bytes": parent_model.stat().st_size,
                    },
                    "sbom": {}, "provenance": {},
                },
                {
                    "id": "s34", "kind": "model-bundle", "path": s34_model.name,
                    "identity": {
                        "sha256": sha256(s34_model), "bytes": s34_model.stat().st_size,
                    },
                    "sbom": {}, "provenance": {},
                },
            ]
            candidate.write_bytes(canonical(document) + b"\n")
            wheel_artifact = {
                "id": "wheel", "kind": "python-wheel", "name": wheel.name,
                "bytes": wheel.stat().st_size, "sha256": sha256(wheel),
            }
            near_artifact = {
                "id": "near", "kind": "model-bundle", "name": parent_model.name,
                "bytes": parent_model.stat().st_size, "sha256": sha256(parent_model),
            }
            s34_artifact = {
                "id": "s34", "kind": "model-bundle", "name": s34_model.name,
                "bytes": s34_model.stat().st_size, "sha256": sha256(s34_model),
            }
            conversion = {
                "source": {"model_id": MODULE["FLAGSHIP_MODEL"]},
                "receipt_id": "sha256:" + "1" * 64, "run_id": "conversion-er-1",
                "tracks": [
                    {"artifact": near_artifact}, {"artifact": near_artifact},
                    {"artifact": near_artifact},
                ],
            }
            estimator = {
                "receipt_id": "sha256:" + "2" * 64, "run_id": "estimator-1",
                "anchor_artifact": wheel_artifact,
            }
            quality = {
                "model_id": MODULE["FLAGSHIP_MODEL"],
                "receipt_id": "sha256:" + "3" * 64, "run_id": "quality-er-1",
                "artifact": near_artifact, "evaluation_id": "sha256:" + "9" * 64,
            }
            refinement = {
                "receipt_id": "sha256:" + "4" * 64, "run_id": "refinement-1",
                "anchor_artifact": s34_artifact, "parent_artifact_id": "near",
                "children": [{"artifact": s34_artifact}],
            }
            ablation = {
                "receipt_id": "sha256:" + "5" * 64, "run_id": "ablation-1",
                "anchor_artifact": s34_artifact, "model_artifact_id": "s34",
                "evaluation_id": quality["evaluation_id"],
            }
            receipts = {
                "conversion-refinement": conversion, "estimator-validation": estimator,
                "quality": quality, "refinement": refinement,
                "baseline-ablation": ablation,
            }
            entries = []
            for kind, receipt in receipts.items():
                path = evidence_root / f"{kind}.json"
                path.write_bytes(b"{}\n")
                parents = {
                    "quality": [conversion["receipt_id"]],
                    "refinement": [conversion["receipt_id"], estimator["receipt_id"]],
                    "baseline-ablation": [
                        conversion["receipt_id"], refinement["receipt_id"],
                        quality["receipt_id"],
                    ],
                }.get(kind, [])
                item = entry(path, receipt, kind=kind, parents=parents)
                item["artifact_id"] = (
                    "wheel" if kind == "estimator-validation"
                    else "s34" if kind in {"refinement", "baseline-ablation"}
                    else "near"
                )
                entries.append(item)
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, entries)
            validators = {
                "validate_flagship_conversion": mock.Mock(return_value=conversion),
                "validate_estimators": mock.Mock(return_value=estimator),
                "validate_flagship_quality": mock.Mock(return_value=quality),
                "validate_refinement": mock.Mock(return_value=refinement),
                "validate_baseline_ablation": mock.Mock(return_value=ablation),
            }
            with mock.patch.dict(evaluate.__globals__, validators):
                report = evaluate(registry_path, candidate, document)
            row = next(
                item for item in report["rows"] if item["id"] == "estimators-refinement"
            )
            self.assertEqual(row["status"], "PASS")

    def test_backend_manifest_requires_candidate_training_bundle(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["kind"] = "training-receipt-bundle"
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "backends.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "c" * 64, "run_id": "backends-1",
                "bundles": [
                    {
                        "artifact": {
                            "id": "cuda-wheel", "kind": "training-receipt-bundle",
                            "name": artifact.name, "bytes": artifact.stat().st_size,
                            "sha256": sha256(artifact),
                        }
                    }
                ],
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [entry(receipt_path, receipt, kind="backend-manifest")],
            )
            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__, {"validate_training_backends": loader}
            ):
                report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "native-backends")
            self.assertEqual(row["satisfied_kinds"], ["backend-manifest"])

            performance_path = evidence_root / "performance.json"
            performance_path.write_bytes(b"{}\n")
            performance = {
                "receipt_id": "sha256:" + "d" * 64, "run_id": "performance-1",
                "backend_manifest_receipt_id": receipt["receipt_id"],
                "measurements": [{"artifact": receipt["bundles"][0]["artifact"]}],
            }
            performance_entry = entry(
                performance_path, performance, kind="performance",
                parents=[receipt["receipt_id"]],
            )
            registry(
                registry_path, candidate,
                [entry(receipt_path, receipt, kind="backend-manifest"), performance_entry],
            )
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_training_backends": mock.Mock(return_value=receipt),
                    "validate_training_performance": mock.Mock(return_value=performance),
                },
            ):
                report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "native-backends")
            self.assertEqual(row["satisfied_kinds"], ["backend-manifest", "performance"])

    def test_onnx_inference_requires_exact_conversion_lineage(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            model_path = candidate.parent / "qwen-refined.salt"
            onnx_path = candidate.parent / "qwen-onnx.tar.zst"
            model_path.write_bytes(b"refined model")
            onnx_path.write_bytes(b"onnx bundle")
            document["artifacts"] = [
                {
                    "id": "qwen-refined", "kind": "model-bundle",
                    "path": model_path.name,
                    "identity": {
                        "sha256": sha256(model_path), "bytes": model_path.stat().st_size,
                    },
                    "sbom": {}, "provenance": {},
                },
                {
                    "id": "qwen-onnx", "kind": "onnx-bundle", "path": onnx_path.name,
                    "identity": {
                        "sha256": sha256(onnx_path), "bytes": onnx_path.stat().st_size,
                    },
                    "sbom": {}, "provenance": {},
                },
            ]
            candidate.write_bytes(canonical(document) + b"\n")
            model_artifact = {
                "id": "qwen-refined", "kind": "model-bundle", "name": model_path.name,
                "bytes": model_path.stat().st_size, "sha256": sha256(model_path),
            }
            conversion = {
                "source": {"model_id": MODULE["FLAGSHIP_MODEL"]},
                "receipt_id": "sha256:" + "a" * 64, "run_id": "conversion-onnx-1",
                "tracks": [{"artifact": model_artifact} for _ in range(3)],
            }
            onnx_artifact = {
                "id": "qwen-onnx", "kind": "onnx-bundle", "name": onnx_path.name,
                "bytes": onnx_path.stat().st_size, "sha256": sha256(onnx_path),
            }
            onnx = {
                "receipt_id": "sha256:" + "b" * 64, "run_id": "onnx-1",
                "artifact": onnx_artifact, "model_artifact_id": "qwen-refined",
                "model": {"model_id": MODULE["FLAGSHIP_MODEL"], "conversion_mode": "refined", "profile": "near-lossless-v1"},
            }
            conversion_path = evidence_root / "conversion-onnx.json"
            onnx_receipt_path = evidence_root / "onnx.json"
            conversion_path.write_bytes(b"{}\n")
            onnx_receipt_path.write_bytes(b"{}\n")
            conversion_entry = entry(
                conversion_path, conversion, kind="conversion-refinement"
            )
            conversion_entry["artifact_id"] = "qwen-refined"
            onnx_entry = entry(
                onnx_receipt_path, onnx, kind="onnx-inference",
                parents=[conversion["receipt_id"]],
            )
            onnx_entry["artifact_id"] = "qwen-onnx"
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [conversion_entry, onnx_entry])
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_flagship_conversion": mock.Mock(return_value=conversion),
                    "validate_onnx_inference": mock.Mock(return_value=onnx),
                },
            ):
                report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "onnx")
            self.assertEqual(row["status"], "PASS")

    def test_flagship_conversion_binds_model_bundle_and_advances_only_one_kind(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            artifact = candidate.parent / "qwen-near-lossless.salt"
            artifact.write_bytes(b"qualified model bundle")
            document["artifacts"] = [
                {
                    "id": "qwen-near", "kind": "model-bundle", "path": artifact.name,
                    "identity": {"sha256": sha256(artifact), "bytes": artifact.stat().st_size},
                    "sbom": {}, "provenance": {},
                }
            ]
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "conversion.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "5" * 64,
                "run_id": "qwen-conversion-1",
                "source": {"model_id": MODULE["FLAGSHIP_MODEL"]},
                "tracks": [
                    {
                        "artifact": {
                            "id": "qwen-near", "kind": "model-bundle",
                            "name": artifact.name, "bytes": artifact.stat().st_size,
                            "sha256": sha256(artifact),
                        }
                    }
                ],
            }
            registry_path = evidence_root / "registry.json"
            receipt_entry = entry(
                receipt_path, receipt, kind="conversion-refinement"
            )
            receipt_entry["artifact_id"] = "qwen-near"
            registry(registry_path, candidate, [receipt_entry])
            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__, {"validate_flagship_conversion": loader}
            ):
                report = evaluate(registry_path, candidate, document)
            flagship = next(row for row in report["rows"] if row["id"] == "flagship-qwen")
            self.assertEqual(flagship["satisfied_kinds"], ["conversion-refinement"])
            self.assertIn("quality", flagship["missing_kinds"])
            loader.assert_called_once_with(
                receipt_path.resolve(), "a" * 40, "1.1.0-rc.0", candidate
            )

            receipt["tracks"] = receipt["tracks"] * 3
            quality_path = evidence_root / "quality.json"
            tasks_path = evidence_root / "tasks.json"
            quality_path.write_bytes(b"{}\n")
            tasks_path.write_bytes(b"{}\n")
            quality = {
                "receipt_id": "sha256:" + "6" * 64,
                "run_id": "qwen-quality-1", "artifact": receipt["tracks"][2]["artifact"],
                "model_id": MODULE["FLAGSHIP_MODEL"],
            }
            tasks = {
                "receipt_id": "sha256:" + "7" * 64,
                "run_id": "qwen-tasks-1", "artifact": receipt["tracks"][2]["artifact"],
                "model_id": MODULE["FLAGSHIP_MODEL"],
            }
            quality_entry = entry(
                quality_path, quality, kind="quality", parents=[receipt["receipt_id"]]
            )
            quality_entry["artifact_id"] = "qwen-near"
            tasks_entry = entry(
                tasks_path, tasks, kind="task-retention",
                parents=[receipt["receipt_id"]],
            )
            tasks_entry["artifact_id"] = "qwen-near"
            registry(
                registry_path, candidate, [receipt_entry, quality_entry, tasks_entry]
            )
            validators = {
                "validate_flagship_conversion": mock.Mock(return_value=receipt),
                "validate_flagship_quality": mock.Mock(return_value=quality),
                "validate_flagship_tasks": mock.Mock(return_value=tasks),
            }
            with mock.patch.dict(evaluate.__globals__, validators):
                report = evaluate(registry_path, candidate, document)
            flagship = next(row for row in report["rows"] if row["id"] == "flagship-qwen")
            self.assertEqual(
                flagship["satisfied_kinds"],
                ["conversion-refinement", "quality", "task-retention"],
            )

            runtime_path = evidence_root / "runtime.json"
            physical_path = evidence_root / "physical.json"
            runtime_path.write_bytes(b"{}\n")
            physical_path.write_bytes(b"{}\n")
            runtime = {
                "receipt_id": "sha256:" + "8" * 64,
                "run_id": "qwen-runtime-1", "artifact": receipt["tracks"][2]["artifact"],
                "model_id": MODULE["FLAGSHIP_MODEL"],
            }
            physical = {
                "receipt_id": "sha256:" + "9" * 64,
                "run_id": "qwen-physical-1", "artifact": receipt["tracks"][2]["artifact"],
                "model_id": MODULE["FLAGSHIP_MODEL"],
            }
            runtime_entry = entry(
                runtime_path, runtime, kind="runtime", parents=[receipt["receipt_id"]]
            )
            physical_entry = entry(
                physical_path, physical, kind="physical-bytes",
                parents=[receipt["receipt_id"]],
            )
            runtime_entry["artifact_id"] = "qwen-near"
            physical_entry["artifact_id"] = "qwen-near"
            registry(
                registry_path, candidate,
                [receipt_entry, quality_entry, tasks_entry, runtime_entry, physical_entry],
            )
            validators.update(
                {
                    "validate_flagship_runtime": mock.Mock(return_value=runtime),
                    "validate_flagship_physical": mock.Mock(return_value=physical),
                }
            )
            with mock.patch.dict(evaluate.__globals__, validators):
                report = evaluate(registry_path, candidate, document)
            flagship = next(row for row in report["rows"] if row["id"] == "flagship-qwen")
            self.assertEqual(flagship["status"], "PASS")
            for record in (receipt["source"], quality, tasks, runtime, physical):
                with mock.patch.dict(record, model_id="Qwen/Qwen3.6-27B"), mock.patch.dict(
                    evaluate.__globals__, validators
                ), self.assertRaisesRegex(EvidenceError, "requires flagship Qwen/Qwen4-35B-A3B"):
                    evaluate(registry_path, candidate, document)

    def test_zoo_community_requires_evidence_ancestry_and_candidate_artifacts(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            anchor = {
                "id": "cuda-wheel", "kind": "python-wheel", "name": artifact.name,
                "bytes": artifact.stat().st_size, "sha256": sha256(artifact),
            }
            paths = {
                name: evidence_root / f"{name}.json"
                for name in ("model", "zoo", "claims", "governance")
            }
            for path in paths.values():
                path.write_bytes(b"{}\n")
            model = {
                "receipt_id": "sha256:" + "1" * 64,
                "run_id": "model-evidence-1",
                "wheel_name": artifact.name,
                "wheel_bytes": artifact.stat().st_size,
                "wheel_sha256": "sha256:" + sha256(artifact),
            }
            zoo = {
                "receipt_id": "sha256:" + "2" * 64,
                "run_id": "zoo-1", "anchor_artifact": anchor,
                "models": [
                    {
                        "artifact_ids": ["cuda-wheel"],
                        "evidence_receipt_ids": [model["receipt_id"]],
                    }
                    for _ in range(4)
                ],
            }
            claims = {
                "receipt_id": "sha256:" + "3" * 64,
                "run_id": "claims-1", "anchor_artifact": anchor,
                "source_receipt_ids": [zoo["receipt_id"], model["receipt_id"]],
            }
            governance = {
                "receipt_id": "sha256:" + "4" * 64,
                "run_id": "governance-1", "anchor_artifact": anchor,
            }
            entries = [
                entry(paths["model"], model, kind="frontend-lifecycle"),
                entry(
                    paths["zoo"], zoo, kind="model-zoo",
                    parents=[model["receipt_id"]],
                ),
                entry(
                    paths["claims"], claims, kind="generated-claims",
                    parents=[zoo["receipt_id"], model["receipt_id"]],
                ),
                entry(paths["governance"], governance, kind="governance-docs"),
            ]
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, entries)
            validators = {
                "validate_hf_lifecycle_receipt": mock.Mock(return_value=model),
                "validate_model_zoo": mock.Mock(return_value=zoo),
                "validate_generated_claims": mock.Mock(return_value=claims),
                "validate_governance_docs": mock.Mock(return_value=governance),
            }
            with mock.patch.dict(evaluate.__globals__, validators):
                report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "zoo-community")
            self.assertEqual(row["status"], "PASS")

            zoo["models"][0]["artifact_ids"] = ["absent-model-artifact"]
            with mock.patch.dict(evaluate.__globals__, validators), \
                    self.assertRaisesRegex(EvidenceError, "candidate artifacts"):
                evaluate(registry_path, candidate, document)

    def test_reproduction_signoff_requires_complete_review_ancestry(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            second_path = evidence_root / "second.json"
            review_path = evidence_root / "review.json"
            second_path.write_bytes(b"{}\n")
            review_path.write_bytes(b"{}\n")
            anchor = {
                "id": "cuda-wheel", "kind": "python-wheel", "name": artifact.name,
                "bytes": artifact.stat().st_size, "sha256": sha256(artifact),
            }
            second = {
                "receipt_id": "sha256:" + "6" * 64,
                "run_id": "second-machine-run-1", "anchor_artifact": anchor,
                "operator": {"id": "operator-2", "organization": "repro-lab"},
            }
            review = {
                "receipt_id": "sha256:" + "7" * 64,
                "run_id": "independent-review-run-1", "anchor_artifact": anchor,
                "reviewed_receipt_ids": [second["receipt_id"]],
                "reviewer": {"id": "reviewer-3", "organization": "audit-lab"},
                "signer_policy": {
                    "sha256": sha256(
                        ROOT / "release/trusted-reviewers-v1.1.allowed_signers"
                    )
                },
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [
                    {
                        "id": second["receipt_id"], "kind": "second-machine",
                        "path": second_path.name, "sha256": sha256(second_path),
                        "artifact_id": "cuda-wheel", "parents": [],
                    },
                    {
                        "id": review["receipt_id"], "kind": "independent-review",
                        "path": review_path.name, "sha256": sha256(review_path),
                        "artifact_id": "cuda-wheel", "parents": [second["receipt_id"]],
                    },
                ],
            )
            review["review_scope_sha256"] = MODULE["review_scope_sha256"](
                json.loads(registry_path.read_bytes())
            )
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_second_machine": mock.Mock(return_value=second),
                    "validate_independent_review": mock.Mock(return_value=review),
                },
            ):
                report = evaluate(registry_path, candidate, document)
            row = next(
                item for item in report["rows"] if item["id"] == "reproduction-signoff"
            )
            self.assertEqual(
                row["satisfied_kinds"], ["independent-review", "second-machine"]
            )

            review["reviewed_receipt_ids"] = []
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_second_machine": mock.Mock(return_value=second),
                    "validate_independent_review": mock.Mock(return_value=review),
                },
            ):
                with self.assertRaisesRegex(EvidenceError, "every other"):
                    evaluate(registry_path, candidate, document)

    def test_browser_receipt_requires_strict_npm_dispatch(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["kind"] = "npm-archive"
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "browser.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "8" * 64,
                "run_id": "physical-browser-run-1",
                "artifact": {
                    "kind": "npm-archive", "name": artifact.name,
                    "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
                },
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [{
                    "id": receipt["receipt_id"], "kind": "browser-conformance",
                    "path": receipt_path.name, "sha256": sha256(receipt_path),
                    "artifact_id": "cuda-wheel", "parents": [],
                }],
            )
            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__, {"validate_browser_receipt": loader}
            ):
                report = evaluate(registry_path, candidate, document)
            # ADR 0178 defers browser WebGPU: a registered receipt is still
            # validated strictly, but no gate row requires it.
            self.assertNotIn("browser", [row["id"] for row in report["rows"]])
            loader.assert_called_once_with(
                receipt_path.resolve(), "a" * 40, "1.1.0-rc.0", artifact
            )

    def test_gates_require_declared_backends_only_per_adr_0178(self):
        gated = {kind for _, required in MODULE["GATES"] for kind in required}
        self.assertEqual(MODULE["KNOWN_KINDS"] - gated, {"browser-conformance"})
        self.assertNotIn("browser", [gate_id for gate_id, _ in MODULE["GATES"]])
        backend = runpy.run_path(
            ROOT / "scripts" / "verify-training-backend-receipt.py"
        )
        performance = runpy.run_path(
            ROOT / "scripts" / "verify-training-performance-receipt.py"
        )
        self.assertEqual(backend["FAMILIES"], ("cpu", "cuda"))
        self.assertEqual(performance["FAMILIES"], backend["FAMILIES"])
        # One source of truth: every verifier reads scripts/_release_scope.py.
        scope = MODULE["RELEASE_SCOPE"]
        self.assertEqual(backend["FAMILIES"], scope["DECLARED_FAMILIES"])
        self.assertEqual(scope["DECLARED_ENGINES"], ())
        browser = runpy.run_path(
            ROOT / "scripts" / "verify-browser-training-receipt.py"
        )
        self.assertEqual(browser["ENGINES"], scope["BROWSER_ENGINES"])

    def test_deferred_lanes_are_reported_deferred_not_missing(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, _, evidence_root = release_fixture(Path(raw))
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [])
            report = evaluate(registry_path, candidate, document)
        self.assertEqual(report["deferred"], [
            {
                "id": "native-backends", "status": "DEFERRED", "decision": "ADR 0178",
                "families": ["rocm", "metal", "wgpu", "wasi", "mcu"],
            },
            {
                "id": "browser", "status": "DEFERRED", "decision": "ADR 0178",
                "engines": ["chrome", "firefox", "safari"],
            },
        ])
        # Deferred lanes never appear as gate rows, so they can neither be MISSING
        # nor hold back `ready`; the declared native gate still needs its evidence.
        self.assertNotIn("browser", [row["id"] for row in report["rows"]])
        backend = next(row for row in report["rows"] if row["id"] == "native-backends")
        self.assertEqual(
            backend["missing_kinds"], ["backend-manifest", "cuda-training", "performance"]
        )
        rendered = render(report).splitlines()
        self.assertIn(
            "DEFERRED         native-backends       "
            "deferred (ADR 0178): rocm,metal,wgpu,wasi,mcu",
            rendered,
        )
        self.assertIn(
            "DEFERRED         browser               "
            "deferred (ADR 0178): chrome,firefox,safari",
            rendered,
        )
        self.assertFalse(
            any(line.startswith("MISSING") and "browser" in line for line in rendered)
        )

    def _native_backend_evidence(self, root: Path, *, legacy: bool):
        """Real (unmocked) backend-manifest and performance receipts on one candidate."""

        from scripts.tests.test_qualify_training_performance import traces
        from scripts.tests.test_verify_training_backend_receipt import (
            fixture as backend_fixture, resign,
        )

        candidate_root = root / "candidate"
        candidate_root.mkdir()
        candidate, built, backend = backend_fixture(candidate_root, legacy=legacy)
        built.unlink()
        document = json.loads(candidate.read_bytes())
        document.update({
            "schema": "tritium.release-candidate.v1", "release": "1.1.0-rc.0",
            "source_revision": "a" * 40,
        })
        candidate.write_bytes(canonical(document) + b"\n")
        evidence_root = root / "evidence"
        evidence_root.mkdir()
        backend_path = evidence_root / "backends.json"
        backend["candidate_manifest_sha256"] = sha256(candidate)
        resign(backend_path, backend)
        trace_root = root / "traces"
        trace_root.mkdir()
        performance = runpy.run_path(
            ROOT / "scripts" / "qualify-training-performance.py"
        )["assemble"](
            evidence_root / "performance", repo=ROOT, candidate=candidate,
            backend_receipt_path=backend_path, trace_paths=traces(trace_root),
            source_revision="a" * 40, release="1.1.0-rc.0", run_id="performance-1",
        )
        performance_path = evidence_root / "performance" / "receipt.json"
        entries = [
            {
                "id": backend["receipt_id"], "kind": "backend-manifest",
                "path": "backends.json", "sha256": sha256(backend_path),
                "artifact_id": "training-cpu", "parents": [],
            },
            {
                "id": performance["receipt_id"], "kind": "performance",
                "path": "performance/receipt.json", "sha256": sha256(performance_path),
                "artifact_id": "training-cpu", "parents": [backend["receipt_id"]],
            },
        ]
        return candidate, document, evidence_root / "registry.json", entries

    def test_scoped_v2_cpu_cuda_receipts_satisfy_native_backends(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, registry_path, entries = self._native_backend_evidence(
                Path(raw), legacy=False
            )
            registry(registry_path, candidate, entries)
            report = evaluate(registry_path, candidate, document)
        row = next(item for item in report["rows"] if item["id"] == "native-backends")
        self.assertEqual(row["satisfied_kinds"], ["backend-manifest", "performance"])
        self.assertEqual(row["missing_kinds"], ["cuda-training"])
        self.assertEqual(
            report["deferred"][0]["families"], ["rocm", "metal", "wgpu", "wasi", "mcu"]
        )

    def test_legacy_v1_seven_family_backend_receipt_still_satisfies_its_kind(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, registry_path, entries = self._native_backend_evidence(
                Path(raw), legacy=True
            )
            registry(registry_path, candidate, entries[:1])
            report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "native-backends")
            self.assertEqual(row["satisfied_kinds"], ["backend-manifest"])
            # Performance must measure the same backends as conformance: a scoped v2
            # performance receipt cannot pair with a seven-family v1 backend receipt.
            registry(registry_path, candidate, entries)
            with self.assertRaisesRegex(EvidenceError, "inventory differs"):
                evaluate(registry_path, candidate, document)

    def test_declaring_a_lane_removes_it_from_the_deferred_report(self):
        scope = dict(MODULE["RELEASE_SCOPE"])
        scope["DEFERRED_FAMILIES"] = ()
        scope["DEFERRED_ENGINES"] = ()
        with mock.patch.dict(evaluate.__globals__, {"RELEASE_SCOPE": scope}):
            self.assertEqual(MODULE["deferred_rows"](), [])
        self.assertEqual(
            [row["id"] for row in MODULE["deferred_rows"]()], ["native-backends", "browser"]
        )

    def test_distributed_receipt_advances_frontend_gate_through_strict_dispatch(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            receipt_path = evidence_root / "distributed.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "9" * 64,
                "run_id": "two-gpu-run-1",
                "artifact": {"kind": "python-wheel"},
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [{
                    "id": receipt["receipt_id"], "kind": "distributed-training",
                    "path": receipt_path.name, "sha256": sha256(receipt_path),
                    "artifact_id": "cuda-wheel", "parents": [],
                }],
            )
            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__, {"validate_distributed_receipt": loader}
            ):
                report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(frontend["satisfied_kinds"], ["distributed-training"])
            loader.assert_called_once_with(
                receipt_path.resolve(), "a" * 40, "1.1.0-rc.0", artifact
            )

    def test_torch_dispatch_overhead_binds_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact),
                "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "torch-dispatch-overhead.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "7" * 64,
                "run_id": "dispatch-overhead-physical-1",
                "wheel": {
                    "name": artifact.name,
                    "bytes": artifact.stat().st_size,
                    "sha256": sha256(artifact),
                },
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [entry(receipt_path, receipt, kind="torch-dispatch-overhead")],
            )
            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__,
                {"validate_torch_dispatch_overhead": loader},
            ):
                report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(
                frontend["satisfied_kinds"], ["torch-dispatch-overhead"]
            )
            loader.assert_called_once_with(
                receipt_path.resolve(),
                expected_revision="a" * 40,
                expected_release="1.1.0-rc.0",
                expected_wheel=artifact,
            )

    def test_torch_dispatch_cuda_binds_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact),
                "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "torch-dispatch-cuda.json"
            receipt_path.write_bytes(b"{}\n")
            receipt = {
                "receipt_id": "sha256:" + "6" * 64,
                "run_id": "dispatch-cuda-physical-1",
                "artifact": {
                    "kind": "python-wheel",
                    "name": artifact.name,
                    "bytes": artifact.stat().st_size,
                    "sha256": sha256(artifact),
                },
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [entry(receipt_path, receipt, kind="torch-dispatch-cuda")],
            )
            loader = mock.Mock(return_value=receipt)
            source_blob = mock.Mock(return_value="b" * 40)
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_torch_dispatch_cuda": loader,
                    "torch_dispatch_git_blob_at": source_blob,
                },
            ):
                report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(frontend["satisfied_kinds"], ["torch-dispatch-cuda"])
            loader.assert_called_once_with(
                receipt_path.resolve(), "a" * 40, "1.1.0-rc.0", artifact, "b" * 40
            )
            source_blob.assert_called_once_with(ROOT, "a" * 40)

            document["artifacts"][0]["identity"]["bytes"] = 999
            with mock.patch.dict(
                evaluate.__globals__,
                {
                    "validate_torch_dispatch_cuda": mock.Mock(return_value=receipt),
                    "torch_dispatch_git_blob_at": mock.Mock(return_value="b" * 40),
                },
            ), self.assertRaisesRegex(EvidenceError, "candidate wheel bytes"):
                evaluate(registry_path, candidate, document)

    def test_hf_lifecycle_binds_candidate_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            checkpoint = evidence_root / "hf-checkpoint"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_bytes(b"HF checkpoint")
            tree = TUTORIAL_RECEIPT_MODULE["tree_identity"](checkpoint)
            receipt = {
                "schema": "tritium.hf-lifecycle.v1", "passed": True,
                "device": "cpu", "seed": 97, "torch_version": "2.11.0",
                "transformers_version": "5.5.3",
                "distribution_version": "1.1.0rc0",
                "tritium_module": "/venv/tritium/__init__.py",
                "source_revision": "a" * 40, "release": "1.1.0-rc.0",
                "run_id": "hf-lifecycle-run-1", "wheel_name": artifact.name,
                "wheel_bytes": artifact.stat().st_size,
                "wheel_sha256": "sha256:" + sha256(artifact),
                "input_ids": [[1, 2, 3, 4]], "initial_loss": 1.0,
                "gradient_norm": 1.0, "optimizer_steps": 1,
                "converted_parameters": 8,
                "recipe": TUTORIAL_RECEIPT_MODULE["EXPECTED_HF_RECIPE"],
                "recipe_sha256": "sha256:" + hashlib.sha256(canonical(
                    TUTORIAL_RECEIPT_MODULE["EXPECTED_HF_RECIPE"]
                )).hexdigest(),
                "tied_before_save": True, "tied_after_reload": True,
                "safe_serialization": True, "checkpoint_dir": "hf-checkpoint",
                "checkpoint_bytes": tree["bytes"],
                "checkpoint_file_count": tree["file_count"],
                "checkpoint_tree_sha256": tree["sha256"],
                "logits_sha256": "sha256:" + "2" * 64,
            }
            receipt["receipt_id"] = TUTORIAL_RECEIPT_MODULE["receipt_id"](receipt)
            receipt_path = evidence_root / "hf-lifecycle.json"
            receipt_path.write_bytes(canonical(receipt) + b"\n")
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [entry(receipt_path, receipt, kind="frontend-lifecycle")],
            )

            report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(frontend["satisfied_kinds"], ["frontend-lifecycle"])
            self.assertIn("installed-qat-tutorial", frontend["missing_kinds"])

    def test_hf_export_binds_candidate_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact), "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            hard = evidence_root / "qat-hard"
            hard.mkdir()
            state = hard / "model.safetensors"
            state.write_bytes(b"hard state")
            manifest = {
                "schema_version": 2,
                "artifact_kind": "tritium.module-qat-hard-v2",
                "artifact_id": "sha256:" + "1" * 64,
                "conversion_artifact_id": "sha256:" + "2" * 64,
                "source_checkpoint_digest": "sha256:" + "3" * 64,
                "hard_state_digest": "sha256:" + "4" * 64,
                "config": {"mode": "qat", "planes": 2},
                "weights": [{} for _ in range(8)],
                "state": {
                    "file": state.name,
                    "sha256": "sha256:" + sha256(state),
                    "bytes": state.stat().st_size,
                    "tensors": [{} for _ in range(8)],
                },
            }
            (hard / "tritium-qat-hard.json").write_bytes(canonical(manifest))
            tree = TUTORIAL_RECEIPT_MODULE["tree_identity"](hard)
            receipt = {
                "schema": "tritium.hf-export-reload.v1", "passed": True,
                "device": "cpu", "seed": 101, "torch_version": "2.11.0",
                "transformers_version": "5.5.3",
                "distribution_version": "1.1.0rc0",
                "tritium_module": "/venv/tritium/__init__.py",
                "source_revision": "a" * 40, "release": "1.1.0-rc.0",
                "run_id": "hf-export-run-1", "wheel_name": artifact.name,
                "wheel_bytes": artifact.stat().st_size,
                "wheel_sha256": "sha256:" + sha256(artifact),
                "input_ids": [[1, 2, 3, 4]],
                "generated_ids": [[1, 2, 3, 4, 5, 6]],
                "initial_loss": 1.0, "gradient_norm": 1.0,
                "optimizer_steps": 1, "converted_parameters": 8, "planes": 2,
                "artifact_dir": "qat-hard", "artifact_id": "sha256:" + "1" * 64,
                "conversion_artifact_id": "sha256:" + "2" * 64,
                "source_checkpoint_digest": "sha256:" + "3" * 64,
                "hard_state_digest": "sha256:" + "4" * 64,
                "state_sha256": "sha256:" + sha256(state),
                "state_bytes": state.stat().st_size, "state_tensors": 8,
                "artifact_bytes": tree["bytes"],
                "artifact_file_count": tree["file_count"],
                "artifact_tree_sha256": tree["sha256"],
                "tied_before_export": True, "tied_after_reload": True,
                "no_dense_weight_shadows": True,
                "logits_sha256": "sha256:" + "6" * 64,
            }
            receipt["receipt_id"] = TUTORIAL_RECEIPT_MODULE["receipt_id"](receipt)
            receipt_path = evidence_root / "hf-export.json"
            receipt_path.write_bytes(canonical(receipt) + b"\n")
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [entry(receipt_path, receipt, kind="export-reload")],
            )

            report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(frontend["satisfied_kinds"], ["export-reload"])
            artifact.write_bytes(b"different candidate wheel")
            with self.assertRaisesRegex(EvidenceError, "export|wheel"):
                evaluate(registry_path, candidate, document)

    def test_installed_qat_tutorial_binds_candidate_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact),
                "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            artifact_dir = evidence_root / "qat-hard"
            artifact_dir.mkdir()
            (artifact_dir / "manifest.json").write_bytes(b"strict hard artifact")
            checkpoint = evidence_root / "latent-checkpoint"
            checkpoint.mkdir()
            model = checkpoint / "model.safetensors"
            optimizer = checkpoint / "optimizer.pt"
            model.write_bytes(b"latent model")
            optimizer.write_bytes(b"optimizer state")
            tree = TUTORIAL_RECEIPT_MODULE["tree_identity"](artifact_dir)
            receipt = {
                "schema": "tritium.installed-qat-tutorial.v3",
                "passed": True,
                "device": "cpu",
                "seed": 73,
                "torch_version": "2.11.0",
                "distribution_version": "1.1.0rc0",
                "tritium_module": "/venv/tritium/__init__.py",
                "source_revision": "a" * 40,
                "release": "1.1.0-rc.0",
                "run_id": "tutorial-run-1",
                "wheel_name": artifact.name,
                "wheel_bytes": artifact.stat().st_size,
                "wheel_sha256": "sha256:" + sha256(artifact),
                "loss": 1.0,
                "gradient_norm": 1.0,
                "converted_parameters": 1,
                "aliases": ["embed.weight", "head.weight"],
                "algorithm_id": "tritium.additive-2/tritium.salt-ste@1",
                "planes": 2,
                "artifact_id": "sha256:" + "1" * 64,
                "hard_state_digest": "sha256:" + "2" * 64,
                "artifact_dir": "qat-hard",
                "hard_artifact_bytes": tree["bytes"],
                "hard_artifact_file_count": tree["file_count"],
                "hard_artifact_tree_sha256": tree["sha256"],
                "checkpoint_model_bytes": model.stat().st_size,
                "checkpoint_model_sha256": "sha256:" + sha256(model),
                "checkpoint_optimizer_bytes": optimizer.stat().st_size,
                "checkpoint_optimizer_sha256": "sha256:" + sha256(optimizer),
                "optimizer_state_entries": 1,
                "resume_steps": 1,
            }
            receipt["receipt_id"] = TUTORIAL_RECEIPT_MODULE["receipt_id"](receipt)
            receipt_path = evidence_root / "tutorial.json"
            receipt_path.write_bytes(canonical(receipt) + b"\n")
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [entry(receipt_path, receipt, kind="installed-qat-tutorial")],
            )

            report = evaluate(registry_path, candidate, document)
            frontend = next(row for row in report["rows"] if row["id"] == "pytorch-hf")
            self.assertEqual(frontend["satisfied_kinds"], ["installed-qat-tutorial"])
            artifact.write_bytes(b"different candidate wheel")
            with self.assertRaisesRegex(EvidenceError, "tutorial|wheel"):
                evaluate(registry_path, candidate, document)

    def test_observability_binds_candidate_wheel_and_advances_frontend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            document["artifacts"][0]["identity"] = {
                "sha256": sha256(artifact),
                "bytes": artifact.stat().st_size,
            }
            candidate.write_bytes(canonical(document) + b"\n")
            telemetry = evidence_root / "telemetry"
            telemetry.mkdir()
            (telemetry / "events.out.tfevents.1").write_bytes(b"events")
            tree = OBSERVABILITY_RECEIPT_MODULE["tree_identity"](telemetry)
            receipt = {
                "schema": "tritium.installed-observability.v1",
                "passed": True,
                "source_revision": "a" * 40,
                "release": "1.1.0-rc.0",
                "run_id": "observability-run-1",
                "wheel_name": artifact.name,
                "wheel_bytes": artifact.stat().st_size,
                "wheel_sha256": "sha256:" + sha256(artifact),
                "distribution_version": "1.1.0rc0",
                "tritium_module": "/venv/tritium/__init__.py",
                "python_version": "3.13.5",
                "torch_version": "2.11.0",
                "tensorboard_version": "2.21.0",
                "wandb_version": "0.28.1",
                "opentelemetry_api_version": "1.44.0",
                "opentelemetry_sdk_version": "1.44.0",
                "environment": {
                    "repository_absent": True,
                    "compiler_absent": True,
                    "network_mode": "offline",
                },
                "snapshot": {
                    "schema_version": 1,
                    "step": 17,
                    "tensor_count": 1,
                    "tensor_path": "left.weight",
                    "aliases": ["left.weight", "right.weight"],
                    "trit_counts": [2, 4, 2],
                    "physical_bytes": 6,
                    "code_scale_bpw": 6.0,
                    "zero_rate": 0.5,
                    "gradient_finite": True,
                    "scalar_metric_count": 17,
                },
                "adapters": {
                    "tensorboard": {
                        "event_files": 1,
                        "scalar_tags": 17,
                        "histogram_tags": 1,
                    },
                    "wandb": {
                        "mode": "offline",
                        "log_calls": 1,
                        "scalar_values": 17,
                        "histograms": 1,
                    },
                    "opentelemetry": {
                        "metric_names": OBSERVABILITY_RECEIPT_MODULE["OTEL_METRICS"],
                        "data_points": 4,
                    },
                },
                "telemetry_dir": "telemetry",
                "telemetry_bytes": tree["bytes"],
                "telemetry_file_count": tree["file_count"],
                "telemetry_tree_sha256": tree["sha256"],
            }
            receipt["receipt_id"] = OBSERVABILITY_RECEIPT_MODULE["receipt_id"](
                receipt
            )
            receipt_path = evidence_root / "observability.json"
            receipt_path.write_bytes(canonical(receipt) + b"\n")
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [entry(receipt_path, receipt, kind="observability")],
            )

            loader = mock.Mock(return_value=receipt)
            with mock.patch.dict(
                evaluate.__globals__, {"validate_observability_receipt": loader}
            ):
                report = evaluate(registry_path, candidate, document)
                frontend = next(
                    row for row in report["rows"] if row["id"] == "pytorch-hf"
                )
                self.assertEqual(frontend["satisfied_kinds"], ["observability"])
                artifact.write_bytes(b"different candidate wheel")
                with self.assertRaisesRegex(EvidenceError, "observability|wheel"):
                    evaluate(registry_path, candidate, document)

    def test_cpu_deployment_requires_exact_image_parents_and_support_bytes(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            image = candidate.parent / "tritium-cpu.oci.tar"
            chart = candidate.parent / "tritium-1.1.0-rc.0.tgz"
            image.write_bytes(b"qualified OCI archive")
            chart.write_bytes(b"qualified Helm chart")
            document["artifacts"] = [
                {
                    "id": "oci-cpu", "kind": "oci-image", "path": image.name,
                    "identity": {"sha256": sha256(image), "bytes": image.stat().st_size},
                    "sbom": {}, "provenance": {},
                },
                {
                    "id": "helm-chart", "kind": "helm-chart", "path": chart.name,
                    "identity": {"sha256": sha256(chart), "bytes": chart.stat().st_size},
                    "sbom": {}, "provenance": {},
                },
            ]
            candidate.write_bytes(canonical(document) + b"\n")
            runtime_path = evidence_root / "runtime-cpu.json"
            runtime = oci_runtime_receipt(runtime_path, image)
            security_path = evidence_root / "security-cpu.json"
            security = oci_security_receipt(security_path, image)
            manifest = evidence_root / "bundle.manifest.json"
            build = evidence_root / "oci-build-cpu.json"
            manifest.write_bytes(b"bundle manifest")
            build.write_bytes(b"OCI build receipt")
            deployment_path = evidence_root / "deployment-cpu.json"
            deployment_raw = {
                "chart_artifact": {"artifact_id": "helm-chart"},
                "bundle_manifest_artifact": {
                    "name": manifest.name, "bytes": manifest.stat().st_size,
                    "sha256": sha256(manifest),
                },
                "build_receipt_artifact": {
                    "name": build.name, "bytes": build.stat().st_size,
                    "sha256": sha256(build),
                },
            }
            deployment_id = "sha256:" + hashlib.sha256(canonical(deployment_raw)).hexdigest()
            deployment_raw["receipt_id"] = deployment_id
            deployment_path.write_bytes(canonical(deployment_raw) + b"\n")
            deployment = {
                "receipt_id": deployment_id, "run_id": "deployment-cpu-1",
                "flavor": "cpu",
                "image_artifact": {
                    "name": image.name, "sha256": sha256(image),
                    "bytes": image.stat().st_size,
                },
                "workload": {"startup_receipt": runtime["startup_receipt"]},
            }
            runtime_entry = {
                **entry(runtime_path, runtime, kind="oci-runtime-cpu"),
                "artifact_id": "oci-cpu",
            }
            security_entry = {
                **entry(security_path, security, kind="oci-security-cpu"),
                "artifact_id": "oci-cpu",
            }
            deployment_entry = {
                **entry(deployment_path, deployment_raw, kind="serving-deployment-cpu"),
                "artifact_id": "oci-cpu",
                "parents": [runtime["receipt_id"], security["receipt_id"]],
            }
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [deployment_entry, security_entry, runtime_entry],
            )
            loader = mock.Mock(return_value=deployment)
            with mock.patch.dict(evaluate.__globals__, {"load_deployment_receipt": loader}):
                report = evaluate(registry_path, candidate, document, "tritium-test")
            serving = next(row for row in report["rows"] if row["id"] == "serving")
            self.assertIn("serving-deployment-cpu", serving["satisfied_kinds"])
            self.assertIn("serving-deployment-cuda", serving["missing_kinds"])
            self.assertEqual(loader.call_args.kwargs["manifest_path"], manifest.resolve())
            self.assertEqual(loader.call_args.kwargs["build_receipt"], build.resolve())

            manifest.write_bytes(b"tampered bundle manifest")
            with self.assertRaisesRegex(EvidenceError, "support|bytes differ"):
                evaluate(registry_path, candidate, document, "tritium-test")
            manifest.write_bytes(b"bundle manifest")

            manifest.rename(evidence_root / "real-bundle.manifest.json")
            manifest.symlink_to("real-bundle.manifest.json")
            with self.assertRaisesRegex(EvidenceError, "symlink"):
                evaluate(registry_path, candidate, document, "tritium-test")
            manifest.unlink()
            (evidence_root / "real-bundle.manifest.json").rename(manifest)

            mismatched = {**deployment, "workload": {
                "startup_receipt": {**runtime["startup_receipt"], "self_test_digest": "9" * 64}
            }}
            with mock.patch.dict(
                evaluate.__globals__,
                {"load_deployment_receipt": mock.Mock(return_value=mismatched)},
            ), self.assertRaisesRegex(EvidenceError, "startup receipt differs"):
                evaluate(registry_path, candidate, document, "tritium-test")

            deployment_entry["parents"] = [runtime["receipt_id"]]
            registry(
                registry_path, candidate,
                [deployment_entry, security_entry, runtime_entry],
            )
            with mock.patch.dict(evaluate.__globals__, {"load_deployment_receipt": loader}), \
                    self.assertRaisesRegex(EvidenceError, "exact matching runtime"):
                evaluate(registry_path, candidate, document, "tritium-test")

    def test_cpu_oci_security_advances_serving_without_waiving_other_gates(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            artifact = candidate.parent / "tritium-cpu.oci.tar"
            artifact.write_bytes(b"qualified OCI archive")
            document["artifacts"] = [{
                "id": "oci-cpu", "kind": "oci-image", "path": artifact.name,
                "identity": {"sha256": sha256(artifact), "bytes": artifact.stat().st_size},
                "sbom": {}, "provenance": {},
            }]
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "security-cpu.json"
            receipt = oci_security_receipt(receipt_path, artifact)
            receipt_entry = entry(receipt_path, receipt, kind="oci-security-cpu")
            receipt_entry["artifact_id"] = "oci-cpu"
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [receipt_entry])
            report = evaluate(registry_path, candidate, document)
            serving = next(row for row in report["rows"] if row["id"] == "serving")
            self.assertEqual(serving["satisfied_kinds"], ["oci-security-cpu"])
            self.assertEqual(
                serving["missing_kinds"],
                ["oci-runtime-cpu", "oci-runtime-cuda", "oci-security-cuda",
                 "serving-deployment-cpu", "serving-deployment-cuda"],
            )
            receipt_entry["kind"] = "oci-security-cuda"
            registry(registry_path, candidate, [receipt_entry])
            with self.assertRaisesRegex(EvidenceError, "flavor differs"):
                evaluate(registry_path, candidate, document)

    def test_cpu_oci_runtime_advances_serving_without_overclaiming_cuda_or_deployment(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            artifact = candidate.parent / "tritium-cpu.oci.tar"
            artifact.write_bytes(b"qualified OCI archive")
            document["artifacts"] = [{
                "id": "oci-cpu", "kind": "oci-image", "path": artifact.name,
                "identity": {"sha256": sha256(artifact), "bytes": artifact.stat().st_size},
                "sbom": {}, "provenance": {},
            }]
            candidate.write_bytes(canonical(document) + b"\n")
            receipt_path = evidence_root / "oci-cpu.json"
            receipt = oci_runtime_receipt(receipt_path, artifact)
            receipt_entry = entry(receipt_path, receipt, kind="oci-runtime-cpu")
            receipt_entry["artifact_id"] = "oci-cpu"
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [receipt_entry])
            report = evaluate(registry_path, candidate, document)
            serving = next(row for row in report["rows"] if row["id"] == "serving")
            self.assertEqual(serving["satisfied_kinds"], ["oci-runtime-cpu"])
            self.assertEqual(
                serving["missing_kinds"],
                ["oci-runtime-cuda", "oci-security-cpu", "oci-security-cuda",
                 "serving-deployment-cpu", "serving-deployment-cuda"],
            )
            receipt_entry["kind"] = "oci-runtime-cuda"
            registry(registry_path, candidate, [receipt_entry])
            with self.assertRaisesRegex(EvidenceError, "flavor differs"):
                evaluate(registry_path, candidate, document)

    def test_crate_archive_receipt_binds_complete_candidate_inventory(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate, document, old_artifact, evidence_root = release_fixture(root)
            old_artifact.unlink()
            document["artifacts"] = []
            packages = []
            for name in ("alpha", "beta"):
                archive = candidate.parent / f"{name}-1.1.0-rc.0.crate"
                archive.write_bytes(name.encode())
                identity = {"sha256": sha256(archive), "bytes": archive.stat().st_size}
                artifact_id = f"crate-{name}"
                document["artifacts"].append(
                    {
                        "id": artifact_id, "kind": "rust-crate", "path": archive.name,
                        "identity": identity, "sbom": {}, "provenance": {},
                    }
                )
                packages.append(
                    {
                        "artifact_id": artifact_id, "name": name,
                        "version": "1.1.0-rc.0", "archive": archive.name,
                        "bytes": identity["bytes"], "sha256": identity["sha256"],
                    }
                )
            candidate.write_bytes(canonical(document) + b"\n")
            receipt = {
                "schema": CRATE_MODULE["SCHEMA"], "release": "1.1.0-rc.0",
                "source_revision": "a" * 40, "run_id": "crate-run-1",
                "started_at_utc": "2026-07-21T12:00:00Z", "duration_ms": 100.0,
                "machine": {
                    "machine_id": "sha256:" + "b" * 64,
                    "system": "Linux", "architecture": "x86_64",
                },
                "toolchain": {"cargo": "cargo 1.89.0", "rustc": "rustc 1.89.0"},
                "command_contract": (
                    "vendor-locked_then_empty-cargo-home_offline-locked-all-targets-v1"
                ),
                "dependency_lock_sha256": sha256(ROOT / "Cargo.lock"),
                "offline": True, "isolated_cargo_home": True, "packages": packages,
                "compiled_packages": ["alpha", "beta"], "result": "pass",
            }
            receipt["receipt_id"] = "sha256:" + hashlib.sha256(
                canonical(receipt)
            ).hexdigest()
            receipt_path = evidence_root / "crates.json"
            CRATE_MODULE["_atomic_write"](receipt_path, receipt)
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [{**entry(receipt_path, receipt, kind="crate-archive"), "artifact_id": "crate-alpha"}],
            )
            report = evaluate(registry_path, candidate, document)
            row = next(item for item in report["rows"] if item["id"] == "packages")
            self.assertEqual(row["satisfied_kinds"], ["crate-archive"])
            self.assertEqual(
                row["missing_kinds"],
                ["clean-install", "compatibility-matrix", "npm-archive"],
            )
            (candidate.parent / "beta-1.1.0-rc.0.crate").write_bytes(b"tampered")
            with self.assertRaises(EvidenceError):
                evaluate(registry_path, candidate, document)

    def test_complete_abi3_matrix_binds_three_candidate_wheels(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate, document, old_artifact, evidence_root = release_fixture(root)
            old_artifact.unlink()
            document["artifacts"] = []
            identities = {}
            platforms = {
                "linux-x86_64-cpu": ("linux", "x86_64", "manylinux_2_28_x86_64"),
                "windows-x86_64-cpu": ("win32", "amd64", "win_amd64"),
                "macos-arm64-cpu": ("darwin", "arm64", "macosx_11_0_universal2"),
            }
            for target, (_, _, platform_tag) in platforms.items():
                wheel = candidate.parent / (
                    f"pytritium-1.1.0rc0-cp39-abi3-{platform_tag}.whl"
                )
                wheel.write_bytes(target.encode())
                identity = (wheel.name, sha256(wheel), wheel.stat().st_size)
                identities[target] = identity
                document["artifacts"].append(
                    {
                        "id": f"wheel-{target}",
                        "kind": "python-wheel",
                        "path": wheel.name,
                        "identity": {"sha256": identity[1], "bytes": identity[2]},
                        "sbom": {},
                        "provenance": {},
                    }
                )
            candidate.write_bytes(canonical(document) + b"\n")
            cells = root / "cells"
            cells.mkdir()
            for target, minors in MATRIX_MODULE["VERSIONS"].items():
                host_os, host_arch, platform_tag = platforms[target]
                wheel_name, wheel_sha, wheel_bytes = identities[target]
                for minor in minors:
                    cell_id = f"{target}-cp3.{minor}"
                    value = {
                        "schema": MATRIX_MODULE["SCHEMA"],
                        "cell_id": cell_id,
                        "target_id": target,
                        "source_revision": "a" * 40,
                        "passed": True,
                        "python_implementation": "CPython",
                        "python_version": f"3.{minor}.7",
                        "host_os": host_os,
                        "host_arch": host_arch,
                        "wheel": wheel_name,
                        "sha256": wheel_sha,
                        "bytes": wheel_bytes,
                        "version": "1.1.0rc0",
                        "platform_tag": platform_tag,
                    }
                    (cells / f"{cell_id}.json").write_bytes(canonical(value) + b"\n")
            receipt = MATRIX_MODULE["aggregate"](
                cells, "a" * 40, "1.1.0-rc.0", "matrix-run-1"
            )
            receipt_path = evidence_root / "matrix.json"
            MATRIX_MODULE["_atomic_write"](receipt_path, receipt)
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [
                    {
                        **entry(
                            receipt_path, receipt, kind="compatibility-matrix"
                        ),
                        "artifact_id": "wheel-linux-x86_64-cpu",
                    }
                ],
            )
            report = evaluate(registry_path, candidate, document)
            packages = next(row for row in report["rows"] if row["id"] == "packages")
            self.assertEqual(packages["satisfied_kinds"], ["compatibility-matrix"])
            self.assertEqual(
                packages["missing_kinds"],
                ["clean-install", "crate-archive", "npm-archive"],
            )
            (candidate.parent / identities["windows-x86_64-cpu"][0]).write_bytes(
                b"tampered"
            )
            with self.assertRaisesRegex(EvidenceError, "candidate wheel bytes"):
                evaluate(registry_path, candidate, document)

    def test_clean_install_receipt_advances_package_gate_without_overclaim(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            evidence = {
                "schema": WHEEL_MODULE["SCHEMA"],
                "source_revision": "a" * 40,
                "passed": True,
                "wheel": artifact.name,
                "wheel_sha256": sha256(artifact),
                "distribution_version": "1.1.0rc0",
                "python_version": "3.13.5",
                "torch_version": "2.11.0",
                "transformers_version": "5.5.3",
                "safetensors_version": "0.8.0",
                "native_device": "cpu",
                "compiled_backends": ["cpu"],
                "tritium_module": "/venv/tritium/__init__.py",
                "converted_parameters": 256,
                "operations": sorted(WHEEL_MODULE["REQUIRED_OPERATIONS"]),
            }
            receipt = WHEEL_MODULE["build_receipt"](
                evidence, artifact, "1.1.0-rc.0", "clean-run-1",
                "2026-07-21T12:00:00Z", 100.0,
            )
            receipt_path = evidence_root / "clean.json"
            WHEEL_MODULE["_atomic_write"](receipt_path, receipt)
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [entry(receipt_path, receipt, kind="clean-install")],
            )
            report = evaluate(registry_path, candidate, document)
            packages = next(row for row in report["rows"] if row["id"] == "packages")
            self.assertEqual(packages["status"], "MISSING")
            self.assertEqual(packages["satisfied_kinds"], ["clean-install"])
            self.assertEqual(
                packages["missing_kinds"],
                ["compatibility-matrix", "crate-archive", "npm-archive"],
            )

    def test_npm_receipt_binds_candidate_archive_and_advances_package_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, old_artifact, evidence_root = release_fixture(Path(raw))
            old_artifact.unlink()
            archive = candidate.parent / "tritium-ai-web-1.1.0-rc.0.tgz"
            archive.write_bytes(b"qualified npm bytes")
            archive_sha = sha256(archive)
            document["artifacts"] = [{
                "id": "tritium-web-node22", "kind": "npm-archive",
                "path": archive.name,
                "identity": {"sha256": archive_sha, "bytes": archive.stat().st_size},
                "sbom": {}, "provenance": {},
            }]
            candidate.write_bytes(canonical(document) + b"\n")
            receipt = {
                "schema": NPM_MODULE["SCHEMA"], "release": "1.1.0-rc.0",
                "source_revision": "a" * 40, "run_id": "npm-run-1",
                "started_at_utc": "2026-07-21T12:00:00Z", "duration_ms": 100.0,
                "machine": {
                    "machine_id": "sha256:" + "b" * 64,
                    "system": "linux", "architecture": "x64",
                },
                "toolchain": {"node": "v22.18.0", "npm": "11.5.2"},
                "artifact": {
                    "kind": "npm-archive", "name": archive.name,
                    "package": "@tritium-ai/web@1.1.0-rc.0",
                    "bytes": archive.stat().st_size, "sha256": archive_sha,
                    "integrity": "sha512-" + base64.b64encode(
                        hashlib.sha512(archive.read_bytes()).digest()
                    ).decode("ascii"),
                },
                "evidence": {
                    "source_dirty": False, "entry_count": 16,
                    "source_free": True, "installed_offline": True,
                    "strict_typescript": True,
                    "wasm_build_id": "tritium-wasm@1.1.0-rc.0+source-git:" + "a" * 40,
                    "wasm_guest_digest": "c" * 64,
                },
                "result": "pass",
            }
            receipt["receipt_id"] = "sha256:" + hashlib.sha256(
                canonical(receipt)
            ).hexdigest()
            receipt_path = evidence_root / "npm.json"
            receipt_path.write_bytes(canonical(receipt) + b"\n")
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path, candidate,
                [{
                    **entry(receipt_path, receipt, kind="npm-archive"),
                    "artifact_id": "tritium-web-node22",
                }],
            )
            report = evaluate(registry_path, candidate, document)
            packages = next(row for row in report["rows"] if row["id"] == "packages")
            self.assertEqual(packages["satisfied_kinds"], ["npm-archive"])
            archive.write_bytes(b"tampered")
            with self.assertRaisesRegex(EvidenceError, "npm-archive validation"):
                evaluate(registry_path, candidate, document)

    def test_gate_status_distinguishes_pass_missing_and_structural(self):
        required = ("quality", "runtime")
        self.assertEqual(gate_row("gate", required, {})["status"], "MISSING")
        self.assertEqual(
            gate_row("gate", required, {"quality": "empirical"})["status"],
            "MISSING",
        )
        self.assertEqual(
            gate_row(
                "gate", required, {"quality": "empirical", "runtime": "structural"}
            )["status"],
            "STRUCTURAL_ONLY",
        )
        self.assertEqual(
            gate_row(
                "gate", required, {"quality": "empirical", "runtime": "empirical"}
            )["status"],
            "PASS",
        )

    def test_empty_registry_reports_every_gate_missing(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, _, evidence_root = release_fixture(Path(raw))
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [])
            report = evaluate(registry_path, candidate, document)
            self.assertFalse(report["ready"])
            self.assertTrue(all(row["status"] == "MISSING" for row in report["rows"]))
            rendered = render(report)
            self.assertIn("MISSING", rendered)
            self.assertIn("EXTERNAL_AUTH_REQUIRED", rendered)

    def test_cuda_receipt_is_empirical_but_does_not_green_backend_gate(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            receipt_path = evidence_root / "cuda.json"
            receipt = cuda_receipt(receipt_path, artifact)
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [entry(receipt_path, receipt)])
            report = evaluate(registry_path, candidate, document)
            backend = next(row for row in report["rows"] if row["id"] == "native-backends")
            self.assertEqual(backend["status"], "MISSING")
            self.assertEqual(backend["satisfied_kinds"], ["cuda-training"])
            self.assertEqual(backend["missing_kinds"], ["backend-manifest", "performance"])

    def test_rejects_unknown_kind_stale_candidate_and_artifact_drift(self):
        for mutation in ("kind", "candidate", "artifact"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                candidate, document, artifact, evidence_root = release_fixture(Path(raw))
                receipt_path = evidence_root / "cuda.json"
                receipt = cuda_receipt(receipt_path, artifact)
                receipt_entry = entry(receipt_path, receipt)
                if mutation == "kind":
                    receipt_entry["kind"] = "self-asserted-pass"
                registry_path = evidence_root / "registry.json"
                registry(registry_path, candidate, [receipt_entry])
                if mutation == "candidate":
                    candidate.write_bytes(candidate.read_bytes() + b" ")
                elif mutation == "artifact":
                    artifact.write_bytes(b"changed")
                with self.assertRaises(EvidenceError):
                    evaluate(registry_path, candidate, document)

    def test_rejects_missing_parent_and_duplicate_run_id(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            first_path = evidence_root / "first.json"
            first = cuda_receipt(first_path, artifact)
            registry_path = evidence_root / "registry.json"
            registry(
                registry_path,
                candidate,
                [entry(first_path, first, parents=["sha256:" + "f" * 64])],
            )
            with self.assertRaisesRegex(EvidenceError, "unknown parent"):
                evaluate(registry_path, candidate, document)

            second_path = evidence_root / "second.json"
            second = cuda_receipt(second_path, artifact, run_id=first["run_id"])
            second["duration_ms"] = 5000.0
            unsigned = dict(second)
            unsigned.pop("receipt_id")
            second["receipt_id"] = "sha256:" + hashlib.sha256(canonical(unsigned)).hexdigest()
            second_path.write_bytes(canonical(second) + b"\n")
            registry(
                registry_path,
                candidate,
                [entry(first_path, first), entry(second_path, second)],
            )
            with self.assertRaisesRegex(EvidenceError, "duplicate run id"):
                evaluate(registry_path, candidate, document)

            second["run_id"] = "run-18"
            unsigned = dict(second)
            unsigned.pop("receipt_id")
            second["receipt_id"] = "sha256:" + hashlib.sha256(canonical(unsigned)).hexdigest()
            second_path.write_bytes(canonical(second) + b"\n")
            registry(
                registry_path,
                candidate,
                [entry(first_path, first), entry(second_path, second)],
            )
            with self.assertRaisesRegex(EvidenceError, "duplicate evidence kind"):
                evaluate(registry_path, candidate, document)

    def test_rejects_leaf_symlink_receipt(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            target = evidence_root / "actual.json"
            receipt = cuda_receipt(target, artifact)
            linked = evidence_root / "linked.json"
            linked.symlink_to(target.name)
            receipt_entry = entry(target, receipt)
            receipt_entry["path"] = linked.name
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [receipt_entry])
            with self.assertRaisesRegex(EvidenceError, "symlink"):
                evaluate(registry_path, candidate, document)

    def test_release_status_registry_wiring_emits_partial_json_and_nonzero(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, artifact, evidence_root = release_fixture(Path(raw))
            receipt_path = evidence_root / "cuda.json"
            receipt = cuda_receipt(receipt_path, artifact)
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [entry(receipt_path, receipt)])
            output = evidence_root / "status.json"
            globals_ = status_main.__globals__
            replacements = {
                "validate": lambda _candidate, _tool: document,
                "_git_gate": lambda _root, _revision: None,
                "_version_gate": lambda _root, _release: None,
            }
            original = {name: globals_[name] for name in replacements}
            globals_.update(replacements)
            stdout = io.StringIO()
            stderr = io.StringIO()
            try:
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "release-status",
                        "--candidate",
                        str(candidate),
                        "--registry",
                        str(registry_path),
                        "--json-output",
                        str(output),
                    ],
                ), mock.patch("sys.stdout", stdout), mock.patch("sys.stderr", stderr):
                    result = status_main()
            finally:
                globals_.update(original)
            self.assertEqual(result, 1)
            self.assertIn("LOCAL_RC_BLOCKED", stderr.getvalue())
            self.assertIn("native-backends", stdout.getvalue())
            self.assertFalse(json.loads(output.read_text(encoding="utf-8"))["ready"])

    def test_release_status_never_calls_unsigned_evidence_local_rc_ready(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, document, _, evidence_root = release_fixture(Path(raw))
            registry_path = evidence_root / "registry.json"
            registry(registry_path, candidate, [])
            report = {
                "schema": "tritium.release-gate-report.v1",
                "release": document["release"],
                "source_revision": document["source_revision"],
                "candidate_manifest_sha256": sha256(candidate),
                "evidence_registry_sha256": sha256(registry_path),
                "ready": True,
                "rows": [],
                "external_activation": "EXTERNAL_AUTH_REQUIRED",
            }
            globals_ = status_main.__globals__
            replacements = {
                "validate": lambda _candidate, _tool: document,
                "_git_gate": lambda _root, _revision: None,
                "_version_gate": lambda _root, _release: None,
            }
            original = {name: globals_[name] for name in replacements}
            globals_.update(replacements)
            stdout = io.StringIO()
            try:
                with mock.patch.object(
                    sys, "argv",
                    ["release-status", "--candidate", str(candidate),
                     "--registry", str(registry_path)],
                ), mock.patch("sys.stdout", stdout), mock.patch.object(
                    globals_["runpy"], "run_path",
                    return_value={"evaluate": lambda *_args: report,
                                  "render": lambda _report: "ALL GATES PASS"},
                ):
                    result = status_main()
            finally:
                globals_.update(original)
            self.assertEqual(result, 2)
            self.assertIn("LOCAL_RC_EVIDENCE_READY_UNSIGNED", stdout.getvalue())
            self.assertNotIn("LOCAL_RC_READY", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
