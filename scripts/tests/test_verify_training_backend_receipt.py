import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODULE = runpy.run_path(ROOT / "scripts" / "verify-training-backend-receipt.py")
SCOPE = runpy.run_path(ROOT / "scripts" / "_release_scope.py")
canonical = MODULE["canonical"]
validate = MODULE["validate"]
TrainingBackendReceiptError = MODULE["TrainingBackendReceiptError"]


def resign(path: Path, receipt: dict) -> None:
    unsigned = {key: value for key, value in receipt.items() if key != "receipt_id"}
    receipt["receipt_id"] = "sha256:" + hashlib.sha256(canonical(unsigned)).hexdigest()
    path.write_bytes(canonical(receipt))


def fixture(root: Path, *, legacy: bool = False, module=None):
    """A passing receipt: schema v2 for the declared scope, or legacy schema v1."""

    module = MODULE if module is None else module
    families = module["V1_FAMILIES"] if legacy else module["FAMILIES"]
    manifest = json.loads((ROOT / "spec/training/v2/manifest.json").read_bytes())
    vectors = json.loads((ROOT / "spec/training/v2/vectors/v2.json").read_bytes())
    operations = [item["id"] for item in manifest["operations"]]
    artifacts = []
    bundles = []
    physical = {
        "cpu": "cpu:x86_64", "cuda": "cuda:0:GPU-1", "rocm": "rocm:0:GPU-2",
        "metal": "metal:Apple-M4", "wgpu": "vulkan:GPU-1",
        "wasi": "wasmtime:46.0.0:x86_64", "mcu": "stm32h7:board-1",
    }
    for ordinal, family in enumerate(families):
        prefix = MODULE["BACKEND_PREFIXES"][family]
        backend_id = prefix + ("device-0" if prefix.endswith(":") else "")
        cases = []
        for case in vectors["cases"]:
            success = case["expected"]["kind"] == "success"
            cases.append(
                {
                    "case_id": case["case_id"],
                    "receipt": {
                        "operation": case["operation"], "execution": case["execution"],
                        "dtype": "f32", "input_digest": f"{ordinal + 1:x}" * 64,
                        "output_digest": f"{ordinal + 2:x}" * 64,
                        "peak_resident_bytes": 4,
                        "scratch_bytes": 0, "host_transfers": 0,
                        "device_resident": True,
                    } if success else None,
                }
            )
        wire = {
            "schema_id": "tritium.training_receipts", "schema_version": 1,
            "backend_id": backend_id,
            "backend_build": f"tritium-{family}+source-git:" + "a" * 40,
            "physical_device": physical[family],
            "manifest_digest": MODULE["MANIFEST_BLAKE3"],
            "vector_digest": MODULE["VECTOR_BLAKE3"],
            "supported_operations": operations, "dtypes": ["f32", "u32", "bytes"],
            "limits": {"max_rank": 8, "max_elements": 1_000_000, "max_bytes": 4_000_000},
            "device_resident": True, "cases": cases,
        }
        path = root / f"{family}.training-receipts.json"
        path.write_text(json.dumps(wire, indent=2) + "\n", encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifact_id = f"training-{family}"
        blake3 = f"{ordinal + 3:x}" * 64
        artifacts.append(
            {
                "id": artifact_id, "kind": "training-receipt-bundle", "path": path.name,
                "identity": {"bytes": path.stat().st_size, "sha256": digest, "blake3": blake3},
            }
        )
        bundles.append(
            {
                "family": family,
                "artifact": {
                    "id": artifact_id, "kind": "training-receipt-bundle", "name": path.name,
                    "bytes": path.stat().st_size, "sha256": digest, "blake3": blake3,
                },
            }
        )
    candidate = root / "manifest.json"
    candidate.write_bytes(canonical({"artifacts": artifacts}))
    receipt = {
        "schema": module["SCHEMA_V1"] if legacy else module["SCHEMA"], "result": "pass",
        "release": "1.1.0-rc.0", "source_revision": "a" * 40,
        "run_id": "training-backends-1",
        "candidate_manifest_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "manifest_sha256": MODULE["MANIFEST_SHA256"],
        "vectors_sha256": MODULE["VECTOR_SHA256"], "bundles": bundles,
    }
    if not legacy:
        receipt["scope"] = module["scope_record"]()
    receipt["receipt_id"] = "sha256:" + hashlib.sha256(canonical(receipt)).hexdigest()
    receipt_path = root / "receipt.json"
    receipt_path.write_bytes(canonical(receipt))
    return candidate, receipt_path, receipt


class TrainingBackendReceiptTests(unittest.TestCase):
    def test_accepts_all_physical_backend_bundles(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw))
            self.assertEqual(
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT), receipt
            )

    def test_rejects_missing_backend(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw))
            receipt["bundles"].pop()
            resign(path, receipt)
            with self.assertRaisesRegex(TrainingBackendReceiptError, "every declared"):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_declared_families_are_cpu_and_cuda_per_adr_0178(self):
        self.assertEqual(MODULE["FAMILIES"], ("cpu", "cuda"))
        # Deferred families keep their identity policy so they can rejoin.
        self.assertEqual(
            MODULE["FAMILIES"] + MODULE["DEFERRED_FAMILIES"],
            tuple(MODULE["BACKEND_PREFIXES"]),
        )

    def test_scope_comes_from_the_single_release_scope_module(self):
        self.assertEqual(MODULE["FAMILIES"], SCOPE["DECLARED_FAMILIES"])
        self.assertEqual(MODULE["DEFERRED_FAMILIES"], SCOPE["DEFERRED_FAMILIES"])
        self.assertEqual(tuple(MODULE["BACKEND_PREFIXES"]), SCOPE["BACKEND_FAMILIES"])
        self.assertEqual(MODULE["scope_record"](), {
            "decision": "ADR 0178",
            "families": ["cpu", "cuda"],
            "deferred_families": ["rocm", "metal", "wgpu", "wasi", "mcu"],
        })

    def test_v2_receipt_with_only_cpu_and_cuda_passes(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw))
            self.assertEqual(receipt["schema"], "tritium.training-backend-qualification.v2")
            self.assertEqual(
                [bundle["family"] for bundle in receipt["bundles"]], ["cpu", "cuda"]
            )
            self.assertEqual(
                receipt["scope"]["deferred_families"],
                ["rocm", "metal", "wgpu", "wasi", "mcu"],
            )
            validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_v2_receipt_missing_cuda_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw))
            receipt["bundles"] = [
                bundle for bundle in receipt["bundles"] if bundle["family"] != "cuda"
            ]
            resign(path, receipt)
            with self.assertRaisesRegex(
                TrainingBackendReceiptError, "every declared backend bundle .*: cpu, cuda"
            ):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)
            # Declaring CUDA deferred in the receipt does not narrow the release scope.
            receipt["scope"] = {
                "decision": "ADR 0178", "families": ["cpu"],
                "deferred_families": ["cuda", "rocm", "metal", "wgpu", "wasi", "mcu"],
            }
            resign(path, receipt)
            with self.assertRaisesRegex(TrainingBackendReceiptError, "scope differs"):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_v2_receipt_scope_must_equal_the_declared_scope(self):
        mutations = {
            "absent": None,
            "extra-family": {
                "decision": "ADR 0178", "families": ["cpu", "cuda", "wgpu"],
                "deferred_families": ["rocm", "metal", "wasi", "mcu"],
            },
            "no-deferral-record": {
                "decision": "ADR 0178", "families": ["cpu", "cuda"],
                "deferred_families": [],
            },
            "other-decision": {
                "decision": "ADR 0033", "families": ["cpu", "cuda"],
                "deferred_families": ["rocm", "metal", "wgpu", "wasi", "mcu"],
            },
        }
        for name, scope in mutations.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as raw:
                candidate, path, receipt = fixture(Path(raw))
                if scope is None:
                    del receipt["scope"]
                else:
                    receipt["scope"] = scope
                resign(path, receipt)
                with self.assertRaisesRegex(
                    TrainingBackendReceiptError, "frozen schema|scope differs"
                ):
                    validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_v1_receipt_still_verifies_as_before_with_all_seven_families(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw), legacy=True)
            self.assertEqual(receipt["schema"], "tritium.training-backend-qualification.v1")
            self.assertEqual(
                [bundle["family"] for bundle in receipt["bundles"]],
                ["cpu", "cuda", "rocm", "metal", "wgpu", "wasi", "mcu"],
            )
            self.assertEqual(
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT), receipt
            )

    def test_v1_receipt_keeps_its_seven_family_meaning(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw), legacy=True)
            seven = list(receipt["bundles"])
            # Under v1 a CPU+CUDA receipt is partial, exactly as before ADR 0178.
            receipt["bundles"] = seven[:2]
            resign(path, receipt)
            with self.assertRaisesRegex(
                TrainingBackendReceiptError,
                "every declared backend bundle .*: cpu, cuda, rocm, metal, wgpu, wasi, mcu",
            ):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)
            # v1 has no scope field; carrying one is not v1.
            receipt["bundles"] = seven
            receipt["scope"] = MODULE["scope_record"]()
            resign(path, receipt)
            with self.assertRaisesRegex(TrainingBackendReceiptError, "frozen schema"):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_unknown_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            candidate, path, receipt = fixture(Path(raw))
            receipt["schema"] = "tritium.training-backend-qualification.v3"
            resign(path, receipt)
            with self.assertRaisesRegex(TrainingBackendReceiptError, "schema or result"):
                validate(path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)

    def test_returning_backend_is_one_scope_line(self):
        """Adding a family to DECLARED_FAMILIES alone makes the verifier require it."""

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            scripts = root / "scripts"
            scripts.mkdir()
            shutil.copyfile(
                ROOT / "scripts" / "verify-training-backend-receipt.py",
                scripts / "verify-training-backend-receipt.py",
            )
            source = (ROOT / "scripts" / "_release_scope.py").read_text(encoding="utf-8")
            line = 'DECLARED_FAMILIES = ("cpu", "cuda")\n'
            self.assertEqual(source.count(line), 1)
            (scripts / "_release_scope.py").write_text(
                source.replace(line, 'DECLARED_FAMILIES = ("cpu", "cuda", "wgpu")\n'),
                encoding="utf-8",
            )
            returned = runpy.run_path(str(scripts / "verify-training-backend-receipt.py"))
            self.assertEqual(returned["FAMILIES"], ("cpu", "cuda", "wgpu"))
            self.assertNotIn("wgpu", returned["DEFERRED_FAMILIES"])
            evidence = root / "evidence"
            evidence.mkdir()
            candidate, path, receipt = fixture(evidence, module=returned)
            self.assertEqual(receipt["scope"]["families"], ["cpu", "cuda", "wgpu"])
            returned["validate"](path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)
            # A receipt produced under the ADR 0178 scope no longer satisfies it.
            old = root / "old"
            old.mkdir()
            candidate, path, _ = fixture(old)
            with self.assertRaisesRegex(
                returned["TrainingBackendReceiptError"], "scope differs"
            ):
                returned["validate"](path, "a" * 40, "1.1.0-rc.0", candidate, ROOT)


if __name__ == "__main__":
    unittest.main()
