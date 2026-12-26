import io
import json
import os
import runpy
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
MODULE = runpy.run_path(ROOT / "scripts" / "generate-crate-sboms.py")
CrateSbomError = MODULE["CrateSbomError"]
inspect_archive = MODULE["inspect_archive"]
bind_sbom = MODULE["bind_sbom"]


def crate_archive(
    path: Path,
    *,
    revision: str,
    dirty: bool = False,
    link: bool = False,
    inherited_version: bool = False,
    extra: str | None = None,
    extra_payload: bytes = b"unexpected source",
):
    prefix = "demo-1.2.3"
    vcs = {"git": {"sha1": revision}, "path_in_vcs": "crates/demo"}
    if dirty:
        vcs["dirty"] = True
    files = {
        "Cargo.toml.orig": (
            b'[package]\nname = "demo"\nversion.workspace = true\n'
            if inherited_version
            else b'[package]\nname = "demo"\nversion = "1.2.3"\n'
        ),
        "Cargo.toml": b'[package]\nname = "demo"\nversion = "1.2.3"\n',
        ".cargo_vcs_info.json": json.dumps(vcs).encode(),
        "src/lib.rs": b"pub fn demo() {}\n",
    }
    if extra:
        files[extra] = extra_payload
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in files.items():
            info = tarfile.TarInfo(f"{prefix}/{name}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        if link:
            info = tarfile.TarInfo(f"{prefix}/escape")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../escape"
            archive.addfile(info)


class GenerateCrateSbomsTests(unittest.TestCase):
    def test_archive_binds_clean_vcs_and_rejects_links_or_dirty_state(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            revision = "a" * 40
            valid = root / "demo-1.2.3.crate"
            crate_archive(valid, revision=revision)
            identity = inspect_archive(valid, "demo", "1.2.3", revision)
            self.assertGreater(identity["bytes"], 0)
            dirty = root / "dirty" / "demo-1.2.3.crate"
            dirty.parent.mkdir()
            crate_archive(dirty, revision=revision, dirty=True)
            with self.assertRaisesRegex(CrateSbomError, "dirty"):
                inspect_archive(dirty, "demo", "1.2.3", revision)
            linked = root / "linked" / "demo-1.2.3.crate"
            linked.parent.mkdir()
            crate_archive(linked, revision=revision, link=True)
            with self.assertRaisesRegex(CrateSbomError, "not a regular file"):
                inspect_archive(linked, "demo", "1.2.3", revision)

            inherited = root / "inherited" / "demo-1.2.3.crate"
            inherited.parent.mkdir()
            crate_archive(inherited, revision=revision, inherited_version=True)
            self.assertGreater(
                inspect_archive(inherited, "demo", "1.2.3", revision)["bytes"], 0
            )

    def test_cuda_source_residue_fails_archive_admission(self):
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "demo-1.2.3.crate"
            for name in ("src/device.cu", "include/mixer.CuH"):
                with self.subTest(name=name):
                    crate_archive(path, revision=revision, extra=name)
                    with self.assertRaisesRegex(CrateSbomError, "CUDA C[+][+]"):
                        inspect_archive(path, "demo", "1.2.3", revision)

    def test_embedded_source_in_crate_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "demo-1.2.3.crate"
            for name in ("src/renamed.inc", "kernels/gqa_attention_v3.hip", "src/lib.rs"):
                with self.subTest(name=name):
                    crate_archive(
                        path,
                        revision="a" * 40,
                        extra=name,
                        extra_payload=b'const CODE: &str = "__' + b'global__ void f() {}";',
                    )
                    with self.assertRaisesRegex(CrateSbomError, "CUDA C[+][+]"):
                        inspect_archive(path, "demo", "1.2.3", "a" * 40)

    def test_build_script_cannot_select_a_cuda_source_compiler(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "demo-1.2.3.crate"
            crate_archive(
                path,
                revision="a" * 40,
                extra="build.rs",
                extra_payload=b"cc::Build::new()." + b"cuda(true);",
            )
            with self.assertRaisesRegex(CrateSbomError, "CUDA C[+][+]"):
                inspect_archive(path, "demo", "1.2.3", "a" * 40)

    def test_sbom_rewrites_all_local_paths_and_binds_archive(self):
        old = "path+file:///home/runner/Tritium/crates/demo#1.2.3"
        target = f"{old} bin-target-0"
        value = {
            "bomFormat": "CycloneDX",
            "specVersion": "1.5",
            "metadata": {
                "component": {
                    "type": "library",
                    "bom-ref": old,
                    "name": "demo",
                    "version": "1.2.3",
                    "purl": "pkg:cargo/demo@1.2.3?download_url=file://.",
                    "components": [
                        {
                            "type": "library",
                            "bom-ref": target,
                            "name": "demo_lib",
                            "version": "1.2.3",
                            "purl": "pkg:cargo/demo@1.2.3?download_url=file://.#src/lib.rs",
                        }
                    ],
                }
            },
            "components": [],
            "dependencies": [{"ref": old, "dependsOn": [target]}],
        }
        bound = bind_sbom(
            value,
            artifact_id="crate-demo",
            name="demo",
            version="1.2.3",
            archive=Path("demo-1.2.3.crate"),
            identity={"bytes": 7, "sha256": "b" * 64},
            revision="a" * 40,
        )
        encoded = json.dumps(bound)
        self.assertNotIn("file://", encoded)
        self.assertNotIn("/home/runner", encoded)
        self.assertEqual(bound["dependencies"][0]["ref"], "crate-demo")
        self.assertTrue(bound["dependencies"][0]["dependsOn"][0].startswith("cargo-local:"))


class WorkspaceSbomsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "release-artifacts/crates"
        self.revision = "a" * 40
        self.members = []
        for name in ("demo", "private"):
            manifest = self.root / name / "Cargo.toml"
            manifest.parent.mkdir()
            self.members.append({
                "name": name,
                "version": "1.2.3",
                "manifest_path": str(manifest),
                "publish": [] if name == "private" else None,
            })
        crate_archive(self.root / "demo-1.2.3.crate", revision=self.revision)

    def generate(self, command):
        metadata = json.dumps({"packages": self.members})
        with (
            mock.patch.object(subprocess, "check_output", return_value=metadata),
            mock.patch.object(subprocess, "run", side_effect=command) as run,
        ):
            written = MODULE["generate_all"](self.root, self.root, self.output, self.revision, 0)
            run.assert_called_once()
            return written

    def write_workspace(self, args, **kwargs):
        self.assertEqual(args[:2], ["cargo", "cyclonedx"])
        self.assertEqual(Path(args[args.index("--manifest-path") + 1]), self.root / "Cargo.toml")
        self.assertEqual(kwargs["env"]["SOURCE_DATE_EPOCH"], "0")
        filename = args[args.index("--override-filename") + 1] + ".json"
        for member in self.members:
            path = Path(member["manifest_path"]).parent / filename
            name = member["name"]
            path.write_text(json.dumps({
                "bomFormat": "CycloneDX",
                "metadata": {"component": {"name": name, "version": "1.2.3", "bom-ref": name}},
                "dependencies": [{"ref": name, "dependsOn": []}],
            }))

    def test_cleans_all_workspace_outputs_and_binds_only_published_archives(self):
        existing = self.root / "private/keep.cdx.json"
        existing.write_text("untouched")
        written = self.generate(self.write_workspace)
        self.assertEqual(written, [self.output / "crate-demo.cdx.json"])
        self.assertEqual(json.loads(written[0].read_bytes())["metadata"]["component"]["bom-ref"], "crate-demo")
        self.assertEqual(existing.read_text(), "untouched")
        self.assertEqual(list(self.root.rglob(".tritium-release-*")), [])
        with self.assertRaises(FileExistsError):
            self.generate(self.write_workspace)

    def test_failed_tool_cleans_every_workspace_member(self):
        def fail(*args, **kwargs):
            self.write_workspace(*args, **kwargs)
            raise subprocess.CalledProcessError(1, "cargo cyclonedx")

        with self.assertRaises(subprocess.CalledProcessError):
            self.generate(fail)
        self.assertEqual(list(self.root.rglob(".tritium-release-*")), [])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_local_references_keep_member_and_target_identity_after_relocation(self):
        def inventory(root):
            package = f"path+{root.as_uri()}/crates/demo#1.2.3"
            targets = [f"{package} bin-target-{i}" for i in range(2)]
            dependencies = [f"path+{root.as_uri()}/{subdir}/lib#1.0.0" for subdir in ("a", "b")]
            value = {
                "bomFormat": "CycloneDX",
                "metadata": {
                    "component": {
                        "name": "demo",
                        "version": "1.2.3",
                        "bom-ref": package,
                        "components": [
                            {"name": "demo", "version": "1.2.3", "bom-ref": ref}
                            for ref in targets
                        ],
                    },
                },
                "components": [
                    {"name": "lib", "version": "1.0.0", "bom-ref": ref}
                    for ref in dependencies
                ],
                "dependencies": [{"ref": package, "dependsOn": targets + dependencies}],
            }
            return bind_sbom(
                value,
                artifact_id="crate-demo", name="demo", version="1.2.3",
                archive=Path("demo-1.2.3.crate"),
                identity={"bytes": 7, "sha256": "b" * 64},
                revision=self.revision, workspace=root,
            )

        first = inventory(self.root / "first location")
        self.assertEqual(first, inventory(self.root / "second"))
        refs = first["dependencies"][0]["dependsOn"]
        self.assertEqual(len(set(refs)), 4)
        self.assertNotIn("file://", json.dumps(first))

    def test_existing_output_for_unpublished_member_is_preserved(self):
        existing = self.root / f"private/.tritium-release-{os.getpid()}.cdx.json"
        existing.write_text("untouched")
        with self.assertRaisesRegex(CrateSbomError, "already exists"):
            self.generate(lambda *_args, **_kwargs: self.fail("tool must not run"))
        self.assertEqual(existing.read_text(), "untouched")

    def test_incomplete_archive_set_fails_before_generation(self):
        self.members[1]["publish"] = None
        with self.assertRaisesRegex(CrateSbomError, "ordinary file"):
            self.generate(lambda *_args, **_kwargs: self.fail("tool must not run"))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_missing_generated_inventory_leaves_no_temporary_files(self):
        def partial(args, **kwargs):
            self.write_workspace(args, **kwargs)
            path = next((self.root / "demo").glob(".tritium-release-*.cdx.json"))
            path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.generate(partial)
        self.assertEqual(list(self.root.rglob(".tritium-release-*")), [])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_both_release_workflows_prepare_and_verify_the_staged_archives(self):
        for name in ("release", "release-candidate"):
            with self.subTest(workflow=name):
                workflow = (ROOT / f".github/workflows/{name}.yml").read_text()
                step = workflow.split("- name: package and qualify Rust crates", 1)[1].split(
                    "- name:", 1
                )[0]
                self.assertNotIn("mkdir -p release-artifacts/crates", step)
                commands = [
                    "cargo fetch --locked",
                    "./scripts/check-publish.sh",
                    "python scripts/generate-crate-sboms.py",
                    "--output release-artifacts/crates",
                    "cp target/package/*.crate release-artifacts/crates/",
                    "python scripts/qualify-crate-archives.py",
                    "--archives release-artifacts/crates",
                    "--output release-artifacts/crates/crate-archive-qualification.json",
                ]
                positions = [step.index(command) for command in commands]
                self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
