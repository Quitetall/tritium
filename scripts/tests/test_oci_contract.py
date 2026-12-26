import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def _ver(text: str) -> tuple[int, ...]:
    """`1.100.1` -> (1, 100, 1), zero-padded so `1.96` and `1.96.0` compare equal."""
    parts = tuple(int(p) for p in text.split("."))
    return parts + (0,) * (3 - len(parts))


def TOOLCHAIN_CHANNEL() -> str:
    """The exact toolchain the release images and wheels build with.

    Development builds and fast CI follow `stable` (rust-toolchain.toml); release and packaging
    builds keep an exact pin so published artifacts are reproducible. The pin is read from the
    manylinux wheel build script, the release contract's single source.
    """
    text = (ROOT / "scripts/build-cpu-manylinux-wheel.sh").read_text(encoding="utf-8")
    return re.search(r'(?m)^\s*(?:readonly\s+)?RUST_TOOLCHAIN=["\']?([0-9][0-9.]*)', text).group(1)


def WORKSPACE_MSRV() -> str:
    """The published floor, from [workspace.package] rust-version -- not the build toolchain."""
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'(?m)^rust-version\s*=\s*"([^"]+)"', text).group(1)


class OciContractTests(unittest.TestCase):
    def dockerfile(self, flavor: str) -> str:
        return (ROOT / f"deploy/oci/Dockerfile.{flavor}").read_text(encoding="utf-8")

    def test_root_developer_dockerfile_is_removed(self):
        self.assertFalse((ROOT / "Dockerfile").exists())

    def test_every_from_is_digest_pinned_and_runtime_is_distroless(self):
        for flavor in ("cpu", "cuda"):
            text = self.dockerfile(flavor)
            syntax = text.splitlines()[0]
            self.assertRegex(syntax.rsplit("@", 1)[1], DIGEST)
            refs = re.findall(r"^FROM\s+([^\s]+)", text, flags=re.MULTILINE)
            self.assertGreaterEqual(len(refs), 2)
            for ref in refs:
                self.assertIn("@sha256:", ref)
                self.assertRegex(ref.rsplit("@", 1)[1], DIGEST)
            # Assert the CONTRACT, not one image name: the runtime stage must be a
            # digest-pinned, nonroot distroless image. Pinning the exact base broke this test
            # when the runtime moved cc-debian12 -> base-nossl-debian13 to drop an unused
            # OpenSSL, which was a deliberate improvement the test should not have blocked.
            self.assertRegex(
                refs[-1], r"^gcr\.io/distroless/[a-z0-9.\-]+:nonroot@sha256:[0-9a-f]{64}$"
            )

    def test_runtime_contract_has_no_installer_or_mutable_volume(self):
        for flavor in ("cpu", "cuda"):
            runtime = self.dockerfile(flavor).split("\nFROM gcr.io/distroless", 1)[1]
            self.assertNotRegex(runtime, r"(?m)^RUN ")
            self.assertNotRegex(runtime, r"(?m)^VOLUME ")
            self.assertIn("USER 65532:65532", runtime)
            self.assertIn('ENTRYPOINT ["/usr/local/bin/tritium-serve"]', runtime)
            self.assertIn("COPY --chown=65532:65532 LICENSE NOTICE", runtime)
            self.assertIn("COPY --chown=65532:65532 deploy/oci/models /models", runtime)

    def test_build_is_offline_frozen_and_attested(self):
        script = (ROOT / "scripts/build-oci-candidate").read_text(encoding="utf-8")
        for token in (
            "status --porcelain=v1 --untracked-files=all",
            '"$root/scripts/release-status" --candidate',
            "candidate_manifest_sha256",
            "candidate manifest changed during admission",
            "candidate manifest changed during OCI build",
            "source_archive_sha256",
            "git -C \"$root\" archive",
            "cargo vendor --locked --versioned-dirs",
            "--network none",
            "--build-arg CARGO_NET_OFFLINE=true",
            'SOURCE_DATE_EPOCH=$epoch',
            "--attest type=sbom",
            "TRITIUM_OCI_BUILDER_ID",
            "type=provenance,mode=max,version=v1,builder-id=$builder_id",
            "mktemp -d",
            'mv -T "$staging" "$final_output"',
            "rewrite-timestamp=true",
            'archive_sha256="$(sha256sum',
            '"archive_bytes":%s',
            'scripts/verify-oci-archive.py',
            '--package-candidate "$candidate"',
            'scripts/generate-deployment-sbom.py',
            '--kind oci-image',
            '--artifact-id "tritium-serve-$flavor"',
        ):
            self.assertIn(token, script)
        self.assertLess(
            script.index('scripts/generate-deployment-sbom.py'),
            script.index('mv -T "$staging" "$final_output"'),
        )
        for flavor in ("cpu", "cuda"):
            text = self.dockerfile(flavor)
            self.assertIn("cargo build --frozen --profile dist", text)

    def test_cuda_build_uses_only_the_staged_rust_bundle(self):
        text = self.dockerfile("cuda")
        build, runtime = text.split("\nFROM gcr.io/distroless", 1)
        self.assertNotIn("nvidia/cuda", build)
        self.assertNotIn("io.tritium.cuda.toolkit", runtime)
        self.assertIn("TRITIUM_CUDA_IMAGES=/opt/tritium-ptx", build)
        self.assertIn("TRITIUM_CUDA_BACKEND=rust", build)
        self.assertIn("TRITIUM_NVCC_FREE=rust", build)
        self.assertIn("ARG TRITIUM_OXIDE_TARGET", build)
        self.assertIn("ARG TRITIUM_CUDA_BUNDLE_SHA256", build)
        self.assertLess(build.index("sha256sum --strict -c -"), build.index("tar -xf"))
        self.assertLess(build.index("tar -xf"), build.index("cargo build --frozen"))
        self.assertIn("--features device-loss-qualification", build)
        self.assertNotIn("tritium-ptx", runtime)
        self.assertNotIn("TRITIUM_CUDA_IMAGES", self.dockerfile("cpu"))
        script = (ROOT / "scripts/build-oci-candidate").read_text(encoding="utf-8")
        self.assertIn('if [[ "$flavor" == cuda ]]', script)
        self.assertIn('"${cuda_args[@]}"', script)
        self.assertLess(
            script.index('git -C "$root" archive'), script.index("bundle.py")
        )
        self.assertLess(script.index("bundle.py"), script.index("cargo vendor"))
        self.assertIn('"TRITIUM_OXIDE_TARGET=$target"', script)
        self.assertIn('"TRITIUM_CUDA_BUNDLE_SHA256=$bundle_digest"', script)

    @unittest.skipUnless(
        sys.platform == "linux", "the CUDA image builder uses Linux host tools"
    )
    def test_cuda_build_checks_archive_bytes_and_staged_files(self):
        text = self.dockerfile("cuda")
        step = text.split("RUN case ", 1)[1].split("\nRUN cargo build", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"example PTX payload"
            name = "general/ptx/general.ptx"
            manifest = f"{hashlib.sha256(payload).hexdigest()}  {name}\n".encode()
            tar = root / "tritium-ptx.tar"

            def attempt(label, target, corrupt=False):
                with tarfile.open(tar, "w") as output:
                    for path, data in [(name, payload), ("SHA256SUMS", manifest)]:
                        item = tarfile.TarInfo(path)
                        item.size = len(data)
                        output.addfile(item, io.BytesIO(data))
                digest = hashlib.sha256(tar.read_bytes()).hexdigest()
                if corrupt:
                    tar.write_bytes(tar.read_bytes() + b"drift")
                destination = root / label
                result = subprocess.run(
                    ["sh", "-ec", "case " + step],
                    check=False,
                    cwd=root,
                    timeout=15,
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "TRITIUM_OXIDE_TARGET": target,
                        "TRITIUM_CUDA_BUNDLE_SHA256": digest,
                        "TRITIUM_CUDA_IMAGES": str(destination),
                    },
                )
                return result, destination

            for target in ("sm_75", "sm_80", "sm_89"):
                result, destination = attempt(target, target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((destination / name).read_bytes(), payload)
            for label, target, corrupt in [
                ("unknown", "sm_90", False),
                ("changed", "sm_89", True),
            ]:
                result, destination = attempt(label, target, corrupt=corrupt)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(destination.exists())
            manifest = f"{'0' * 64}  {name}\n".encode()
            result, _ = attempt("stale", "sm_80")
            self.assertNotEqual(result.returncode, 0)

    def test_packaging_jobs_override_the_development_toolchain(self):
        channel = TOOLCHAIN_CHANNEL()
        self.assertRegex(channel, r"^\d+\.\d+\.\d+$")
        cuda = (ROOT / "scripts/build-cuda-manylinux-wheel.sh").read_text()
        self.assertIn(f'RUST_TOOLCHAIN="{channel}"', cuda.splitlines())
        expected = {
            "release": {"resolve", "package-evidence", "crates"},
            "release-candidate": {"package-evidence", "assemble"},
            "wheels": {"wheels", "torch-functional-smoke", "cuda-wheel-smoke"},
        }
        selected = "${{ env.RUSTUP_TOOLCHAIN }}"
        for workflow, jobs in expected.items():
            with self.subTest(workflow=workflow):
                text = (ROOT / f".github/workflows/{workflow}.yml").read_text()
                header, body = text.split("\njobs:\n")
                self.assertIn("\nenv:\n", header)
                self.assertIn(
                    f'  RUSTUP_TOOLCHAIN: "{channel}"',
                    header.split("\nenv:\n")[1].splitlines(),
                )
                self.assertNotIn("RUSTUP_TOOLCHAIN:", body)
                blocks = re.split(r"^  ([\w-]+):\n", body, flags=re.MULTILINE)
                entries = dict(zip(blocks[1::2], blocks[2::2], strict=True))
                self.assertEqual(
                    {key for key, val in entries.items() if "uses: dtolnay/rust-toolchain@" in val},
                    jobs,
                )
                for job in sorted(jobs):
                    self.assertEqual(
                        re.findall(r"(?m)^          toolchain: (.+)$", entries[job]), [selected], job
                    )
                if workflow == "wheels":
                    self.assertIn(
                        f"          rust-toolchain: {selected}", entries["wheels"].splitlines()
                    )

    def test_image_toolchain_matches_the_release_pin_and_clears_the_msrv(self):
        """The images must build with the release compiler, which must satisfy the MSRV.

        This assertion used to be ``assertIn("RUSTUP_TOOLCHAIN=1.89.0", text)`` -- a literal
        that agreed with the Dockerfiles only because all three were edited together. When the
        MSRV moved to 1.96 the Dockerfiles kept 1.89.0 and this test kept passing, because a
        string match cannot notice that ``cargo`` now refuses the pair:

            error: rustc 1.89.0 is not supported by the following packages:
              tritium-core@1.1.0-rc.1 requires rustc 1.96

        Nothing builds these images in CI, so the text match was the only thing standing
        between a toolchain bump and a broken container. Deriving both ends removes the
        constant that drifted.
        """
        channel = TOOLCHAIN_CHANNEL()
        msrv = WORKSPACE_MSRV()
        self.assertGreaterEqual(
            _ver(channel),
            _ver(msrv),
            f"release Rust pin {channel} is below the workspace MSRV {msrv}",
        )
        for flavor in ("cpu", "cuda"):
            text = self.dockerfile(flavor)
            pinned = re.findall(r"RUSTUP_TOOLCHAIN=([0-9][^ \\\n]*)", text)
            self.assertTrue(pinned, f"Dockerfile.{flavor} pins no RUSTUP_TOOLCHAIN")
            for got in pinned:
                self.assertEqual(
                    got,
                    channel,
                    f"Dockerfile.{flavor} builds with {got} but the release pin is {channel}",
                )
            # The base image must carry that same toolchain, or RUSTUP_TOOLCHAIN silently
            # triggers a download at build time and the digest pin stops meaning anything.
            for ref in re.findall(r"^FROM\s+(\S*library/rust:\S+)", text, flags=re.MULTILINE):
                self.assertIn(
                    f"rust:{channel}-",
                    ref,
                    f"Dockerfile.{flavor} base image {ref} disagrees with toolchain {channel}",
                )

    def test_image_metadata_matches_source_contracts(self):
        cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
        version = re.search(r'(?m)^version = "([^"]+)"', cargo).group(1)
        startup = (ROOT / "crates/tritium-serve/src/startup.rs").read_text(encoding="utf-8")
        loader = (ROOT / "crates/tritium-nn/src/model/qwen35_salt_v2.rs").read_text(
            encoding="utf-8"
        )
        self.assertIn("schema_version: 1", startup)
        # The loader delegates to the shared descriptor; image labels must
        # still match its actual admission rule, not a former inline spelling.
        self.assertIn("LegacySaltV2BundleDescriptor as BundleManifest", loader)
        validator = loader.split("fn validate_manifest(", 1)[1].split("\n}", 1)[0]
        self.assertIn(".validate(QWEN36_27B_REVISION)", validator)
        descriptor = (ROOT / "crates/tritium-schema/src/model_import.rs").read_text(encoding="utf-8")
        admission = descriptor.split("impl LegacySaltV2BundleDescriptor", 1)[1]
        schema = re.search(r"self\.schema_version\s*!=\s*(\d+)", admission).group(1)
        self.assertEqual(schema, "3")
        for flavor in ("cpu", "cuda"):
            text = self.dockerfile(flavor)
            self.assertIn(f'org.opencontainers.image.version="{version}"', text)
            self.assertIn(f'io.tritium.artifact.schema="{schema}"', text)
            self.assertIn('io.tritium.startup-receipt.schema="1"', text)

    def test_compose_enforces_runtime_controls(self):
        for flavor in ("cpu", "cuda"):
            text = (ROOT / f"deploy/oci/compose.{flavor}.yaml").read_text(encoding="utf-8")
            for token in (
                "read_only: true",
                "cap_drop: [ALL]",
                "no-new-privileges:true",
                "noexec,nosuid,nodev,size=64m",
                ":/models/bundle:ro",
                "--bundle",
                "--profile",
                "--queue-cap",
                "TRITIUM_QUEUE_CAP",
                "127.0.0.1:",
            ):
                self.assertIn(token, text)

    def test_compose_launcher_rejects_mutable_image_tags(self):
        path = ROOT / "scripts/run-oci-compose"
        script = path.read_text(encoding="utf-8")
        self.assertIn("@sha256:[0-9a-f]{64}", script)
        self.assertIn("TRITIUM_BUNDLE must be an ordinary schema-v3 bundle directory", script)
        self.assertIn("TRITIUM_BUNDLE lacks ordinary required asset", script)
        self.assertIn('export TRITIUM_BUNDLE TRITIUM_PROFILE', script)
        environment = os.environ.copy()
        environment["TRITIUM_IMAGE"] = "tritium:latest"
        result = subprocess.run(
            [path, "cpu", "config"],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("exact name@sha256 digest", result.stderr)

    def test_runtime_qualifier_covers_production_and_hardening_gates(self):
        script = (ROOT / "scripts/qualify-oci-runtime.py").read_text(encoding="utf-8")
        for token in (
            "production_artifact_admitted",
            "startup_receipt",
            "manifest_package_id",
            "/v1/chat/completions",
            "data: [DONE]",
            "ReadonlyRootfs",
            "CapDrop",
            "no-new-privileges",
            '"--signal", "TERM"',
            "nvidia-smi",
            "receipt_id",
            "MAX_SSE_RESPONSE_BYTES",
            "auth-required",
            "malformed-json",
            "principal-rate-limit",
            "queue-backpressure",
            "slow-sse-disconnect",
            "sigterm-queue",
            "sigterm-prefill",
            "sigterm-decode",
            "TRITIUM_RATE_LIMIT_RPM",
            "retry-after",
            "tritium_rate_rejections_total",
            "tritium_queue_rejections_total",
            "tritium_stream_disconnects_total",
            "tritium_worker_phase",
            "shutdown_scenarios",
            "Compose cleanup failed",
        ):
            self.assertIn(token, script)

    def test_security_qualifier_is_offline_candidate_bound_and_zero_finding(self):
        script = (ROOT / "scripts/qualify-oci-security.py").read_text(encoding="utf-8")
        for token in (
            '"--offline-scan"',
            '"--skip-db-update"',
            '"--scanners", "vuln"',
            '"--severity", "HIGH,CRITICAL"',
            '"--scanners", "secret"',
            "trivy_db_sha256",
            "executable_sha256",
            "security receipt does not bind candidate OCI bytes",
            "security receipt contains blocking findings",
        ):
            self.assertIn(token, script)


if __name__ == "__main__":
    unittest.main()
