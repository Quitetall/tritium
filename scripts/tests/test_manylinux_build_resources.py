"""Actual builder invocation with stubbed external tools; not wheel evidence."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ManylinuxBuildResourceTests(unittest.TestCase):
    def test_container_job_limits_and_cuda_bundle_mount(self):
        for backend in ("cpu", "cuda"):
            for jobs in (None, "1", "4"):
                with self.subTest(backend=backend, jobs=jobs), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    binary = root / "bin"
                    binary.mkdir()
                    sysroot = root / "rust"
                    (sysroot / "bin").mkdir(parents=True)
                    for name in ("rustc", "cargo"):
                        executable = sysroot / "bin" / name
                        executable.write_text("#!/bin/sh\nexit 0\n")
                        executable.chmod(0o755)
                    image = root / "images" / "eat" / "ptx" / "eat.ptx"
                    image.parent.mkdir(parents=True)
                    image.write_bytes(b"test image A")
                    tools = {
                        "git": """#!/bin/sh
case "$*" in
  *--local-env-vars*) printf 'GIT_DIR\\nGIT_WORK_TREE\\nGIT_INDEX_FILE\\n' ;;
  *--show-toplevel*) printf '%s\\n' "$FIXTURE_ROOT" ;;
  *status*) exit 0 ;;
  *'rev-parse HEAD'*) printf '%040d\\n' 1 ;;
  *) exit 2 ;;
esac
""",
                        "rustup": '#!/bin/sh\nprintf "%s\\n" "$FIXTURE_SYSROOT"\n',
                        "python": """#!/bin/sh
case "$1" in
  */_qualification_git.py) exec /usr/bin/python3 "$@" ;;
  *) exit 0 ;;
esac
""",
                        "docker": """#!/usr/bin/python3
import json, os, pathlib, sys
pathlib.Path(os.environ["FIXTURE_DOCKER_ARGS"]).write_text(json.dumps(sys.argv[1:]))
""",
                    }
                    for name, source in tools.items():
                        executable = binary / name
                        executable.write_text(source)
                        executable.chmod(0o755)
                    environment = dict(os.environ)
                    environment.pop("CARGO_BUILD_JOBS", None)
                    environment.update({
                        "PATH": f"{binary}:/usr/bin:/bin",
                        "FIXTURE_ROOT": str(root),
                        "TRITIUM_CUDA_IMAGES": str(root / "images"), "FIXTURE_SYSROOT": str(sysroot),
                        "FIXTURE_DOCKER_ARGS": str(root / "docker.json"),
                        f"TRITIUM_{backend.upper()}_MANYLINUX_CACHE": str(root / "cache"),
                    })
                    if jobs is not None:
                        environment["CARGO_BUILD_JOBS"] = jobs
                    arguments, container_environment = self.build(root, backend, environment)
                    expected = f"CARGO_BUILD_JOBS={jobs if jobs is not None else '2'}"
                    self.assertIn(expected, container_environment)
                    if backend == "cuda":
                        original = self.mount(root, arguments, container_environment)
                        self.assertIn("TRITIUM_OXIDE_TARGET=sm_89", container_environment)
                        self.assertFalse(any("NVCC" in s or "CUDA_HOME" in s
                                             for s in container_environment))
                        if jobs is None:
                            self.check_bundle_change(root, environment, image, original)

    def build(self, root, backend, environment):
        result = subprocess.run(
            ["bash", str(ROOT / f"scripts/build-{backend}-manylinux-wheel.sh"),
             str(root / "dist")],
            env=environment, check=False, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads((root / "docker.json").read_text())
        return arguments, [arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--env"]

    def mount(self, root, args, env):
        path, = [s.split("=", 1)[1] for s in env if s.startswith("TRITIUM_CUDA_IMAGES=")]
        self.assertRegex(path, r"^/cuda-images/[0-9a-f]{64}$")
        self.assertIn(f"{root.resolve()}/images:{path}:ro", args)
        return path

    def check_bundle_change(self, root, environment, image, original):
        # PTX archives have fixed timestamps. Cargo must still invalidate a
        # different bundle when only its bytes change, even with a stale manifest.
        manifest = root / "images" / "SHA256SUMS"
        manifest.write_text("unchanged")
        os.utime(image, (0, 0))
        self.assertEqual(self.mount(root, *self.build(root, "cuda", environment)), original)
        image.write_bytes(b"test image B")
        os.utime(image, (0, 0))
        self.assertNotEqual(self.mount(root, *self.build(root, "cuda", environment)), original)


if __name__ == "__main__":
    unittest.main()
