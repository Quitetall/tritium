"""Static CUDA migration checks supplement the traced build and execution gates."""

import io
import os
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "crates/tritium-cuda"
DEVICE = ROOT / "crates/tritium-cuda-kernels"
ARCHIVE = HOST / "kernels"
INVENTORY = Path(__file__).with_name("legacy_cuda.sha256")

# Only the Ptx type of the compiler feature is needed by the cudarc loader.
FORBIDDEN = re.compile(
    r"\b(?:compile_ptx\w*|nvrtc(?:Compile|Create|Get|Destroy)\w*|__(?:global|device)__)\b"
    r"|\bnvrtc\s*::\s*(?!Ptx\b)\S"
    r"""|["'](?:[^"'\n]*/)?(?:nvcc(?:\.exe)?|libnvrtc[^"']*|[^"'\n]+\.cuh?)["']"""
    r"|^\s*(?:exec\s+)?nvcc(?:\s|$)",
    flags=re.MULTILINE,
)


def archive_residue(root):
    """No helpers, ignored files or links may occupy the retired directory."""
    path = root / ARCHIVE.relative_to(ROOT)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        return {path.relative_to(root).as_posix()}
    return {
        item.relative_to(root).as_posix()
        for item in path.rglob("*")
        if item.is_symlink() or not item.is_dir()
    }


SOURCE = runpy.run_path(ROOT / "scripts/_cuda_source.py")
git_result = runpy.run_path(ROOT / "scripts/_qualification_git.py")["git_result"]
HIP_KERNELS = {"crates/tritium-rocm/" + name for name in SOURCE["HIP_KERNELS"]}


def embedded_sources(root, names):
    bad = set()
    for name in names:
        if not name:
            continue
        path = root / name
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError):
                bad.add(name)
                continue
            if (
                not target.is_relative_to(root)
                or not target.is_file()
                or target.name.lower().endswith((".cu", ".cuh"))
            ):
                bad.add(name)
                continue
        if not path.is_file():
            continue
        if name in HIP_KERNELS:
            with path.open("rb") as stream:
                if SOURCE["crate_has_cuda_source"](
                    "tritium-rocm", name.removeprefix("crates/tritium-rocm/"), stream
                ):
                    bad.add(name)
            continue
        data = path.read_bytes()
        if SOURCE["has_cuda_source"](data, markdown=path.suffix.lower() == ".md"):
            bad.add(name)
    return bad


def require_source_free(root, *, committed=True):
    """Milestone A has no historical source exemption, even for pinned files."""
    # Source snapshots can exercise the content policy. Only a clean Git
    # checkout can pass the explicit retirement gate.
    if (root / ".git").exists():

        def paths(*args):
            result = git_result(root, *args, text=False)
            if result.returncode:
                raise ValueError("cannot inspect the source checkout")
            return set(os.fsdecode(result.stdout).split("\0")) - {""}

        names = paths("ls-files", "-z", "--cached", "--others", "--exclude-standard")
        if committed:
            names.update(paths("ls-tree", "-r", "-z", "--name-only", "HEAD"))
            # A clean status alone can hide locally edited or sparse files.
            hidden = {
                entry[2:] for entry in paths("ls-files", "-v", "-z") if entry[0] != "H"
            }
            if hidden:
                raise ValueError(
                    "unchecked index entries: " + ", ".join(sorted(hidden))
                )
    elif committed:
        raise ValueError("source retirement requires a Git checkout")
    else:
        names = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_symlink() or p.is_file()
        }
    remaining = {n for n in names if n.lower().endswith((".cu", ".cuh"))}
    remaining.update(archive_residue(root))
    prefix = ARCHIVE.relative_to(ROOT).as_posix().lower()
    remaining.update(
        n for n in names if n.lower() == prefix or n.lower().startswith(prefix + "/")
    )
    if remaining:
        raise ValueError(
            "CUDA C++ sources or archive files remain:\n" + "\n".join(sorted(remaining))
        )
    inventory = root / INVENTORY.relative_to(ROOT)
    if (
        inventory.exists()
        or inventory.is_symlink()
        or INVENTORY.relative_to(ROOT).as_posix().lower() in {n.lower() for n in names}
    ):
        raise ValueError("retire the historical CUDA source inventory")
    embedded = embedded_sources(root, names)
    if embedded:
        raise ValueError("embedded CUDA C++ in " + ", ".join(sorted(embedded)))
    # Do not allow a locally edited or staged file to mask a committed
    # implementation. Report source paths above before ordinary dirt.
    if committed and paths("status", "--porcelain", "-z", "--untracked-files=all"):
        raise ValueError("source retirement requires a clean checkout")


def fixture(source):
    # Mark a token boundary so negative fixtures are only CUDA text inside
    # the temporary test tree. The checkout scanner checks this file too.
    return source.replace("@", "")


class CudaSourcePolicy(unittest.TestCase):
    def test_completion_requires_a_checkout_and_zero_sources(self):
        # Do not inherit a caller's Git index or working directory.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, env, clear=True),
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Git checkout"):
                require_source_free(root)

            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, timeout=10)

            git("init", "-q")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("commit", "--allow-empty", "-qm", "clean fixture")
            require_source_free(root)
            archive = root / ARCHIVE.relative_to(ROOT)
            archive.mkdir(parents=True)
            old = archive / "prior.cu"
            old.write_bytes(b"previous")
            inventory = root / INVENTORY.relative_to(ROOT)
            inventory.parent.mkdir(parents=True)
            inventory.touch()
            with self.assertRaisesRegex(ValueError, "prior.cu"):
                require_source_free(root)
            old.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                require_source_free(root)
            inventory.unlink()
            helper = archive / "extra.py"
            helper.touch()
            with self.assertRaisesRegex(ValueError, "extra.py"):
                require_source_free(root)
            helper.unlink()
            extra = root / "example.CuH"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("add", "-f", "--", extra.name)
            extra.unlink()
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("commit", "-qm", "tracked source")
            git("rm", "--cached", "-q", "--", extra.name)
            with self.assertRaisesRegex(ValueError, "example.CuH"):
                require_source_free(root)
            git("commit", "-qm", "retire fixture")
            require_source_free(root)
            with patch.dict(os.environ, {"GIT_DIR": str(root / "foreign-index")}):
                require_source_free(root)

            generator = root / "build.rs"
            generator.write_text(fixture('let kernel = "__@device__ int f()";'))
            git("add", "--", generator.name)
            git("commit", "-qm", "renamed source")
            with self.assertRaisesRegex(ValueError, "embedded CUDA"):
                require_source_free(root)
            git("update-index", "--assume-unchanged", generator.name)
            generator.write_text("// cleaned up locally")
            with self.assertRaisesRegex(ValueError, "unchecked index entries"):
                require_source_free(root)
            git("update-index", "--no-assume-unchanged", generator.name)
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                require_source_free(root)
            git("add", "--", generator.name)
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                require_source_free(root)
            git("commit", "-qm", "retire embedded source")
            require_source_free(root)
            git("update-index", "--skip-worktree", generator.name)
            generator.unlink()
            with self.assertRaisesRegex(ValueError, "unchecked index entries"):
                require_source_free(root)

    def test_the_source_policy_itself_is_scanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy = root / Path(__file__).resolve().relative_to(ROOT)
            policy.parent.mkdir(parents=True)
            policy.write_text(fixture("__@global__ void extra() {}"))
            with self.assertRaisesRegex(ValueError, "embedded CUDA"):
                require_source_free(root, committed=False)

    def test_embedded_symlink_to_external_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            root.mkdir()
            data = root.parent / "hidden.inc"
            data.write_text(fixture("__@global__ void k() {}"))
            try:
                (root / "link.md").symlink_to(data)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            self.assertEqual(embedded_sources(root, ["link.md"]), {"link.md"})

    def test_archive_scan_handles_chunk_boundaries_and_hip(self):
        inspect = SOURCE["crate_has_cuda_source"]
        source = b"x" * (1024 * 1024 - 6) + fixture(" __@global__ void k()").encode()
        self.assertTrue(inspect("demo", "src/lib.rs", io.BytesIO(source)))
        hip = fixture("#include <hip/hip_runtime.h>\n__@global__ void k()").encode()
        name = "kernels/tq2_0_add.hip"
        self.assertFalse(inspect("tritium-rocm", name, io.BytesIO(hip)))
        self.assertTrue(inspect("demo", name, io.BytesIO(hip)))
        self.assertTrue(inspect("tritium-rocm", "kernels/extra.hip", io.BytesIO(hip)))
        self.assertTrue(
            inspect(
                "tritium-rocm",
                name,
                io.BytesIO(hip + fixture("\n#include <cuda@.h>").encode()),
            )
        )
        self.assertTrue(
            inspect("tritium-rocm", name, io.BytesIO(hip + b"\ncompile_ptx(s)"))
        )

    def test_scan_distinguishes_renamed_kernels_from_rust_ptx_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                (
                    "example.md",
                    fixture("```cuda\n__@global__ void kernel() {}\n```").encode(),
                ),
                ("kernel.cu.in", fixture("__@shared__ float table[32];").encode()),
                ("inline.md", fixture("`__@global__ void embedded() {}`").encode()),
                ("helper.sh", b"  exec nvcc -ptx generated"),
                (
                    "tool.py",
                    fixture('subprocess.run@(["/usr/bin/nvcc", src])').encode(),
                ),
                ("build.rs", fixture('Command::new@("nvcc")').encode()),
                (
                    "code.py",
                    fixture(r'program = "\n__@global__ void embedded() {}"').encode(),
                ),
                (
                    "kernel.inc",
                    fixture("__@global__ void surprise(int* v) {}").encode(),
                ),
                (
                    "nested/run.rs",
                    fixture(
                        'let source = r#"__@device__ float hidden(float v)"#;'
                    ).encode(),
                ),
                ("embedded.dat", fixture("\0# include <cuda@_runtime.h>\n").encode()),
                ("generated.py", fixture('write("f<<@<1, 2>>>(buf)")').encode()),
                ("compile.rs", fixture("sys::nvrtcCreateProgram@(src)").encode()),
                (
                    "loader.rs",
                    fixture("let ptx = compile_ptx_with_opts@(src, opts);").encode(),
                ),
            ]
            for name, body in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
            allowed = root / "load.rs"
            allowed.write_bytes(b"use cudarc::nvrtc::Ptx;")
            candidates = [name for name, _ in files]
            self.assertEqual(
                embedded_sources(root, [*candidates, allowed.name]), set(candidates)
            )

    def test_no_cuda_sources_or_archive_exceptions(self):
        require_source_free(ROOT, committed=False)

    def test_exported_tree_rejects_source_and_broken_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            require_source_free(root, committed=False)
            renamed = root / "material.inc"
            renamed.write_bytes(fixture("__@global__ void removed() {}").encode())
            with self.assertRaisesRegex(ValueError, "material.inc"):
                require_source_free(root, committed=False)
            renamed.unlink()
            archive = root / ARCHIVE.relative_to(ROOT)
            archive.mkdir(parents=True)
            disguised = archive.with_name("KERNELS") / "helper.py"
            disguised.parent.mkdir(exist_ok=True)
            disguised.touch()
            with self.assertRaisesRegex(ValueError, "helper.py"):
                require_source_free(root, committed=False)
            disguised.unlink()
            extra = archive / "nested"
            extra.mkdir()
            helper = extra / "compile.py"
            helper.touch()
            with self.assertRaisesRegex(ValueError, "compile.py"):
                require_source_free(root, committed=False)
            helper.unlink()
            try:
                helper.symlink_to(root / "missing")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "compile.py"):
                require_source_free(root, committed=False)

    def test_runtime_and_producer_have_no_source_compiler(self):
        for root in (HOST, DEVICE):
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertFalse(path.name.lower().endswith((".cu", ".cuh")))
                    if path.suffix.lower() in (".rs", ".sh", ".py"):
                        self.assertIsNone(FORBIDDEN.search(path.read_text()))
        self.assertNotIn("/kernels/**", (HOST / "Cargo.toml").read_text())

    def test_regression_examples(self):
        for text in [
            fixture('Command::new@("/opt/cuda/bin/nvcc")'),
            fixture("nv@cc -ptx foo.cu"),
            'include_str!("any/foos.cuh")',
            fixture("let ptx = compile_ptx_with_opts@(source, opts);"),
            "use cudarc::nvrtc::{compile_ptx, Ptx};",
            fixture("sys::nvrtcCompileProgram@(handle)"),
            fixture('dlopen@("libnvrtc.so.13");'),
            fixture("__@global__ void kernel() {}"),
        ]:
            self.assertIsNotNone(FORBIDDEN.search(text), text)
        self.assertIsNone(FORBIDDEN.search("use cudarc::nvrtc::Ptx;"))

    def test_all_target_digests_cover_the_same_ordered_inventory(self):
        inventory = [
            row.split()[0] for row in (DEVICE / "modules.txt").read_text().splitlines()
        ]
        self.assertEqual(len(set(inventory)), 17)
        for target in ("sm_75", "sm_80", "sm_89"):
            rows = [
                row.split()
                for row in (DEVICE / f"{target}.b3").read_text().splitlines()
            ]
            self.assertEqual([name for name, _ in rows], inventory)
            for _, digest in rows:
                self.assertRegex(digest, r"^[a-f0-9]{64}$")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-free"]:
        try:
            require_source_free(ROOT)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print("No CUDA C++ sources or historical controls in the clean checkout")
    else:
        unittest.main()
