"""The pre-push hook and tools/fast_gate.sh: routing, cache and lock (ADR 0191).

Real Git fixtures; Cargo is stubbed and the API generator is a recorder, so this
is not a compilation gate.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / ".githooks" / "pre-push"

CARGO = r"""#!/bin/sh
if [ -n "$EXPECT_RUSTFLAGS" ]; then
  [ "$RUSTFLAGS" = "$EXPECT_RUSTFLAGS" ] || { echo "caller flags changed" >&2; exit 1; }
  [ "$CARGO_BUILD_WARNINGS" = deny ] || { echo "warnings allowed" >&2; exit 1; }
fi
printf '%s|%s\n' "$CARGO_TARGET_DIR" "$*" >> "$CALL_LOG"
if [ "$1" = metadata ]; then
  printf '{"workspace_root": "%s", "packages": [{"name": "tritium-a", "manifest_path": "%s/crates/a/Cargo.toml"}, {"name": "tritium-b", "manifest_path": "%s/crates/b/Cargo.toml"}]}\n' "$PWD" "$PWD" "$PWD"
fi
"""
API = """import os, sys
with open(os.environ["API_CALL_LOG"], "a") as f:
    f.write(os.getcwd() + "|" + " ".join(sys.argv[1:]) + "\\n")
"""


class PrePushGateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tritium-prepush-cache-test-")
        root = self.root = Path(self._tmp.name)
        self.source = root / "source"
        (self.source / "tools").mkdir(parents=True)
        (self.source / "scripts").mkdir()
        for d in ("a", "b"):
            (self.source / "crates" / d / "src").mkdir(parents=True)
            (self.source / "crates" / d / "Cargo.toml").write_text(f'[package]\nname = "tritium-{d}"\n')
            (self.source / "crates" / d / "src/lib.rs").write_text("\n")
        shutil.copyfile(ROOT / "tools/fast_gate.sh", self.source / "tools/fast_gate.sh")
        (self.source / "scripts/generate-api-diff.py").write_text(API)
        # The synthetic crates have no Foundation surface. Record that the
        # gate still invoked the second check from the pushed tree.
        (self.source / "scripts/check-inference-freeze.py").write_text(
            API.replace("API_CALL_LOG", "FREEZE_CALL_LOG")
        )
        bins = root / "bin"
        bins.mkdir()
        (bins / "cargo").write_text(CARGO)
        (bins / "cargo").chmod(0o700)
        self.cache = root / "cache"
        self.log = root / "cargo-calls"
        self.api_log = root / "api-calls"
        self.freeze_log = root / "freeze-calls"
        env = dict(os.environ)
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "CARGO_TARGET_DIR",
                     "GATE_BASE"):
            env.pop(name, None)
        env.update(PATH=f"{bins}:{env['PATH']}", XDG_CACHE_HOME=str(self.cache), CALL_LOG=str(self.log),
                   API_CALL_LOG=str(self.api_log), GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1",
                   GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@invalid", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@invalid")
        self.env = dict(env, FREEZE_CALL_LOG=str(self.freeze_log))
        self.git("init", "--quiet", "--initial-branch=work")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "base")
        self.base = self.git("rev-parse", "HEAD")

    def tearDown(self):
        self._tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.source, env=self.env, check=True,
                              capture_output=True, text=True, timeout=30).stdout.strip()

    def push(self, remote_ref, sha, target=None):
        env = dict(self.env)
        if target is not None:
            env["CARGO_TARGET_DIR"] = target
        return subprocess.run(
            ["bash", str(HOOK)], check=False, cwd=self.source, env=env, capture_output=True, text=True, timeout=60,
            input=f"refs/heads/x {sha} {remote_ref} {'0' * 40}\n",
        )

    def cargo_calls(self):
        if not self.log.exists():
            return []
        return [line.split("|", 1) for line in self.log.read_text().splitlines()]

    def run_without_base(self, target):
        result = self.push("refs/heads/topic", self.base, target)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.cargo_calls()
        self.assertEqual([c[1] for c in calls], [
            "fmt --all --check",
            "clippy --locked --workspace --all-targets -- -D warnings",
        ])
        expected = target or str(self.cache / "tritium-prepush" / "target")
        self.assertEqual({c[0] for c in calls}, {expected})
        self.assertEqual(self.api_log.read_text().strip(),
                         f"{self.cache / 'tritium-prepush' / 'worktree'}|--check")
        self.assertEqual(self.freeze_log.read_text().strip(),
                         f"{self.cache / 'tritium-prepush' / 'worktree'}|")
        self.assertFalse((self.cache / "tritium-prepush" / "lock").exists())

    def test_explicit_project_cache_is_used_without_skipping_checks(self):
        self.run_without_base("/mnt/4tb/tmp/tritium-research-target")

    def test_local_gates_preserve_compiler_flags_and_deny_warnings(self):
        flags = "-C target-cpu=native"
        self.env.update(RUSTFLAGS=flags, EXPECT_RUSTFLAGS=flags, CARGO_BUILD_WARNINGS="allow")
        self.run_without_base(None)
        self.log.unlink()
        # Only Cargo's environment and arguments are under test here.
        python = self.root / "bin/python3"
        python.write_text("#!/bin/sh\nexit 0\n")
        python.chmod(0o700)
        result = subprocess.run(
            ["bash", str(ROOT / "tools/green_gate.sh")], cwd=self.source, env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        clippy = [args for _, args in self.cargo_calls() if args.startswith("clippy ")]
        self.assertTrue(any("tritium-cuda" in args for args in clippy))
        self.assertTrue(all(args.endswith("-- -D warnings") for args in clippy))

    def test_unset_cache_preserves_legacy_default(self):
        self.run_without_base(None)

    def test_empty_cache_preserves_legacy_default(self):
        self.run_without_base("")

    def test_clippy_is_sized_to_the_diff_against_yellow(self):
        self.git("update-ref", "refs/remotes/origin/yellow", self.base)
        (self.source / "crates/b/src/lib.rs").write_text("// changed\n")
        self.git("commit", "--quiet", "-am", "touch b")
        result = self.push("refs/heads/topic", self.git("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([c[1] for c in self.cargo_calls() if not c[1].startswith("metadata")], [
            "fmt --all --check",
            "clippy --locked -p tritium-b --all-targets -- -D warnings",
        ])

    def test_pushed_tip_not_head_is_checked(self):
        self.git("update-ref", "refs/remotes/origin/yellow", self.base)
        (self.source / "crates/a/src/lib.rs").write_text("// changed\n")
        self.git("commit", "--quiet", "-am", "touch a")
        tip = self.git("rev-parse", "HEAD")
        self.git("checkout", "--quiet", "-b", "other", self.base)
        result = self.push("refs/heads/topic", tip)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("clippy --locked -p tritium-a --all-targets -- -D warnings",
                      [c[1] for c in self.cargo_calls()])
        self.assertEqual(self.git("rev-parse", "HEAD"), self.base)

    def test_main_and_green_are_refused_and_promote_skips_the_gate(self):
        for ref in ("refs/heads/main", "refs/heads/green"):
            result = self.push(ref, self.base)
            self.assertEqual(result.returncode, 1)
            self.assertIn("moves only by tools/promote.sh", result.stderr)
        result = self.push("refs/heads/promote/abc", self.base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.cargo_calls(), [])

    def test_another_runs_lock_is_left_alone(self):
        lock = self.cache / "tritium-prepush" / "lock"
        lock.mkdir(parents=True)
        result = self.push("refs/heads/topic", self.base)
        self.assertEqual(result.returncode, 1)
        self.assertIn("holds", result.stderr)
        self.assertTrue(lock.is_dir())


if __name__ == "__main__":
    unittest.main()
