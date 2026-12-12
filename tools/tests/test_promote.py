"""tools/promote.sh against a local bare remote and a fake `gh` (GH=...).

Byte-identical in LamQuant, Ranger and Tritium. Runs under pytest or
`python3 -m unittest tools/tests/test_promote.py`; needs git, bash, python3.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROMOTE = Path(__file__).resolve().parents[1] / "promote.sh"

# The fake gh answers from state.json; it emulates only the calls promote.sh makes,
# already reduced to what each call's --jq would print.
FAKE_GH = textwrap.dedent(
    r'''
    import json, os, subprocess, sys
    state_path = os.environ["FAKE_GH_STATE"]
    state = json.load(open(state_path))
    args = sys.argv[1:]
    state.setdefault("calls", []).append(args)
    def save():
        json.dump(state, open(state_path, "w"))
    def out(lines):
        save()
        for line in lines:
            print(line if isinstance(line, str) else json.dumps(line))
        sys.exit(0)
    if args[:2] == ["pr", "list"]:
        out([str(state["open_pr"])] if state.get("open_pr") else [])
    if args[:2] == ["pr", "create"]:
        state["created_pr"] = args
        out([])
    if args[0] == "api":
        rest = [a for a in args[1:] if a != "--paginate"]
        if rest[:2] == ["-X", "PATCH"]:
            branch = rest[2].rsplit("/", 1)[1]
            sha = next(a[4:] for a in rest if a.startswith("sha="))
            if state.get("refuse_patch"):
                save(); sys.exit(1)
            git = ["git", "-C", os.environ["FAKE_GH_REMOTE"]]
            old = subprocess.run(git + ["rev-parse", branch], capture_output=True, text=True).stdout.strip()
            if subprocess.run(git + ["merge-base", "--is-ancestor", old, sha]).returncode:
                save(); sys.exit(1)
            subprocess.run(git + ["update-ref", "refs/heads/" + branch, sha, old], check=True)
            state["patched"] = [branch, sha]
            out([])
        path = rest[0]
        if path.endswith("/protection/required_status_checks"):
            branch = path.split("/")[-3]
            if branch not in state.get("classic", {}):
                save(); sys.exit(1)  # 404: not protected
            out(state["classic"][branch])
        if "/rules/branches/" in path:
            out(state.get("rules", {}).get(path.rsplit("/", 1)[1], []))
        if "/check-runs" in path:
            out(state.get("check_runs", []))
        if "/statuses" in path:
            out(state.get("statuses", []))
    print("fake gh: unexpected call " + " ".join(args), file=sys.stderr)
    save()
    sys.exit(99)
    '''
)


def run(cmd, cwd, **kw):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, **kw).stdout.strip()


class PromoteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.remote = tmp / "remote.git"
        self.clone = tmp / "clone"
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            env.pop(key, None)
        self.env = env
        run(["git", "init", "-q", "--bare", "-b", "main", str(self.remote)], tmp, env=env)
        run(["git", "clone", "-q", str(self.remote), str(self.clone)], tmp, env=env)
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.git("commit", "-q", "--allow-empty", "-m", "work")
        self.work = self.git("rev-parse", "HEAD")
        for branch, sha in (("main", self.base), ("green", self.base), ("yellow", self.work)):
            self.git("push", "-q", "origin", f"{sha}:refs/heads/{branch}")
        fake = tmp / "fake_gh.py"
        fake.write_text(FAKE_GH)
        self.gh = tmp / "gh"
        self.gh.write_text(f"#!/bin/sh\nexec {sys.executable} {fake} \"$@\"\n")
        self.gh.chmod(0o755)
        self.state_path = tmp / "state.json"
        self.set_state(classic={"green": ["gate"], "main": ["gate"]}, open_pr=7)

    def tearDown(self):
        self._tmp.cleanup()

    def git(self, *args):
        return run(["git", *args], self.clone, env=self.env)

    def set_state(self, **state):
        self.state_path.write_text(json.dumps(state))

    def state(self):
        return json.loads(self.state_path.read_text())

    def promote(self, *args):
        env = dict(self.env, GH=str(self.gh), PROMOTE_REPO="o/r", FAKE_GH_STATE=str(self.state_path),
                   FAKE_GH_REMOTE=str(self.remote))
        return subprocess.run(["bash", str(PROMOTE), *args], cwd=self.clone, env=env,
                              capture_output=True, text=True)

    def remote_tip(self, branch):
        return run(["git", "rev-parse", branch], self.remote, env=self.env)

    def check(self, name, conclusion, at="2026-12-12T01:00:00Z", status="completed", id=1):
        return {"id": id, "name": name, "status": status, "conclusion": conclusion, "at": at}

    # --- verdict -------------------------------------------------------------

    def test_required_check_run_green_dry_run_moves_nothing(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7, check_runs=[self.check("gate", "success")])
        r = self.promote("yellow", "green")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("would fast-forward green", r.stdout)
        self.assertEqual(self.remote_tip("green"), self.base)

    def test_apply_fast_forwards_the_exact_sha(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7, check_runs=[self.check("gate", "success")])
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.remote_tip("green"), self.work)
        self.assertEqual(self.state()["patched"], ["green", self.work])

    def test_commit_status_satisfies_a_required_context(self):
        # A commit status (GitHub lists newest first): the newest entry wins over the older pending one.
        self.set_state(classic={"green": ["gate", "iOS app (green check)"]}, open_pr=7,
                       check_runs=[self.check("gate", "success")],
                       statuses=[{"context": "iOS app (green check)", "state": "success", "at": "2026-12-12T02:00:00Z"},
                                 {"context": "iOS app (green check)", "state": "pending", "at": "2026-12-12T01:00:00Z"}])
        r = self.promote("yellow", "green")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_missing_required_check_exits_3(self):
        self.set_state(classic={"green": ["gate", "iOS app (green check)"]}, open_pr=7,
                       check_runs=[self.check("gate", "success")])
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("missing  iOS app (green check)", r.stdout)
        self.assertEqual(self.remote_tip("green"), self.base)

    def test_skipped_does_not_count_as_run(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7, check_runs=[self.check("gate", "skipped")])
        self.assertEqual(self.promote("yellow", "green").returncode, 3)

    def test_running_check_exits_3(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7,
                       check_runs=[self.check("gate", "failure", "2026-12-12T01:00:00Z"),
                                   self.check("gate", None, "2026-12-12T02:00:00Z", status="in_progress")])
        self.assertEqual(self.promote("yellow", "green").returncode, 3)

    def test_orphaned_older_run_in_progress_does_not_block(self):
        # Codemagic once left two runs of a check in progress beside the one that passed,
        # all started in the same second; the newest (highest id) decides.
        self.set_state(classic={"green": ["ios"]}, open_pr=7,
                       check_runs=[self.check("ios", "success", id=30),
                                   self.check("ios", None, status="in_progress", id=20),
                                   self.check("ios", None, status="in_progress", id=10)])
        self.assertEqual(self.promote("yellow", "green").returncode, 0)

    def test_newer_run_in_progress_waits(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7,
                       check_runs=[self.check("gate", "success", "2026-12-12T01:00:00Z", id=1),
                                   self.check("gate", None, "2026-12-12T02:00:00Z", status="queued", id=2)])
        self.assertEqual(self.promote("yellow", "green").returncode, 3)

    def test_failed_required_check_exits_1(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7, check_runs=[self.check("gate", "failure")])
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 1)
        self.assertIn("red      gate", r.stdout)
        self.assertEqual(self.remote_tip("green"), self.base)

    def test_newest_rerun_decides(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7,
                       check_runs=[self.check("gate", "failure", "2026-12-12T01:00:00Z"),
                                   self.check("gate", "success", "2026-12-12T02:00:00Z")])
        self.assertEqual(self.promote("yellow", "green").returncode, 0)

    def test_unrequired_red_check_does_not_block(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7,
                       check_runs=[self.check("gate", "success"), self.check("lint-extra", "failure")])
        self.assertEqual(self.promote("yellow", "green").returncode, 0)

    def test_ruleset_checks_are_required_too(self):
        self.set_state(classic={}, rules={"green": ["ci-required"]}, open_pr=7,
                       check_runs=[self.check("gate", "success")])
        r = self.promote("yellow", "green")
        self.assertEqual(r.returncode, 3)
        self.assertIn("missing  ci-required", r.stdout)

    def test_target_without_required_checks_refuses(self):
        self.set_state(classic={}, open_pr=7, check_runs=[self.check("gate", "success")])
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 1)
        self.assertIn("requires no status checks", r.stderr)

    # --- fast-forward and promotion pull request ------------------------------

    def test_opens_pinned_promotion_pull_request(self):
        self.set_state(classic={"green": ["gate"]})
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 0, r.stderr)
        head = f"promote/{self.work[:12]}"
        self.assertEqual(self.remote_tip(head), self.work)
        self.assertIn(head, self.state()["created_pr"])
        self.assertEqual(self.remote_tip("green"), self.base)

    def test_green_to_main_needs_no_pull_request(self):
        self.git("push", "-q", "origin", f"{self.work}:refs/heads/green")
        self.set_state(classic={"main": ["gate"]}, check_runs=[self.check("gate", "success")])
        r = self.promote("green", "main", "--apply")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.remote_tip("main"), self.work)
        self.assertFalse(any(c[:2] == ["pr", "list"] for c in self.state()["calls"]))

    def test_non_fast_forward_refuses(self):
        self.git("checkout", "-q", "-b", "side", self.base)
        self.git("commit", "-q", "--allow-empty", "-m", "on green only")
        self.git("push", "-q", "origin", "HEAD:refs/heads/green")
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a fast-forward", r.stderr)

    def test_sha_not_on_source_refuses(self):
        self.git("checkout", "-q", "-b", "side", self.work)
        self.git("commit", "-q", "--allow-empty", "-m", "unmerged")
        r = self.promote("yellow", "green", "--sha", self.git("rev-parse", "HEAD"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("is not on origin/yellow", r.stderr)

    def test_dirty_tree_refuses(self):
        (self.clone / "f").write_text("x")
        self.git("add", "f")
        self.assertEqual(self.promote("yellow", "green").returncode, 1)

    def test_usage_errors_exit_2(self):
        self.assertEqual(self.promote("yellow", "main").returncode, 2)
        self.assertEqual(self.promote("yellow").returncode, 2)
        self.assertEqual(self.promote("yellow", "green", "--bogus").returncode, 2)

    def test_already_at_sha_is_a_no_op(self):
        self.git("push", "-q", "origin", f"{self.work}:refs/heads/green")
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 0)
        self.assertIn("nothing to promote", r.stdout)

    def test_server_refusal_is_reported(self):
        self.set_state(classic={"green": ["gate"]}, open_pr=7, check_runs=[self.check("gate", "success")],
                       refuse_patch=True)
        r = self.promote("yellow", "green", "--apply")
        self.assertEqual(r.returncode, 1)
        self.assertIn("GitHub refused", r.stderr)


if __name__ == "__main__":
    unittest.main()
