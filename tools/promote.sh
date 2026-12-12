#!/usr/bin/env bash
#
# promote.sh -- move a tested commit up the branch pipeline by FAST-FORWARD.
#
#   tools/promote.sh yellow green [--apply] [--sha SHA]
#   tools/promote.sh green main   [--apply] [--sha SHA]
#
# One script, byte-identical in LamQuant, Ranger and Tritium (owner decision
# 2026-12-12; AGENTS.md, Branches):
#
#   yellow  pull requests from agent/<task> branches land here as merge commits,
#           after the local diff-sized gate (tools/fast_gate.sh, run by
#           .githooks/pre-push). No required remote CI.
#   green   yellow promotes through a pinned pull request promote/<sha> -> green,
#           which runs the repository's green CI on that exact SHA. When every
#           status check green's branch protection requires has passed on the
#           SHA, this script fast-forwards `green` to it.
#   main    with the owner's approval, main is fast-forwarded to a SHA that
#           passed on green. Its required checks are green's, already on the SHA.
#
# Why the ref is moved here and not by the pull request's merge button: GitHub
# offers merge commit, squash and rebase, and all three make a NEW commit. None is
# a fast-forward, so the commit that lands would not be the commit CI tested. The
# ref update below (`PATCH git/refs` with force=false) is fast-forward only on the
# server too, and GitHub marks the open promotion pull request merged once its
# head SHA is on green. The pull request's CI ran on GitHub's test merge of head
# into base; when base is an ancestor of head that tree IS head's tree, which is
# why the fast-forward check comes first.
#
# The CI verdict: the TARGET branch's required status checks (classic branch
# protection and rulesets), each of which must be a successful check run or
# commit status on the exact SHA. A skipped or neutral result has not run.
#
# Refuses (nonzero, nothing moved): a dirty working tree (exit 1), a target that
# is not an ancestor of the SHA (non-fast-forward, exit 1), a required check that
# failed on the SHA (exit 1), a target that requires no checks (exit 1), and a
# required check that is missing or still running (exit 3: wait and re-run).
# Usage errors exit 2. Dry run by default; `--apply` opens the promotion pull
# request (yellow green) and moves the ref.
#
# Environment (tests and forks): PROMOTE_REMOTE (default origin), PROMOTE_REPO
# (OWNER/NAME; default asks `gh repo view`), GH (default gh).
set -euo pipefail

usage() {
  sed -n '5,6p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

from="${1:-}"
to="${2:-}"
[[ -n "$from" && -n "$to" ]] || usage
shift 2
apply=0
sha=""
while (($#)); do
  case "$1" in
    --apply) apply=1 ;;
    --sha)
      [[ $# -ge 2 ]] || usage
      sha="$2"
      shift
      ;;
    -h | --help) usage ;;
    *)
      echo "promote: unknown argument: $1" >&2
      usage
      ;;
  esac
  shift
done

case "$from->$to" in
  "yellow->green" | "green->main") ;;
  *)
    echo "promote: only 'yellow green' and 'green main' are promotions (got '$from $to')" >&2
    exit 2
    ;;
esac

remote="${PROMOTE_REMOTE:-origin}"
gh_bin="${GH:-gh}"
mode="dry run"
((apply)) && mode="apply"

refuse() {
  echo "promote: REFUSED -- $1" >&2
  exit "${2:-1}"
}

# 1. Clean tree. The script moves remote refs only, but a dirty tree means the
#    operator is mid-change and may be promoting something other than they think.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  refuse "the working tree has uncommitted changes to tracked files; commit or discard them first"
fi

# 2. Current remote state.
git fetch --quiet "$remote" \
  "+refs/heads/$from:refs/remotes/$remote/$from" \
  "+refs/heads/$to:refs/remotes/$remote/$to" ||
  refuse "could not fetch $remote/$from and $remote/$to"
from_tip="$(git rev-parse --verify "refs/remotes/$remote/$from^{commit}")"
to_tip="$(git rev-parse --verify "refs/remotes/$remote/$to^{commit}")"
if [[ -z "$sha" ]]; then
  sha="$from_tip"
else
  sha="$(git rev-parse --verify "$sha^{commit}" 2>/dev/null)" || refuse "--sha does not name a commit"
fi

if [[ "$sha" == "$to_tip" ]]; then
  echo "promote: $to is already at ${sha:0:12}; nothing to promote."
  exit 0
fi
if ! git merge-base --is-ancestor "$sha" "$from_tip"; then
  refuse "${sha:0:12} is not on $remote/$from; only a commit that is on $from can be promoted from it"
fi
# 3. Fast-forward only. Never a merge commit, never a rewrite of the target.
if ! git merge-base --is-ancestor "$to_tip" "$sha"; then
  refuse "$remote/$to (${to_tip:0:12}) is not an ancestor of ${sha:0:12}: not a fast-forward. Bisect and revert on yellow; never patch $to."
fi

repo="${PROMOTE_REPO:-}"
if [[ -z "$repo" ]]; then
  repo="$("$gh_bin" repo view --json nameWithOwner --jq .nameWithOwner)" || refuse "gh cannot name the repository; set PROMOTE_REPO"
fi

echo "promote: $from -> $to ($mode)  ${to_tip:0:12} -> ${sha:0:12}  repo $repo"

# 4. The promotion pull request (yellow -> green only); it runs green's CI.
if [[ "$from" == yellow ]]; then
  # The promotion pull request is pinned: its head is promote/<sha>, a branch that
  # never moves, so merges into yellow do not restart its CI.
  head="promote/${sha:0:12}"
  pr="$("$gh_bin" pr list --repo "$repo" --base green --head "$head" --state open \
    --json number --jq '.[0].number // empty')" || refuse "gh could not list pull requests"
  if [[ -n "$pr" ]]; then
    echo "promote: promotion pull request #$pr is open at ${sha:0:12}."
  elif ((apply)); then
    git push --quiet "$remote" "$sha:refs/heads/$head" ||
      refuse "could not push $head"
    "$gh_bin" pr create --repo "$repo" --base green --head "$head" \
      --title "promote: yellow -> green @ ${sha:0:12}" \
      --body "Pinned promotion pull request (AGENTS.md, Branches). Do not merge with the button: once green's required checks pass on ${sha:0:12}, \`just promote yellow green --apply --sha ${sha:0:12}\` fast-forwards green to it." ||
      refuse "gh could not open the promotion pull request"
    echo "promote: opened the pinned promotion pull request; re-run with --sha ${sha:0:12} once its CI has finished."
    exit 0
  else
    echo "promote: would push $head and open a pull request into green."
  fi
fi

# 5. CI on the exact SHA: every status check the target branch requires, from
#    classic branch protection (404 when there is none) and from rulesets.
classic="$("$gh_bin" api "repos/$repo/branches/$to/protection/required_status_checks" \
  --jq '[.contexts[]?, .checks[]?.context] | unique | .[]' 2>/dev/null)" || classic=""
ruled="$("$gh_bin" api "repos/$repo/rules/branches/$to" \
  --jq '.[] | select(.type == "required_status_checks") | .parameters.required_status_checks[].context')" ||
  refuse "gh could not read the rules on $to"
required="$(printf '%s\n%s\n' "$classic" "$ruled" | sed '/^$/d' | sort -u)"
[[ -n "$required" ]] ||
  refuse "$to requires no status checks, so nothing vouches for ${sha:0:12}; set its branch protection first"

# Only the fields the verdict reads: a raw listing can outgrow one environment
# variable (E2BIG) once a SHA has a few dozen runs.
checks="$("$gh_bin" api --paginate "repos/$repo/commits/$sha/check-runs?filter=all&per_page=100" \
  --jq '.check_runs[] | {id, name, status, conclusion, at: (.started_at // "")}')" ||
  refuse "gh could not read the check runs on ${sha:0:12}"
statuses="$("$gh_bin" api --paginate "repos/$repo/commits/$sha/statuses?per_page=100" \
  --jq '.[] | {context, state, at: (.updated_at // .created_at // "")}')" ||
  refuse "gh could not read the commit statuses on ${sha:0:12}"
set +e
verdict="$(
  REQUIRED="$required" CHECKS="$checks" STATUSES="$statuses" python3 - <<'PY'
import json, os, sys

def objects(text):
    # `gh api --paginate --jq` prints one JSON object per line.
    return [json.loads(line) for line in text.splitlines() if line.strip()]

# As GitHub does, the newest check run of a name decides (started_at, then id): an
# app that leaves an older run stuck in progress does not hold the verdict back.
results = {}  # context -> [(order, state, detail)]
for run in objects(os.environ["CHECKS"]):
    if run.get("status") != "completed":
        state = "pending"
    elif run.get("conclusion") == "success":
        state = "success"
    elif run.get("conclusion") in ("skipped", "neutral"):
        state = "skipped"
    else:
        state = "failure"
    detail = f"check run {run.get('conclusion') or run.get('status')}"
    results.setdefault(run.get("name"), []).append(((run.get("at") or "", run.get("id") or 0), state, detail))
# A commit status is a stream (pending, then success): only its newest entry counts.
newest = {}
for st in objects(os.environ["STATUSES"]):
    if st.get("context") not in newest or (st.get("at") or "") > (newest[st.get("context")].get("at") or ""):
        newest[st.get("context")] = st
for context, st in newest.items():
    state = {"success": "success", "pending": "pending"}.get(st.get("state"), "failure")
    results.setdefault(context, []).append(((st.get("at") or "", 0), state, f"status {st.get('state')}"))

code = 0
for context in [c for c in os.environ["REQUIRED"].splitlines() if c]:
    seen = results.get(context, [])
    ran = [r for r in seen if r[1] != "skipped"]
    if not ran:
        print(f"missing  {context}" + (" (only skipped)" if seen else ""))
        code = code or 3
        continue
    _, state, detail = max(ran, key=lambda r: r[0])
    if state == "pending":
        print(f"pending  {context}")
        code = code or 3
    else:
        print(f"{'green' if state == 'success' else 'red':<8} {context} ({detail})")
        if state != "success":
            code = 1
sys.exit(code)
PY
)"
status=$?
set -e
echo "$verdict"
case "$status" in
  0) ;;
  1) refuse "a check $to requires failed on ${sha:0:12}. Bisect on yellow (just bisect) and revert the culprit there; never patch $to." 1 ;;
  3) refuse "a check $to requires is missing or still running on ${sha:0:12}; re-run when it has finished." 3 ;;
  *) refuse "could not judge CI on ${sha:0:12} (verdict exit $status)" 1 ;;
esac

# 6. Move the ref: fast-forward only, enforced again by the server (force=false).
if ((apply)); then
  "$gh_bin" api -X PATCH "repos/$repo/git/refs/heads/$to" -f "sha=$sha" -F force=false >/dev/null ||
    refuse "GitHub refused the fast-forward of $to to ${sha:0:12}"
  git fetch --quiet "$remote" "+refs/heads/$to:refs/remotes/$remote/$to"
  now="$(git rev-parse "refs/remotes/$remote/$to")"
  [[ "$now" == "$sha" ]] || refuse "$remote/$to reads ${now:0:12} after the update, not ${sha:0:12}"
  echo "promote: $to fast-forwarded to ${sha:0:12}."
  if [[ "$from" == yellow ]]; then
    git push --quiet "$remote" --delete "refs/heads/promote/${sha:0:12}" 2>/dev/null || true
  fi
else
  echo "promote: would fast-forward $to to ${sha:0:12} (dry run; pass --apply)."
fi
