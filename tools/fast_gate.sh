#!/usr/bin/env bash
# The local gate, sized to the diff against yellow (ADR 0191).
#
#   tools/fast_gate.sh [SHA...]     default HEAD; the pre-push hook passes the pushed tips
#
# It checks each COMMITTED tree, never the working tree: this repository's
# checkouts routinely carry another session's uncommitted work.
#
#   1. cargo fmt --all --check                      seconds; the most frequent breaker
#   2. the public API projection check              python only
#   3. cargo clippy on the crates the diff touches  the whole workspace only when
#                                                   there is no yellow to diff against
#   4. the changed Python test files                scripts/tests, tools/tests
#
# The workspace clippy and the GPU-feature clippy legs moved to tools/green_gate.sh
# and green's CI. Trees are checked in a persistent scratch worktree with a
# persistent target dir under ~/.cache/tritium-prepush, so warm runs are
# incremental (cargo fingerprints include source paths; a stable path matters).
# One run at a time, by the lock the old pre-push hook used.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""

repo_root=$(git rev-parse --show-toplevel)
for git_context_var in $(git rev-parse --local-env-vars); do
    unset "$git_context_var"
done
cd "$repo_root"

CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/tritium-prepush"
WT="$CACHE/worktree"
LOCK="$CACHE/lock"
# Honour an explicitly selected project cache; an unset or empty value keeps the default.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$CACHE/target}"
# Keep the caller's compiler flags and the shared dependency cache.
export CARGO_BUILD_WARNINGS=deny

(($#)) || set -- HEAD
tips=()
for t in "$@"; do tips+=("$(git rev-parse --verify "$t^{commit}")"); done

mkdir -p "$CACHE"
# mkdir is the atomic lock. Another run's lock is never removed here.
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "gate: another gate run holds $LOCK; wait for it (if it crashed, rmdir it yourself)." >&2
    exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
trap 'rmdir "$LOCK" 2>/dev/null; trap - EXIT; exit 130' INT TERM

recreate_worktree() {
    git -C "$repo_root" worktree remove --force "$WT" >/dev/null 2>&1 || true
    /usr/bin/rm -rf "$WT"
    git -C "$repo_root" worktree prune >/dev/null 2>&1 || true
    git -C "$repo_root" worktree add --detach "$WT" "$1" >/dev/null
    git -C "$WT" clean -qfd
}
# Reuse the scratch worktree; recreate it when missing, broken or dirty after the
# checkout (a successful checkout once left tracked files missing, 2026-09-04).
checkout_tip() {
    if git -C "$WT" checkout --quiet --detach "$1" 2>/dev/null; then
        git -C "$WT" clean -qfd
        if [[ -n "$(git -C "$WT" status --porcelain 2>/dev/null)" ]]; then
            echo "gate: scratch worktree $WT is dirty after checkout; recreating." >&2
            recreate_worktree "$1"
        fi
    else
        recreate_worktree "$1"
    fi
}

step() { printf 'gate: %s\n' "$1"; shift; "$@"; }

check_tip() {
    local tip=$1 base="" changed=() rs=() tests=() workspace=0 f
    if base=$(git -C "$repo_root" merge-base "${GATE_BASE:-origin/yellow}" "$tip" 2>/dev/null); then
        mapfile -t changed < <(git -C "$repo_root" diff --name-only --diff-filter=d "$base" "$tip")
        if ((${#changed[@]} == 0)); then
            echo "gate: ${tip:0:12} changes nothing against ${base:0:12}"
            return 0
        fi
    else
        workspace=1 # nothing to diff against: check everything
    fi
    for f in "${changed[@]+"${changed[@]}"}"; do
        case "$f" in
            *.rs | */Cargo.toml) rs+=("$f") ;;
            Cargo.toml | Cargo.lock) workspace=1 ;;
            scripts/tests/test_*.py | tools/tests/test_*.py) tests+=("$f") ;;
            tools/promote.sh) tests+=(tools/tests/test_promote.py) ;;
        esac
    done

    checkout_tip "$tip"
    (
        cd "$WT"
        step "fmt (${tip:0:12})" cargo fmt --all --check
        step "public API projection" python3 scripts/generate-api-diff.py --check
        step "Foundation inference freeze" python3 scripts/check-inference-freeze.py
        if ((workspace)); then
            step "clippy --workspace" cargo clippy --locked --workspace --all-targets -- -D warnings
        elif ((${#rs[@]})); then
            local pkgs=() args=() p
            mapfile -t pkgs < <(cargo metadata --no-deps --format-version 1 --offline |
                CHANGED="${rs[*]}" python3 -c '
import json, os, sys
from pathlib import Path
meta = json.load(sys.stdin)
root = Path(meta["workspace_root"])
dirs = sorted(((Path(p["manifest_path"]).parent.relative_to(root), p["name"]) for p in meta["packages"]),
              key=lambda e: len(e[0].parts), reverse=True)
hit = set()
for f in os.environ["CHANGED"].split():
    for d, name in dirs:
        if d in Path(f).parents:
            hit.add(name)
            break
print("\n".join(sorted(hit)))')
            if ((${#pkgs[@]})); then
                for p in "${pkgs[@]}"; do args+=(-p "$p"); done
                step "clippy ${pkgs[*]}" cargo clippy --locked "${args[@]}" --all-targets -- -D warnings
            fi
        fi
        if ((${#tests[@]})); then
            mapfile -t tests < <(printf '%s\n' "${tests[@]}" | sort -u)
            step "pytest ${tests[*]}" timeout 600 python3 -m pytest -q -x -p no:cacheprovider "${tests[@]}"
        fi
    )
}

current=""
trap 'rc=$?; rmdir "$LOCK" 2>/dev/null
      if ((rc)) && [[ -n $current ]]; then
          echo "gate: FAILED for ${current:0:12}: the COMMIT fails (the working tree is irrelevant); fix it with a new commit." >&2
      fi' EXIT
for current in "${tips[@]}"; do
    check_tip "$current"
done
current=""
echo "gate: ok"
