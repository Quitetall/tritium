# Tritium: one recipe per workflow. `just --list` is the menu.
#
# Lifecycle: `just start NAME` -> edit -> `just commit MSG` -> `just push` ->
# `just pr TITLE BODY` -> merge -> `just done NAME`. `just sync` brings yellow in.
# Never push to main or green: `just promote` moves them (pinned SHA, fast-forward).

set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments := true

# Where `just start` puts worktrees.
work := env("TRITIUM_WORK", "/mnt/4tb/tmp/tritium-worktrees")

[private]
default:
    @just --list

# --- work ---

# Worktree off origin/yellow at $TRITIUM_WORK/NAME on branch agent/NAME.
start name:
    git fetch -q origin yellow
    git worktree add -q --no-track -b "agent/$1" "{{work}}/$1" origin/yellow
    @echo "cd {{work}}/$1"

# Merge origin/yellow into this branch.
sync:
    git fetch -q origin yellow
    git merge -q --no-edit origin/yellow

# Commit the staged index; MESSAGE is a file or text.
commit message:
    if [ -f "$1" ]; then git commit -q -F "$1"; else git commit -q -m "$1"; fi
    @git log -1 --format='     %h %s'

# Push this branch (the pre-push hook runs `just gate`).
push:
    git -c core.hooksPath="$PWD/.githooks" push -q -u origin HEAD

# Open a pull request into yellow: TITLE, BODY file.
pr title body:
    gh pr create --base yellow --title "$1" --body-file "$2"

# After the merge: remove the worktree and branch of `just start NAME`.
done name:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "$(git rev-parse --path-format=absolute --git-common-dir)/.."
    git fetch -q --prune origin
    git merge-base --is-ancestor "agent/$1" origin/yellow || { echo "agent/$1 is not merged into yellow"; exit 1; }
    git worktree remove "{{work}}/$1"
    git branch -q -D "agent/$1"

# --- checks ---

# Only what the diff touches, on the committed tree: fmt, API projection, clippy on changed crates, changed tests.
gate:
    bash tools/fast_gate.sh

# Green's compile-and-lint core: workspace clippy and the GPU-feature legs (green CI is the authority).
green-gate:
    bash tools/green_gate.sh

# Install a validated Rust image bundle for the selected target (default sm_89).
install-ada images:
    bash tools/install_ada.sh "$1"

# Milestone A also requires retiring every historical CUDA C++ source.
cuda-source-free:
    python3 -B -m scripts.tests.test_cuda_source_policy --source-free

# Build real CUDA without nvcc. Reject compiler fallbacks and legacy PTX.
nvcc-free mode="rust":
    bash tools/nvcc_free.sh "$1"

# Trace real model, EAT-O, and training operations on an available Linux CUDA device.
cuda-runtime:
    python3 -B tools/cuda_runtime.py

# Check small Qwen4 and training adapter cases with Compute Sanitizer.
cuda-sanitizers:
    python3 -B tools/cuda_runtime.py --sanitizer-regressions

# Build and verify both Ada Qwen4 variants in an empty external directory.
qwen4-oxide cuda_rust out:
    bash benches/oxide-parity/qwen4/gate.sh "$1" "$2"

# The explicit local gate tiers: `just verify precommit|prepush|ci|release`.
verify tier:
    ./scripts/verify-gates.sh "$1"

# --- orchestrator ---

# Promote by fast-forward of a pinned SHA: `just promote yellow green --apply [--sha SHA]`.
promote from to *flags:
    bash tools/promote.sh "$@"

# Find the yellow merge that turned green's gate red; then revert it on yellow.
bisect good bad:
    #!/usr/bin/env bash
    set -euo pipefail
    trap 'git bisect reset >/dev/null 2>&1 || true' EXIT
    git bisect start --first-parent "$2" "$1"
    git bisect run bash tools/green_gate.sh

# Scaffold a reference topic without overwriting an existing page.
man-new category name:
    python3 scripts/reference.py --new "$1" "$2"

# Validate headings and links without invoking a renderer.
man-check:
    python3 scripts/reference.py

# Render the manual into a destination outside the checkout.
man-build out:
    python3 scripts/reference.py --out "$1"
