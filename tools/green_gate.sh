#!/usr/bin/env bash
# green_gate.sh: the slow local checks that left the pre-push hook (ADR 0191),
# for `just green-gate` and `just bisect`. Green's CI (ci.yml, docs.yml,
# capstone.yml, codeql.yml on the promote/<sha> pull request) stays the
# authority; this is its compile-and-lint core, run on the working tree.
#
#   fmt, the public API projection, workspace clippy, the GPU-feature clippy legs
#   (no toolkit needed: TRITIUM_CHECK_ONLY=1), the promote.sh tests.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES=""
# Keep the caller's compiler flags and the shared dependency cache.
export CARGO_BUILD_WARNINGS=deny
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/tritium-prepush/target}"

step() { printf '== %s\n' "$1"; local t=$SECONDS; shift; "$@"; printf '   %ss\n' "$((SECONDS - t))"; }

step "fmt" cargo fmt --all --check
step "public API projection" python3 scripts/generate-api-diff.py --check
step "Foundation inference freeze" python3 scripts/check-inference-freeze.py
step "workspace clippy" cargo clippy --locked --workspace --all-targets -- -D warnings
# Keep in sync with the gpu-feature-check lane in .github/workflows/ci.yml.
export TRITIUM_CHECK_ONLY=1
step "clippy cuda" cargo clippy --locked -p tritium-cuda --features nccl,device-loss-qualification --all-targets -- -D warnings
step "clippy rocm" cargo clippy --locked -p tritium-rocm --features rocm --all-targets -- -D warnings
step "clippy wgpu" cargo clippy --locked -p tritium-wgpu --features register --all-targets -- -D warnings
step "clippy cuda consumers" cargo clippy --locked -p tritium-ai -p tritium-nn -p tritium-cli -p tritium-py -p tritium-salt -p tritium-benches \
    --features tritium-ai/cuda,tritium-nn/cuda,tritium-cli/nccl,tritium-py/cuda,tritium-salt/cuda,tritium-benches/cuda --all-targets -- -D warnings
step "clippy wgpu/rocm consumers" cargo clippy --locked -p tritium-cli -p tritium-benches \
    --features tritium-cli/wgpu,tritium-cli/rocm,tritium-benches/wgpu,tritium-benches/rocm --all-targets -- -D warnings
step "clippy serve" cargo clippy --locked -p tritium-serve --features cuda,e2e,device-loss-qualification --all-targets -- -D warnings
unset TRITIUM_CHECK_ONLY
step "promote.sh tests" timeout 120 python3 -m pytest -q -p no:cacheprovider tools/tests/test_promote.py
echo "green gate: ok (${SECONDS}s)"
