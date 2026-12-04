# ADR0073 — Explicit opt-in device-f32 SwiGLU region

Status: PROPOSED (implementation candidate, 2026-10-12).
Plan0055 residency prerequisite, not whole-graph or quality qualification.

The typed MLP currently transfers activations around three independent matrix
calls and executes SiLU on the host. This proposal retains the region on device
behind one portable port, with explicit numerical opt-in because device expf
cannot promise host-bit-identical arithmetic. It is a prerequisite for the final
shared resident executor, not a substitute for that architecture.

Add optional `TernaryBackend::try_tensor_swiglu(TensorSwiGlu) -> Result<bool>`.
False means unsupported/not enabled and must not mutate caller output. True
means actual execution; allocation, ownership, shape and device failures are
errors, not silent fallback. Weights use the existing shared tensor handles.
The NN SwiGLU layer dispatches only when all three projections are typed tensors,
without a CUDA import or backend downcast. Legacy and unsupported paths retain
their current arithmetic. NN stages output so failure does not publish it.

CUDA provides explicit consumed-builder opt-in `with_device_swiglu()`, disabled
by default. The enabled backend identity carries `:swiglu-device-f32`, so upload/
run fingerprints distinguish the numerical mode. Configure before loading.
The device computes `z / (1 + expf(-z)) * up`; host exp and device expf need not
be bit-identical. No default rounding change or weakened exact matrix/basis
gate. Fixture tolerance checks are bounded observations, not universal quality
claims. Full model quality/performance/reproduction gates must clear any default
activation policy separately; this candidate does not approve that change.

Keep input, rotated input, gate, up and output on CUDA for all three projections,
including each tensor's own basis; reuse the existing packed matrix kernels and
dense forward kernel. Upload one activation region and download only final
output. A single mutex-protected geometry-keyed workspace retains bounded
scratch, no weights, and is replaced transactionally on shape changes. Caller
output is committed after successful staged readback. Workspace/driver/allocator
bytes remain outside the weight-only upload budget and need full-model admission.

Verify actual NN dispatch/fallback/error/output transactionality using a test
adapter, then physical CUDA parity against ordinary shared tensor operations
over dense/additive/rotated/compact/mixed weights and multiple batches. Test
foreign ownership, invalid geometry, empty batches and repeated calls. No
missing-GPU self-skip, fake resident executor or copied arithmetic test oracle.
Keep frozen matrix/basis tests unchanged. Rollback removes the optional region;
defaults already remain on the original host SwiGLU path.

## Implementation observation — 2026-10-13

The candidate now reaches the production `SwiGluMlp::forward` via the portable
port. Structural tests exercise dispatch, default fallback, mixed projections,
invalid buffers and injected partial-write failures. Physical RTX 4090 tests
exercise dense and native additive weights, all four admitted laws, D2/B3/S34,
Uniform/PerTile allocation, distinct projection bases, pruning, mixed weights,
empty and repeated batches and geometry changes. Three physical tests passed,
including 608 paired NN forward comparisons with absolute/relative tolerance
1e-4. These are toy-fixture developer observations, not a release receipt.

A first anti-zero check failed on a near-cancelling rotated fixture: host final
output was 2.0372681e-10 and device output zero. Reproducing one row and changing
only down to expose hidden lanes produced approximately 0.008 on both paths,
with tiny rounding differences. The retained regression requires hidden-lane
agreement within 1e-7 and cancellation outputs/difference below 1e-8. The general
zero-output guard now applies only above its declared absolute tolerance. No
matrix/basis gate, production kernel arithmetic or default numerical policy was
relaxed. Failure and diagnosis logs are retained separately from successful runs.

This remains PROPOSED. Whole-graph residency, capacity admission, optimized
throughput, flagship quality, all-backend portability and independent release
qualification are still owed. Promotion of this mode to a default is not approved.

The expanded NN suite also exposed pre-ADR0071 assumptions in `tensor_loading`:
it equated allowing emulation with requiring Emulated receipts, and expected
native-only additive CUDA loading to fail. The default CUDA backend now has the
verified packed native adapter. The test now requires Native receipts and
native-only admission, verifies that dropping the loaded model releases its
budget, and retains its original numerical comparison. The single affected
physical test passed after correction.

## Frozen-source checkpoint

Code `3c68d3f26ceb75e3f8bc40fe429dc8498148e60b` records the candidate. The
separately executed scoped controller `tritium-device-swiglu-scoped-20261013d`,
invocation `318adeb3cc3e40b69599c605de0bd0e5`, finished at
`2026-10-13T04:18:27Z` with controller/unit exit 0 and no live main process.
107 tests passed, zero failed/ignored. Actual CUDA tests ran with check-only
unset; strict Clippy was explicitly compile-only. All twelve source files
matched their frozen hashes before/after and matched the committed tree.
Normal canonical staged precommit and the normal commit hook passed.

Durable record and remaining full-release tracks:
`/mnt/4tb/artifacts/Tritium/keep/verification/device-swiglu-20261013/README.md`.
This is developer verification, not independent empirical release approval.

Normal full prepush (no bypass) passed pushed-tree formatting, workspace strict
Clippy and every GPU-feature Clippy leg. Publication unit
`tritium-device-swiglu-publish-20261013`, invocation
`8da5637e6ed84e1e88ee9ec1b5f94504`, finished at `2026-10-13T04:21:50Z`
with controller/unit exit 0/MainPID0; independent `ls-remote` confirms code
`3c68d3f26ceb75e3f8bc40fe429dc8498148e60b` on
`feat/release-input-admission`. The owned code worktree is clean. Hosted CI,
quiet-box model runtime/performance and full RC/empirical gates remain unverified.
