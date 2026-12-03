# ADR 0055 — Production fitting kernel ownership

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no owner acceptance/profile freeze is recorded here.
- Implements accepted ADR0044 D3/D11 and plan0055 P3; does not change its gates.

## Context

The shipping activation-aware fitter lives in NN alongside calibration collection
and depends on training for ladder rounding/rotation. The quantize crate already
owns the f64 BlockLDL/reference feedback implementation and joint fitter. Training
and NN already use quantize as a test dependency; sharing the fitter makes those
normal dependencies without introducing a quantize-to-training cycle. Precision is a real semantic constraint:
the shipping path keeps working weights/reconstruction in f32 and factorization/
corrections/search metrics in f64. Calling the all-f64 reference is not a bit-exact
replacement. A precision change still requires recorded model-quality A/B.

## Candidate implementation

Move the actual shipping activation-aware numerical implementation to
`tritium-quantize::engine`, including its config/refit types, damping/inverse-
Cholesky, deterministic feedback, group refit, discrete search and reconstruction.
NN keeps calibration taps and source-compatible reexports; it must not keep a
second numerical fitter or reverse dependency. Rust nominal type ownership moves
to quantize; source construction/calls through old NN paths remain available.
These types currently have no shared serialized wire schema. Reexports are a
migration adapter, not a claim that legacy entrypoints are already deleted.

The ladder grid/rounding/group fit has one implementation in quantize and training
reuses it. Exact quarter-octave constants, tie-breaking, operation order and
balanced-ternary digits must stay unchanged. Canonical f32 Hadamard belongs in
the existing core basis module, with training's public helper reexport retained.
Its power-of-two input/panic contract and numerical outputs require exact checks
against the pre-move implementation, not only comparisons between two callers of
the same newly shared implementation. The group tail rule remains explicit.

The extended portability checks also exposed a pre-existing core optional-serde
dependency that enabled std. Use the existing workspace no-std serde dependency
for core derives, preserving all three legacy format tokens and public feature
names. The canonical gate checks bare-metal serde with and without alloc; host
roundtrip tests check unchanged tokens. This repairs the advertised compile
contract, not physical MCU qualification or a wire-format change.

Capture fixed scale-bit/trit fixtures on externally pinned source e7bc4f9f before
moving math. Test the candidate against those unchanged outputs, original
production fitting/search/decay/refit tests, training ladder/device parity and
core basis vectors. Structural moves and regression tests are not quality, speed,
physical-byte, memory, SOTA or release qualification. Existing freezes/tolerances,
candidate identity preimages and artifacts are unchanged.

## Boundaries and remaining work

This is production ownership consolidation toward the full engine, not completion
of `Engine::run(QuantPlan,WeightSource,TensorSink,Evidence)`. The new typed plan,
pluggable SALT/QTEA/ExTernD/TWLA profiles, calibration, direct-fit allocator, joint
and ladder fitter selection, validated common feedback interface, source/sink
streaming, GPU/out-of-core/refinement, `.trit` writing and thin surfaces remain.
The f64 reference stays explicit until the unified precision-aware engine can
preserve each profile's semantics. No default switches to f64.

Legacy conditional group/tail rotation is not automatically the admitted typed
`Basis::Hadamard { block }`, which requires a block dividing the entire input
axis. This move grants no new law/group/basis/backend admission and does not
pretend ragged legacy fits are canonical typed `.trit` tensors. Exact migration
and any required basis-profile amendment remain separate gates.
Legacy optional-None/fallback and valid-input numerical semantics must be retained;
complete typed input/resource validation belongs to the eventual plan admission.

No campaign, model download, cloud fit, model payload migration or public release
is authorized by this draft. All independent empirical/human gates remain open.

## Migration and rollback

Existing NN/training callers delegate to the sole relocated kernels. No immutable
receipt or artifact is rewritten. If exact regression checks fail, repair the
move or revert the candidate before publication; do not update goldens or weaken
gates. Rollback restores original ownership and removes candidate reexports.
Legacy API deletion occurs only through ADR0044's measured migration/deletion
sequence, not because the numerical implementation moved.
