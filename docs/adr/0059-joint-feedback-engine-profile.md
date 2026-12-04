# ADR 0059 — Joint feedback in the typed quantization engine

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no profile freeze or public activation recorded.
- Implements accepted ADR0044 D5/D11; extends candidates ADR0056–0058.

## Decision candidate

Add `JointFeedbackGroups` to the Rust-owned direct-fit vocabulary. It combines
the existing joint row-group fitter with the existing validated sequential
inverse-Hessian Schur feedback engine, not another fitting pipeline. Each level
starts from original weights. Group order is contiguous input-axis order,
including a ragged final group. The declared basis transforms both source and
Gram before fitting. The joint objective uses each original Gram principal
block; feedback uses the inverse of the full Gram plus `damp * max(mean(diag),
1e-12) I`. Invalid factorization is an error, never identity fallback.

Working precision is explicit: `F32Accum64` (default vocabulary value) rounds
working values and fitted reconstructions to f32, subtracts residuals in f32,
accumulates group corrections in f64 and subtracts their f32-rounded value from
f32 working values. `F64` preserves the existing feedback oracle arithmetic.
Both profiles invoke the existing **f32-input** joint fitter: F64 feedback does
not imply an f64 joint solver. The f64 working block is narrowed explicitly at
that fitter seam, and overflow is rejected. Stored scales retain their declared
F16/F32 rounding, and their actual fitted reconstruction drives propagation.
The reference state retains widened f32 values in f64 buffers; the precision
selection is arithmetic, not a promise to halve memory or bound process RSS.

Decay/ramp reuse `FeedbackDecay`; unit decay retains the existing f64 feedback
bit pattern, zero decay still validates the metric. Refits retain precision and
decay, validate all updates before mutation, and reject nonfinite results.
Closed-form ladder and joint adapters share an internal level-fitter interface
parameterized by the actual layout/law. Existing ladder and independent joint
profiles preserve their arithmetic, golden values and rejection behavior.

The model engine records the actual new profile in existing typed direct-fit
observations, seals the fitting log, verifies the `.trit` package/log binding and
publishes through existing sinks. No parallel receipt or release verdict is added.
JSON projections are derived from Rust; older enum variants remain unchanged.
The candidate Rust `QuantAction::Fit.plan` becomes `Box<DirectFitPlan>` to avoid
making every dense action carry the growing fitter-profile payload inline.
Rust builders migrate with `Box::new(plan)`; derived JSON payload shape and
identities do not change for older requests. This is a source-level candidate
interface change, not a frozen-profile compatibility promise.

## Verification and remaining scope

Check explicit F64 against the unchanged legacy entrypoint bit-for-bit; fixed
analytic F32 feedback/refit cases and finite-overflow rejection; decay-zero joint
parity with independent fits at zero damping; nonzero correlated feedback changes
later groups; ragged groups, F16/F32 scales, basis rotation, directly fitted levels,
record/replay and complete model-package binding. Run canonical software gates.

These are software checks, not official Qwen quality/performance or SOTA proof.
The shipping ladder's per-column/in-loop-scale-refit loop remains separate until
its strict bit-exact parity gate is met. Full f64 joint fitting, unified calibration
taps/allocator, production adapters, full RSS/streaming/GPU/out-of-core/refinement,
all projections/profile freeze/migration, official language+MTP empirical gates,
physical backends/browser, serving/security/RC/zoo/community, independent clearance
and human public activation remain. No law/group/plane cap or release gate changes.
Rollback removes only this additive candidate profile, not immutable artifacts.
