# Precision preserving SignedRht metric transforms in direct fitting

Status: **PROPOSED** implementation candidate (2026-10-14). Implements accepted
ADR 0044 D3/D5/D11 and completes the transform prerequisite identified in
candidate ADR 0056. No owner profile freeze or empirical release clearance is
inferred.

Use the common core's single butterfly/sign implementation for both f32
activations/weights and f64 calibration metrics. Narrowing a covariance matrix
to f32 to reuse the activation transform loses information before factorization;
copying SignedRht sign generation into a fitter creates a second semantic source
of truth. Instead, add f64 core transform entrypoints over the same private
implementation and preserve the existing f32 and legacy f64 normalization bits.

For forward basis `B = H D`, direct fitting transforms source rows into that
basis and the metric into `B G B^T`, applying the forward transform to each
matrix row and then each matrix column. Signs use the existing seed/domain and
global coordinate within the input axis, not a restarted counter per block.
Inverse f32 gather semantics remain `D H`. Basis block and scale group remain
independent. Invalid geometry refuses before mutation; transformed nonfinite
values retain the existing explicit direct-fit error behavior.

The typed direct controller may admit SignedRht only after precision-preserving
transforms and numerical/package replay checks pass. Each quality level still
fits the original weights independently. F32Accum64 remains the default; neither
this change nor an f64 metric transform promotes f64 working weights or solver
precision. Existing Identity/Hadamard outputs, scale rounding, seed domains,
schema/wire tags, logical limits, unsupported transports/allocation laws, and
release gates remain unchanged. No new backend conformance, native GPU, memory,
performance, model-quality or SOTA result is granted by CPU fitting tests.

Check f64 perturbations that f32 narrowing would destroy; existing normalization
and f32 goldens; seed/domain/block behavior; signed-diagonal conjugation parity
against the unchanged Hadamard fitting path for ladder, independent joint and
feedback profiles; calibrated row metrics; source immutability; overflow/invalid
geometry; complete `.trit` package and sealed-log replay. Physical and model
qualification remain separate. Rollback restores the candidate SignedRht fit
refusal without rewriting any existing artifacts or evidence. Fitter-specific
sign/transform code and f32 metric narrowing are rejected alternatives.
