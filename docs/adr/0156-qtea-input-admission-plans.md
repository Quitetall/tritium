# Bind borrowed QTEA inputs before fitting and plan wire bytes without encoding

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0154–0155;
no human acceptance, catalog activation, empirical qualification or model run.

Make native QTEA input planning a real checked module interface rather than
duplicating shape/recipe/source validation and hashing in a frontier adapter.
Expose an immutable borrowed `TensorFitPlan`: exact weights, source-bound full
InputGram, recipe, geometry, conservative fitting bound and computed input
fingerprints. Existing `TensorFit::fit` delegates through that plan so the new
seam is also the production path, not an uncalled metadata scaffold.

## Contract

- Validate geometry/config/source and the caller fitting cap before scans or
  allocation. Refuse nonfinite weights and nonfinite/asymmetric/negative/dead-row
  inconsistent f32 Gram inputs with the existing error classes. Planning does
  not factor a Gram or assert SPD/conditioning, and may therefore succeed before
  an actual fit later refuses a pivot. No adaptive retry or fallback is added.
- Compute actual original f32 weight bits/geometry identity, canonical full Gram
  identity and the existing numerical recipe identity once. Keep valid-result
  digests and f32 fitting/reduction order unchanged. Bind them and source identity
  into a new domain-separated numerical-input plan digest; do not confuse this
  with original checkpoint/BF16 bytes, a model-owner/name identity, a serialized
  QTEA file checksum or the frontier complete-file ContentId.
- The plan borrows inputs immutably for its lifetime. Its fields are private;
  fitting consumes it and uses those exact sources and cached identities. Caller
  source mutation must be prevented by Rust borrowing, not a caller-provided
  identity assertion. Diagnostics summarize geometry/identities, not weight/Gram
  payloads. No new input array or dense matrix is allocated by planning.
- Reuse the same preflight from the legacy fit entrypoint. Preserve valid-input
  numerical behavior and refusal before returning/writing output. Conditioning,
  group fitting and numerical overflow remain actual execution checks; a plan is
  not a completed fit or successful artifact.
- Expose the format owner's existing checked metadata-to-byte-ledger calculation
  without constructing an encoded tensor. Plan receiver caps and required column
  validation bytes before fitting/export; no duplicated wire-size formulas in
  the solver layer. Optional caller-owned inputs/fit results and actual encoded
  capacity/handle/allocator/physical peaks remain distinct.

## Frontier consequence, not activation

The next admitted QTEA adapter can wrap this numerical plan with source model,
tensor owner/name/index and original storage provenance, then bind its exact
input ID to the existing portable stage request and caller-owned machine/evidence
resource estimate. Those wrappers must not substitute a grouped S2KF or diagonal
for a full observed Gram or fabricate hardware/custody evidence. Writing occurs
only after complete admission and actual fitting/export checks.

This proposal does not introduce an alternate experimental solver ID to bypass
the unavailable builtin. Keep current registry/catalog behavior unchanged until
the complete adapter/writer/capture and separately executed conformance work is
done. Certified profiles and all model/release obligations remain independent.

## Verification and rollback

Exercise both direct fit and plan→fit against the pinned full-driver corpus,
preserving exact semantic/digest/encoded bytes, including actual pivots/dead
channels. Change weights/Gram/source/recipe and verify the plan identity changes.
Check early budget/error refusal and instrument zero planning heap requests;
byte plans must equal actual encoded ledgers for tails/residual fractions.
Test lifetime protection with a compile-fail example and safe diagnostic output.
These are component conformance observations, not physical/model/SOTA receipts.

Rollback restores the original fit entrypoint implementation and removes additive
planning methods. No wire schema, existing input identity, recipe, recovery format,
frozen threshold/token/spend policy or already stored QTEA payload is migrated.
