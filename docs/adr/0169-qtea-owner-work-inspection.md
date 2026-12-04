# Inspect actual QTEA owner work before selecting its admission

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0167
and ADR0168; not campaign execution, qualification or human release acceptance.

Expose QteaModelBuilder::inspect_owner as a bounded, non-fitting callback over
the existing borrowed QteaTensorWorkPlan. It reads and verifies actual observed
original bytes, widens one matrix and prepares its explicit calibrated/native
curvature using the same private preparation implementation as fit_owner. Return
caller-owned planning data, including exact work identity and logical bounds,
without exposing a second numerical planner or a deserializable admission token.
Inspection never accesses the spool, inserts a fitted owner, or invokes the native
fitter. The callback only borrows the plan and cannot consume it to fit.

Inspection errors do not poison the cohort because no fit/publication state was
changed. Existing fit failures still poison it. Unknown/vector/already-fitted
owners, changed source bytes, wrong native source binding, unsupported calibrated
metrics and input/numerical/work caps retain the execution path's refusals.
Inspection is not SPD validation, fit success, aggregate spool availability,
machine admission, measured RSS, source authentication or capture provenance.

An inspected plan is not an execution reservation or snapshot: fit_owner rereads
the observed source, reconstructs actual work, checks remaining spool space and
requires the caller's opaque selected admission and separately expected plan ID
through the unchanged admission gate. Changed numerical inputs must not reuse an
old selected request. Do not cache widened original matrices between inspection
and execution or silently substitute identity curvature for embedding gathers.

This is the shared prerequisite for CLI/Python inspect-then-run orchestration,
not those frontends themselves. File request/curvature transport and any new
campaign schema remain follow-up contracts. Verify zero spool operations and no
fit/owner mutation, exact inspection/execution identity continuity, source and
curvature substitution refusal, and unchanged complete standard/hybrid outputs.
Rollback removes only the additive inspection interface; existing work IDs,
package grammar, fitting, publication and release gates remain unchanged.
