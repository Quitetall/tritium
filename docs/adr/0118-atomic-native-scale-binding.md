# Atomic native scale candidates and packed owner binding

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0109,
ADR0114 and ADR0117; not Python training, publication or release qualification.

Split the existing common scale step into unchanged candidate computation and
infallible commit. Expose a borrowed, nonescaping candidate view to one staging
callback after every numeric check, before any scale/moment/cursor mutation.
Callback error or unwinding preserves the old common state. Preserve caller
staging error types; arbitrary callback external effects are not transactional.
Direct steps use the same implementation with an infallible empty stager. No
coefficient/master clone, optimizer equation, recipe or checkpoint change.

Provide an opt-in native-cpu training adapter (not a dependency of the inference
CPU crate). It owns the common session and complete ordered named handle set.
Bind actual packed values/geometry/codes against the common state's selected
owners, privately pin exact initial scale snapshots, and reject mismatches before
exposing the binding. This numeric comparison is not model/source authentication.
Initial snapshots use the common state's current scales, allowing checkpoint
resume over original code roots; resulting versions must exactly match state.
This does not authenticate the original input handles' scale lineage.
Stage every owner's next CPU snapshot into a private vector; on any late failure
drop all staged handles/reservations and keep state/cursor/current handles. Only
after staging succeeds commit the common state and replace the complete handle
set under the same exclusive borrow. Old graph Arcs retain old versions. Reuse
the consumer reducer with actual packed adjoints, not another gradient/fitter.
Require explicit snapshot payload admission; existing logical workspace ledgers
do not claim complete callback/graph/process memory admission. The adapter still
owns decoded reference state, not production packed/out-of-core optimizer state.

Safe DeviceBuffer wrappers can change the object returned by as_any. Record the
actual original backend-root address as a process-local nonpersistent guard and
reject a changed root before lookup/output mutation, including chained snapshots.
Do not dereference stored addresses or treat them as model/source identities.
Keep original handle/lease ownership; no unsafe self-referential storage. Add
exact packed-vs-view comparison for binding, including actual scale bits, and
preserve valid existing handles/capability reports. Test the switching-wrapper
failure before fixing it rather than assuming Arc alone pins forwarded roots.

Verify numeric/error parity with direct steps, staged-error/unwind rollback,
late-owner budget failure and reservation release, exact continuation, repeated
tied consumers, actual packed loss, immutable old graphs and coefficient-size-
independent allocation. Python graph capture, native code/PV updates, authenticated
objective replay/evidence and complete immutable single-level child publication
remain required. Rollback removes additive staging/binding APIs without rewriting
prior states, checkpoints, artifacts or quality gates.
