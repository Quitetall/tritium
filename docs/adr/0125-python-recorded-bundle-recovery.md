# Python recorded bundle save and actual-parent recovery

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0122–0124;
not empirical qualification, objective/source authentication or public activation.

Expose `NativeScaleTrainer.save_resume(directory, limits=...)` over the actual
common TNSB publisher, returning a frozen NativeScaleResumeBundle descriptor.
Expose explicit directory/BlobId/positive bundle limits on descriptor open and
verify. Its admission is byte-consistent-unqualified, never numerical replay or
quality acceptance. Keep original identity, plan and cursor observations in Rust;
reopen actual bytes against that identity on each operation. No checkpoint-sized
buffer needs to remain resident merely to hold the Python descriptor.

`native_scale_training(..., resume=bundle, recording=...)` derives the frozen
request from the bundle when plan is omitted, or rejects a different explicit
plan. Explicit selected level and original NativeModelConversion still required.
Raw checkpoint and recorded bundle are mutually exclusive; recorded continuation
always requires a fresh owned journal directory, never an unrecorded fallback.
Reopen/admit the actual original parent, decode it once, replay through the common
bundle reader/continuation and bind the reproduced state to original packed CPU
roots. Do not construct a throwaway optimizer or duplicate decoded parent merely
to reach a cursor. Count the retained bundle checkpoint in decoded-parent working
admission. Admit declared complete-journal/replay limits before writing history.

Creation/replay/binding failure drops native files/state before removing only its
owned new journal, then Python removes only its unique temporary directory.
Never overwrite the bundle, original parent or old journal. New work cannot be
under the parent or saved bundle. Saving must be outside parent and owned work;
immutable bundle survives trainer close/destruction. Save works only while the
recording writer is live; closed/failed/sealed states are not silently restarted.
Publication after resumed completion uses unchanged actual-parent numerical
replay and immutable child publisher. Validation remains unqualified observation.

Save checks the existing private graph/preserved-state/backward-failure guards.
It captures only committed Rust scale/moment/cursor/history state. Pending
gradients/autograd graphs, RNG, optimizer/data-loader state and arbitrary Python
nonpersistent buffers are not serialized. Recompute any pending window; exact
remaining trajectory requires the same inputs/backward results. This is not a
general arbitrary-PyTorch training checkpoint or authenticated objective replay.

Prepare fallible metadata before publication where needed; a committed bundle is
not relabeled failed because of a later reopen/serialization step. Keep explicit
postcommit sync/cleanup warnings. Each save copies the full prefix with the
common byte ceilings; no automatic cadence, pruning or compressed-storage claim.

Test installed clean-commit wheel: real loss/backward, save/close/delete-old-work,
open/recover from actual parent, continue and publish/load. Require exact checkpoint,
journal and outputs versus uninterrupted runs, multiple owners/tied consumers,
f16/bf16/f32, compact/full levels and a tiny HF language model. Exercise zero/end
cursors, wrong plans/levels/parents/IDs, modified bundle bytes, tight caps,
no-clobber/overlap, failed-state refusal, owned cleanup and unchanged unrecorded
resume behavior. Keep public refine orchestration, refined-parent chaining,
objective/data/teacher custody, native code/PV and independent release gates open.
Rollback removes additive Python adapters, never rewrites saved bytes/history.
