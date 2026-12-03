# Python recorded scale training and explicit unqualified native child results

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0119–0121;
not algorithm/model/physical/security qualification or public release activation.

Keep Torch graphs and Rust updates/journaling/replay/publication. Opt-in recording
uses an owned temporary directory under an explicit work directory and a new
exclusive journal file. Admit exact journal/work caps before creating that file.
Recorded steps use the common packed CPU transaction; never fall back to an
unrecorded step after a writer failure/seal. Finish only a complete zero-origin
journal, retain it for retry after publication refusal, and clean only owned
temporary work when the trainer closes. Partial-journal continuation is separate;
existing unrecorded checkpoint/resume stays unchanged.

The trainer's explicit publication method validates its private graph/preserved
state, reopens the original native conversion, independently replays the actual
journal from original parents under declared bounds, then invokes the common
immutable child publisher. Validation losses/machine labels remain observations,
not callback authentication. A successful publication returns a distinct
NativeModelRefinement; do not relabel it NativeModelConversion or modify the
existing completed-conversion gate. Keep the live training shell unpublished;
load the returned artifact to obtain the frozen child model.

Standalone child loading must not require retaining the full parent model merely
to infer. Add a Rust-owned record-consistency view over actual child metadata,
the unchanged native lifecycle, replay observation and exact companions. It
checks Refined ancestry/request/root/inventory/cursors/IDs, but cannot establish
unchanged parent state or numerical replay without original parent bytes. Expose
that admission as record-consistent and unqualified, never parent-verified,
objective-authenticated or quality-qualified. A separate parent-backed verifier
replays the actual journal and also binds encoded replayed owner state to actual
child blobs; matching checkpoint IDs alone are insufficient.

Factor native event folding so standalone and original-parent views use the same
strict lifecycle rules. Add a replay-with-state return adapter to the existing
common replayer, without another optimizer or coefficient clone. Parent-backed
verification consumes decoded originals once; separate bounds admit reference
state, encoded owner/checkpoint transfer and replay workspace. These are logical
payload limits, not aggregate RSS, production packed/out-of-core training or
independent empirical acceptance.

Reopen/verify/export child results with exact package/log/checkpoint/journal
identities and byte ceilings. Export copies the original log without resealing,
uses common no-clobber companion publication, and checks exact original PackageId
before commit. No fallible caller reopen/metadata extraction may turn successful
publication into failure. Frozen level execution reuses the existing packed
loader after distinct result admission. The current executable v2 Torch catalog
is level-independent (graph/config/coverage/state, not a per-level map), so keep
it byte-for-byte unchanged rather than inventing a catalog rewrite. Future
level-bound catalogs need their own explicit ancestry-aware interpretation.

Test installed-wheel real loss/backward/record/publish/export/reopen/load on tied
modules and a tiny tied HF language model, including multiple selected owners,
preserved state, exact output/token parity, parent removal for standalone loading,
corrupt/swapped companions/records, forged checkpoint-owner bindings, caps before
copies, no-clobber, failed-step retry/poisoning and owned scratch cleanup. Existing
legacy/refinement/inference defaults must remain unchanged. Native public refine
orchestration, resumable journal recovery, objective/data custody, native code/PV,
GPU/distributed/browser/model and independent release gates remain required.
Rollback removes additive adapters, never rewrites old checkpoints/history.
