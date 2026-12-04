# ADR0080 — Inspect original migration requirements before creating output

Status: PROPOSED (2026-10-13). Extends ADR0044's one-way importer and ADR0079's
common typed serving path; does not admit a model or change release gates.

Expose read-only logical spool planning through the existing strict SALT reader,
count remapper, PerTilePlan and shared encoder sizing code. Reuse it for actual
staging rather than duplicating codec/index arithmetic in a CLI estimator.
Inspection validates metadata/count geometry and logical caps, but does not prove
target scale-bit representability, encode/publish bytes, authenticate official
weights or grant runtime/quality/physical-memory authority. Those obligations
remain in actual import, terminal source guards, replay and independent gates.

Add --inspect-only to the existing migrate salt-v2-bundle command. It requires
no output/spool/run-id and rejects them when supplied, retaining source/profile/
codec/group/cap controls and the same descriptor/HF/preserved/strict profile
checks. Qwen inventory is compared against the owning public language/MTP schema
before a real import can create a spool. Generic existing import fixtures remain
generic and report architecture coverage unknown. Reports explicitly preserve
original complete_model/official-source flags and state that scale proof, total
physical RSS/VRAM and container overhead are not covered.

An import uses the same planner before creating its spool, so an oversized late
matrix cannot first write many gigabytes. This is logical payload admission,
not filesystem free-space, full package receiving/manifest limits or power-loss
qualification. Existing no-clobber publication, source guard, exact scale/trit
checks and imported provenance are unchanged. No fitting, old-artifact deletion,
automatic cap expansion or public model activation is authorized.

Verify actual CLI inspection leaves output/spool absent, matches completed import
payload sizes, preserves exact existing migrations, rejects malformed inventory
and too-small caps, and never claims import success. Run read-only inspection on
the preserved real bundle before choosing any large write or GPU load.

## Developer checkpoint — 2026-10-13

Code d37821989c954c4c603fb755eaf29fcf9638a5c9 is published with normal hooks.
Frozen verifier cd4b05a9aa524e3c95a5b60b6c7e2187 finished exit0 at23:18:04Z:
1348 tests passed, zero failed and five preexisting manual tests ignored.
Actual original CLI inspection/import cases preserve exact migrations and test
that logical planning does not replace target scale-bit proof. Nine source
files match frozen/commit-tree hashes. Full normal pre-push passed; publication
7366508c799345b69d2e51962616d9a1 finished exit0 at23:21:54Z with exact remote
verification.

Real preserved compact inspection and an optimized replay both finished exit0
and produced identical reports:506 matrices/360 preserved tensors match the
Qwen language/MTP schema; raw planned spool7573756086 bytes. The largest tensor
needs3736766720 logical trits, exceeding CLI defaults. No output/spool, scale
representability, GPU load or qualification follows from inspection. Candidate
remains PROPOSED; [checkpoint](../checkpoints/import-inspection-20261013.md)
records source identities, terminal custody, receiving-limit caveat and all
remaining public-release work.
