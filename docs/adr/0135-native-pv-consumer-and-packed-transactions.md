# Native P/V consumer reduction and atomic packed transactions

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0115,
ADR0118, ADR0129–0130 and ADR0133–0134; not Python or release qualification.

Use one private native consumer reducer for scale-only and alternating P/V.
Preserve NativeScaleContribution and expose NativePvContribution as its explicit
profile alias: both describe original-coordinate Matmul/Embed inputs/cotangents,
not per-plane gradients or an authenticated complete graph. Reuse shape/index/
finite preflight and deterministic occurrence-order f64 accumulation, narrowing
once per owner. Scale-only arithmetic and admission remain unchanged. P/V reduces
both actual stored scales and present stored-weight coordinates, including zero
trits and excluding pruned tiles; never build a full pruned dense master.

Let G=sum(stored scales + present weights), M=max(per-owner combined count),
C=max(columns), L=the existing common numerical update workspace. Before scanning
inputs or allocating native scratch, require max(4G+8M+4C,4G+L) within the frozen
workspace cap. Reuse one f64 owner buffer and one f32 basis row; retain only f32
owner adjoints through the update. Metadata/allocator capacity, caller inputs,
external graphs and separately budgeted packed versions remain excluded. This
also reproduces the old scale-only formula exactly with G=S and L=16S. Existing
direct-step ledgers, checkpoints and optimizer math do not change. Empty owner
use lists mean zero adjoints and still receive the declared optimizer/decay step;
the common engine applies the declared window weight once, not the reducer.

Provide direct and recorded P/V consumer steps through the common optimizer and
TNPJ writer. Add an opt-in native-cpu binding owning common state and the entire
ordered packed handle set. Bind only exact CURRENT state, including codes/scales/
geometry, then privately admit complete packed snapshots. A resumed checkpoint
requires matching current hard handles, not silently rebinding old parent codes.
This is numeric state compatibility, not source/lineage/objective authentication.

Stage all owners' next full snapshots inside the existing borrowed P/V candidate
callback. Only after every snapshot succeeds may the recorded path append/flush
the exact unweighted adjoints and commit all optimizer moments, hard weights,
cursor and handles. Snapshot refusal writes no journal bytes; write/flush failure
or unwind releases staged versions and preserves old numerical/packed state,
while the existing writer poisoning rules apply. Old graphs retain old Arcs and
admission. Generic flush is not fsync or durable recovery. Expose no mutable
session escape. Keep decoded reference state and explicit packed admission;
this is not production GPU/paged state, model-wide graph admission or Python P/V.

Test decoded/packed/direct-gradient parity, all profiles and exact restart/replay,
actual consumer-derived tiny loss and code movement, repeated/tied uses, single
window weighting, empty uses, strict binding, caps before allocation, late-owner
snapshot failure before journal writes, journal failure/unwind rollback and old
graph/version/lease isolation. Preserve frozen scale journal vectors. Python
controller, durable P/V bundles and objective/data/teacher/independent custody
remain next. Rejected alternatives are a separate fitter/reducer per backend or
committing owners/journal before all packed versions exist. Rollback removes only
these additive adapters; never rewrites checkpoints/evidence or weakens gates.
