# Owner-paged CPU P/V runtime controller and recorded handle commit

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0140–0147;
not objective/graph/source custody, physical-memory, quality or release acceptance.

Bind seek-backed native P/V state to actual current CPU packed handles through
the common owner visitor. Require exact names/order/codes/scales/geometry, stage
budget-admitted snapshots and return no driver after late source/binding refusal.
Retain immutable packed model handles under their existing budget, not all decoded
optimizer owners. Old graph Arcs continue to pin old versions and admission.

Stage recorded numerical updates through the existing paged TNPJ transaction,
snapshotting one new packed owner alongside each candidate. Return an opaque
single-use update through the original-parent source scope; only then commit the
existing journal transaction and return a complete next driver/handle cohort.
Pin a distinct opaque cohort token per generation, refusing another driver/fork
before append. Old driver/checkpoint/handles remain an unchanged recovery snapshot;
switch to the returned driver explicitly. No fallible allocation after append
commit, no second optimizer/projector/journal and no partial owner exposure.

Factor owner reduction from the shared ordered f64 consumer accumulator, reused
by resident and paged paths. Packed Matmul/Embed VJP stays the same backend code;
narrow unweighted adjoints once per owner, apply window weight only in the common
updater, and preserve tied/repeated/empty uses. Paged consumer scratch is separately
capped at12(S+A)+4cols for one owner, alongside numerical/source/packed budgets.
Late per-owner input/adjoint/snapshot failure may leave private spools but cannot
advance live recording/current state; append failure/unwind preserves existing
writer poisoning and releases staged new handles. Inputs/external graphs/metadata/
allocator/OS caches and physical RSS/VRAM remain outside these logical caps.

Test actual packed forward/Matmul/Embed gradients, resident numerical/checkpoint/
journal parity across laws/codecs/bases/allocations, changing codes and old graph
stability, empty/pruned owners, binding/cohort/version/budget/input/I/O/unwind
refusals, resource drops and file-backed owner-bounded heap behavior. Python/live
recovery/publication integration, within-owner/packed/GPU state, raw disk/I/O costs
and empirical release gates remain work. Rollback removes adapters without
rewriting checkpoints, artifacts, receipts or frozen release conditions.
