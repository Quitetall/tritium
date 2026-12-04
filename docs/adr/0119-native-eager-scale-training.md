# Native eager scale training through Torch graphs and Rust atomic state

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0109,
ADR0112 and ADR0118; not full native refinement publication or release approval.

Add an explicit CPU eager first-order scale-training factory over a fresh native
model shell, an actual NativeModelConversion, explicit parent level and frozen
Rust NativeRefinementPlan. Reverify the parent's original conversion evidence and
package, bind the complete requested parent tuple and selected canonical owners,
decode exact reference parents under explicit state/transfer caps, then use the
existing atomic NativeCpuScaleSession. No Python fitter or dense selected master.
The common session still owns decoded ternary reference state; do not claim
production packed/out-of-core training memory. Native refine/export remains
unavailable until replay/evidence and complete child publication exist.

Owner choice: each run selects exactly one parent quality level and targets its
own complete immutable child package. Never implicitly refine every parent level
or modify the parent package in place. The explicit level is part of plan and
checkpoint identity; resuming it against another level must fail. This bridge
implements selected-level training, not that future child publisher.

Torch owns graphs/losses and f64 accumulation into one private owner gradient leaf
mirroring actual stored scales. This leaf is a gradient transport buffer, not an
ordinary optimizer Parameter: only the Rust trainer may update deployed scales.
Native Matmul/Embed custom backward calls actual packed scale VJPs; Matmul also
propagates input adjoints. Capture immutable forward handles and saved activation/
index tensors, not mutable module handles or dense weights. Guard leaf versions,
owner topology and training revision; refuse stale backward/step, external leaf
updates, higher-order training, autocast and unqualified devices/dtypes before
record/update. Existing input-only higher-order and inference defaults unchanged.
Use standard Torch f64 owner-gradient accumulation order, not a claim of the
separate ordered-consumer replay profile or cross-runtime reproducibility.

Require explicit logical saved-input and output/workspace caps before copies.
The saved-input budget is lifetime-bound to graph contexts; snapshot payload
admission follows retained versions. Caller Torch graphs/conversions/allocator
capacity/process memory remain separate. A step requires the next declared window
identity and at least one owner gradient; unused selected owners get explicit zero
gradients under the common recipe. Failure keeps Rust state/handles and gradients
for retry. Current frames/gradient leaves are refreshed lazily by authoritative
Rust revision, avoiding fallible Python handle publication after Rust commit.

Keep the private training shell independent of source tensors, including derived
nonpersistent buffers. Freeze preserved state and detect topology/state-version
changes. Closing stages current inference handles before detaching training and
marks the result unpublished; never relabel the parent artifact as trained output.
Checkpoint/resume preserves the native TNSR contract; objective/data/teacher
identities are declarations, not callback authentication or quality proof.

Test installed-wheel real Rust/Torch backward, tied/repeated Linear/Embedding,
actual loss/update/restart, graph/leaf lifetime and stale refusal, byte refusal
before copies, failed-step retry and source/preserved restoration. GPU/distributed,
compile/vmap/JVP, code/PV updates, authenticated replay, full child publication,
physical memory/performance/model quality and independent gates remain open.
Rollback removes the additive training path without changing old inference,
checkpoints, parent artifacts or quality contracts.
