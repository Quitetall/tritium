# Eager Python native P/V training and typed publication

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0119,
ADR0131–0135; not high-level teacher/data refinement or release qualification.

Add distinct native_pv_training / NativePvTrainer and Rust NativePvTraining
interfaces. Preserve ScaleOnly factory/class admission and behavior. PyTorch owns
first-order eager CPU graphs/losses, while the existing NativeCpuPvSession owns
all hard values, moments, atomic versions and P/V updates. Do not create another
Python optimizer/fitter or turn an alternating request into scale-only recovery.

Reuse the existing graph/controller guards and immutable packed forward/input
adjoint path. For P/V, one private f64 transport leaf per owner has actual stored
scales followed by zero placeholders for present stored-weight coordinates.
Its values never enter deployed forward arithmetic. It is not a latent/dense
weight master or torch.optim Parameter. Backward uses the real packed stored-scale
and present-weight VJPs in original consumer coordinates, concatenated in that
order. Tied/repeated uses accumulate through Torch in f64; Rust narrows once per
owner and applies the window weight once. This is not per-trit differentiation
or the separately ordered Rust consumer-reduction replay profile.

Admit the complete transport leaf/output plus row/index scratch before copies;
extend saved-input graph-lifetime reservations by the combined coordinate count.
Check gradient shapes/dtypes/finite narrowing, aggregate transfer/update workspace,
exact revision/window/owners and complete schedule before commit. Keep topology,
preserved-state, leaf-version and immutable-forward-handle guards; reject stale,
failed, higher-order, autocast, compile/vmap and unsupported device/dtype paths.
Frames refresh lazily from authoritative Rust revision, with no fallible Python
handle publication after the Rust commit. Closing pins current hard inference
handles and marks the shell unpublished, never relabels its parent artifact.

Bind actual conversion/refined parent bytes and exact selected level/owner tuple
through the P/V parent decoder. Unrecorded raw TNPV checkpoint restart is explicit;
materialize checkpoint-current packed roots under the snapshot budget before
strict current-state binding. This reference bridge may need two packed payload
sets during that restart; it is not production paged/GPU memory evidence.

Fresh recording uses the existing TNPJ writer and actual common P/V transaction.
Full-schedule publication replays exact gradients from the actual original parent,
then calls the existing typed P/V child publisher and returns the distinct
NativeModelRefinement with alternating-pv recipe and unqualified flags. Share
request/path/limit admission with scale publication, never reseal old artifacts
or reinterpret scale journals/receipts. Refuse failed/sealed/incomplete or
checkpoint-origin recording and path overlap/no-clobber violations. Flush is not
fsync, objective authentication or independent quality acceptance.

Durable P/V resume bundles/save_resume and public high-level teacher/data refine
remain explicitly unavailable until their actual common contracts are integrated;
never accept a scale bundle for P/V. Keep ScaleOnly facade guard. Verify an
installed clean-commit wheel with real Torch/HF backward, code changes, exact
restart and journal/child replay, standalone export/reload, aliases/preserved
state, budget refusal/retry, stale/failed graphs and malformed/mixed profiles.
GPU/distributed/physical memory/quality/security/second-machine and human release
gates remain open. Rollback removes these additive interfaces without rewriting
prior packages, checkpoints, evidence, legacy behavior or frozen gates.
