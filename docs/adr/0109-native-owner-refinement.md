# Native-owner refinement through the common recovery engine

Status: **PROPOSED implementation candidate**, 2026-10-21. The owner confirmed
one explicit parent level per immutable child on 2026-10-21. That scope choice
is adopted; it is not blanket adoption of the remaining schema/numerical design,
an implemented capability, or release qualification.
Continues ADR0033, accepted ADR0044, ADR0098 and ADR0108.

## Current gap

Source `c3c9d1bd` has native owner conversion, packed CPU shell loading and bounded
transient artifact access/export, but not the native refinement phase. The public
refiner's `_parent_conversion` accepts only legacy ModuleQuantizationResult and
RefinementResult. NativeModelConversion is rejected before refinement.

This is not just a missing dispatch branch:

- A native package can contain several independently fitted levels. The current
  refine signature has no parent-level argument. Refining one level must not
  silently choose a default, take a prefix, or imply that other levels were refined.
- `tritium-train::pv_tuning` already supplies transactional continuous-scale and
  discrete-code updates, blockwise continuation, checkpoints and state identities.
  Its current representation stores f16 scales and one to three planes. Native
  scale law/precision, basis and allocation are separate typed contracts. A
  bf16/f32 parent cannot be silently rounded to this representation.
- The legacy Python hard refinement primitive has its own diagonal-curvature
  scale solve and code sweeps. It is not the same update rule as the Rust
  gradient/Adam proposal and selected-subspace P/V engine. Their existing recipe
  identities must not be treated as interchangeable.
- NativeTernaryWeight's packed adapter is explicitly inference-only: it detaches
  matmul inputs, rejects required input gradients, and has no packed weight/scale
  backward interface. Calling it inside an ordinary optimizer loop would not
  establish differentiable native refinement.
- LevelFit currently distinguishes Direct, ImportedPrefixOf and Imported, not a
  refined child. The conversion evidence fold admits completed PTQ runs, not
  recovery runs. A child cannot acquire ancestry merely by reusing a PTQ label.

## Proposed direction

PyTorch continues to own model graphs, losses and ordinary orchestration. Rust
owns the admitted recovery recipe, exact ternary state, updates, checkpoint
identity, parent-child binding and publication. Use the existing common P/V
implementation; do not add another Python fitter, convert the native parent into
a legacy artifact, keep latent dense selected weights, or create a second native
recovery algorithm to avoid extending the common one.

Keep legacy refinement interfaces, algorithm identities and checkpoints readable
until their replacement passes the declared migration/parity gates. New behavior
is a versioned native recipe, not a silent reinterpretation of legacy hard-PV.

### Parent-level scope — owner confirmed

Native refine requires an explicit parent level and publishes one
separate, complete refined child for that level. Bind parent PackageId, parent
level name and ModelId, exact source/evidence identities, the selected owner set,
recipe and ordered data identities. Repeating for another direct-fit level is a
separate run and child. All required dense-preserved state, alias catalog and
assets accompany that child; unrelated parent levels are not implicitly selected.

The unselected alternative was a declared whole-level-set recipe that refines every level and publishes
one child package. That requires a frozen per-level schedule, independent
acceptance/continuation state and complete set-level failure semantics. It is not
equivalent to selecting one level and retaining the others unchanged.

Owner response: "One explicit level per child (Recommended)." Do not add a default
level or implicitly refine/retain other levels as part of that child. This resolves
the scope prerequisite for defining the distinct native child schema/lifecycle;
the implementation and independent qualification obligations below remain open.

### Exact state, training and evidence

Preserve admitted layout, basis, actual plane allocation and scale bits at
session admission. Extend the common recovery representation/checkpoint contract
where needed; do not silently coerce existing f16 checkpoints or hash domains.
Every newly admitted training combination needs explicit capability and numerical
conformance. Unsupported combinations fail before source mutation or publication;
inference support alone is not a training capability.

Add explicit packed training adapters for the supported owner consumers. Forward,
input VJP and owner/scale/code update contributions must use the same basis and
law semantics as deployment. Tied embedding/head and repeated Linear uses reduce
to one owner update through the existing owner-window/adjoint machinery. Declared
trainable preserved state must not silently enter the selected ternary owner set.
No persistent whole-model dense shadow or undeclared host transfer is permitted.
Block workspace, optimizer state, observed windows and disk checkpoints need
separate byte admission; logical ledgers are not physical RSS receipts.

The Rust schema owns refinement discriminants, recipes and ancestry. Add a distinct
refined-level interpretation and registered recovery lifecycle/view with generated
projections and explicit compatibility rules. Parent evidence is verified as
parent evidence, not resealed from reopened JSON. Only a completed actual recovery
session can produce its corresponding child lifecycle. Original sources, data,
objective, teacher state, selected level, checkpoint and exact child bytes must
remain independently re-verifiable. An unchanged/non-regressing candidate does
not by itself prove quality improvement or satisfy the refined release gate.

Publish through the common pending-file/no-clobber sink and checked streaming
readers from ADR0108. Preserve parent bytes, alias ownership, exact required assets
and original evidence; changed child state has its own identities. Partial or
failed runs never publish as complete children. Keep source/teacher restoration,
disjoint train/validation content, no-overlap work/output paths, interruption and
strict resume semantics at least as strong as the existing workflow.

## Executable integration order

1. With the owner-confirmed single-level scope, define the Rust-owned native refinement
   request, refined-level ancestry and lifecycle registration in tritium-schema
   and tritium-evidence. Generate projections; test rejection of swapped parent,
   level, source, recipe, data, incomplete run and PTQ/refined relabeling. Keep old
   completed-conversion admission unchanged.
2. Extend/adapt tritium-train/pv_tuning to consume exact common additive state,
   preserving precision/law/basis/allocation and existing v1 checkpoint behavior.
   Test admitted f16/bf16/f32 state bits, transactional P/V updates, frozen-code
   scale-only behavior, overflow/caps and interrupted blockwise continuation.
   Do not mark an unimplemented combination supported.
3. Add the packed training/owner-gradient adapter used by PyTorch and the Rust
   recovery driver. Test real Linear and Embedding backward, tied/repeated owner
   use, basis behavior and parameter/buffer restoration. Compare through public
   execution/step interfaces, not a separately implemented numerical fitter.
4. Materialize a complete immutable child through the common typed writer and
   sink. Test exact preserved state/assets, new child identities, unchanged parent,
   corruption, changed source, injected I/O, no-clobber and failed-run cleanup.
   Parent/child replay must distinguish PTQ and refined lineage.
5. Wire public refine/export/load to the new native result and recipe without
   bridging through ModuleQuantizationResult or changing the legacy route. Require
   explicit level selection under the chosen scope contract. Test source-bound
   teacher and ordered datasets, disjoint validation, restart equivalence, changed
   input refusal and portable standalone export/reload after parent-directory
   removal where the admitted child contract permits it.
6. Run the installed-wheel public prepare/calibrate/convert/refine/export/load
   lifecycle on local tied modules and a tiny tied language model, then the frozen
   Stage7 ladder before flagship Qwen. Record scale-only and true hard-PV behavior
   separately, exact continuation and generated-token parity, actual physical
   memory/bytes and held-out metrics. GPU/distributed/hardware, second-machine,
   independent quality/security and human activation remain separate release gates.

Steps 1–5 are software plus bounded local fixture work. Step 6 starts with local
fixtures; model-backed or accelerated campaigns require their existing resource,
source-custody, recipe-freeze and execution authority. This proposal launches none.

## Rollback and claim boundary

Rollback removes additive native adapters/registrations while retaining prior
readers and immutable evidence. Do not rewrite parent/child history or relabel an
artifact to make an old reader accept it. Native-owner refinement stays unavailable
until the actual lifecycle is implemented and verified. No claim of SOTA, quality
retention, bounded whole-process memory, hardware speed or release acceptance is
earned by this design or by software fixture checks.

Source audit anchors at `c3c9d1bd`:
`crates/tritium-py/python/tritium/torch/{refinement,refinement_core,native_load}.py`,
`crates/tritium-train/src/pv_tuning/{representation,session,blockwise,checkpoint,size}.rs`,
`crates/tritium-schema/src/model.rs`, and
`crates/tritium-quantize/src/engine/{model,sinks}.rs`.
