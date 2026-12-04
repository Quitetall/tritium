# ADR0103 — Shared structural resident payload planning

Status: PROPOSED implementation candidate, 2026-10-15. Extends ADR0085 and
ADR0102 under ADR0033; no empirical qualification or public activation.

The CUDA decoder computes its allocation sizes only after matrices are uploaded.
Extract that calculation into one pure planner shared by inspection and the real
factory, instead of adding an independent model-size estimator. A resident payload
plan describes checked logical matrix, preserved-vector, cache/state and workspace
bytes for one graph and stream policy. It differs from the configured reserved
envelope and from measured physical memory.

## Interface and invariants

`DecoderAllocationMetadata` supplies authoritative geometry, standard/hybrid
semantics, ordered layer coefficient lengths, the unique native matrix-byte sum
and the maximum input width of an executed nonidentity-basis projection. Tied
handles count once; retained MTP matrices contribute bytes without adding language
rotation scratch. Metadata contains no weights, device handles, per-tile index
copies or numerical-value certification.

`CudaBackend::plan_decoder_metadata` runs without a context or GPU and returns a
checked `DecoderPayloadPlan`. The backend trait's matching optional planner
defaults to unknown. Unknown is not a zero-cost plan. CUDA's real factory retains
device ownership, shape, numerical coefficient and source checks, derives the
same metadata from actual bindings, and uses the same planner before any graph
state/vector/workspace allocation. Its reported payload must equal that plan.
Standard, gated-attention and DeltaNet geometry, launch limits, overflow and
coefficient lengths remain fail-closed. DeltaNet structural and value-aware
planning share their arithmetic rather than duplicating state formulas.

The plan is descriptive, not a reservation, support receipt, model-load event or
physical-fit claim. Metadata/tokenizer heaps, driver/allocator/pinned/compiler
overhead and host execution scratch remain uncovered. It does not authenticate
an official checkpoint, alter the source format, change numerical kernels or
replace quality/runtime/reproduction gates.

## Delivery sequence and verification

1. Extract and test the pure structural planner, and make real CUDA graph
   construction consume it. Compare planned and reported bytes for actual
   standard/hybrid dense/packed graphs, tied heads, retained matrices, rotations
   and stream limits. Keep CPU-logit and lifetime/rollback tests.
2. Build its metadata from the common retained source plan before full weight
   materialization/upload. Freeze the result, enforce the configured envelope,
   reconcile the actual factory result and expose the same plan through bounded
   read-only inspection. Test early refusal, unknown support, mutation/drift and
   preserved-host plus MTP accounting without initializing a GPU for inspection.
3. Run explicitly controlled real-artifact load/prefill/decode with independent
   physical-memory observation. Logical equality alone cannot clear this step.

The first step is a prerequisite, not completion of the second. Default host
execution and existing envelope reservations remain unchanged until common-loader
adoption is separately verified. Rollback restores the previous internal sizing
implementation and removes the new optional planner; it does not rewrite models,
evidence, identities or frozen release gates.

## Common loader adoption candidate

Resource-planned resident loads require a known structural declaration in addition
to ADR0102's positive envelope. Compile metadata from the same standard requests
or separate canonical Qwen language/MTP schemas used for admission. Include the
retained matrix shapes so pure planning checks their launch extents too; exclude
nonexecuted retained matrices from rotation scratch. This extends the unreleased
metadata structure with `retained_matrix_shapes`; constructors must supply an
empty slice when none are retained.

Before full tensor collection/decode/upload, require the declared matrix bytes to
equal the frozen upload sum and the total to fit the configured resident envelope.
Reserve that whole envelope as before, not merely the plan's smaller total. Retain
the owned structural inputs until construction, recheck backend selection and the
complete plan immediately before the factory, and require its reported total to
equal the frozen plan before ModelLoaded. Unknown planning, declaration drift,
wrong matrix sums or over-envelope totals refuse without fallback. Host resource
loads and non-resource compatibility paths retain their current behavior.

`ModelResourceAdmission` and bounded readiness gain optional
`resident_device_payload_plan`; its serialized fields are matrix, preserved,
state, workspace and total payload bytes. It is omitted for host admissions, whose
existing five-field JSON remains unchanged. It is descriptive, not qualification.
Only serialization is provided for checked plans; this does not introduce an
unchecked deserialization route.

Add `inspect_trit_file_streamed_resident` with injected pure tensor and decoder
planners plus an explicit resident ceiling. It uses the same calculation, performs
no reservation or backend initialization and verifies the retained source before
returning. `inspect-trit --max-device-payload-bytes N` opts backend inspection into
that route; it requires `--backend`, positive bounds and the existing full stream
policy. Unsupported/missing CUDA builds refuse. Preserve bounded atomic report
publication, source checks, provenance/completeness flags and candidate readiness.

Verify source-plan versus factory equality for standard variations/ties/rotations
and hybrid preserved/MTP roles. Prove unknown/too-small/drifting plans reject before
upload or before construction as appropriate, rollback every reservation, and
report both the reserved ceiling and planned total without claiming physical fit.
