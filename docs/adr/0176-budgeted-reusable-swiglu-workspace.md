# Admit and reuse SwiGLU workspace through shared logical budgets

Status: **PROPOSED implementation candidate**, 2026-10-26. Continues ADR0175 and
ADR0174, not full-model physical admission, speed/quality or release approval.

Use existing lifetime-bound TensorPayloadBudget reservations for explicitly opted
in inference scratch. Add checked resize/query to storage guards so construction
temporaries can be released after their storage drops, without replacing the
budget or losing its parent lifetime. Growing reserves atomically before storage
growth; shrinking is caller-authorized only after the corresponding storage is
gone. Failed growth leaves the guard/counter unchanged. This is logical admission,
not a physical allocator/RSS/VRAM measurement.

Add an explicit CUDA workspace-resources builder with positive cloned host/device
budgets. Callers may share ledgers with other models/domains or partition an
aggregate ledger; independent ledgers do not coordinate. Configure before loading.
Resource selection does not enable device-f32 arithmetic; the existing numerical
opt-in remains separate. No existing CPU/ordered-host/numerical profile changes.

One backend cache slot serves both shared-tensor and packed-QTEA SwiGLU, keyed by
workspace kind and exact batch/input/hidden geometry. Store no weights or model/
cache state there. Reserve device requests and host construction peak before
allocation, check actual Vec capacities before GPU allocation, then release the
temporary host scale storage before shrinking its reservation. Keep guards after
owned buffers so storage drops first. Per-call QTEA caps remain enforced even on
reuse. Empty calls allocate/resize nothing; existing admitted retention remains
separately visible and can be explicitly released.

For a kind/shape miss, evict the obsolete functional workspace before reserving
and allocating its replacement. Do not allocate old+new simultaneously outside
the cap. A later budget/allocation failure may leave the cache empty, but output,
weights and graph state stay unchanged. Same-key calls overwrite input/hidden/
output and reset status, reusing only capacity. Numeric failures retain admitted
scratch and must not contaminate a valid retry. Status/finite refusal remains
ADR0175/0174 behavior. One mutex serializes slot use/release; no foreign context
reset, global toggle or unbounded fallback is allowed in admitted mode.

Expose a pure checked workspace footprint plan, descriptive cache snapshot and
explicit cache release. Reuse/allocation counters are diagnostic, not execution
attestation or a performance receipt. Plans/snapshots do not admit weights,
authenticate sources or qualify physical fit. Preserve legacy shared scratch and
uncached QTEA behavior when resources are not selected. New standard/hybrid
`cuda-swiglu-reuse-host-load.v1` profiles opt into device arithmetic and per-backend
budgets from existing positive staging caps, with a distinct reuse execution label.
The JSON budgets do not cover matrices/other backends; Rust callers can explicitly
share a parent ledger where desired. No numerical or stored package identity changes.

Verify atomic guard resize/parent lifetime/concurrency, checked geometry/overflow,
exact cap boundaries, actual physical same-key reuse, cross-kind/shape eviction,
shared-ledger aggregation, external contention failure, output transactionality,
numeric retry, explicit release/drop and old-profile continuity. Replay actual NN
and cold chat in the new profile. Retain original numerical bounds and source/
device/run evidence. No large/pretrained/cloud campaign is authorized. Rollback
removes additive resources/cache/profiles while leaving old execution usable;
independent release gates remain open.
