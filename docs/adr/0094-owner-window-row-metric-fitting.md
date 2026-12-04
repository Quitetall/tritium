# Weighted owner-window row metrics through the common fitter

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends 0092–0093;
no estimator qualification or public activation is inferred.

Reduce an explicitly ordered list of immutable owner caches with finite
nonnegative window weights. Each list position is one scalar-loss window;
repeated cache IDs deliberately repeat an observation and are not deduplicated.
Require complete expected/actual cache-ID equality, the same original source,
tensor, tokenizer and objective interpretation, and positive finite total weight.
Contexts may differ between windows. Zero-weight windows remain bound and
validated; they do not affect the normalized numerical sum.

For row r use `M_r = sum_w(a_w g_wr g_wr^T)/sum_w(a_w) + damping*I`, where
the existing owner collector reconstructs g in f64 across every recorded use
before the outer product. This is an uncentered empirical window-score row-block
matrix: within-row cross-use and cross-token terms are retained; inter-row blocks
are deliberately omitted. It is not per-token K-FAC, model Fisher or GGN. Window
partition, objective loss reduction and the weight denominator remain semantic.

Generalize the common deterministic Gram reduction's internal scalar input to
f64 without changing legacy f32 data traces, normalization, arithmetic or
package encoding. The private f64 path uses a distinct sample domain and never
exports old InputGram/K-FAC identities as owner evidence. Reuse the same
canonical segment merge and finite outer-product implementation. Extract the
existing row-local fitting controller for both calibrated K-FAC and owner rows;
do not copy the solver, basis rotation or output installation.

The metric stream identity is BLAKE3 derive-key
`tritium.owner-window.metric-stream.v1` over: window count u64 LE; each ordered
32-byte actual cache ID and canonical finite weight f64 LE; canonical damping
f64 LE. Signed zero is canonicalized. A row metric identity uses derive-key
`tritium.owner-window.row-metric.v1` over stream identity, row ordinal and
column count u64 LE, then row-major canonical finite metric f64 LE. Cache IDs
already bind source/tensor/context/estimator; limits and addresses are excluded.
Only finalize identities from admitted actual caches and completed reduction.
These runtime identities are not qualification receipts or recorded fit events.

Before reduction admit window count, aggregate retained logical cache payload,
row-score output and a conservative bound on common reducer numerical scalar
storage. This is not allocator/tape/source/solver/metadata/process-RSS admission.
DirectFitPlan independently admits complete source/output/metric elements.
Materialize only one owner row score at a time and one full row metric, never a
V*D gradient or V*D*D curvature. Full D*D rows are an initial dense adapter;
structured/lazy and out-of-core adapters remain required for frontier capacity.

Check mixed-use reinforcement/cancellation, weighting/denominator, f64 values
not representable in f32, identity/order/recipe/source/limits, corruption and
package replay; compare fitted artifacts with the actual common direct fitter
using explicit row metrics. Legacy calibrated fitting must remain unchanged.
Recorded fit/schema/model-engine/Python integration, complete HF/MTP conversion,
qualified probes and GPU/RSS/independent release gates remain required. Rollback
removes additive interfaces without relabeling or rewriting old evidence.
