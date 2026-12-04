# Native QTEA reference arithmetic needs a distinct residual-bearing representation

Status: **PROPOSED implementation candidate**, 2026-10-24. No human acceptance,
frozen campaign amendment, solver registration or empirical clearance.

ADR0043 L-E calls for a reproduced QTEA baseline, not a renamed SALT fit. The
[primary-source intake](../checkpoints/frontier-method-port-research-20261024.md)
and product637c8b25 show the distinction: SALT's zero-point-free additive ladder
cannot encode QTEA's affine group centers, column rescaling and sparse FP8 error
compensation exactly. Preserve SALT unchanged and port the missing method in
native Rust, starting with a bounded single-tensor CPU reference. Python remains
an oracle, not the product implementation, as required by ADR0035.

## Numerical target and deliberate differences

Pin the [MIT reference](https://github.com/Intelligent-Microsystems-Lab/QTEA/tree/e39bd8c0297e3427daeb404427c74cb6e202b683)
and retain its attribution when deriving code or fixtures. Target its arithmetic,
not an undocumented mixture with paper equations. In particular, the reference
column update divides selected centered magnitudes by the whole-group mean alpha;
the paper's Eq.5 averages normalized selected entries. Heterogeneous-alpha goldens
must distinguish them. The reference's curvature-dependent exponential block
feedback is also not Tritium's existing linear decay ramp. Do not market existing
SALT in-loop group refits as an exact QTEA implementation.

Freeze a versioned recipe before exposing this port: geometry, group/residual
sizes, dead-zone/fit/refinement counts, saliency ratio and count rounding, damping,
feedback, precision, ordering and tie policy. Tritium must state deterministic
ties explicitly rather than inheriting device-dependent argsort behavior. A
deterministic tie rule, stricter input admission or changed numerical precision
is a named port policy, not a claim of bitwise identity to every upstream run.

Admit finite weights and content-bound input Gram evidence under explicit shape,
symmetry, curvature, conditioning and resource checks. Declare damping in the
recipe and receipt. Reject unsuccessful admitted factorization; never silently
use the upstream diagonal fallback or label changed curvature as the same input.
Specify dead-channel handling and pivot/permutation semantics before porting the
driver. No fallback to the existing SALT solver is permitted under a QTEA identity.

## Representation and availability

The semantic reconstruction is an affine ternary base plus a sparse residual.
A complete native representation needs trits, group alpha/beta, column-v,
salient column identities, 1:4 row positions, E4M3FN residual bytes and their
column scales, and a defined mapping back to original coordinates. Fitting order
and provenance must remain replayable; persisted redundant permutations are not
mandatory if canonical reconstruction and replay identity remain complete.

Do not smuggle these fields into SALT master/CompactV1, discard beta, synthesize
an unpriced dense side tensor, or mark the result pure ternary/multiply-free.
`SalientTernaryResidual` is presently a representation identity, not a complete
codec. Design and version its actual codec and CPU execution contract before
public writer/backend registration. Count every serialized/resident/transient
component including offsets, indices, scales, alignment and workspace. A semantic
in-memory object alone is not a shippable compressed artifact.

Keep the current QTEA catalog entry **Unavailable** until native fitting, checked
codec/reopen, real CPU execution, frontier admission/writer/resource accounting,
and separately executed conformance all exist. Registration trust does not imply
model-quality, GPU/performance or release qualification. GPU, model loading and
serving support need their own actual implementation and evidence.

## Startable implementation sequence

1. Native checked tensor arithmetic and small independent reference fixtures:
   affine group projection, column rescale, deterministic ordering and residual
   selection/rounding. Keep implementation helpers private. The additive
   `tritium_quantize::qtea_reference` interface below exposes arithmetic only,
   not a solver, profile, model converter or serialized package.
2. Full single-tensor feedback sweep with explicit Gram/pivot admission, caller
   budgets and a semantic fitted object. No whole-model or out-of-core claim:
   one tensor plus a full input Gram and fitting temporaries remain a real cost.
3. Separately versioned bounded codec, corruption/resource refusal, reopen and
   CPU forward against an independent dense reconstruction. Then integrate the
   frontier fitter/writer and complete identity/byte ledger; do not flip status
   early just because the math kernel passes.
4. Independently execute conformance and then reproduce a held-model baseline
   under the frozen campaign's authorization and matched-byte protocol. Report
   quality/bytes/runtime outcomes, including negative results, without borrowing
   author numbers. This proposal authorizes no actual campaign or paid compute.

Required local cases include heterogeneous alpha; equal-score and residual-argmax
ties; zero/dead columns; group rounding boundaries; E4M3FN ties/subnormals/finite
limits; invalid/singular curvature; permutation inversion; complete feedback vs
the pinned oracle with stated f32/f64 tolerances; exact payload accounting; and
truncation, duplicate indices, trailing bytes and oversized-allocation refusal.
Heuristic QTEA updates carry no blanket monotone-loss guarantee. Synthetic
conformance is not a real-model quality or physical-memory receipt.

### Arithmetic V1 interface contract

Expose checked `GroupParameters::fit`, its `refine_column` method, and
`SparseResidualColumn::fit`/`decode_into`, plus `SalientRanking::rank`, under
arithmetic identity
`qtea.cpu-arithmetic.f32.v1`. Use f32 scalar operations and left-to-right
reductions, with no fused multiply-add; compare to Torch with declared tolerances,
not universal bitwise equality. Fit one nonempty row-major column group with at
most4096 columns and2^24 rows; fit/refinement iterations are independently0..=64.
Initial
assignment uses strict dead-zone comparisons; reassignment picks outer levels on
equal distance. Preserve the reference's original-centered ITF least-squares
loop, determinant threshold1e-8, alpha floor1e-8 and column-v floor0.01.

Reject nonfinite input/intermediates and group rows with no surviving initial
assignment: upstream can produce NaN there, and V1 does not silently invent
constant-row scales. A zero centered column with valid group parameters is
admitted, including the reference's v-reset-to-one behavior. Broader dead-channel
or constant-group policies belong to the later full fitting recipe.

Fix residuals to1:4 rows, first row wins equal-magnitude ties, one column scaling
multiplier448/max(peak,1e-10), finite E4M3FN round-to-nearest/ties-to-even bytes,
and signed zero preservation. Return actual code bytes and2-bit-valued positions
as unpacked u8 arrays, not a compressed format claim. Decode into caller storage
only after exact output-shape validation. Keep the full codec/writer seam absent.

Every fitting/refinement entrypoint accepts a maximum live logical heap-element byte
budget, checks products/sums before allocating and uses fallible reservation.
Group fit charges12*rows+sizeof(Trit)*columns; column refinement charges
(8+sizeof(Trit))*rows; sparse residual fit charges2*(rows/4). These include new
returned arrays plus live scratch, exclude borrowed inputs/retained group state,
and are not allocator capacity/RSS or full-model peak guarantees. Explicit caller
clones and simultaneously retained results are outside a call's budget. Reject an
insufficient budget rather than fall back. No format/backend or catalog status
changes are part of this arithmetic contract.

Saliency accepts at most2^24 rows/columns, a finite nonnegative input diagonal,
and a group size1..=4096 dividing columns; this is not full Gram admission. Rank
descending max_row(W²*H_diag²), with ascending original column index for ties.
For a positive finite f64 ratio<=1, select max(1,round_ties_even(blocks*ratio))
whole groups; ratio0 selects none. Return remaining columns in importance order,
not LDL order. Charge `(sizeof(usize)+4)*columns` logical live heap-element bytes.

## Scope and rollback

### Single-tensor CPU fitting candidate

Continue arithmetic V1 with `TensorFit::fit` and checked `TensorFitConfig`, under
distinct numerical identity `qtea.cpu-tensor.f32.v1`. Accept an actual source-bound
`InputGram`, retain its exact digest and the actual input-weight/recipe digests,
and reject unbound evidence. These are data-flow identities, not independent
source custody or model qualification. Require rows divisible by4, group size
2..=4096 dividing columns, rows/columns<=2^24. Actual large tensors remain gated
by checked byte budgets and real resource evidence; a4096-column tensor cap would
unnecessarily exclude flagship MLP projections. Keep arithmetic V1 group behavior.

Convert the Gram to f32 with exact numerical symmetry/finite checks. Zero diagonal
channels must have zero Gram rows; set their diagonal to1 and their weights to0,
as in the pinned reference. Fit groups in original coordinates before reordering.
Rank salient columns, then order the remaining damped principal Gram by native
unblocked lower Bunch-Kaufman1x1 pivots (LAPACK SSYTF2 selection rules), preserving
deterministic ties. Admit SPD matrices only: reject failed/too-small pivots and
any2x2 pivot request rather than accepting an indefinite fallback. Native scalar
rounding is not bitwise LAPACK/BLAS identity; test actual pivot swaps explicitly.

Use only the recipe's declared relative damping, no adaptive retries/diagonal
fallback. Build an upper Cholesky factor of the inverse of the permuted damped
Gram. The positive relative pivot floor is an admission rule, not an estimated
spectral condition number. Reject failures before returning a fitted result.
Run the complete original-group affine fit, column-v/refinement, salient residual,
curvature-dependent exponential within-block feedback and undecayed cross-block
feedback, preserving the original-to-fitting coordinate mapping.

Return semantic trits/group parameters/column-v/residuals/order and exact input
identities, with checked caller-buffer reconstruction. This is not a compressed
codec or a backend execution/qualification. A conservative constructor budget of
64*C*C+64*R*C+256*C+4096 logical bytes covers returned arrays, nested metadata and
all live fitting/hash/factorization scratch; borrowed inputs, explicit caller
clones, allocator/RSS and full-model memory remain excluded. Use fallible owned
array reservations and streaming Gram hashing, not an uncharged full canonical
copy. Refuse insufficient budgets; do not shrink the problem or change its recipe.
Full-model/GPU/OOC fitting, publication/reopen, frontier registration and independent
conformance remain later work. The frozen campaign is unchanged.

This is a baseline/solver capability lane, not a replacement for additive SALT,
the current Qwen artifact, B3 reconstruction work or ADR0033's remaining gates.
ExTernD's two-factor ALS is not additive plane fitting and remains de-escalated
under accepted ADR0043 D-4. TWLA is not subsumed by fixed Hadamard rotation; its
source reuse license remains UNKNOWN, so do not copy its implementation without
permission. These facts do not alter the frozen plan0043 protocol or thresholds.

Rejecting this proposal leaves current SALT packages and catalog behavior intact.
Before any future public registration, rollback must remove only the optional
new solver/codec path and continue to reject unsupported payloads explicitly;
never reinterpret a QTEA package as SALT. No existing recovery or package format
is migrated by this proposal.
