# Bind live Torch/HF calibration to the exact QTEA file source

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0170;
not official-source, objective/capture authentication or empirical qualification.

Add a separate strict source-preparation request, without fabricated cache/work/run
IDs, to admit the complete original-only plan and QTEA model profile before
calibration exists. Reuse original byte observation and the existing NN inventory/
builder preparation. Return actual source/tensor/asset observations, not a new
opaque execution grant. Preserve the existing file-campaign request grammar.

The opt-in live Torch/HF adapter compares all ordinary persistent CPU state against
those exact original bindings using the shared Rust digest implementation. Resolve
only identical aliases to canonical stored owners; reject missing/extra owners,
partial views, duplicate canonical storage and dtype/shape/value disagreements.
Revalidate files/live state and graph/options before and after capture/fitting.
No source download, new dense checkpoint copy, hidden model loader, unrelated SALT
fit recipes, mutation or official-source authority is introduced.

Factor the existing actual Matmul cache-capture loop into one private implementation
used by both old native calibration and QTEA. For QTEA, protect captured owner reads
through the existing owner-dispatch guard, exact unmodified Linear forwards and
invocation hooks; reject hidden functional/view/regularizer reads and altered outputs.
Capture actual inputs/tokens/masks/weights into the shared immutable Rust caches,
without claiming Python hooks prove arbitrary model semantics or producer custody.
Do not change legacy native calibration's public behavior or numerical identities.

Every matrix not covered by compatible Linear consumers must have an explicitly
supplied, bounded native Gram whose actual digest/shape/source is checked before
objective execution. This includes embedding or shared gather/matmul owners. Never
silently substitute identity curvature, relabel embedding gather as Matmul, discard
Fisher factors, or claim a new scientifically qualified embedding metric.

The calibrated adapter fills final cache IDs from actual finished caches and uses
the unchanged shared file inspect/run/publication route with caller-provided owner
recipes/profiles/estimates/run identity. Temporary cache/spool files are private,
bounded and cleaned; source weights stay in their existing files. Outputs remain
unqualified residual-bearing QTEA. Capture is explicitly CPU-only here; GPU,
out-of-core, MTP-specific consumer coverage, large-model quality/performance,
attestation, distribution rights and release gates remain separate obligations.

Verify real tiny Transformers source/capture-to-candidate/cold-chat flows, exact
source/alias/recipe/estimate bindings, mask/weight replay, source and graph mutation,
unsupported reads/consumers, late failures and cleanup. Existing native-calibration
and file-campaign outputs must retain their behavior and identities. No expensive
or real-model campaign is authorized. Rollback removes only additive source/live
adapters and restores the private capture extraction; no stored carrier is redefined.
