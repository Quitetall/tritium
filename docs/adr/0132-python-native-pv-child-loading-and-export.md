# Python loading and export of recorded native P/V children

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0122,
ADR0127 and ADR0131; not public P/V training or release qualification.

Extend the distinct NativeModelRefinement descriptor through one private typed
scale/P/V record adapter. Dispatch from the strict recorded native-start recipe,
then use that family's original record reader; never guess from file existence,
try-and-fallback after an admission failure, or accept a P/V child as completed
PTQ. Preserve existing scale descriptor interfaces and companion behavior. Add a
read-only recovery_recipe string: `scale-only` or `alternating-pv`. Its value is
record interpretation, not an execution/quality verdict.

P/V uses actual TNPV/TNPJ companions under their original observed hashes/lengths
and caller/plan ceilings. Reopen and verify exact model/log/companion identities
for verify, asset access, snapshots, parent views and export. Export copies the
original native model, log and profile-selected companions through the existing
guarded no-clobber original-file publisher, without resealing provenance or doing
fallible metadata extraction after successful commit. Preserve all stored assets,
alias catalogs and level ancestry. Native inference continues through the same
packed CPU shell/level loader. Neither complete original parents nor their dense
weights are required merely to load/export the complete child.

Explicit parent-backed verification selects the actual P/V numerical child
verifier and code-moment-aware source/replay limits; scale verification retains
its original verifier. It proves the current immediate edge only. Parent admission
selects the corresponding original standalone record constructor and exact cached
PackageId; a P/V child can supply hard values for a fresh supported scale round.
Never imply transitive lineage, original-source/objective/teacher authenticity or
quality from record consistency or numerical replay. All qualification flags stay
false and admission remains record-consistent-unqualified.

Keep native Python AlternatingPv training rejected until actual present-weight
adjoints, full immutable packed snapshots and recorded controller publication are
implemented. Loading an inference artifact does not establish a trainable backend.

Test installed wheels against real Rust-published P/V packages, using actual
Torch-converted tied models and a tiny tied HF language model. An opt-in Rust
integration producer/receiver drives source conversion, common recorded P/V,
publication and installed Python loading/replay/export under explicit test bounds;
do not hand-write manifests/receipts or add a production testing-only fitter API.
Wire this corpus probe into the owning wheel workflow. Check original and child
IDs, actual output/reference and standalone export/reload parity, alias/preserved
state, parent removal, mixed/missing/swapped/corrupt companions/records, tight caps,
no-clobber/overlap and wrong parent/profile refusal. Existing installed scale and
PTQ regressions remain required. Fixture numeric parity is not real-model quality.
Remove generated scratch/environments after retaining small reproducible evidence.

Rollback removes additive P/V descriptor dispatch/property while retaining old
scale readers and immutable artifacts; it never rewrites old models or lowers
training, independent quality/security/physical or human activation gates.
