# Build complete QTEA models from observed bytes and exact admitted tensor work

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0166;
not whole-model physical admission, source authentication or release acceptance.

Add one metadata-only NN inventory preparation interface shared by QTEA cold
loading and model building. It uses the existing standard model plan and exact
Qwen language/MTP schema, rather than a second list of names/dimensions. Admit
complete original shapes/configuration before tensor work; no partial architecture,
alias guessing, vision inclusion or dense-matrix fallback.

Add a SALT-controller incremental QTEA model builder over an actual
ObservedWeightSource and an empty caller-owned Read/Write/Seek spool. Compute
original bindings with the existing observer; require explicit campaign identity,
profile, source/receiver and per-tensor widened/native/logical/encoded/validation,
spool and fit-observation limits. Read actual original bytes, verify their observed
binding, and widen with the shared DensePayloadDecoder. Construct the existing
QteaTensorWorkPlan with the canonical owner/raw digest/original ordinal.

Keep actual CalibratedTensor Full/Matmul/input-only work and explicitly supplied
native InputGram work distinct. The calibrated bridge's grouped/gather/output
refusals remain binding. In particular, embedding gather is NOT relabelled as a
captured full matmul; a native Gram is an explicit caller input, not an automatic
identity fallback or author-capture claim. Real-model metric selection and matched
quality/reproduction remain required.

Before every native fit, require the caller's selected opaque AdmittedSolverPlan,
exact FrontierStageRequest and separately supplied expected plan ID through the
existing work.admit gate. Do not invent a planner, machine/evidence ID, physical
measurement or stage completion receipt. The builder prices only its documented
logical domains; caller-retained calibration/model/process memory is separate.

Stream each actual admitted output into a bounded hashing spool range; validate
its output metadata/identity/ledger and retain an owner observation. Duplicate,
wrong-source, missing, unsupported or failed work poisons this unpublished cohort;
there is no in-place rollback, adaptive retry, partial success or publication.
Every in-scope matrix must be fitted exactly once. Preserve original floating
state and asset bytes exactly. Reserve qtea-fit.json for bounded actual fit
observations (source/owner/raw/numerical/recipe/admission/request/output identities),
not a signed verifier, measured ResourceVector or source-authentication receipt.
This additional asset uses existing model-asset limits, not relaxed V1 grammar.

Factor existing numerical/work/admitted-plan/output identity derivations into
shared pure helpers without changing their V1 bytes. Record verification checks
those same calculations and actual wire/header/source/asset bindings; it cannot
deserialize an opaque admission token, approve estimates or authenticate producer,
original data, capture execution or physical measurements. The numerical metadata
fingerprint helper is a mathematical identifier, never an admission/fit verdict.

Finalization requires an empty caller-owned output, complete inventory and caps.
Use the existing canonical spool writer and retained QTEA reader; check every
actual numeric payload and writer/reopened PackageId, revalidate the entire
observed original source, and terminally verify output before returning a candidate
build result. Late errors may leave private spool/output bytes but return no
successful result. Generic stream completion is NOT fsync/no-clobber filesystem
publication, official source, qualification or distribution permission; the caller
must discard failed private streams. Existing directory publication, sealed model
fit logs and Stage7 gates are not bypassed or satisfied by this observation asset.

Verify actual collector/cache/native admitted fitting to whole standard/hybrid
packages and cold execution, precise original asset/state preservation, complete
owner/role/source/admission/cap refusals, failed/partial writers, poisoned finalization,
source mutation and package replay. No real-model/cloud campaign is started by
these synthetic software tests. CLI/Python campaign orchestration, authenticated
capture/metrics, durable publication, independent qualification and human activation
remain explicit follow-up work. Rollback removes the additive builder/asset contract;
no released standard or hybrid model is reinterpreted or assigned new authority.
