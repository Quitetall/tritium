# Native artifact export and one call owner conversion

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends ADR0098.

Make the public owner workflow usable as one composed call and make its result
portable through the ordinary export/load functions. Preserve the existing
conversion package and original evidence bytes rather than inventing another
bundle, hash domain, fit receipt or qualification verdict.

Add DirectoryTensorSink::publish_verified_model over immutable admitted package
and original JSONL buffers. Verify the complete existing package/log binding
before creating a destination, then use the same sync, hard-link no-clobber
commit, owned-file cleanup and post-commit warnings as ordinary conversion.
Keep SealedEvidence restricted to an actual recorder seal; reopening old JSONL
does not manufacture a new seal. Original canonical JSONL is preserved;
noncanonical input is rejected by the existing verifier, not normalized.

NativeModelConversion.export reopens source files within the original result's
package/evidence bounds and optional tighter caller ceilings, verifies their
original identities and publishes those exact buffers through the shared sink.
It returns the existing result type at the new location, preserving source,
package, level/model, evidence and run identities and prior warnings. Publication
warnings are appended explicitly. Do not reopen a committed destination in a way
that turns post-commit cleanup/sync trouble into false failed publication.
Only model.trit and evidence.jsonl belong to this export; unrelated source-folder
files are not copied. Existing destinations, including symlinks, are not replaced.

Public export delegates to that native method. Public load accepts explicit
format="trit" for a verified native conversion directory, with optional physical
package/evidence byte ceilings. A typed native result remains self-identifying;
explicit model-shell execution still requires level, load_run_id and inplace.
Native limits do not silently enter legacy artifact paths, and legacy profile/
device selectors do not silently enter native execution. Unknown explicit formats
fail closed. This does not make imported/provisional packages into completed
conversions or add missing Torch catalogs to arbitrary models.

Public quantize composes the existing native prepare/calibrate/convert phases
when native_options are supplied for a live module. Require explicit inplace,
bounded windows, the existing frozen owner recipe/objective, output directory and
run identity. Reject incompatible legacy arguments and existing destinations
before objective execution. Without native_options, preserve the old local-Qwen
workflow and its required receipt, revision and byte-limit arguments. Previously
required keywords become optional in the shared Python signature only to permit
the distinct native route; the legacy route explicitly rejects missing values.
No numerical, cache or evidence implementation is duplicated in the composition.

Validate actual three-precision plain/K-FAC/owner exports, byte/identity equality,
saved artifact reopen and packed execution, mutation/corruption/mismatched log,
limits, no-clobber, unrelated-file exclusion and standalone-fit refusal. Compare
one-call with explicit phases using real tied weights and actual HF scalar loss,
then load and generate in a fresh process after removing the original conversion
directory. Preserve all old lifecycle suites and normal local gates.

This route still buffers a bounded complete package and verified log in Rust;
it is not a streaming export, immutable external-writer snapshot or whole-process
RSS guarantee. Qualified profile/default migration, source/data/writer custody,
GPU/out-of-core execution and all independent ADR0033 empirical/security/release
gates remain open. Export preserves the original claim, including its limits; it
does not authorize distribution. Rollback removes these additive adapters without
rewriting published packages/logs or reclassifying their provenance.
