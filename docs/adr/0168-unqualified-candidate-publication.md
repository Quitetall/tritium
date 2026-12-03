# Publish QTEA candidates without inventing sealed fit evidence

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0167;
not source/quality/physical/security qualification or human public activation.

Reuse the existing DirectoryTensorSink transaction for QTEA candidate publication
rather than copy filesystem commit/cleanup code or forge an evidence.jsonl. Add
an explicit unqualified candidate route with a fixed candidate.json record:
schema tritium.unqualified-candidate.v1, qualification=false, actual PackageId.
Its parser rejects oversize/unknown/duplicate fields, other schema, true scope or
zero identity. This is data binding, not a receipt, opaque admission or approval.

The emitter writes into the existing owned empty readable pending model file and
returns its expected exact PackageId. Reopen that same file under explicit
receiving limits, validate all actual blob digests and terminal package identity,
and require the writer/reader identity match before generating candidate metadata.
Sync metadata and pending bytes before the existing no-clobber model.trit hard-link
commit. Remove only owned pending/log paths on pre-commit refusal; preserve all
preexisting destinations and unexpected foreign files. Existing explicit
post-commit cleanup/directory-sync warnings remain warnings, not rollback.

Keep the sealed-evidence route's name, metadata-before-emitter order, verification
and compatibility unchanged. Both routes share one private transaction; candidate
publication cannot call a weaker production admission path. Published candidates
contain candidate.json, not evidence.jsonl. Empty/partial metadata without the
model.trit commit marker is not successful publication. Existing source/spool/
parent-directory immutable/exclusive custody obligations remain: no adversarial
directory-writer, atomic multi-file snapshot, power-loss or security proof claimed.

Add QteaModelBuilder::publish_candidate as a thin adapter over this transaction:
the complete existing finish/source/observation/numeric checks run in its pending
file, then the sink independently binds the actual bytes. No fitter, source schema,
metadata identity or filesystem commit algorithm is copied. The result and
warnings do not upgrade Experimental trust, Unverified MTP, source authenticity,
quality, physical fit, Stage7, distribution rights or public-release status.

Verify actual standard/hybrid builder publication and cold serving; existing-file
and symlink refusal, mismatched expected IDs, corrupt digests, partial/late emitter
failure, cleanup preserving injected foreign files, strict record parsing and
legacy sealed/companion regression suites. No new real-model/cloud campaign.
CLI/Python campaign orchestration and all independent/human release gates remain.
Rollback removes only the additive candidate route; existing published sealed
artifacts are neither rewritten nor assigned new authority.
