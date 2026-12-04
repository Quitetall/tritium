# ADR0084 — Opt-in canonical-manifest-bound import evidence

Status: PROPOSED (2026-10-13 local). Extends ADR0083; adds a registered evidence
event/API/CLI route, not a release qualification or change to frozen v1 bytes.

Add an opt-in compact import preparation that records the actual canonical
manifest CBOR length and plain BLAKE3 digest, original legacy ID, companion
source identity and complete observed companion tensor/asset bindings. The
canonical manifest remains in the ordinary .trit file; do not encode millions
of PerTile counts a second time into a JSON Value tree. Compute the digest
through the owning format encoder from a resolved, validated manifest, never
from guessed/planned identities or a parallel encoder. Evidence depends on the
owning format implementation rather than accepting a caller-supplied hash as truth.

Keep the existing embedded-manifest v1 event, registration, API and default CLI
route unchanged. Both recorders use one strict importer, exact trit/scale proof,
preflight, spool writer, typed receiving/source guards and no-clobber publisher.
Add --compact-evidence explicitly; no automatic protocol/cap expansion. New
readers can verify either route; v1-only callers do not silently accept compact
logs or fabricate an embedded observation. Reject mixed/duplicate preparations.

Compact folds reverify the log chains/root, strict schema/version, actual full
canonical manifest length/digest, structural Imported ancestry and the same
companion identity/completeness/shape/precision/content/shard bindings as v1.
Unified cold model replay also validates complete payload inventory and terminal
exact package identity. A digest match alone is neither a payload proof nor an
import/publication/quality/source-authentication/release approval. Original
completeness and official-source flags stay unchanged.

Generate the new schema projection through the owner generator and preserve
existing projections. Test actual CLI/library imports/replay across both routes,
identical .trit bytes, malformed/resealed compact observations, changed metadata,
unsupported versions, mixed logs, source/output mutations and no-clobber refusal.
The remaining typed/canonical manifest/source/receiving memory and whole RSS
remain to be admitted before recovered-Qwen migration. No fitting/cloud or
large model migration is authorized by this decision alone.

## Developer checkpoint — 2026-10-13 local

Code839426db21b2133f2f6b2b2b289496b244d38426 is pushed with normal hooks;
694 scoped tests passed, none failed and five manual cases remained ignored.
Actual CLI/library compact import/cold replay and byte-identical .trit output
are checked, along with re-sealed lies, changed metadata, version/field refusal,
mixed/duplicate logs, registration/source guards and no-clobber behavior.
Only the new schema projection was generated; v1 projections remain unchanged.
[Checkpoint](../checkpoints/compact-import-20261013.md) records source/terminal
custody, the verifier-script repair and all ten open release tracks. No Qwen
migration or full memory/quality/runtime qualification follows; status PROPOSED.
