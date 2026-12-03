# ADR0105 Read-only tensor work views

Status: PROPOSED implementation candidate, 2026-10-15. No owner acceptance or
release qualification is recorded here.

Recovered tensor work must be inspectable without creating workspace directories
or acquiring campaign ownership. `TensorWorkStore::open` is deliberately an
open-or-create operation, so it is not the appropriate interface for a recovery
archive or read-only mount. Add `TensorWorkReader::open(root)`,
`open_verified(receipt)` and `try_visit_verified(receipt, chunk_limit, visitor)`
over the existing record-verification implementation. The view has no publish,
install, scavenge or campaign-mutating methods. It requires an existing ordinary
root and `objects` directory, but does not require or create `.tmp`.

Both the read-only view and the existing writer's record-read methods use the
same deterministic record path, exact framing/receipt/digest checks and retained
file reader. Recheck ordinary directory ancestors, including the two-digit
record-prefix directory, before each new record open. A prefix directory replaced
with a symlink after construction is rejected rather than followed. Existing
retained record handles keep their original path-replacement semantics. Visitor
effects remain nontransactional until terminal verification succeeds; the
caller must stage outputs. No unknown record, corruption or unsupported schema
becomes an empty or successful result.

This is an access interface, not a filesystem sandbox, immutable namespace
snapshot, official-source registration or qualification receipt. It performs no
application writes, directory creation or filesystem synchronization. The OS
may still update access times according to filesystem policy. External mutable
writers and inaccessible namespaces are not made safe by this view.

Opening a writable store on the archive or copying gigabytes of master payloads
to a temporary writable store were rejected: neither is necessary to read
already stored work. A second record parser was rejected because corruption,
identity and retained-handle semantics must stay local to one implementation.

The record format, identities, bytes, write/publication behavior and empirical
release gates do not change. Existing writer reads gain the same fail-closed
directory recheck. Test absent roots/objects without creation, reads without a
temporary directory, unchanged namespace metadata, byte-equal bounded visits,
typed visitor errors, corruption, symlinked ancestors/prefixes and retained
handle behavior. Local recovery use must retain exact source/record/master
identities and its partial qualification status.

Rollback removes the view and restores prior writer delegation; no stored
record or campaign is rewritten. Public promotion still follows the repository's
ADR promotion and independent release rules.
