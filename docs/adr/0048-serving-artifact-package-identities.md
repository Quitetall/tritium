# ADR 0048 — Canonical package identities in serving receipts

Status: **PROPOSED** (2026-10-04)

- **Deciders:** Brian Lam
- **Relates:** ADR 0033 (v1.1 release gates), ADR 0044 D7/P6 (one identity
  system and serving adapters), and ADR 0045 (managed serving contract).

## Context

The strict Qwen SALT V2 loader computes identities for the manifest, selected
SALT package, preserved tensors, and configuration using Tritium's
domain-separated `PackageId`. Its display form is `trp1_` followed by 64
lowercase hexadecimal characters. The production startup adapter currently
validates these values as bare 64-character hexadecimal strings. Its
loopback-only provisional adapter accepts the `trp1_` form. Thus the same
authenticated load receipt can be rejected by production startup but accepted
provisionally.

There is a second mismatch at the OCI boundary. `tritium release digest` reports
raw SHA-256 and BLAKE3 file digests, while `qualify-oci-runtime.py` compares the
startup field named `manifest_package_id` directly with the raw BLAKE3 digest.
Raw BLAKE3 and `PackageId` are different identities: the latter is
domain-separated and has a type prefix. Treating them as interchangeable makes
the production receipt path impossible to qualify correctly.

## Decision proposed

1. Every startup receipt field ending in `_package_id` carries the canonical
   display form of its typed Tritium package identity. For exact byte packages,
   that is `trp1_<64 lowercase hex characters>`. Bare digests are not package
   IDs.
2. Production and provisional admission apply the same syntactic identity
   validation. Provisional mode differs only in its explicit research-serving
   policy; it does not accept a weaker identity format.
3. `manifest_package_id` means the domain-separated package identity of the
   exact manifest bytes. A raw SHA-256 or BLAKE3 digest must use a field named
   for that algorithm and must never be compared as if it were a package ID.
4. `tritium release digest` emits the typed package identity alongside the
   existing raw file digests. The file-identity JSON schema is versioned for
   this addition; consumers that verify serving receipts compare
   `manifest_package_id` to the digest tool's `package_id` value.
5. Startup receipt and qualification fixtures are updated together. The
   qualification path must prove that the loader, startup receipt, digest CLI,
   and OCI verifier all agree on one manifest's exact bytes and package ID.

## Compatibility and migration

This corrects an unreleased v1.1 candidate contract. No stable v1.1 receipt has
been published. The startup receipt schema version and release file-identity
schema version must be incremented; readers must reject an unsupported version
and must not guess whether a bare digest is a package ID. Existing internal
fixtures using synthetic bare digests are migrated with the implementation.
No artifact bytes or SALT package encoding change.

Rollback is to revert the startup/digest/qualification change as one unit. The
previous strict production path cannot qualify a loader-produced `trp1_`
identity, so rollback restores the serving blocker rather than a valid
production behavior. Provisional serving remains explicitly loopback-only.

## Acceptance gates

- Production admission accepts valid `trp1_` identities from a strict loader
  receipt and rejects bare hex, malformed prefixes, uppercase hex, and wrong
  lengths.
- Provisional admission applies the same package-ID syntax checks and retains
  its separate policy boundary.
- File and stream digest commands agree on the `PackageId` for identical bytes;
  raw BLAKE3 remains independently reported and distinct.
- OCI readiness validation compares the startup package ID to the digest
  command's `package_id`, and rejects a raw BLAKE3 value in that field.
- A matched CPU bundle test covers loader → production startup → digest CLI →
  OCI receipt verification without a fabricated identity.
- `scripts/verify-gates.sh` and the relevant serving, release CLI, OCI, and
  Kubernetes contract tests pass. Real-model CUDA/OCI gates remain separate and
  cannot be inferred from these software tests.

This proposal changes a public receipt contract and requires explicit owner
acceptance before implementation. It does not authorize a Qwen capture, fitting
run, campaign restart, or release qualification.
