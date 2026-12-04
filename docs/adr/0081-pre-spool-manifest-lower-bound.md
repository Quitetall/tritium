# ADR0081 — Reject known manifest overflow before writing an import spool

Status: PROPOSED (2026-10-13). Extends ADR0080 inspection without changing
ADR0044's encoding, identities, exact import proof or empirical release gates.

Count each actual TensorStorage fragment through the shared schema serializer
into an allocation-free checked writer. Canonical map ordering changes byte
order but not length for this primitive-key, integer-only schema. Sum those
exact fragment sizes as a guaranteed manifest lower bound; reject a receiving
manifest cap below it before creating or writing a spool, including through
the library importer. Use the already prepared target PerTile counts without
cloning or retaining all tensors' count vectors during inspection.

This is deliberately a lower bound, not full manifest/package admission. The
schema serializes BlobId's byte array as variable-width CBOR integers, and
encoded blob identities and deduplication are unknown before actual encoding.
Do not manufacture placeholder identities or build a parallel model encoder
to present an exact total. Tensor names, references, assets, ancestry, collection
headers, alignment, directory, footer and evidence are not included. Passing
the lower-bound check does not establish that the eventual package fits.

The existing receiving caps are not increased automatically; scale-bit proof,
source guards, no-clobber publication and cold replay remain mandatory. Test
fragment sizes against the reference canonical encoder across integer/header
width changes, and compare the bound with actual imported manifests through
the public CLI/library. Verify rejection leaves an empty/absent spool and no
published output. The next sizing work must cover the omitted manifest and
container terms before a multi-gigabyte recovered-model migration is chosen.

## Developer checkpoint — 2026-10-13

Code086e866a3a1d17d746eecba1bd533d7c543ca9ec is published with normal hooks;
651 scoped tests passed, none failed and five preexisting manual cases remained
ignored. The [checkpoint](../checkpoints/manifest-bound-20261013.md) records
source/custody and terminal real compact inspection: the default16MiB cap
correctly refuses the106817142-byte lower bound. No model/spool was written.
Status remains PROPOSED,
and no complete model/package, quality, physical-byte or release claim is made.
