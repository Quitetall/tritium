# ADR0082 — Full encoded-container bounds without invented identities

Status: PROPOSED (2026-10-13). Extends ADR0080/0081 logical preflight; does
not change ADR0044 wire bytes, default types, identity domains or release gates.

Parameterize the existing model-reference schema by identity type, defaulting
to BlobId. A sizing-only parameter is not a BlobId and cannot cross resolved
manifest validation/encoding/publication interfaces. Derive sizes through the
same schema serializer and shared imported-manifest construction. Count each
actual tensor once at a time; retain numeric bounds, not all PerTile vectors.
Default schema projections and canonical fixture bytes must remain unchanged.

Use the minimum/maximum encoded widths of the schema's digest byte array for
unknown future blob identities. Include every tensor field, name/reference,
asset, level, ancestry and collection header in manifest bounds. Do not hash
invented payloads, substitute source identities as target identities, introduce
a second model vocabulary or present bounds as exact measured output sizes.

Bound complete .trit framing/directory/payload/alignment through the owning
package encoder's shared kind/tuple vocabulary. The upper bound assumes no
deduplication and worst-case alignment/integer widths. Deduplication can only
reduce it. The lower bound is deliberately conservative. Reject a receiving
manifest/directory/package cap below its upper bound before spool creation or
library writes, including when an eventual smaller package might fit. This is
an explicit conservative admission rule, not automatic cap expansion.

Test bounds against actual imports and all package adapters, including shared
payloads with multiple kinds, empty/ragged/large-width cases and overflow.
Preserve exact scale/trit proof, terminal guards, no-clobber publication, cold
replay and actual final receiving validation. Passing encoded-byte bounds says
nothing about parsed heap/RSS, page cache, disk free space, source completeness,
official authentication, runtime, quality, physical-byte qualification or public
activation. Independent empirical gates remain required. Heavy fitting/cloud
or the recovered-model migration is not authorized by this ADR.

## Developer checkpoint — 2026-10-13 local

Codee2984aea395a9ff35d8d6ad8f148c83127273ce0 is pushed with normal hooks.
667 scoped tests passed, zero failed and five manual cases remained ignored;
default projections are unchanged. Actual recovered compact read-only planning
gives manifest106921987–106949987 bytes and full .trit upper7680974789 bytes,
not an observed output size. No spool/model was created and original flags
remain unchanged. The [checkpoint](../checkpoints/container-bounds-20261013.md)
records terminal/source custody, both failed attempts, next evidence-memory work
and all ten open release tracks. Status remains PROPOSED, not owner approval.
