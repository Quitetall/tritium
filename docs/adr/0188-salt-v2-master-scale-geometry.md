# ADR 0188 — Version SALT V2 tensor-master scale geometry

> **Renumbered 2026-12-09.** Formerly `0052-salt-v2-master-scale-geometry.md`.
> ADR 0052 stays with the record committed first under that number,
> [`0052-cuda-owner-stream-isolation.md`](./0052-cuda-owner-stream-isolation.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-10-09)

- **Decider:** Brian Lam
- **Relates:** [ADR 0028](./0028-salt-v2-additive-ternarization.md),
  [ADR 0035](./0035-frontier-methods-integration.md),
  [ADR 0046](./0046-salt-v2-g256-scale-geometry.md), and
  [plan 0043](../plans/0043-salt-v2-sota-campaign.md).
- **Claim boundary:** This proposal defines a compatible work-artifact format
  extension. It reports no fitting result, model-quality result, Stage-7
  qualification, or release-gate pass.

## Context

The canonical SALT V2 tensor-master stream stores fitted ternary planes,
per-group scales, prefix losses, and tensor lineage. Its metadata v1 does not
carry the deployment scale-group width; both the scale payload geometry and
parent-lineage digest are implicitly G128. The streaming encoder and decoder
also use G128 when deriving scale counts and lineage.

Stage-7's frozen recipe grid includes G64, G128, and G256 deployment groups.
Package v2 already has explicit G64 geometry, and ADR 0046 proposes G256
geometry there. Those package contracts do not make a G64/G256 tensor master
replayable: fitting at another group width changes scale count, fitted scale
values, recipe identity, and parent-lineage identity. Reinterpreting a v1
master with another width would make identical bytes mean different artifacts.

The curvature evidence contract remains unchanged. ADR 0035 freezes S2KF at
G128. A deployment G64 objective can use the corresponding 64-by-64 principal
blocks of each G128 evidence block. A deployment G256 objective can combine two
adjacent G128 blocks as a block-diagonal 256-by-256 metric; cross-block terms
are absent from the admitted evidence and must remain zero, not be synthesized.
These mappings preserve the S2KF bytes and meaning but are approximations of a
full G64/G256 capture, not equivalent to capturing curvature at those widths.

## Proposal

Add tensor-master metadata v2 with an explicit `scale_group_size` field and
geometry-aware scale counts and lineage. Support only the existing canonical
widths G64, G128, and G256. Unknown widths and reserved geometry values fail
closed.

Keep the v1 contract byte-for-byte stable:

- v1 metadata decodes as G128 and retains its current canonical bytes, schema
  identity, tensor-master ID, and parent-lineage digest;
- new G128 masters may continue to use v1;
- v2 is required for G64 and G256 masters and binds the width in metadata,
  tensor-master identity, and parent lineage; and
- a v1 reader rejects v2 rather than guessing geometry.

The producer must require each matrix's feature width to be divisible by its
selected deployment group. For G64 and G256, it must reblock the admitted G128
S2KF input curvature exactly as described above, bind the original curvature
artifact digest unchanged, and include deployment geometry in the rate-free
recipe identity. It must not rewrite, relabel, or regenerate the S2KF record.

Package conversion must preserve the selected group width when reopening a
master and emit the package version/tag required by the selected codec-format
contract. The master reader, package writer, restart/replay path, physical-byte
accounting, and Stage-7 measurement runner must agree on that width. G128
remains the default; G64/G256 remain ablations and gain no promotion from this
serialization change.

## Compatibility and rollback

Existing v1 metadata and master IDs remain valid and byte-identical. Readers
gain additive v2 support; v1 readers continue to reject v2. A producer may
write v2 only when explicitly configured for G64 or G256. No existing file is
rewritten in place. Rollback disables new non-G128 production but retains v2
read support for already emitted evidence; removing that read support requires
a separate migration decision.

Before implementation is considered complete, require:

1. golden v1 metadata, tensor-master ID, and parent-lineage fixtures unchanged;
2. canonical v2 fixtures and strict round-trip/rejection tests for G64/G256;
3. byte-identical one-shot, streaming, and resumed writes at each geometry;
4. package reopen tests proving version/tag and per-plane scale counts;
5. numerical tests for G64 cropping and G256 block-diagonal assembly, including
   explicit zero cross-block terms; and
6. a Stage-7 measurement-runner test showing the geometry, source S2KF digest,
   recipe identity, artifact, and physical report remain bound end-to-end.

All measured quality, runtime, and physical-byte gates remain those frozen by
ADR 0028 and plan 0043. Implementation or format parity alone is not a
qualification result.

## Alternatives

1. **Continue to advertise G64/G256 candidates while retaining a G128-only
   master.** Rejected: the candidate recipe cannot be replayed from its durable
   master without changing the meaning of stored scales and lineage.
2. **Infer geometry from package or recipe data when reading v1.** Rejected:
   v1 metadata and its content identity do not bind that choice.
3. **Change S2KF from G128 to G64/G256.** Rejected for this extension: it
   changes the frozen evidence contract and would invalidate existing campaign
   identities; any such change needs a separate ADR and migration.

## Acceptance required

This is a proposal only. Owner acceptance is required before changing the master
wire format or producing non-G128 tensor masters. The Stage-7 runner may be
implemented against v1/G128 while this proposal is pending, but it must report
G64/G256 unavailable and must not emit synthetic capability claims.
