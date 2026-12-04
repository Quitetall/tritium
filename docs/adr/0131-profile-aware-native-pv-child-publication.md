# Profile-aware native P/V child evidence and immutable publication

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0121,
ADR0127 and ADR0129–0130; not quality/security or public-release authorization.

Publish native AlternatingPv children only through an actual completed TNPV state
and privately constructed TNPJ replay observation rechecked against that exact
state. Add distinct NativePvReplayObserved/event `tritium.refine.pv_replay_observed`
version1 and P/V child receipt/standalone record views. Reuse private lifecycle,
replay-span, ancestry, manifest/inventory and exact-package checks with explicit
recipe/event adapters. Scale-only views continue to require ScaleOnly and their
original event; P/V views require AlternatingPv and the new event. Strengthen the
parent-backed scale receipt fold to enforce its intended recipe too; do not admit
cross-profile records or reinterpret a scale replay as P/V evidence.

Both profiles use one private publication implementation and the existing shared
spool, typed receiving planner, parent guard and no-clobber directory sink, not a
copied filesystem transaction. Retain existing scale public interfaces; reuse
algorithm-independent limits/size/guard/error contracts through additive neutral
and P/V aliases. A distinct P/V replay error preserves its original cause. Public
P/V source/result types still require P/V proof/receipts, never resource aliases
as authorization. A private closed profile adapter owns request/state/replay,
actual-parent fingerprint domain, recorded execution label and companion names.

Bind the actual selected original tensors to the original P/V parent fingerprint,
not the updated codes or caller metadata. Preserve exact selected layout/basis/
law/precision/allocation, all unselected tensors, dense state and assets. Selected
encoding remains Raw transport only; unsupported combinations reject before spool
or publication writes. One explicitly selected level produces one complete Refined
child, with separate package/lineage even if ModelId is unchanged. P/V companions
are fixed `checkpoint.tnpv` and `gradients.tnpj`; scale companions stay unchanged.
Use the common start/checkpoint/completion lifecycle with the distinct replay
child-span event. Machine and finite validation values remain caller observations,
not quality acceptance; no official-source, objective/data/teacher or transitive
ancestry authentication is inferred.

Share original-parent decoding and encoded-child verification under explicit
profile state accounting: P/V includes8bytes of code moments per present base-plane
coordinate, including zero coefficients, in addition to decoded codes/index and
scale state. Check caps before decoding payloads, preserve original read/seek/I/O
causes and replay through the common engine. Verify actual encoded selected child
bytes against replayed tensors, not just matching manifest/log hashes. Recheck
actual parent and child source guards before returning numerical observations.

Standalone P/V records retain their exact observed PackageId and reverify it
before use. Add an explicit immediate-parent constructor for that distinct record;
it does not invent original-parent admission or authenticate earlier edges. Test
PTQ->P/V and subsequent immediate-edge runs without relabeling as Direct, complete
asset preservation, new/unchanged semantic identities, wrong original state,
forged but record-consistent encoded children, swapped profile events/recipes,
companion corruption, source changes, exact caps, no-clobber and owned-only cleanup.

All claims remain unqualified. Packed/Python backward/orchestration/loader support,
durable P/V bundles, objective/data/teacher custody, production GPU/paged state and
independent model/physical/security/second-machine gates remain owed. Rollback
removes additive P/V adapters/events/readers; never overwrites historical models,
rewrites evidence or weakens scale/quality/release gates to accept a new profile.
