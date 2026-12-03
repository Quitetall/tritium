# Source-bound streaming owner loading for paged recovery

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0140;
does not qualify source authenticity, model quality, physical memory or release.

Extend the existing incremental additive validator with private decoded-value
visitors and a public bounded owned decoder. Reuse its canonical codeword,
padding, scale, tied-law, length and poisoning rules, not a second byte parser.
Reserve one owner's decoded coefficient/scale/index payload only after geometry
and explicit decoded cap validation. Pending/code scratch remains fixed; no
complete encoded owner/model is retained. Finish transfers the decoded payloads
and creates the same validated AdditiveTensor, with one owned compact index.

Expose bounded decoding through TritTensorStream: stream actual retained blob
bytes, preserve original source/codec errors, require exact blob/length identity,
and return no owner after source or decoding refusal. Charge the source's64KiB
visit window and decoder's fixed carry/scratch separately from decoded payloads;
metadata, allocator slack, caller stream buffers and OS caches are not physical
memory evidence. Unsupported entropy/shards/layouts retain their existing
fail-closed behavior. Existing borrowed and range-based validation stays intact.

Provide a scoped NativeRefinementOwnerSource over a real TritModelReader,
original NativeRefinementParentView and frozen plan. Preflight all selected
metadata and largest decoded-owner working cap before decoded allocation, verify
the original parent at entry, enforce canonical name/index traversal, and poison
ignored read/refusal errors. Only return a consumer's owned staged result after
a complete traversal and fresh terminal parent/package verification. Pin the
original reader/view/plan identities outside the mutable loan: swapping valid
scoped providers cannot redirect terminal verification to another context. No decoded
owner/cache survives a load. Consumer effects must remain private until success;
generic streams and callback results are not filesystem custody or publication
authority. This source composes with unchanged owner-paged initialization,
reopen and staged updates, keeping the exact global request and parent identity.

Preserve existing resident parent decoder limits/behavior rather than silently
changing their aggregate memory contract. Both paths continue to use the same
format-owned canonical codec. Test actual recorded PTQ parent packages through
paged recovery, complete checkpoint/numerical parity, multiple owners/levels,
preserved tensors/assets, strict order/caps/poisoning and source/visitor failures.
Measure allocation/carry bounds without calling them RSS/VRAM or model-memory
qualification. Paged journal recording and child verification/publication are
still required before calling this a production refinement workflow; no direct
promotion of a byte-consistent checkpoint is authorized.

Rejected alternatives: hide a Vec of all parents in the provider; buffer the
encoded owner before decoding; copy the manifest/count arrays per traversal;
weaken parent verification; invent source IDs or wire formats; or claim streaming
alone closes provenance, GPU, quality or release gates. Rollback removes the
additive decoder/source adapters without rewriting any existing evidence, parent
package, checkpoint, journal or frozen gate.
