# ADR 0047 — SALT V2 resident scale-update API

Status: **PROPOSED** (2026-10-04)

- **Deciders:** Brian Lam
- **Relates:** [ADR 0035](./0035-frontier-methods-integration.md),
  [plan 0054](../plans/0054-frontier-methods-integration.md), and the SALT V2
  `SaltV2ScaleUpdate` package contract.

## Context

Plan 0054's output-reconstruction path produces scale candidates while keeping
the fitted trits fixed. The existing package operation can apply those
candidates to a semantic package, but repeated model evaluation should not need
to rebuild or repack every resident matrix. Qwen's packed language graph also
needs a deterministic path from a package tensor index to exactly one resident
projection.

The current implementation supports host-resident SALT V2 matrices. CUDA
residents need package tensor identity and transactional scale replacement;
MTP update semantics are not verified. Neither path may silently fall back to
copying or reconstructing a dense representation.

## Proposal

1. Record each matrix's physical package-record index when it is loaded by the
   strict SALT V2 reader.
2. Accept one candidate call for exactly one package tensor. Reject empty or
   mixed-index update sets and require exactly one matching projection in the
   language graph.
3. Validate the full candidate set against resident trits and scale geometry
   before publishing any scale changes. Leave packed trits, allocation
   metadata, and all other tensors unchanged.
4. Require unique ownership of the resident matrix for in-place mutation.
   Shared handles fail closed.
5. For CUDA residents, keep the package index plus compact host copy of the
   allocation map/rank prefixes. Only when a candidate contains a zero scale,
   copy back that bounded packed plane, decode it with the format oracle, and
   prove the zero cannot erase nonzero trits. Positive-scale candidates avoid
   device-to-host payload reads. This validation copy is on the update path,
   never the inference path.
6. Apply CUDA candidates to a device-to-device clone of the scale arena, then
   publish the replacement arena only after all host-to-device writes enqueue
   successfully. This gives all-or-nothing handle mutation but temporarily
   requires one extra full scale arena on the device; callers must include that
   exact scratch allocation in peak-memory accounting. No dense weight shadow
   or packed-payload clone is allowed.
7. MTP update semantics remain unsupported until separately specified and
   tested. Unsupported tensor roles fail closed.

The Qwen host method is a refinement primitive, not a campaign receipt, a model
quality claim, or permission to publish an incomplete bundle. Candidate
selection and output-evidence admission remain governed by ADR 0035 and plan
0054.

## Compatibility and release boundary

This operation changes only resident host scales for an already loaded model;
it does not change the SALT V2 wire format or default inference behavior.
Because the public Rust surface is additive, it is provisional while this ADR is
proposed. It must not be represented as a stable v1.1 release contract until
the proposal is accepted and the release gates below pass.

Rollback removes the model-level convenience path and retains package-based
candidate evaluation. It must not alter existing package decoding or inference
of bundles that have no scale updates.

## Acceptance gates

- A package with multiple same-shaped matrices proves tensor-index routing
  changes only the intended matrix.
- Empty, mixed-index, duplicate, out-of-order, malformed, shared-handle, and
  trit-erasing updates leave the model unchanged.
- The candidate path passes host output reconstruction and deterministic
  before/after replay on a fixture model.
- CUDA tests prove physical package-index routing, invalid/zero-erasing update
  rejection without output change, valid output change, and transactional
  replacement. The exact extra scale-arena scratch is reported and no dense
  shadow is created.
- The final PyTorch/Hugging Face refinement workflow consumes the same typed
  update contract and preserves source, recipe, candidate, and replay evidence.

Owner acceptance is required before this becomes an adopted public API. CUDA
support remains provisional until its device-lane gates and independent review
pass; the proposal does not authorize Qwen-scale fitting or campaign compute.
