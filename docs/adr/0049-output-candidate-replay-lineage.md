# ADR 0049 — Candidate-bound replay evidence for SALT output reconstruction

Status: **PROPOSED** (2026-10-05)

- **Deciders:** Brian Lam
- **Relates:** ADR 0028 (SALT V2 additive package contract), ADR 0035 / plan
  0054 (output-reconstruction optimization), ADR 0047 (resident scale updates),
  and the existing `TSQ36EX` / `TSQ36SB` Qwen execution receipts.

> **Claim boundary.** This proposal defines how a fixed-trit scale candidate may
> receive fresh Qwen replay evidence. It does not claim that B3 is implemented,
> that any candidate improves quality, or that a Qwen campaign is authorized.

## Context

Output reconstruction changes package scales while keeping trits fixed. The
current evidence path does not bind those two facts together:

- `OutputReconstructionSpec::scale_update_candidate` hashes the exact ordered
  scale updates and parent package digest into one candidate identity.
- `Qwen36AdmittedExecutionReceipt::output_candidate_id` derives a different
  identity from the admitted campaign, package, and output specification; it
  does not include scale updates.
- `bind_output_reconstruction_scopes` replays the admitted base model. Its v1
  final-logit check requires the candidate's final-logit digest to equal the
  base `TSQ36EX` digest.

Consequently, v1 scope binding cannot prove that the candidate updates were
applied before replay. Reusing it for changed scales would either reject a real
candidate whose logits changed or bind base-model outputs to a candidate label.
Neither result is acceptable. `TSQ36EX` is still valid evidence for the base
package and must remain distinct from candidate execution evidence.

## Decision proposed

Add a versioned candidate-execution path. Preserve `TSQ36EX` and `TSQ36SB` v1
semantics; never reinterpret their bytes as evidence for updated weights.

1. Define one canonical update-set identity over the parent package identity,
   output-spec identity, ordered tensor/tile/plane coordinates, and exact
   positive-f16 scale bytes. Reject duplicate or out-of-order coordinates,
   missing planes, unknown tensors, mixed parents, malformed scales, and any
   update that changes trits or package geometry.
2. From the live package-admission capability, construct a **fresh candidate
   execution session** from the exact admitted parent package, apply the full
   update set transactionally, and replay the frozen token batches and scope
   masks. Do not mutate or reuse the base execution session. Do not accept
   caller-supplied candidate IDs or output digests as proof of application.
3. Emit a candidate-execution receipt (`TSQ36CE` v1) that binds the base
   admission and `TSQ36EX` identity, parent package, update-set identity,
   output-spec and token-stream identities, backend/device identity, and fresh
   candidate final-logit and block/window transcript digests and counts.
4. Define `TSQ36SB` v2 to bind the selected output-reconstruction receipt to
   that exact candidate-execution receipt. Candidate final logits are compared
   to `TSQ36CE`; base final logits remain exclusively in `TSQ36EX`. A v2
   receipt is not valid without the candidate replay receipt and update set.
5. Retain v1 readers for audit and unchanged-base compatibility only. A v1
   receipt can never be upgraded or relabeled as v2 without a fresh candidate
   execution. Unknown versions fail closed.
6. The first implementation is limited to language-model tensor roles accepted
   by the current typed scale-update adapter. MTP, vision, and other unsupported
   roles fail closed; this ADR does not claim their candidate replay is covered.

The capability owns package reopening, update application, replay, and receipt
minting behind one small interface. Backend-specific execution remains behind
the existing runtime adapter seam. CPU fixtures and the production CUDA adapter
must exercise the same interface; a fixture pass does not qualify CUDA or model
quality.

## Compatibility and rollback

This is a pre-1.1 contract addition. It does not alter SALT V2 package bytes,
base-package inference, `TSQ36EX`, or existing `TSQ36SB` v1 interpretation. New
candidate evidence uses the new receipt versions. Old evidence remains readable
for what it actually proves and cannot satisfy candidate-bound B3 acceptance.

Rollback disables candidate-bound output reconstruction and returns to the
unchanged PTQ package. It must not mint candidate receipts, weaken the frozen
campaign gates, or modify any admitted base package in place.

## Acceptance gates

- Canonical update-set bytes and identity are deterministic; reordering,
  duplicate coordinates, changed scales, changed parent, or changed spec are
  rejected or produce a different identity as appropriate.
- Candidate construction begins from the admitted parent on every replay.
  Tests prove the base session and package remain unchanged after candidate
  success and after every injected failure point.
- Fresh candidate outputs differ when a valid update changes the model, and
  the receipt binds those outputs to the exact update set, token stream, scopes,
  backend, and parent admission.
- A base execution receipt cannot be substituted for candidate execution;
  candidate receipts from another parent, update set, spec, token stream,
  runtime, or device fail closed.
- `TSQ36SB` v1 golden bytes remain unchanged. V2 round-trip, canonicalization,
  strict reopen, malformed-version, and mutation tests pass.
- CPU end-to-end tests pass before CUDA tests. CUDA tests prove candidate
  updates remain device resident, have no unauthorized host transfer, and
  account for all candidate-session scratch and model reload memory.
- Existing PTQ output, frozen quality thresholds, physical-byte accounting,
  and release gates remain unchanged. No fixture or unit test is reported as
  Qwen quality or SOTA evidence.

Owner acceptance is required before implementing the new public receipt
contract. This ADR does not authorize capture, fitting, campaign restart, paid
compute, or release qualification.
