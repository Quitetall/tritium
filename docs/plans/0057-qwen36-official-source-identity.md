# Plan 0057 — Qwen3.6 official source identity registration

> **2026-12-13 · [ADR 0192](../adr/0192-unified-developer-experience.md)**
> Qwen4-35B-A3B supersedes prior flagship selections for language and MTP.
> Earlier model pins, inventories and measurements remain historical. Qwen4
> requires fresh admission and qualification before any release claim.

- **Decision:** [ADR 0183](../adr/0183-qwen36-official-source-identity.md)
- **Parent:** [ADR 0033](../adr/0033-v11-full-public-release.md), [plan 0043](./0043-salt-v2-sota-campaign.md)
- **Status:** PROPOSED; verifier prototype and one local receipt exist, gate integration pending owner acceptance.
- **Scope:** bind a measured Qwen3.6 semantic identity to the exact official checkpoint bytes without changing the source-admission receipt.

## Fixed identity

- Repository: `Qwen/Qwen3.6-27B`
- Immutable revision: `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`
- Semantic ModelId: `trm1_126eb094f936c87bf7aeff60e57dadf5351ff082a48b8d63c7553919029cd3ca`
- Semantic manifest: `tsc1_9553bf20975ed88ab3a673522930f9b585ae2e205959ea3dd00ee79c9587c0ba`
- Source proof: `tsc1_7e0c191fefc020e74bb0ea1da33d11f69a517a231970d6c9174ee66494e52aa1`

## Slices

1. **Pinned manifest and filesystem verifier — implemented in Tritium commit `294fc95c`.**
   Fetch the exact Hub revision, require the frozen 29-file inventory and byte
   total, verify LFS SHA-256 and Git blob identities, reject unexpected files
   and symlinks, and require the source-admission receipt to match the pinned
   semantic identity tuple. Emit a separate canonical receipt.
2. **Local verification — passed 2026-09-30.** The durable local snapshot
   matched all 29 Hub files (55,586,107,940 bytes). Receipt ID:
   `sha256:154f7807dc5aa829dd061020c4cf8e10db1aefafd2f6f95d6ab8301d5c01dbc9`.
   This is local generated evidence, not a registered release gate.
3. **Receipt contract and release gate — pending acceptance.** Add strict offline
   receipt validation and an `official-source-identity` evidence kind parented
   to `source-admission`; require both for the existing Qwen source gate.
4. **Campaign authorization — pending acceptance.** Add a typed registration
   token created only from the validated pair. Require it at the flagship
   tensor-master entry point and bind both receipt IDs through workspace,
   completion, allocation, package, and execution provenance. Keep the original
   source-admission status false.
5. **Migration and adversarial tests.** Prove old measured receipts remain
   readable but cannot authorize a campaign; reject mismatched ModelId,
   revision, manifest/proof IDs, parent receipt, file list, file digest,
   duplicates, symlinks, path replacement, and forged status fields. Confirm
   every downstream record preserves the official registration parent.
6. **Reproduce before expensive fitting.** Re-run source admission and the
   official-file verifier on the durable snapshot with the release build. Only
   after both receipts validate, reconcile the preserved campaign workspace
   and confirm it has no admissible tensor masters or completion seal before
   authorizing/resuming the 506-tensor fit. Never overwrite the stale staged
   record or treat 360 preserved tensor records as fitted masters.

## Exit criteria

- ADR 0183 accepted by the owner before the public gate/API is changed.
- All local and CI tests pass; release registry has strict validators for both
  receipt types and rejects either one without the other.
- The current exact source produces a reproducible pair of receipt IDs and a
  registered combined-gate PASS; the measured source-admission receipt remains
  unauthenticated.
- The Qwen campaign entry point refuses missing, malformed, stale, or mismatched
  official identity evidence before creating work or touching an existing
  campaign namespace.

No quality, performance, fitting-completion, or SOTA result is claimed by this
plan. Expensive conversion remains governed by plan 0043 and the user's local
compute/spend authorization.
