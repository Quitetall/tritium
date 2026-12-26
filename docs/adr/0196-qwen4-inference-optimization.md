# ADR 0196 — Profile the packed Qwen4 runtime before optimizing it

Status: **PROPOSED**, 2026-12-14. Implementation work order:
[0061](../plans/0061-qwen4-inference-optimization.md). This records a development
direction, not approval of a format, release, backend switch or speed claim.

## Context

[ADR 0192](0192-unified-developer-experience.md) selects Qwen4-35B-A3B.
[ADR 0193](0193-inference-api-freeze.md) freezes the inference interface.
The first subject is the **actual P2 + Q8 + T2** candidate from
[PR #143](https://github.com/Quitetall/tritium/pull/143), not its BF16-table
predecessor, a synthetic tensor, or a reconstruction in Torch. It combines
two-plane routed experts and file-backed n-gram rows with Q8 mixers/shared
experts and preserved weights, including a BF16 vocabulary head. It is a
hybrid, not every weight ternarized. MTP is off.

The [development profile](../research/qwen4-t2-profile-2026-12-14.md)
separates the minutes spent starting a process from the milliseconds spent
generating a token. Improving either can leave the other unchanged. On a
follow-up turn the current session renders the full transcript and the CUDA
worker resets and prefills it again. Existing graphs already replay the
decode body and head. Eager launch counts are not host dispatch counts.

## Decision

1. Establish the hardware and correctness baseline first. Record raw
   observations, including failures, and keep instrumented runs separate from
   application timings. The primary experience is an ordinary local user
   loading a model, seeing an answer, and continuing the same conversation.
2. Keep **inference optimization** on the current reference CUDA implementation.
   Change one of layout, state reuse, execution, compression, decoding policy,
   or scheduling per comparison. Preserve the render/token/stop contract,
   bounded memory and original artifact. Lossy or numerically different
   candidates get a new identity and quality evaluation, not a parity waiver.
3. Run **cuTile and CUDA Oxide migration** as a separate engineering project.
   Separate branches, PRs, builds, baselines, owners of changes, and results.
   Port one operation at fixed math, layout, precision, launch contract and
   workload. A Rust port that also optimizes the algorithm is two experiments.
   Keep the shipping path selectable and the experimental compiler out of
   ordinary builds. Neither workstream waits for the other.
4. Reconcile only after independent checks. For a changed kernel compare
   reference/original, reference/optimized, port/original and port/optimized
   on the same input. Report optimization and port effects separately, plus
   any interaction. Missing cells mean attribution is unknown; never claim a
   combined change as a compiler win. The migration has no default dispatch
   authority here.
5. Keep the current inference surface. Add diagnostic examples and offline
   tooling only; no production knobs for profilers. New storage contracts,
   limits or wire semantics require their own ADRs and any required owner
   amendment before changing frozen behavior.

## Alternatives and consequences

- Rewriting the engine first loses the known-good reference, obscures
  attribution and couples the schedule to a new toolchain.
- Optimizing solely for repeated decode ignores storage, prompt work, host
  synchronization, cancellation and concurrent users.
- Replacing the authoritative checkpoint with a hardware cache saves space
  only by dropping portability and recovery. Any cache must be optional,
  content-bound, budgeted and disposable.
- Retaining reference paths costs testing and storage. Retire them only
  under a later compatibility decision, after hardware parity and rollback
  have been demonstrated. A failed candidate restores the reference path;
  it never rewrites model inputs or deletes negative results.

## Scope of proof

No paid compute, promotion or public activation follows. [Plan 0060](../plans/0060-qwen4-benchmarks.md)
remains the historical pilot protocol. [Plan 0043](../plans/0043-salt-v2-sota-campaign.md)
and the [public release plan](../plans/0044-v11-full-public-release.md) still
require Qwen4-specific preregistration, physical accounting, independent
verification and human authorization. A passing development profile satisfies
none of those on its own.
