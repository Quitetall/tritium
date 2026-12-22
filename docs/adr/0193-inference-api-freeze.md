# ADR 0193 — Freeze the Foundation inference API

Status: **ACCEPTED** by owner direction, 2026-12-13. Baseline:
`e208fcbfb24f2c1ed9e05eea559ddf81e1dddfda` on yellow. Amends
[ADR 0192](0192-unified-developer-experience.md) and
[plan 0059](../plans/0059-tritium-foundation.md) for the v1.1 cycle.

## Decision

Freeze the Foundation **user-facing** inference surface, including additions.
Keep the baseline spelling, signatures, defaults, result fields and semantics:

- CLI doctor, add, list, show, verify, pull, remove, run, chat, serve, ps and
  stop; the documented REPL commands, stdout/diagnostic split and JSON result.
- Rust tritium-ai exports, types and methods (Artifact, Model, Session, Runtime,
  device, execution, inspection, registration and errors).
- Python tritium.open, load, devices, list_models and doctor, plus their public
  handles, session methods, streaming deltas and terminal result.
- Local HTTP chat completions (buffered and SSE), models, health, readiness and
  metrics under the existing [engine contract](../serving/engine-contract.md).

Preserve direct/auto/connect, source rendering, greedy Qwen4, usage excluding
EOS, cancellation without committing a partial turn and explicit unsupported
request refusals. Keep compatibility adapters. Changes to engines, internal
control messages and benchmark-only examples are permitted behind the same
contract. No new inference flags or public benchmark API. Correctness fixes
must preserve the contract and include regression coverage.

## Enforcement and exit

Run `python3 scripts/check-inference-freeze.py` on each change. The checked-in
structural snapshot catches declaration drift; it cannot establish behavioral
compatibility. Retain smoke, wire and device gates. Changes require a dated
owner-approved amendment with migration, tests and rollback **before** changing
the snapshot. Revert an incompatible implementation by PR without modifying
model files or evidence. This temporary freeze is stricter than the evolving
[Tier 2](../STABILITY.md) policy; it does not promise a stable ABI or close
any acceptance gate. Revisit at v1.1 release.

Begin [Qwen4 development benchmarks](../plans/0060-qwen4-benchmarks.md) in
parallel with remaining acceptance. Conversion, training and adapter work
remain on the roadmap. Formal scoring still requires ADR 0192 evidence.

## Amendment proposed 2026-12-22

[ADR 0200](0200-lamu-engine-contract-v1.md) proposes the dated amendment for
engine contract v1: `--identify`, `--source`, probe schema v2, `/health`,
OpenAI request tolerance, sampling on every format (Qwen4 stays greedy by
default), tool calls and long context. It takes effect only on the owner's
acceptance of ADR 0200; until then this freeze applies unchanged.
