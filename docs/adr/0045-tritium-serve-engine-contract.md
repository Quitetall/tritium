# ADR 0045 — tritium-serve as a managed inference engine

Status: **PROPOSED** (2026-09-24). Superseded on acceptance by
[ADR 0200](0200-lamu-engine-contract-v1.md) (engine contract v1, proposed 2026-12-22).

- **Deciders:** Brian Lam
- **Relates:** 0013/0018 (resident decode), 0014 (tree verify), 0044 (one core; D8 `resident()`
  executor shape), RFC 0001 (relaxed numerics tier).
- **Contract text:** `docs/serving/engine-contract.md` (tracked).

## Context

The owner wants `tritium-serve` to be a first-class engine that LAMU launches and proxies the way it
launches `llama-server` or `vllm serve`. Until now LAMU guessed: its `tritium_salt` preset hardcoded
`--backend cpu` and no `--profile`, so the Qwen3.6 SALT bundle loaded the allocation-starved
`compact-v1` profile on the CPU (LAMU measured 0 content tokens in 245 s). The 74 tok/s device-resident
executor (branch `perf/salt-decode`) was reachable only from benchmarks. LAMU also could not tell a
missing CUDA build from a bad bundle, and its reconcile loop polled a `/health` route Tritium does
not serve.

## Decision

`tritium-serve` publishes a versioned, additive engine contract:

1. **`--probe`**: JSON (`tritium-serve-probe/1`) describing linked backends, numerics tiers, the fast
   tier's context cap, endpoints and, with `--bundle`, bundle identity and per-profile sizes. No model
   or device is touched. Managers choose `--backend`, `--numerics` and `--profile` from it.
2. **`--numerics exact|fast`**: `exact` (default) keeps the bit-identical host forward. `fast` serves
   Qwen3.5/3.6 bundles on the device-resident CUDA executor, falling back to `exact` where it cannot
   run. The exact tier stays the default because the fast tier has passed a 42-token greedy-identity
   gate, not RFC 0001's 256-token bar; the manager opts in explicitly.
3. **`--ctx N`**: context size in `llama-server -c` terms, capping one request's prompt+completion
   and sizing the fast tier's KV.
4. **Typed exit codes and one stable fatal line**: 3 backend unavailable, 4 backend init, 5 model
   invalid, 6 out of memory, 7 bind, 8 self-test, 1 other; stderr
   `tritium-serve: fatal[<class>]: <message>`.
5. **Lifecycle**: no listener while loading, then `/readyz` is the readiness endpoint.

LAMU owns lifecycle, residency, scan and presets; Tritium owns this contract. Neither edits the
other's repository (coordinated 2026-09-24 with the LAMU Main and LAMU Release sessions).

## Consequences

- New flags and exit codes are public surface; removals or changes need an amendment here.
- The fast tier is served only on request; promoting it to default needs RFC 0001's bars
  (256-token greedy identity, ppl ratio <= 1.001) measured and independently verified.
- The startup receipt does not yet record the numerics tier in effect (schema change deferred); the
  tier is logged on stderr at startup.

## Rollback

All additions are opt-in. Omitting `--numerics` and `--ctx` reproduces prior behaviour; exit code 1
remains valid for every failure a pre-0045 manager handled.
