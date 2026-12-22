# ADR 0200 — tritium-serve as LAMU's engine: engine contract v1

Status: **PROPOSED** (2026-12-22). Becomes accepted only on the owner's
explicit approval.

- **Deciders:** Brian Lam
- **Supersedes:** [ADR 0045](0045-tritium-serve-engine-contract.md). This ADR
  turns its proposal into a versioned contract, v1.
- **Amends:** [ADR 0193](0193-inference-api-freeze.md). This is the dated
  amendment that freeze requires, with migration, tests and rollback below.
- **Pairs with:** LAMU ADR 0103, which adopts this contract on the LAMU side.
- **Plan:** owner decisions D1–D21, grilled 2026-12-22. They are summarised
  under Decision.

## Context

The owner wants every Tritium model to be his daily driver through LAMU:
`lamu chat` and `lamu launch <coding harness>` on the RTX 4090, with no
hand-edited configuration. LAMU is the front end: registry, scheduling, chat
TUI and app launch. Tritium is the engine, and it does not grow its own app.

LAMU already starts `tritium-serve` for its `tritium` and `tritium_salt` kinds.
A survey of both `origin/yellow` branches on 2026-12-22 found that the
integration fails in practice:

- **Qwen4-35B-A3B is unreachable.** The `tritium-serve` binary cannot load
  Qwen4-35B-A3B, the flagship. Only `tritium serve` (tritium-cli) and
  `tritium-ai` can.
- **Qwen4 requests are refused.** The Qwen4 route uses `deny_unknown_fields`.
  LAMU always sends `top_k`, `min_p`, `repeat_penalty`, `tools` and
  `response_format`, so every LAMU request would get a 400.
- **Sampling is silently greedy.** `lower_sampling` (`router.rs`) samples only
  when `top_p` is present. LAMU never sends `top_p`, so every request it makes
  is greedy without saying so. `top_k` exists in the generator but is not
  reachable over HTTP. Qwen4 is greedy-only.
- **Tool calls are missing.** There is no tool support: no DTO fields, no
  template rendering, no parser. LAMU's static `Abilities::ENGINE` claims tools,
  vision and embeddings for `tritium`.
- **Models can't be identified.** There is no single way to identify a model.
  `--probe` describes only schema-v3 bundles, and `tritium show` only Qwen4 and
  I2_S GGUF. Of the 11 on-disk formats Tritium can parse, four have no serve
  path at all.
- **Long context is pinned off.** Qwen4 serving is pinned to 2,048 tokens
  (`tritium-ai/src/qwen.rs`). The QSA indexer path the checkpoint was trained
  for reaches 1,048,576 positions, but nothing serves it.

## Decision

`tritium-serve` is the one Tritium engine. It publishes **engine contract v1**:
a versioned, conformance-tested surface that a manager can rely on for every
Tritium format. `tritium serve` (tritium-cli) becomes a thin wrapper that starts
the same engine.

### 1. Identify

    tritium-serve --identify <path>

The command loads no weights and touches no device. It prints one JSON object
with schema `tritium-identify/1` and exits 0, including when the path is not a
model. Keys are only ever added.

| Key | Meaning |
|---|---|
| `schema`, `contract_version` | `"tritium-identify/1"`, `1` |
| `path`, `supported` | the path, and whether this binary can serve it |
| `reason` | when unsupported: why, as one line (for example "calibration cache, not a model", or "needs a cuda build") |
| `format` | one of `salt-bundle-v3`, `bitnet-gguf`, `salt-q2_0-gguf`, `qwen35-gguf`, `qwen4exp-gguf`, `converted`, `typed-trit`, `qtea`, `qwen4-ternary`, `salt-v2-package` |
| `family`, `architecture`, `quant`, `params_b` | what the model is |
| `level` | `production`, `compatibility` or `experimental`, from the qualification evidence |
| `devices` | backends that can run it, for example `["cuda"]` |
| `requires` | build features and device floor, for example `{"features":["host-qtea"],"min_cuda_arch":"sm_89"}` |
| `capabilities` | `sampling` (list of honoured controls), `tools`, `logprobs`, `thinking`, `vision`, `embeddings` |
| `memory` | `weights_bytes`, `state_bytes`, `kv_bytes_per_token`, `index_bytes_per_token` |
| `context` | `trained_max`, plus `tiers[]` of `{name, max_ctx, vram_bytes, host_bytes}`. Tiers are `gpu`, where everything is resident, and `offload`, where KV lives in host memory |
| `launch` | the exact `tritium-serve` arguments that serve this model at each tier |

Identification lives in one module, grown from `tritium-ai`'s `Artifact`, and
is reused by `--identify`, `--probe`, `--source` and `tritium show`. Managers
never parse Tritium formats.

### 2. Probe v2

`--probe [--source <path>]` keeps every `tritium-serve-probe/1` key and adds
the following:
- `schema: "tritium-serve-probe/2"`;
- `contract_version`;
- with `--source`, the same `identify` object.

It now covers all five existing source flags, not only bundles.

### 3. One source flag

`--source <path>` detects the format and loads it. The existing
`--bundle`, `--model`, `--converted`, `--typed` and `--qtea` flags remain as
aliases with unchanged meaning.

For typed and QTEA sources, the load configuration that `--typed` and `--qtea`
require is generated from identification. `--source` binds loopback only, as
those flags already do.

### 4. HTTP

These are additions to the existing routes. Nothing is removed.

- **`/health`:** `GET /health` becomes an alias of `/healthz`.
- **Request tolerance:** every route accepts the full OpenAI chat request
  shape, and the Qwen4 route loses `deny_unknown_fields`. Each field falls into
  one of three groups:
  - **Honoured:** it changes the output and the model supports it.
  - **Ignored:** it has no effect on output, such as `user`, `metadata`,
    `cache_prompt`, `parallel_tool_calls` without tools, or a sampler at its
    neutral value (`repeat_penalty: 1`, `presence_penalty: 0`).
  - **Refused with 400:** it would change the output and is not supported.
    The error names the field, using the existing `invalid_request_error`
    envelope.
  - The capability lists in `--identify` say which group each field falls into
    for each model.
- **Content arrays:** `content` may also be an array of `{type:"text"}` parts.
  Any other part type is refused.
- **Sampling:**
  - `temperature > 0` samples, even without `top_p`.
  - `top_k`, `min_p` and `seed` are honoured on every format.
  - Defaults are unchanged: temperature 1 on the shared route, greedy on the
    Qwen4 route when `temperature` is omitted.
- **Tools:**
  - `tools` and `tool_choice` are rendered through the model's own chat
    template.
  - Calls come back as OpenAI `tool_calls`, both in responses and as streamed
    deltas, with `finish_reason: "tool_calls"`.
  - Models whose `capabilities.tools` is false refuse `tools` with 400.

### 5. Context and memory

- Qwen4 serves past 2,048 tokens through the QSA indexer path.
- The `gpu` tier is as large as device memory allows. The `offload` tier
  reaches 1,048,576 tokens by keeping the full K/V in pinned host memory: the
  QSA index keys stay on the device, and each step fetches only the selected
  blocks.
- `--ctx` picks the tier.
- `--identify` reports VRAM and host bytes for every tier, so a manager can
  schedule both.

### 6. Versioning and conformance

- **Versioning:** `contract_version` is an integer. Additive changes keep it;
  a removal or a change in meaning increments it, with an ADR.
- **Tritium's side:**
  - `crates/tritium-serve/tests/contract.rs` checks every v1 rule against CPU
    fixtures, one per format where the format allows.
  - Golden `--identify` and `--probe` outputs are checked into
    `docs/serving/contract-v1/`.
- **LAMU's side:** LAMU pins contract v1 and tests against those golden files
  and a fake engine.

### 7. Ownership

LAMU owns lifecycle, residency, scheduling, scan, registry, auth and UI.
Tritium owns this contract and its conformance.

ADR 0045's rule that "neither edits the other's repository" is replaced: one
effort may change both, provided LAMU pins a published contract version and
neither side depends on unpublished behaviour.

## Amendment to ADR 0193 (dated 2026-12-22)

This amendment takes effect only once the owner accepts this ADR. It unfreezes
exactly the following:

- **Engine surface:**
  - the `tritium-serve` flags `--identify`, `--source` and `--probe` schema v2;
  - `/health`;
  - the HTTP request-tolerance, content-array, sampling, tool and context rules
    in Decision §4–§5.
- **Qwen4 behaviour:** "greedy Qwen4" in ADR 0193's preserved list becomes
  "greedy Qwen4 by default". Sampling is now opt-in per request.
- **`tritium serve`:** it may delegate to the `tritium-serve` engine. Its own
  flags and output stay frozen.

Everything else in ADR 0193 stays frozen.

**Migration.** Nothing breaks for existing users:
- Every existing flag, route, default and response field keeps its meaning.
- Clients that sent unknown fields to the Qwen4 route used to get 400 and now
  get a response.
- Clients that sent `temperature` without `top_p` used to get greedy output and
  now get sampled output. That is the documented OpenAI meaning, and it is
  noted in the changelog.

**Tests.**
- Before each snapshot change, `scripts/check-inference-freeze.py` is updated
  in the same PR.
- The contract suite (§6) and the existing smoke, wire and device gates stay
  required.
- Greedy output on every format must stay byte-identical to pre-amendment
  output on the same build.

**Rollback.** Each addition lands in its own PR and is reverted by PR. Clients
that used only pre-0200 surface see no difference after a revert. No model
files or evidence are modified.

## Consequences

- **Freeze snapshot:** `tritium-serve` gains public flags and a second probe
  schema, so `scripts/check-inference-freeze.py`'s snapshot grows in step with
  each PR.
- **Formats that load only in tests now need serve paths:** Bonsai 2 `qwen35`
  GGUF, `qwen4exp` GGUF, the standalone SALT V2 package and SALT Q2_0 GGUF.
  For SALT Q2_0, `--model`'s BitNet-only architecture lock is lifted.
- **Qwen4 sampling:** sampling in the resident CUDA decode path, plus
  speculative rejection sampling for MTP, become correctness-critical code with
  their own gates. MTP stays exact-greedy when sampling is off.
- **Long context:** the 1M offload tier needs about 22 GB of host memory per
  loaded Qwen4 and minutes to prefill a full prompt. LAMU therefore makes 1M
  opt-in per model and defaults to the `gpu` tier.
- **Not part of v1:**
  - continuous batching for non-GGUF sources;
  - LAMU driving `/v1/tree/*`;
  - `/v1/completions` and `/v1/embeddings`.

## Validation

- The contract suite is green in Tritium CI on every promotion. LAMU's pinned
  tests are green in LAMU CI.
- `--identify` on every real model on disk reports the right format and level,
  and refuses `.trit` calibration caches.
- On the 4090, under a `gpu-lease` lease:
  - `lamu model scan` registers every model with no edits.
  - Greedy output through `lamu chat` is byte-identical to direct
    `tritium-serve`, with at most 5% tokens-per-second overhead.
  - Seeded sampling reproduces.
  - Speculative sampling matches serial sampling's distribution.
- Long context:
  - QSA output equals dense attention at 2,048 tokens or fewer.
  - Long-context evals pass at the `gpu` tier and at 1M with offload.
- A `lamu launch` coding-harness session on Qwen4 completes a multi-step tool
  task.
- Revisit if LAMU needs behaviour the contract does not describe. That is a v2
  question, not a side channel.
