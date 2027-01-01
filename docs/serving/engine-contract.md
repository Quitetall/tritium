# tritium-serve engine contract

What an engine manager (LAMU, systemd, a container runtime) may rely on when it
launches `tritium-serve` as an OpenAI-compatible inference engine, the way it
would launch `llama-server` or `vllm serve`. Additions keep the existing
keys, flags and codes; removing or changing one is a contract change
([ADR 0200](../adr/0200-lamu-engine-contract-v1.md), which supersedes ADR 0045).

## Binaries

`tritium-serve` links the backends it was built with. A plain build links `cpu`
only; `--features cuda` adds `cuda`. Do not assume a backend: ask the binary
(`--probe`, below). Two builds may coexist on one machine under different names
(for example `tritium-serve` CPU-only and `tritium-serve-cuda`).

## Contract version

This is **engine contract v1** ([ADR 0200](../adr/0200-lamu-engine-contract-v1.md)).
`--probe` and `--identify` report `contract_version: 1`. Additive changes keep
the number; a removal or a change in meaning increments it, with an ADR. Golden
`--identify` and `--probe` outputs for small synthetic fixtures are checked in
under [`contract-v1/`](contract-v1/) (paths normalised to `<fixtures>`, version
fields to `<version>`); `crates/tritium-serve/tests/identify_contract.rs`
regenerates and compares them. `identify-*.json` and `probe-*.json` are what a
CPU-only build prints; `identify-*-cuda.json` are what a cuda build prints for
the formats whose answer depends on the build (Qwen4, BitNet GGUF, bundle).
Every other fixture identifies the same on both builds, which the test checks.

## Identify

    tritium-serve --identify <path>

Prints one JSON object (schema `tritium-identify/1`) on stdout and exits 0,
including when the path is not a model. It reads manifests, configs and
container headers only: it loads no weights and touches no device. It exits 1
only when the path cannot be read. Keys are only ever added; every key below is
always present, with `null` where the value is unknown or does not apply.

| Key | Meaning |
|---|---|
| `schema`, `contract_version` | `"tritium-identify/1"`, `1` |
| `path` | the path as given |
| `supported` | whether **this binary** can serve the path (a CPU build cannot serve a CUDA-only format) |
| `reason` | when unsupported, why, as one line; `null` when supported |
| `format` | one of `salt-bundle-v3`, `bitnet-gguf`, `salt-q2_0-gguf`, `qwen35-gguf`, `qwen4exp-gguf`, `converted`, `typed-trit`, `qtea`, `qwen4-ternary`, `salt-v2-package`; `null` when not recognised |
| `family`, `architecture`, `quant` | what the model is |
| `params_b` | parameters in billions, counted from tensor metadata; `null` where the format does not record it cheaply |
| `level` | `production`, `compatibility` or `experimental` |
| `devices` | backends that can run the format, e.g. `["cpu", "cuda"]` |
| `requires` | `features` (cargo features of `tritium-serve`, e.g. `["cuda"]`) and `min_cuda_arch` (`null` until recorded) |
| `capabilities` | `sampling` (honoured controls), `tools`, `logprobs`, `thinking`, `vision`, `embeddings` |
| `memory` | `weights_bytes`, `state_bytes`, `kv_bytes_per_token`, `index_bytes_per_token`, `streamed_bytes` (an addition: bytes read from disk per lookup, never held in memory) |
| `context` | `trained_max`, and `tiers[]` of `{name, max_ctx, vram_bytes, host_bytes}` |
| `launch` | per tier this binary can launch, the exact `tritium-serve` arguments; `{}` when unsupported |

What is detected today:

| `format` | Detected by | `supported` in this release |
|---|---|---|
| `qwen4-ternary` | directory with `tritium-ternary.json`; the layer and preserved safetensors headers and the source `config.json` are opened, and the source `generation_config.json` and `tokenizer-compat/` tokenizer, tokenizer config and chat template must exist | cuda build: yes, `--source <dir> --backend cuda`. CPU build: no, "Qwen4 needs a cuda build" |
| `bitnet-gguf` | `GGUF` magic, `general.architecture` `bitnet` or `bitnet-b1.58`, I2_S, TQ1_0, TQ2_0 or Q2_0 tensors | yes, `--model` |
| `salt-bundle-v3` | directory with `tritium.json` `schema_version: 3` (the same reading as `--probe --bundle`) | yes, `--bundle`, if the `compact-v1` profile file is present |
| `converted`, `typed-trit`, `qtea` | `model.tslb`; `.trit` manifest with `levels` + `architecture`; `.trit` manifest profile `tritium.qtea-*` | no: not yet described by `--identify`; they still load through `--converted`, `--typed` and `--qtea` |
| `qwen35-gguf`, `qwen4exp-gguf`, `salt-q2_0-gguf`, `salt-v2-package` | GGUF architecture `qwen35` / `qwen4exp`; a non-BitNet GGUF with Q2_0 tensors or a SALT export key; `TSLT2PKG` magic | no: not yet served by this binary |

Anything else is refused with a reason, `format: null`: `.trit` caches and
other typed payloads ("calibration cache (tritium.calibration-cache.v1), not a
model"), GGUFs of other architectures, unrecognised files, and directories with
no model manifest.

`level` comes from the repository's own statements: `bitnet-gguf` is
`compatibility` (`--model` is "compatibility serving" in `--help`); a bundle is
`production` ("production path") unless `complete_model` is `false`, which makes
it a measured research bundle and `experimental`; `qwen4-ternary` is
`experimental` while the flagship's release gates are open (README).

`capabilities.sampling` lists the request controls that change the output.
The shared route lists `greedy`, `temperature`, `top_k`, `top_p`, `min_p` and
`seed`: `temperature` 0 is greedy, any other value samples, shaped by the
others (see "HTTP requests (v1)" below). Qwen4 lists `greedy` only: its route
refuses `temperature > 0` and `logprobs` (see "Greedy-only route (Qwen4)"
below). Use the reported `tools` capability for Qwen4. Vision and embeddings remain unavailable.

`memory` and `context`:

- `weights_bytes` is the weights held in memory at serve time, as stored: the
  GGUF tensor-data section; the bundle's `compact-v1` `resident_bytes`; for
  Qwen4 the checkpoint files the resident executor uploads (manifest, preserved
  tensors, layer files).
- `streamed_bytes` is data read from disk row by row while serving and never
  held in memory, so it is not part of any tier budget. For Qwen4 it is the PLE
  n-gram table (about 160M rows: B3 56 or T2 68 bytes per row from
  `ple-t2.safetensors`, else the source checkpoint's bf16 rows), which
  `Qwen4PleShardTable` reads with positioned reads behind at most a small fixed
  row cache. It is 0 for formats without such a table.
- `kv_bytes_per_token` is the K/V cache as the executor allocates it: f32 keys
  and values on every full-attention layer (BitNet: the CPU `KvCache` and the
  CUDA default `TRITIUM_KV=f32`; bundle: the fast tier; Qwen4: the resident
  executor at the GPU tier maximum).
- `state_bytes` is fixed per-sequence state: DeltaNet convolution and recurrent
  state, the Qwen4 PLE convolution history and its MTP drafter's fixed
  2,048-position K/V. `index_bytes_per_token` includes the QSA index when enabled.
- Tiers: `gpu` (everything resident on the device), `cpu` (host only; an
  addition to ADR 0200's `gpu`/`offload`, for formats a CPU build serves), and
  `offload` (mapped host KV for long Qwen4). `vram_bytes`/`host_bytes` are
  `weights_bytes + state_bytes + max_ctx * kv_bytes_per_token` on the side that
  holds the model, excluding the backend's context, scratch and allocator
  slack (a few hundred MB on CUDA). Qwen4's `gpu` tier reports the loader's
  free-memory floor at its maximum. BitNet's `gpu` tier reports the CUDA
  backend's own allocations (`tritium_cuda::footprint`): every layout it keeps
  of the weights and embedding, the KV and one prompt as long as the context;
  only the CUDA context and allocator slack are excluded. The CUDA backend
  sizes BitNet's KV from the GGUF's context length, not from `--ctx`, so the
  tier's `max_ctx` is that length. Optional tier `windows` contain
  `max_ctx`, `vram_bytes`, `host_bytes` and `kv_type`. Select the smallest
  inclusive bound covering the launch context and use its budgets in
  place of the tier estimates. With no match retain the tier estimates. `null` marks a
  footprint not modelled yet (for example host memory of a CUDA tier).

## Probe

    tritium-serve --probe [--bundle <dir>] [--source <path>]

Prints one JSON object (schema `tritium-serve-probe/2`) on stdout and exits 0,
without loading a model or touching a device. It keeps every
`tritium-serve-probe/1` key. Keys are only ever added.

| Key | Meaning |
|---|---|
| `schema` | `"tritium-serve-probe/2"` |
| `contract_version` | `1` |
| `version`, `version_line` | crate version; the `--version` line with source identity |
| `backends` | backends linked into this binary, e.g. `["cpu", "cuda"]` |
| `numerics` | tiers this binary can serve: `"exact"`, plus `"fast"` on CUDA builds |
| `fast_max_context` | the fast tier's largest context in tokens, or `null` |
| `endpoints` | HTTP routes served |
| `bundle` | present with `--bundle`: see below |
| `identify` | present with `--source <path>`: the `--identify` object for that path |

With `--probe`, a `--source` path that cannot be read exits 1.

`bundle` (read from the bundle's `tritium.json` and `config.json`):

| Key | Meaning |
|---|---|
| `path`, `artifact_kind`, `schema_version`, `admission_id`, `source_revision` | bundle identity |
| `complete_model` | `false` means a measured research bundle |
| `needs_allow_incomplete_bundle` | the launch must pass `--allow-incomplete-bundle` (loopback only) |
| `default_profile` | the profile served when `--profile` is omitted |
| `profiles[]` | `name`, `file`, `present` (file exists), `package_id`, `resident_bytes`, `serialized_bytes` |
| `max_position_embeddings` | the model's trained context window |
| `fast_kv_bytes_per_token` | fast tier KV cost per context token (f32 K+V, full-attention layers) |
| `fast_state_bytes` | fast tier fixed recurrent + convolution state |

Device memory for a fast-tier launch is about `resident_bytes + fast_state_bytes
+ ctx * fast_kv_bytes_per_token`, plus a few hundred MB of CUDA context and scratch.

## Source

    tritium-serve --source <path> [options]

`--source` (ADR 0200 §3) identifies `<path>` exactly as `--identify` does, then
serves it as the flag for its format would:

| `format` | Served as |
|---|---|
| `qwen4-ternary` | the Qwen4 resident path; cuda builds only, with `--backend cuda` |
| `bitnet-gguf` | `--model <file>` (a directory holding one `.gguf` serves that file) |
| `salt-bundle-v3` | `--bundle <dir>` |

`--source` is the only way to serve Qwen4 from `tritium-serve`; `--bundle`,
`--model`, `--converted`, `--typed` and `--qtea` keep their meaning. `--source`
binds loopback only and has no `--config` or `TRITIUM_*` form. A path this
build cannot serve exits before loading anything, with `--identify`'s `reason`:
`fatal[backend_unavailable]` (3) when a cuda build would serve it (Qwen4 on a
CPU build), `fatal[model_invalid]` (5) otherwise. An unreadable path exits 1.

For Qwen4, `--ctx` sets the context the resident executor allocates, at most
the selected tier's `max_ctx`; `--raw-tokens`,
`--spec`, `--draft-model`, `--batch-slots` above 1 and `--kv-pool-tokens` are
refused. The model loads on `cuda:0` of the visible devices
(`CUDA_VISIBLE_DEVICES`). Loading fails as `backend_init` (4) when the device
cannot be opened, `out_of_memory` (6) below the loader's free-memory floor
for that window, and `model_invalid` (5) otherwise. Requests are served by the
greedy-only route below. `tritium serve` (tritium-cli) runs the same loader,
generator and route.

## Launch flags an engine manager needs

| Flag | Meaning |
|---|---|
| `--source <path>` | model source detected from the path (above); loopback only |
| `--bundle <dir>` / `--model <gguf>` / `--converted <dir>` | model source, exactly one of these or `--source` |
| `--profile <name>` | bundle profile (default `compact-v1`) |
| `--backend cpu\|cuda` | must be one of the probe's `backends` |
| `--numerics exact\|fast` | bundle numerics tier. `exact` (default): bit-identical host forward. `fast`: the device-resident CUDA executor, gated on relative error and greedy agreement against `exact` (`qwen36_resident_parity`); falls back to `exact` where it cannot run (a non-bundle source, the CPU backend, a bundle it does not serve, a request longer than its context); the fallback is noted on stderr, never an error. Must be one of the probe's `numerics`. |
| `--ctx <N>` | context size: the most prompt + completion tokens one request may use, the same quantity as `llama-server -c`. Also sizes the fast tier's KV (capped at `fast_max_context`). |
| `--host <ip>` `--port <N>` | bind address; non-loopback requires `TRITIUM_AUTH_TOKEN(S)` |
| `--model-id <s>` | the id `/v1/models` reports and responses carry |
| `--allow-incomplete-bundle` | admit a measured research bundle; loopback only |

Launch flags also have `--config <json>` forms (kebab-case keys), and the model,
profile, backend, numerics and ctx flags have `TRITIUM_BUNDLE`, `TRITIUM_PROFILE`,
`TRITIUM_BACKEND`, `TRITIUM_NUMERICS` and `TRITIUM_CTX` forms. Precedence is
defaults < config file < environment < CLI.

## Lifecycle and readiness

1. The process validates arguments (for `--bundle`, including that the binary
   was built from one clean Git revision; a dirty build exits 1 at once), then
   loads the model and runs a short
   deterministic generation as a self-test and warm-up, so one-time device
   setup (kernel compiles, graph capture) is done before readiness and the
   first request is not slow. **Nothing listens during this phase:**
   connections to the port are refused. Loading a 12 GB bundle takes on the
   order of 1-2 minutes.
2. It then binds `--host:--port`. From that moment:
   - `GET /healthz` (liveness) returns 200 while the decode worker runs, 503
     if it has stopped.
   - `GET /readyz` (readiness) returns 200 only while the worker runs, the
     server is not draining, the backend has not faulted and the admitted
     artifact is serving; otherwise 503. This is the endpoint to poll.
   - `GET /v1/models` lists exactly one model, whose `id` is `--model-id`.
3. `SIGTERM` or `SIGINT` drains in-flight requests, then exits 0.

A manager should treat "connection refused" as "still loading" until its own
timeout, and read the exit status and stderr if the process exits first.

## HTTP requests (v1)

Engine contract v1 (ADR 0200 §4) for `POST /v1/chat/completions` on the shared
route. The Qwen4 route applies the same table with its sampling fields
reclassified ("Greedy-only route (Qwen4)" below).
`GET /health` is an alias of `GET /healthz`: same handler, same status codes,
same body.

Every field of the OpenAI chat request falls into one class:

- **honoured:** it changes the output and the engine implements it.
- **ignored:** it is accepted and has no effect on the output.
- **neutral only:** ignored at its neutral value; any other value is refused
  with HTTP 400, `type: "invalid_request_error"`, and `param` naming the field.

A `null` field counts as absent. A field not in the table, OpenAI or vendor, is
ignored. The table is `REQUEST_FIELDS` in `crates/tritium-serve/src/dto.rs`; a
contract test keeps the two identical.

| Field | Class | Rule or neutral value |
|---|---|---|
| `model` | honoured | the served id or `default` |
| `messages` | honoured | content is a string or text parts |
| `stream` | honoured | SSE deltas |
| `stream_options` | honoured | `include_usage`; other keys ignored |
| `max_tokens` | honoured | >= 1 |
| `max_completion_tokens` | honoured | alias of `max_tokens`; must agree with it |
| `temperature` | honoured | [0, 2]; 0 is greedy; default 1 |
| `top_p` | honoured | (0, 1]; default 1 |
| `top_k` | honoured | <= 0 disables; llama.cpp extension |
| `min_p` | honoured | [0, 1]; 0 disables; llama.cpp extension |
| `seed` | honoured | reproducible sampling |
| `stop` | honoured | up to 4 non-empty strings |
| `logprobs` | honoured | per-token logprobs |
| `top_logprobs` | honoured | [0, 20]; needs `logprobs` |
| `chat_template_kwargs` | honoured | `enable_thinking` only |
| `user` | ignored | |
| `metadata` | ignored | |
| `store` | ignored | |
| `service_tier` | ignored | |
| `prompt_cache_key` | ignored | |
| `safety_identifier` | ignored | |
| `prediction` | ignored | latency hint only |
| `cache_prompt` | ignored | llama.cpp extension |
| `parallel_tool_calls` | ignored | tools are refused |
| `n` | neutral only | 1 |
| `presence_penalty` | neutral only | 0 |
| `frequency_penalty` | neutral only | 0 |
| `repeat_penalty` | neutral only | 1 (llama.cpp extension) |
| `logit_bias` | neutral only | `{}` |
| `response_format` | neutral only | `{"type":"text"}` |
| `tools` | neutral only | `[]` |
| `tool_choice` | neutral only | `"none"` or `"auto"` |
| `functions` | neutral only | `[]` |
| `function_call` | neutral only | `"none"` or `"auto"` |
| `modalities` | neutral only | `["text"]` |
| `audio` | neutral only | none (only null) |
| `reasoning_effort` | neutral only | none (only null) |
| `verbosity` | neutral only | none (only null) |
| `web_search_options` | neutral only | none (only null) |

The shared route refuses tools. A
request with `tools: []` or no tools is served.

**Content.** A message's `content` is a string or an array of
`{"type":"text","text":...}` parts. Parts are concatenated in order with no
separator, as Hugging Face chat templates render them; other keys in a part
are ignored. Any other part type (`image_url`, `input_audio`, ...) is refused
with 400, `param: "messages"`, and a message naming the part type.

**Sampling.** `temperature: 0` is greedy (argmax) whatever else is set, and
its output is unchanged by this contract. Any `temperature > 0` samples; it no
longer needs `top_p`. The truncation order is llama.cpp's default sampler
sequence:

1. drop non-finite logits;
2. `top_k`: keep the `k` highest logits (absent or `<= 0`: keep all);
3. `top_p`: keep the smallest prefix whose probability mass, at temperature 1
   over the tokens still kept, reaches `top_p` (absent: 1, keep all);
4. `min_p`: keep tokens whose temperature-1 probability is at least `min_p`
   times the most likely token's (absent: 0, keep all);
5. temperature: divide the survivors' logits by `temperature`, renormalize,
   and draw one token.

At least one token always survives; ties keep vocabulary order. Draws are
seeded from `seed` and the decode step, so a fixed seed reproduces the output
on the same build and decode path (the plain, batched and speculative paths
draw differently). An absent `seed` uses a fixed default, so
unseeded requests are reproducible too. Defaults are unchanged: `temperature`
1 on the shared route.

### Greedy-only route (Qwen4)

Qwen4 decodes greedily only (`capabilities.sampling: ["greedy"]`). Its route
accepts the full request shape above, with these fields reclassified; every
other field except function calls follows the shared table. When `tools`
is advertised, the route accepts function schemas, tool messages and
assistant call history, `parallel_tool_calls` and `tool_choice` (auto, none,
required or named). See [native calls](../../crates/tritium-serve/README.md#qwen4-long-context-and-native-function-calls)
for validation and streaming limits. The sampling table is
`GREEDY_ONLY_FIELDS` in `crates/tritium-serve/src/dto.rs`; a contract test keeps
the two identical.

| Field | Class | Rule or neutral value |
|---|---|---|
| `temperature` | neutral only | 0 (greedy); default 0 |
| `top_p` | ignored | no effect on greedy decoding |
| `top_k` | ignored | no effect on greedy decoding |
| `min_p` | ignored | no effect on greedy decoding |
| `seed` | ignored | no effect on greedy decoding |
| `logprobs` | neutral only | `false` |
| `top_logprobs` | neutral only | none (only null) |

An omitted `temperature` is 0 on this route, so a request that sets only
`top_p`, `top_k`, `min_p` or `seed` is greedy and those fields have no effect,
as on the shared route at `temperature: 0`. Any other `temperature` is refused
with 400, `param: "temperature"`. `chat_template_kwargs.enable_thinking`
defaults to `false` here. The route serves the context the model was launched
with (`--ctx`, at most 2,048 tokens today).

## Exit codes

| Code | Class (`fatal[<class>]`) | Meaning |
|---|---|---|
| 0 | | clean exit (`--help`, `--version`, `--probe`, `--identify` of a readable path, or drained shutdown) |
| 1 | | any other error, including invalid arguments or configuration |
| 3 | `backend_unavailable` | the requested `--backend` is not linked into this binary |
| 4 | `backend_init` | the backend is linked but failed to initialize (no device, driver) |
| 5 | `model_invalid` | the model, bundle or profile could not be loaded or admitted |
| 6 | `out_of_memory` | an allocation failed while loading or preparing the model |
| 7 | `bind` | the listener could not bind (for example, the port is in use) |
| 8 | `self_test` | the startup self-test decode failed |

A classified failure writes exactly one line to stderr:

    tritium-serve: fatal[<class>]: <message>

Other errors write `tritium-serve error: <message>`.

## Environment and secrets

`tritium-serve` reads only documented variables: the `TRITIUM_*` launch
overlays, `TRITIUM_AUTH_TOKEN` / `TRITIUM_AUTH_TOKENS` (bearer tokens for
non-loopback binds), and diagnostic `TRITIUM_*` tuning switches. It reads no other credentials and
makes no network requests beyond its own listener.
