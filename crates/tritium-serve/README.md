# tritium-serve

OpenAI-compatible serving for ternary models: continuous batching, paged KV, speculative decoding.

Part of [Tritium](https://github.com/Quitetall/tritium) — Apache-2.0 infrastructure for
quantizing, training, and serving additive-ternary ({-1, 0, +1}) neural networks with
exact byte accounting and receipt-backed benchmarks.

See the [repository README](https://github.com/Quitetall/tritium#readme) and the
[book](https://github.com/Quitetall/tritium/tree/main/docs/book) for usage.

## Source chat controls

Chat completions accept this optional Tritium extension in buffered or SSE mode:

```json
{
  "model": "default",
  "messages": [{"role": "user", "content": "Hi"}],
  "max_tokens": 64,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

This supplies a boolean to the loaded tokenizer's own chat template; it does
not rewrite the template, enforce output policy or guarantee a final answer.
A template may ignore it. Omission, outer `null` and `{}` preserve source
defaults. A present `enable_thinking` must be a non-null boolean. Unknown nested
keys, duplicate fields and nonboolean values are rejected. This is not an
arbitrary Hugging Face keyword map or a field supported by every compatible server.

Unsupported explicit controls and missing/refused source rendering return
HTTP400 before tokenization or generation, without legacy formatting fallback.
Omitting controls preserves the existing fallback only when no source template
exists; declared template errors never fall back. Clients that support extension
request bodies can send the object there. No serving default is changed.

## Explicit host QTEA candidates (experimental)

Build `tritium-serve` with `--features host-qtea` and run:

```text
tritium-serve --qtea /absolute/load.json --host 127.0.0.1 --port 8080
```

`TRITIUM_QTEA` and the launch config's `qtea` key select the same source, with
the existing file/environment/CLI precedence. It is exclusive with every other
model source. The strict load JSON is shared with CLI generation through
[`QteaLoadConfig`](../tritium-nn/README.md#explicit-qtea-command-request-experimental).
It loads the actual packed model, tokenizer and template into the existing
common runner and OpenAI HTTP/SSE paths. The tokenizer's EOS is used. Missing
source template refuses startup, rather than inventing a family formatter.

This path requires CPU, loopback and one stream. Raw-ID chat, speculative/draft,
batching and paged-KV selections refuse before model/backend initialization.
QTEA matrices stay packed, with scalar-host execution and no GPU/dense fallback.
Readiness reports `production_artifact=false`, no production startup receipt,
host execution and the actual bounded context/segment. Logical caps do not
measure RSS; HTTP200 from a synthetic model is not pretrained coherence,
original-source authentication, security clearance or release qualification.
The explicit hybrid load profile is described in the shared NN contract; its
language/MTP matrices stay packed and MTP remains Unverified. Real-model capture
and physical/runtime/quality release gates remain open.

## Typed portable candidates

`--typed /absolute/path/load.json` loads a complete selected `.trit` level through
the common `tritium_nn::load` interface and streams its standard or hybrid
language graph through `RunnerGenerator`. It uses the real embedded tokenizer,
not a raw-ID substitute. `TRITIUM_TYPED` and the strict launch config's `typed`
key select the same source. Exactly one source is allowed.

The separate load JSON uses snake_case and requires every field below. These
are illustrative ceilings, not a capacity recommendation for any model:

```json
{
  "path": "/models/example/model.trit",
  "level": "imported",
  "max_source_bytes": 1073741824,
  "max_manifest_bytes": 1048576,
  "max_directory_bytes": 1048576,
  "max_config_bytes": 1048576,
  "max_tensor_bytes": 33554432,
  "max_decoded_tensor_bytes": 134217728,
  "max_payload_bytes": 4294967296,
  "native_only": false
}
```

```bash
tritium-serve --typed /models/example/load.json --backend cpu --port 8099
```

The load JSON is capped at 16KiB and rejects missing/unknown fields, nonpositive
limits, relative model paths and absent explicit levels before backend init.
The backend payload cap is not a total RSS/KV/tokenizer/concurrency ledger;
`native_only` rejects backend-declared emulation, not all dense tensors. Choose
ceilings from the actual package and separately assess machine capacity.

Optional `stream_limits` bounds the selected context, each native forward segment
and the existing logical host-cache plan. Serving splits longer prompts into
segments; hybrid DeltaNet continuation stays one token. The selected capacity,
not the source model's maximum, bounds requests/completions.

To require resource-admitted encoded matrix streaming, add `streamed_resources`
and explicit `stream_limits` to the complete load JSON. This selects the common
`load_streamed_with_resources` path, without decoded-upload fallback:

```json
{
  "stream_limits": {
    "max_context": 4096,
    "max_segment_tokens": 128,
    "max_host_cache_payload_bytes": 1073741824
  },
  "streamed_resources": {
    "max_source_workspace_bytes": 67108864,
    "max_host_workspace_bytes": 536870912,
    "max_device_workspace_bytes": 0,
    "max_retained_host_bytes": 2147483648
  }
}
```

These are illustrative ceilings, not model-fit recommendations. Existing
`max_payload_bytes` bounds aggregate native matrix payload; the four additional
ceilings cover concurrent source work, backend-declared host/device upload work,
and preserved widened values plus host cache. A zero device-workspace ceiling
is allowed only when the backend explicitly plans zero. Other ceilings must be
positive. Unknown streaming/resource support refuses before matrix upload.
Reservations follow the loaded runner into the serving worker; failure drops
private partial handles. Preserved host vectors retain their bounded decode path.
Metadata/tokenizer heaps, allocator/driver/pinned costs, host execution scratch
and resident host metadata remain excluded: this is logical admission, not
complete physical fit.
CUDA streams into unpublished device storage using bounded host windows. Its
logical plan charges192KiB additive/384KiB dense host upload workspace, including
its bounded pinned double buffers, plus a
4-byte additive device validation flag. Additive CUDA requests must therefore set
`max_device_workspace_bytes` to at least4; zero deliberately refuses that cost.
Driver registration/page-rounding/compiler/allocator overhead and physical peaks
remain unknown. Per-buffer completion events protect reuse and cleanup; final
stream checks still precede exposure. Actual overlap/throughput is not qualified.
`streamed_resources` also supports explicit `resident_device_f32` execution.
For that combination, `max_payload_bytes` must cover the entire configured
`execution.max_device_payload_bytes` envelope. The caller's payload ledger
reserves that full ceiling before weight upload, including matrices and resident
vectors/cache/workspace; matrix leases do not charge the parent twice. The real
loader compiles the resident structural payload plan from the admitted source
metadata before full tensor decoding or upload. The declared matrix sum must
match the upload plans and its complete total must fit the envelope. Unknown
planning, an unavailable/changed backend ceiling, or insufficient capacity
refuses rather than falling back to host execution. Before graph construction,
the loader rechecks the frozen declaration; the CUDA factory uses the same
planner and its reported payload must match before the model is exposed.

Readiness keeps `payload_bytes` as the exact declared matrix payload and adds
`resident_device_payload_limit` only for a reserved resident envelope, together
with `resident_device_payload_plan` (matrix, preserved-vector, state, workspace
and total logical bytes). Host admissions omit both optional fields. The
separate `runtime_info.resident_payload_bytes` is the actual declared graph
payload and must equal that planned total. A reserved ceiling and a structural
plan are neither measured VRAM nor proof of physical fit.
Runner retains the envelope until its executor has dropped, including after
handoff to the worker. Omitting `streamed_resources` preserves the explicit
compatibility loader and does not invent resource admission.

Optional `execution` defaults to `{"kind":"host"}`. To request the common CUDA
device-f32 graph, build with `--features cuda`, use `--backend cuda`, and merge:

```json
{
  "max_payload_bytes": 17179869184,
  "stream_limits": {
    "max_context": 4096,
    "max_segment_tokens": 128,
    "max_host_cache_payload_bytes": 1073741824
  },
  "execution": {
    "kind": "resident_device_f32",
    "max_device_payload_bytes": 17179869184
  }
}
```

These are illustrative fields to merge into the complete load JSON, not a
standalone load config or model capacity recommendation. Resident mode requires
explicit positive stream/device limits. Unsupported backends/graphs or exceeded
bounds fail without host fallback. This arithmetic profile is not host bit-exact
or independently quality/performance qualified. Weight-upload and resident-graph
payload caps cover different domains; neither is a complete physical-memory ledger.

`GET /readyz` adds nullable `runtime_info`: actual `execution` (`host` or
`resident_device_f32`), admitted `max_context`, `max_segment_tokens` and logical
`resident_payload_bytes` (null for host). Unknown/legacy generators return null.
This snapshot is descriptive, not a receipt or inference/self-test probe.
Its nullable `resource_admission` reports the five covered logical byte domains
when resource admission was selected; compatibility loading returns null.
Neither this field nor successful streaming changes production readiness.

This route is loopback-only and unqualified. It rejects raw-token mode, spec,
draft, batching and KV-pool options. Hybrid MTP remains privately Unverified,
with no draft/tree authority. Source-bound templates take precedence; only their
absence permits the legacy QwenIm/Concat selection when no explicit controls
were requested. Strict schema-v3 bundle admission is unchanged.
Compatibility readiness means worker liveness: `production_artifact` is false,
`startup_receipt` is null, and it is not public-release clearance. Resident
real-model qualification, typed production readiness, complete memory admission and remaining
thin-surface migrations are still owed.

## Local converted models (legacy)

`tritium convert` directories can be served locally with the same OpenAI wire
contract. This path loads `model.tslb`, `config.json`, and the copied HF
tokenizer; it is a compatibility path and does not claim schema-v3 production
admission or release qualification.

```bash
target/release/tritium-serve \
  --converted /models/my-converted-model \
  --backend cpu \
  --model-id local-ternary \
  --port 8099
```

```bash
curl http://127.0.0.1:8099/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-ternary","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

`TRITIUM_CONVERTED` and the `converted` JSON configuration key provide the
same model-path setting. `--converted` cannot be combined with speculative
decoding, batching, raw token mode, or a draft model.

### Manual native-model serving checks

These ignored tests use real converted SALT weights and their HF tokenizer:

```bash
TRITIUM_SERVE_E2E=1 TRITIUM_CONVERTED_PATH=/models/my-converted-model \
  timeout 900 cargo test --locked -p tritium-serve --features e2e --test e2e \
  serve_e2e_converted -- --ignored --nocapture --test-threads=1
```

The smoke check requires a completion. The lifecycle check compares greedy
SSE text, finish reason and usage with a non-streaming reference, drops real
responses during observed worker prefill and decode phases, then requires worker/queue
recovery without backend faults and identical subsequent completions. Missing
opt-in or model inputs fail an explicitly selected test; default CI keeps these
tests ignored. The model must produce a content token for the declared prompt
to exercise decode disconnect. Execution timeouts are test bounds, not release
latency thresholds. The phase gauge does not pinpoint an individual native
checkpoint. This is in-process compatibility-router coverage, not
socket transport, strict schema-v3 readiness, paged-KV/memory qualification,
model-quality or performance evidence.

## Deployment configuration

Launch configuration is fail-closed and has one precedence order:

```text
built-in defaults < --config strict.json (or TRITIUM_CONFIG) < TRITIUM_* < CLI
```

The JSON file uses kebab-case keys and rejects unknown keys before model or
backend initialization. Example:

```json
{
  "bundle": "/models/qwen36-salt-v3",
  "profile": "compact-v1",
  "backend": "cpu",
  "queue-cap": 32,
  "max-completion-tokens": 4096
}
```

Every non-secret CLI setting has a matching uppercase `TRITIUM_*` variable
(for example `TRITIUM_BUNDLE`, `TRITIUM_BACKEND`, `TRITIUM_QUEUE_CAP` and
`TRITIUM_MAX_COMPLETION_TOKENS`). Bearer credentials remain environment-only:
use `TRITIUM_AUTH_TOKEN` or bounded rotation via `TRITIUM_AUTH_TOKENS`.

For orchestrated shutdown, opt into a separate loopback-only listener with
`--admin-host 127.0.0.1 --admin-port 9090` (or `admin-host`/`admin-port` in the
strict config). It exposes only `GET|POST /drain`, which sets the same one-way
drain flag as SIGTERM; it never serves model, health, readiness, or metrics
routes. Kubernetes `preStop` hooks should target `127.0.0.1` explicitly.

## Cancellation diagnostics

`GET /healthz` includes `cancellation` metadata in healthy and unhealthy
responses, under the same authentication policy as other probes. Schema
`tritium.cancellation-capabilities.v1` reports configured generation, tree
session/verify, model-draft, batch-prompt, batch-speculation and batch-decode
checkpoints separately. The snapshot is taken before worker handoff; probing
health does not build a resident model or run inference.

Legacy defaults report entry/token-delivery checks, not interruption of an
entered prefill. `unknown` is undeclared behavior; `not_enabled` is an
unconfigured route. `cooperative_if_available` is conditional on native route
availability and request eligibility, not a guarantee that the operation can
run. Ordinary lockstep batch decode reports `cooperative_boundaries`: queries
run outside capture/replay and between eager head rows, before a single
whole-batch commit. Successful cancellation publishes no row result or history
progress and preserves committed prefixes for peer retry. Running kernels and
graphs are not preempted: `kernel_preemption` is always false.

These declarations are descriptive, not evidence of rollback, cancellation
latency, resource reclamation or release readiness. `qualification` is always
`not_assessed`; `/readyz` and independent candidate-bound gates remain unchanged.

## Metrics

`GET /metrics` uses same authentication boundary as generation. Prometheus
exposition has fixed-cardinality labels and schema marker
`tritium_metrics_schema_info{version="1"}`. Paged-KV deployments expose:

- `tritium_kv_pool_capacity_tokens` — shared logical token capacity;
- `tritium_kv_pool_free_tokens` — current free logical tokens;
- `tritium_kv_pool_reservations_total` — successful page-reservation operations;
- `tritium_kv_pool_releases_total` — successful page-release operations.

Dense per-slot KV reports zero for all four pool metrics. Token gauges describe
allocator capacity, not serialized/resident model bytes or compression ratio;
use artifact byte gauges and startup receipt for physical-byte claims.

## OpenTelemetry traces

OTLP trace export is opt-in. Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` or
`OTEL_EXPORTER_OTLP_ENDPOINT` to enable the standard OTLP/HTTP protobuf exporter;
without either variable the server makes no telemetry export connection. The
server uses parent-based always-on sampling: root requests are sampled, while a
valid incoming W3C `traceparent` sampling decision is preserved. Export shutdown
is bounded to five seconds. Prompts, completions, auth tokens, and model names
are not emitted as trace attributes.

## Qwen4 long context and native function calls

The experimental `qwen4-long` feature extends the normal CUDA Rust build
for complete 35B-A3B checkpoints with QSA index tensors. Build the extra
FP16 module in a fresh copy of the pinned image bundle. Use the same
compiler and environment as the normal CUDA Rust producer.

```sh
bash crates/tritium-cuda-kernels/build-qsa-half.sh "$OXIDE" "$TRITIUM_CUDA_IMAGES"
cargo build --release --locked -p tritium-serve --features qwen4-long
tritium-serve-cuda --identify "$MODEL"
```

Install the resulting tritium-serve binary as tritium-serve-cuda for LAMU.
Use the engine's identify launch arguments. The GPU tier serves through
131,072 tokens. Dense attention runs through 2,048, indexed attention
above that. KV changes from FP32 to FP16 above 32,768. Above 131,072 the
FP16 KV is mapped host memory. At 1,048,576 tokens reserve 20 GiB pinned
plus 4 GiB host headroom. The index and arithmetic stay on the GPU.
Direct launches above 128K must also raise --max-prompt-tokens and
--max-total-tokens to the selected context and --max-prompt-bytes to
8388608. Input and output share the window. Expect long prefill times.
The loader refuses missing indexers, insufficient memory or a context
above the supported tier. Never infer the served limit from trained_max.

With the recorded Qwen4 template, function requests use the OpenAI
chat-completions shape. Send tools with type function, a unique name and
object parameters. The engine supports auto, none, required and named
function choice. It emits validated complete calls as tool_calls in a
whole message or indexed SSE deltas, with finish_reason tool_calls.
Return one tool message with the matching tool_call_id per call.
Execution and permission checks belong to the client. Validate arguments
against the application's full schema before executing them. The parser
checks nested parameter types, required names, enum, array lengths and extra keys.
Strict JSON Schema mode is refused. This remains greedy text generation.

In LAMU select the offload tier explicitly before requesting 1m. Use
the full model ID if qwen4 is ambiguous. Reload after changing tiers.

```sh
lamu model set qwen4 context_tier offload
lamu model set qwen4 context 1m
lamu chat -m qwen4
```

To return to interactive GPU use, set context to 32k and context_tier
to gpu. Chat also supports /ctx 1k, /ctx 32k, /ctx 128k and /ctx max
within the selected tier. Rescan the model after upgrading to register per-window budgets. The engine also enforces its own memory floor at startup.

### Conversation reuse

LAMU terminal chat supplies its conversation ID automatically. With an
authenticated local API request, use a stable `x-lamu-conversation-id`
per conversation and always send the complete history. LAMU scopes the
hint to that caller, project, model and service lifetime. Set
`cache_prompt: false` to opt out. Only an exact extension of the last
consumed token sequence can hit. Changes to the template, tools, injected
memories or transcript may force a full prefill. The engine exposes
`tritium_tokens_reused_total`, `tritium_prefill_submitted_tokens` and
`tritium_prefill_prompt_tokens` at /metrics. These are engine-wide counters
and gauges. The latter two describe the most recent prefill.

See [ADR 0208](../../docs/adr/0208-qwen4-session.md) for the optional
encrypted slot, prefill geometry and mapped-host staging experiments.
Run scripts/qwen4-session.py and scripts/qwen4-agent-check.py only on a
dedicated endpoint. Both use synthetic data and simulated tool results.

### Experimental QSA controls

See [ADR 0209](../../docs/adr/0209-qwen4-cache.md). With the long build,
set `TRITIUM_QWEN4_KV=int8` in both identification and server environments
to use signed INT8 with a half-precision scale per 32 values. The dense
tier stays FP32. At 1M the indexed KV payload would use 10.625 GiB plus
4 GiB host headroom, before manager reserves. GPU floors are unchanged.
Do not use with disk snapshots. Quantization can change output.

`TRITIUM_QWEN4_QSA_ASYNC=1` uses a second CUDA stream during mapped-host
prefill. It implies anchor reuse and has no effect on device-only KV.
Unset it and `TRITIUM_QWEN4_QSA_ANCHOR` to return to basic staging.

For developer verification set `TRITIUM_QWEN4_VERIFY=1` and
`TRITIUM_QWEN4_VERIFY_QSA=1` with default FP32 QSA through 8K.
Run the ignored qwen4_practical indexed_rollback test under GPU admission.
Existing 2K profiles cannot enable indexed drafting. No qualified
long-context speed profile ships with this change.

### Elastic Qwen4 experiments

On the device QSA tier, set `TRITIUM_QWEN4_ELASTIC=1` before starting
the engine. Select the largest context you intend to use at load time.
The model keeps its CUDA graphs while physical KV backing grows in
allocation granules, retained until unload. The engine still checks
headroom for the configured tier. Host offload, index storage and
workspace do not grow dynamically. Disk snapshots are incompatible.

`TRITIUM_QWEN4_MTP_WINDOW=1024` bounds draft attention to 1,024 cells.
It skips draft work on whole prompt chunks before the window and leaves
the target unchanged. Indexed verification supports a 32K target with
the window and both verification switches. Serving still requires a
qualified, pinned version 2 profile with matching context and window.

`TRITIUM_QWEN4_KV=k8v4` packs values into four bits and keys into eight
bits, with 32-element groups. Choose the same mode for identification
and serving. `TRITIUM_QWEN4_HOST_DMA=1` stages batched host writes.
See [ADR 0210](../../docs/adr/0210-qwen4-elastic.md) for constraints.

### Experimental device memory management

For the long Qwen4 build set `TRITIUM_QWEN4_ELASTIC=1` and
`TRITIUM_QWEN4_RECLAIM=1` for both identification and serving on the
GPU tier through 131072. Re-identify after changing the environment. A large ceiling
does not guarantee a large request fits. Each turn checks free memory
for its prompt and maximum completion. Lower the completion limit or
shorten the prompt if admission fails. A session reset releases unused
physical mappings while preserving weights and graph addresses.

For bounded draft storage use `TRITIUM_QWEN4_MTP_RING=1` together with
`TRITIUM_QWEN4_MTP_WINDOW=1024` and a matching pinned ring profile.
No performance profile is shipped. See [ADR 0211](../../docs/adr/0211-qwen4-ring.md)
for the experimental rotated value cache and shared expert fusion.
