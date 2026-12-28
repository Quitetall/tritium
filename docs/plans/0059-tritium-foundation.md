# 0059 — Tritium Foundation

Status: **IN PROGRESS**. Scope locked 2026-12-13 by [ADR 0192](../adr/0192-unified-developer-experience.md).
Part of [plan 0044](0044-v11-full-public-release.md). The first journey is load → chat → serve.

## Seven commitments

1. **Install and diagnose.** Linux x86-64 standalone CLI, pytritium inference
   wheel without Torch, embeddable Rust facade without Python or HTTP. Report
   versions, device support, conflicting installs and storage through `doctor`.
2. **Resolve models.** Accept local files, directories, aliases and supported
   Hub downloads. `list`, `add`, `show`, `verify`, `pull` and `remove` share
   one registry. Reference local files in place. Pin downloads by revision and
   file identity, resume safely and check integrity. Only explicit purge can
   delete managed downloads. Validate required assets before allocating weights.
3. **Embed in Rust.** Artifact::open and info inspect offline. Model::load and
   its builder select device and context. Model generates and streams, Session
   holds independent chat state, Runtime owns resources. Expose usage, finish
   reason, available timings, capabilities and structured errors.
4. **Embed in Python.** Bind the same operations through PyO3. The new convenience
   surface is `open`, `load`, `devices`, `list_models` and `doctor`. Support
   context managers, explicit close and GIL release during native execution.
5. **Run and chat.** `tritium run MODEL [PROMPT]` accepts text or stdin. With
   an interactive terminal and no prompt it opens `tritium chat MODEL`.
   Stream UTF-8 text to stdout, diagnostics and load stages to stderr. Support
   single-shot `--json`, Ctrl+C cancel and Ctrl+D exit. REPL commands are
   /help, /info, /stats, /context, /system (reset), /clear, /retry, /save,
   /load and /exit. Explicit transcript files carry messages and configuration
   identity. Never serialize KV state.
6. **Serve.** `tritium serve MODEL` reuses the existing server, one model per
   instance at 127.0.0.1:8080. Preserve the [engine contract](../serving/engine-contract.md),
   authentication, limits, bounded queues, graceful shutdown, models, buffered
   and streaming chat completions, health, readiness and metrics. Default Qwen4
   to greedy. Refuse unsupported explicit options before dispatch.
7. **Manage residency.** `serve --detach`, `ps`, `stop`. Auto reuses a compatible
   local instance or runs directly. `--direct` forces independent execution and
   `--connect` requires a managed match. Bind artifact, profile, device, context
   and execution options to the instance. Serialize startup. Default idle eviction
   after ten minutes, accept durations, zero and forever. Keep the endpoint alive
   for reload and drain before stop. Never evict active work.

## Compatibility inventory and implementation order

| Phase | Existing implementation to reuse | Exit check |
|---|---|---|
| P0 | ADRs 0033, 0044, 0178 and 0191 | Scope, roadmap and book agree on the current target |
| P1 | CLI generate/inspect, Python Model/QwenModel and torch.load, server probe, Qwen4 JSONL example | Map each below and keep existing callers working |
| P2 | GGUF reader, Qwen4TernaryCheckpoint, tokenizer and config readers | Same metadata and actionable refusals before allocation |
| P3 | ModelRunner, LoadedModel, Generator and source chat renderer | One stream with buffered collection, isolated history and cancellation |
| P4 | BitNet 2B4T I2_S GGUF | CPU and CUDA references agree under their numerical contract |
| P5 | Resident Qwen4-35B-A3B | CUDA two-plane and Q8 mixer/shared variants, exact BF16 and file-backed INT8 PLE, both stop tokens and source prompt parity |
| P6 | Existing tritium binary and pull cache | Direct CLI journey, registration and diagnostics |
| P7 | tritium-serve and its probe | Same requests over HTTP and managed lifecycle |
| P8 | PyO3 extension and Rust facade | Installed Python stream in fewer than ten lines and Rust with one dependency |
| P9 | Candidate packages, examples, mdBook | Clean install, real models and cross-interface checks |

Keep exact-ID generate and GGUF inspect as script adapters. Keep explicit
bundle, converted, typed and QTEA admission on the standalone server. Keep
framework-specific training/load routines in tritium.torch. The Qwen4 benchmark
and product must share executor logic. No fallback to raw IDs for text requests.

## Acceptance and limits

Run doctor, pull and chat with bitnet:2b in a clean install. Register local
Qwen4 without loader flags. Compare prompt IDs, greedy tokens, stop behavior,
usage and buffered versus streamed delivery across CLI, Rust, Python and HTTP
on each supported device and profile. Test invalid assets, device mismatch,
memory refusal, interrupted requests followed by reuse, context overflow,
independent conversations, concurrent startup, idle release/reload and shutdown
without orphans. Preserve existing numerical and performance gates. Record
device-specific proof and skipped checks separately. Test LAMU after standalone
acceptance through the standard API.

With the matching CLI and wheel installed, start a managed model with
`tritium serve NAME --detach --context 2048`. Once `tritium ps` reports it
loaded, run `python scripts/foundation-smoke.py NAME --context 2048`. This
compares one prompt through the connected CLI, streamed Python, buffered HTTP
and SSE, including usage and finish reason. Stop it with `tritium stop NAME`.
For direct Rust, run the opt-in tests in `crates/tritium-ai/tests/foundation.rs`
with the model-specific environment variables documented there. Do not count
shared-worker agreement as independent device or numerical parity.

Excluded from Foundation: MCP, skills, LAMU extensions, GUI/TUI projects, agents,
tools, RAG, memory databases, multi-model scheduling, distributed inference,
multimodality, additional architectures, new algorithms, training redesign,
automatic conversion, framework rewrites, marketplaces, cloud services, unrelated
kernel campaigns, large fitting runs and paid compute. Route new requests to the
backlog under ADR 0192. No stage completion implies release or quality approval.

## Progress

- 2026-12-13: [API freeze](../adr/0193-inference-api-freeze.md) at
  `e208fcbf`. Continue acceptance and [benchmarking](0060-qwen4-benchmarks.md)
  without expanding the user-facing surface.

- P0–P1: scope and compatibility inventory recorded. The user-facing guide is
  [Quickstart](../book/src/quickstart.md), with lifecycle details in
  [Serving](../book/src/serving.md). Keep examples there, decisions in the ADR,
  phase status here and qualification evidence in the release ledger.
- P2–P3, P6–P8: first shared implementation in `tritium-ai`, the existing CLI,
  PyO3 wheel and server. The local registry only removes references. No weight
  deletion or cache purge command is available.
- P4: the CPU BitNet smoke exercised the CLI, Rust sessions, installed Python
  without Torch, HTTP and detached idle/reload. The first CUDA run timed out
  during the cold autotune sweep at 110 seconds. With `TRITIUM_IMMA_TUNE=load`
  and an empty tuning cache, the RTX 4090 returned the same `Hello!` as CPU
  (8 input / 2 output, length). Full numerical parity remains separate work.
- P5: local RTX 4090 development smoke (2026-12-13, context 256). Direct
  P2 with original BF16 PLE responded to `Hello` and stopped. The mixed
  P2 + Q8 checkpoint with file-backed INT8 PLE served the CLI, Torch-free
  Python wheel, HTTP and SSE on a shared CUDA worker. The four clients agreed
  on both a length-limited greeting (24 input / 12 output) and a natural stop
  (37 input / 1 output, `4` for `What is 2 + 2? Reply with just the digit.`).
  REPL save/clear/load/retry restored the previous answer. Still compare
  token IDs and both stop IDs across the full profile/interface matrix.
- P9: open. The book builds with the pinned link checker. Exercise a clean
  pinned download and published-format installs and attach device receipts. These
  development checks do not clear any v1.1 release or model-quality gate.

- 2026-12-28, Linux x86-64 local development. On `a3b19c9b` the CPU CLI
  completed a clean pinned BitNet pull, repeat verification and local Qwen4
  registration without loader flags. The private manylinux CPU wheel built
  from `847df209` ran without Torch. At context 256 the same BitNet greeting
  matched across connected CLI, Python streaming, HTTP and SSE before and
  after eight-second idle eviction. The managed instance stopped and alias
  removal preserved the verified download. The [Foundation tests](../../crates/tritium-ai/tests/foundation.rs)
  at `74f60a03` also checked both invalid token budgets, cancellation, isolated
  history, retry and Qwen4 tokenizer agreement. This leaves full profile,
  token and stop-ID parity on CUDA, concurrent startup, memory refusal and
  distribution acceptance open. See the [study guide](../research/ternary-paper-series.md).
- 2026-12-28, local RTX 4090. The opt-in BitNet direct CUDA cancellation
  test matched the CPU response, finish reason and counts. A separate
  Torch-free CUDA wheel checked context refusal and buffered versus
  streamed delivery. These are shared-device correctness checks. The
  [study notes](../research/paper-findings.md) retain the adaptive expert
  serving refusal and the outstanding cross-interface requirements.
- 2026-12-28, adaptive candidate. The opt-in boundary test checked the
  real study inventory and preserved the public refusal. The CUDA build
  includes an idle-device cancellation and replay test. See the
  [serving evidence and remaining requirements](../research/qwen-allocation.md#paper-iv--serving-gate).

### 2026-12-28 · Adaptive candidate

[Paper IV receipts](../research/frontier-systems.md) cover host validation
of adaptive-v2 and the ordinary loader's refusal. CUDA cancellation,
deterministic replay and admission for production remain open.
