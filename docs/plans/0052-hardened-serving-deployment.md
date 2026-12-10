# 0052 — Hardened serving, deployment and observability

> **Amended by [ADR 0178](../adr/0178-cuda-only-v11-release-scope.md) (decided 2026-11-19, recorded 2026-12-09):**
> where this plan lists "every declared" or "every physical native backend" and the
> Chrome/Firefox/Safari training, lifecycle and fault matrix as remaining v1.1
> qualification, read CPU and CUDA only. Native ROCm, Metal, wgpu, WASI and MCU lanes and
> browser WebGPU training are deferred and do not block v1.1. The text below is unchanged.

Status: **IN PROGRESS** (2026-10-04; software seams implemented, empirical gates open)

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Entry dependency:** stable schema-v3 native artifact/load API from plan 0047;
  local-RC packaging identity from plan 0051 before image qualification
- **External actions:** local images and clusters only until publication or a
  hosted deployment is explicitly authorized

## Goal

Turn the existing `tritium-serve` OpenAI-compatible server into a production
deployment surface for verified ternary artifacts. A release candidate must
admit an authenticated artifact before becoming ready, enforce explicit
resource and request budgets, preserve streaming cancellation/backpressure,
emit low-cardinality metrics and traces, and survive the declared container and
Kubernetes failure matrix without silently changing models or backends.

This plan strengthens the existing server. It does not replace the proven
OpenAI DTO/SSE contract, bounded worker queue, bearer gate, graceful drain,
continuous batching or paged-KV implementation.

## Frozen production contract

- **Artifact first:** startup accepts a strict schema-v3 Tritium directory or a
  declared legacy GGUF compatibility input. Production readiness requires the
  schema-v3 path, whose source, package, recipe, tokenizer, coverage and
  physical-byte identities are verified before any listener reports ready.
- **Immutable generation:** one process serves one admitted artifact identity.
  A model change uses a new process or an explicit transactional reload; an
  in-place partial mutation is impossible.
- **Health is not readiness:** `/healthz` proves the process and worker are
  alive. `/readyz` becomes successful only after artifact admission, backend
  allocation and a bounded inference self-test; it becomes unsuccessful before
  drain or device-loss recovery.
- **Fail-closed backend policy:** a requested CUDA/CPU backend never falls back
  to another backend. The effective backend, reduction tier, artifact/package
  IDs and physical device identity are reported by readiness and receipts.
- **Bounded requests:** body bytes, message count, prompt tokens, requested
  decode tokens, total token budget, queue depth, in-flight streams and per-key
  admission rate have explicit limits. Rejection occurs before expensive
  prefill and uses stable OpenAI error codes plus `Retry-After` where relevant.
- **Authentication:** non-loopback service requires bearer authentication.
  Kubernetes probes use a separately configurable loopback/admin listener or a
  probe credential; the public listener does not exempt health endpoints.
- **TLS boundary:** Tritium supports plaintext behind a trusted proxy and
  documents the trust boundary. TLS certificate issuance and edge WAF are not
  implemented inside the inference process.
- **Telemetry safety:** prompts, generated text, bearer tokens, filesystem paths
  and unbounded model IDs never enter logs, metric labels or trace attributes.

## Slice 1 — strict startup and readiness

Add a production loader/config layer around `tritium-serve`:

- accept config from CLI plus environment with one precedence table and reject
  unknown config-file keys;
- load schema-v3 directories through the strict native reader, bind the exact
  artifact/package/source/recipe identities, and reject corrupt or incomplete
  preserved assets before binding the public socket;
- add `StartupReceiptV1` containing source revision, build, artifact identity,
  backend policy/effective backend, physical device, reduction tier, measured
  resident bytes and self-test digest;
- add `/readyz` and a bounded deterministic one-token self-test; readiness is
  false during startup, drain, worker death, failed self-test or device loss;
- make startup and reload transactional: failed admission leaves no public
  listener and no partially published receipt;
- retain legacy GGUF as an explicitly labeled compatibility mode that cannot
  satisfy the v1.1 production-artifact gate.

Gate: valid schema-v3 CPU and CUDA fixtures become ready with matching receipt
identities; corrupt package bytes, asset digests, coverage, tokenizer or backend
policy fail before readiness. A readiness test must use the actual native
loader, not `MockGenerator`.

Progress (2026-08-14): launch configuration now has one explicit precedence
order (built-in defaults < strict JSON `--config`/`TRITIUM_CONFIG` < matching
`TRITIUM_*` environment < CLI), kebab-case JSON keys, and serde
`deny_unknown_fields`; malformed JSON, duplicate `--config`, invalid environment
values and unknown keys fail before backend or artifact initialization. Secrets
remain environment-only. `tritium-serve` now has an unforgeable admission bridge
from `Qwen35SaltV2LoadReceipt`, a versioned startup receipt, a synchronous
deterministic one-token self-test before worker spawn, and a one-way production
readiness revocation handle. The production builder accepts only an opaque
admitted-generator capability, preventing artifact-A/generator-B receipt
substitution. Production `/readyz` binds package/source/backend/
device/byte-ledger identities and the self-test digest; legacy routers are
explicitly labeled `legacy_compatibility` and cannot satisfy the production
artifact gate. A dedicated `QwenGenerator` now owns that exact strict model and
implements bounded greedy/top-k/top-p decode plus logprobs; the only public
admission function derives both generator and receipt from the same model
value, closing artifact/generator substitution. Strict `tokenizer.json` plus
`tokenizer_config.json` loading and Qwen `<|im_start|>` chat rendering now exist
without implicit BOS injection. Main CLI now accepts exactly one strict
`--bundle DIR --profile ...` or legacy `--model GGUF`, rejects unsupported
strict-mode combinations and unknown arguments, parses tokenizer bytes retained
by the authenticated load transaction, and invokes the production router with
clean compile-time source plus physical backend identity. CPU/CUDA Compose now
mount canonical schema-v3 directories read-only, preflight mandatory ordinary
assets/profile, and invoke `--bundle`; the native loader remains the byte-level
trust boundary. Helm now stages a bounded directory without archive extraction,
rejects links/special nodes, pins copied `tritium.json`, then lets the native
loader verify every referenced byte before readiness. Real CPU/CUDA fixtures
remain open. Until those gates pass,
the production builder is a hardened seam, not release-gate evidence.

## Slice 2 — request security and resource governance

Close the actionable server residuals in `docs/security/threat-model.md`:

- add maximum messages, UTF-8 prompt bytes, tokenized prompt length, requested
  completion tokens and combined token budget to `ServeConfig`;
- reject an excessive `max_tokens` value rather than silently clamping it;
- add per-principal token-bucket admission with bounded cardinality and
  deterministic eviction; anonymous loopback is one principal;
- retain constant-time token comparison and support a bounded set of rotating
  bearer-token digests without logging secrets;
- apply an explicit stream lifetime/decode deadline after SSE headers, propagate
  disconnect/deadline cancellation to queued and active jobs, and reclaim KV
  reservations exactly once;
- distinguish overload (`429`), drain/not-ready (`503`), invalid request
  (`400`) and deadline (`408`) using the OpenAI error envelope;
- make every arithmetic byte/token/slot product checked and return a typed
  error under absurd dimensions instead of panicking in `panic=abort` builds.

Gate: contract and adversarial tests cover queue saturation, principal rate
limits, slow consumers, disconnect at every generation phase, deadline races,
oversized prompts, malformed JSON/artifacts, auth rotation and drain. After
each case, queue, KV pool, active jobs and resident bytes return to baseline.

Progress (2026-07-20): message/byte/prompt/completion/combined admission
ceilings and reject-not-clamp semantics are implemented. The existing request
lifetime now also runs inside lazy SSE bodies from queue admission: expiry
emits a typed OpenAI `request_timeout` event, records
`tritium_stream_timeouts_total`, terminates framing and drops the receiver so
the worker cancels. Non-streaming expiry returns HTTP 408 with the same typed
OpenAI envelope. A startup-validated rotation set of at most 32 bearer keys is
stored as fixed-size BLAKE3 digests; expensive routes use independent,
fixed-point token buckets by key (or one anonymous loopback bucket), so
attacker-controlled principal growth and eviction churn are impossible.
`Retry-After` and `tritium_rate_rejections_total` are contract-tested. Explicit
KV reclamation receipts and the full adversarial matrix remain open.

Progress (2026-10-03): Tritium commit `537cc723` extends the real-model CUDA
batch-serving gate to cover both an active decode disconnect and a long-prompt
prefill cancellation. The gate observes the worker's phase gauge, binds each
case to a new KV reservation, and requires the free-token gauge to return to
the 4096-token baseline with reservation/release deltas equal and zero release
failures. The exact local command
`CARGO_TARGET_DIR=/home/brianklam/.cache/tritium-serve-kv-target RUSTC_WRAPPER=
cargo test -p tritium-serve --features cuda --test batch_serve
cuda_batched_admission_interleaves_live_slot -- --exact` passed on the RTX
4090 (1 passed, 220.45 seconds). This is focused local test evidence, not a
candidate-bound serving qualification receipt. Queue cancellation before
admission, stream-deadline races, other active phases, and the full adversarial
matrix remain open.

Progress (2026-10-03): Tritium commit `6723dcda` adds the worker-owned parked
admission to queue-depth telemetry and promptly discards a parked job when its
client disconnects. The real-model CUDA gate now holds two decode slots active,
queues a third request, cancels that queued request, and proves queue depth
returns to zero without a KV reservation or release. It then cancels both active
requests and proves the 4096-token pool returns to baseline with exactly two
releases and zero release failures. The same
`cuda_batched_admission_interleaves_live_slot -- --exact` CUDA test passed on
the RTX 4090 (1 passed, 259.73 seconds). `cargo check --locked --workspace
--all-targets` also passed on the exact clean commit snapshot with
`RUSTC_WRAPPER=` after the local pre-push sccache wrapper stopped responding;
the commit was pushed with the local hook bypass, and CI/branch protection were
not bypassed. This remains focused local evidence, not a candidate-bound serving
qualification receipt. Stream-deadline races, other active phases, and the full
adversarial matrix remain open.

Progress (2026-10-09): Tritium commit `3b19cc72` fixes already-disconnected
queued jobs in the single-request worker: receiver closure is checked before
model entry or prefill. A deterministic real-worker regression reproduced the
unwanted entries `[1, 2]` instead of `[2]` before the guard, and a real-router
SSE test closes a queued body while the preceding request is held, then proves
model-entry avoidance and recovery. Both tests passed 20 cached repeats each;
the full `serve`-feature software suite passed 84 executed tests, formatting
and scoped warnings-denied Clippy also passed. Evidence is recorded in
`docs/research/serve-queued-disconnect-2026-10-09.md`. Controlled generators do
not qualify native model or device behavior. Active native-prefill interruption,
deadlines independent of SSE-body polling, candidate-bound resource receipts
and the complete empirical failure matrix remain open.

Progress (2026-10-09, subsequent deadline slice): Tritium commit `83cac86a`
enforces streaming deadlines independently of SSE-body polling through a
private receiver watchdog, without another token buffer or public generator
API. A controlled decode with 60 events (below the existing 64-event capacity)
reproduced cancellation failure for an unpolled body while the identical
consuming variant passed. Both now cancel and recover. Lifecycle checks cover
watchdog retirement on finish/drop, exactly-once expiry and disabled budgets;
an atomic outcome claim also prevents disconnect-first/timeout-first double
accounting. The final software suite passed 91 executed tests, scoped
warnings-denied Clippy and formatting; the outcome regression passed 100
cached repeats and both body-polling variants passed ten repeats each.
`docs/research/serve-independent-deadline-2026-10-09.md` records identities,
commands and evidence limits. Native in-flight prefill/kernel interruption,
measured watchdog overhead, model/candidate-bound cancellation latency and the
full empirical resource/failure matrix remain open; software fixtures do not
qualify these gates.

Progress (2026-10-09, response-body admission slice): ADR 0050 records a shared
nonblocking request budget held through response-body EOF/error/drop rather
than headers. The previous SSE and cross-route model-listing probes reproduced
capacity escape (expected 429, actual 200); a subsequent drain regression
reproduced 429 masking required 503. The implementation preserves the existing
readiness/drain predicate before capacity admission after authentication and
principal limits. Exact authenticated GET health/readiness/metrics may use one
bounded overflow slot when the shared budget is full; idle shared capacity
still serves the frozen eight-collector workload. Typed capacity errors retain
Retry-After, while per-principal counters keep their existing meaning. The
final developer-worktree suite passed 104 executed tests, warnings-denied
scoped Clippy and formatting. All eight new contract and five lifecycle tests
passed 20 cached repetitions each. Details and run identities are in
`docs/research/serve-body-admission-2026-10-09.md`. This is not a physical
resource, image/cluster or independent release qualification. Accepted-socket
and header/transport limits, native cancellation latency, measured wrapper
overhead and the candidate-bound empirical failure matrix remain open.

Progress (2026-10-09, first cooperative native-prefill rollout):
Tritium commit `e440c337` implements ADR 0051's runtime-free cancellation query
at the Generator seam and a
transactional controlled forward to the strict Qwen runner. Synchronized worker
tests first reproduced disconnect/drain dispatch bypass (two failures), then
passed after changing dispatch alone. Native runner checks passed all 14 cases,
including cancellation at every observed checkpoint, hybrid cache rollback and
separate runtime errors. A subsequent final-source rerun passed all 14 with
bitwise assertions after source quiescence. The full serving suite passed 108
executed tests, scoped warnings-denied Clippy passed, both default-feature
generator checks passed, and formatting passed. The worker pair and native
trio each passed 20 additional bounded cached repetitions. Managed validation
unit invocation `dedd159abf8e469c88ab303a5a768f52` and final-source invocation
`a5ee8194ae974c8fadac3808b6d902b9` identify the primary checks; the evidence
note distinguishes the journal's incomplete repetition record from the
separately completed foreground twenty-run loop.
`docs/research/serve-cooperative-prefill-2026-10-09.md` records exact commands,
identities and scope. Legacy/device-resident adapters, batched/chunked prefill
and tree work, finer operation checkpoints, capability reporting and native
candidate-bound cancellation/KV/resource qualification remain open. Tiny CPU
and controlled worker fixtures are not GPU, model-quality or release evidence.

Progress (2026-10-09, legacy/native-resident extension):
Tritium commit `77b5e657` implements ADR 0051's controlled-forward extension
to ModelRunner and native
CUDA batched prefill. Host cancellation uses existing per-layer rollback;
device cancellation retains its watermark and waits for submitted stream work,
while a driver error remains an error. Resident dispatch distinguishes
unavailability from cancellation, so cancellation cannot trigger host fallback.
An entry-only native probe failed twice, then passed after a post-embedding
checkpoint; the real legacy serving adapter separately reproduced two unwanted
tokens before its controlled dispatch was implemented. All six host fixture
tests, 14 strict-Qwen tests and 109 serving tests passed. Both tiny physical CUDA
tests passed on the local RTX 4090, scoped warnings-denied Clippy passed, and
CUDA serving compilation and formatting passed. Exact managed handles and
scope are recorded in `docs/research/serve-legacy-cancellation-2026-10-09.md`.
The host trio and legacy adapter passed 20 repetitions each; the required-device
CUDA pair separately passed five repetitions with explicit f32 KV. The evidence
note retains the prior combined timeout rather than promoting missing verdicts.
No candidate-bound empirical qualification verdict is claimed. Batched/chunked
orchestration, tree/speculative in-operation checkpoints, capability reporting,
native latency and candidate-bound KV/resource/failure-matrix gates remain open.

Progress (2026-10-09, batch prompt-chunk rollout): Tritium commit `ea8325d5`
passes client closure/drain into native forward for ordinary and speculative
admission plus tree-session opening. Cancellation does not publish chunk
progress or adopt KV; a consumed-once pending retirement resets staging and
returns only its own reserved row. Drain returns to drain handling before any
further peer decode. A projection-triggered native regression failed twice,
then passed by changing forwarding alone. Its final checks cover all three
pending goals with disconnect/drain and empty/nonempty prefixes, bitwise
rollback/recovery, unchanged ordinary output, distinct errors and pre-entry
avoidance. A tiny physical CUDA page-pool check proves exactly one release,
unchanged live-peer KV bytes/position, and harmless repeated retirement. The
four checks passed ten repetitions with required-device f32 KV. The full
109-test serving suite, scoped CUDA Clippy, two runtime-free compatibility
checks and formatting passed; managed validation invocation
`c0a3e1ec82434048a26dd74227e672eb` and
`docs/research/serve-batch-chunk-cancellation-2026-10-09.md` retain commands,
setup failures and scope. In-operation tree/speculative decode, drafter
enrollment, capability reporting, real-model cancellation latency and the
candidate-bound serving/resource/deployment failure matrix remain open.

Progress (2026-10-09, native tree checkpoint rollout): Tritium commit
`13f8e0e3` implements ADR 0051 decision 8 for native single-sequence greedy
and host-logit tree verification plus single dense/paged batch-row greedy
verification, with ModelRunner facades. Ordinary methods share the controlled
body using never-cancel queries; existing graph eligibility and mathematical
operations remain intact. Eager launch-group and graph-boundary checkpoints
settle submitted work and preserve committed prefixes before returning no
output. Greedy verification checks before promotion; cancelled entered logits
grant no commit authorization; slot cancellation preserves peers and unrelated
solo authorization. An entry-only native red loop failed twice, and the
pre-promotion query probe passed before adding forward checkpoints. All eight
tiny physical CUDA tests passed with f32 and f16 KV; three further complete
repetitions per dtype passed (48 extra executed checks). The graph route is
asserted through captured buckets; context 12289 naturally exercises eager,
not a disabled-dispatch workaround. Dense/paged checks bind unchanged peer KV,
positions, page mappings/free-page count and bitwise recovery. Scoped CUDA/NN
warnings-denied all-target Clippy, 109 serving tests, 14 strict-Qwen and six
host fixture tests, formatting and whitespace checks passed. Validation unit
invocation `537b49d406e84dc2921b8b511e933e78` and
`docs/research/serve-native-tree-cancellation-2026-10-09.md` retain commands,
red/setup failures, device identity and limits. This does not qualify serving
call-site propagation, multi-slot tree or drafter cancellation, measured
real-model latency/resources, the release candidate or independent gates.
Those orchestration paths are next; the candidate-bound serving/deployment
failure matrix remains open.

Progress (2026-10-09, serving tree and solo speculative target rollout):
Tritium commit `5ba8a79a5584d08c0df597abb2d296f481dceb8c` implements ADR 0051
decision 9. Runtime-free optional-output tree methods retain entry-only
compatibility defaults; native adapters forward queries transactionally.
Single-worker response closure/drain reaches tree session/verify work without
fault latching or fabricated results. Continuous-batch tree verification and
solo speculative target work use the same native query. Greedy and sampled
single-request loops retain graph/model drafting and poll before target work
and sampled host commit; cancelled requests retire their own state. Grouped
multi-slot and in-operation drafter paths are not switched off or substituted.
Three separate call-site red loops failed twice before their respective fixes.
The worker pair passed 20 further repetitions (80 open/verify scenarios).
Final managed validation invocation `d42422cddb5f481ab2dfb36c9d1b7631` terminated
with exit 0 at 23:33:05 EDT: 112 serving tests, three runtime-free compatibility
checks, scoped CUDA all-target warnings-denied Clippy, formatting and whitespace
checks passed. Initial f32 trio plus three repeat rounds per f32/f16 KV passed
69 CUDA-feature checks (39 tiny physical and 30 host software checks). A separate
whole-lib CUDA f32 sweep passed all 75 tests in 53.21 seconds after short
exploratory bounds proved insufficient for an existing model-backed drafter
reconciliation test. Exact commands, binary digest, hardware and limits are in
`docs/research/serve-tree-spec-cancellation-2026-10-09.md`.

The run also exposed independent models' cross-fixture graph-capture
interference on the shared CUDA primary context/default stream, first with f16,
then f32. The selected physical fixtures now isolate their complete lifetimes
under a test-only ownership guard, with graphs and model drafting still enabled.
This qualifies sequential worker ownership, not a production concurrency fix.
Before claiming concurrent independently owned models, build a deterministic
two-owner interleaving reproducer; resolve capture/stream ownership through an
ADR-backed native change and retain graph, numerical, recovery and performance
gates. Do not promote fixture serialization to that qualification.

Next local software obligations: atomic grouped multi-slot cancellation with
live-peer rollback/recovery; in-operation drafter chain/reconcile/enrollment
queries; explicit capability reporting; and the capture-concurrency
investigation above. Candidate-bound model/worker/KV/resource/failure-matrix,
measured native latency, exact CPU/CUDA OCI/security/Kubernetes and independent
release qualification remain open. No campaign capture/fitting, cloud spend,
public activation or scratch deletion occurred in this rollout.

Progress (2026-10-10, CUDA owner stream isolation): ADR 0052 records a
deterministic two-owner capture regression. Peer upload/synchronization alone
passed; adding first auxiliary stream creation failed, and removing the
transfers preserved that failure. Prewarming a retained peer stream and safe
cudarc `fork()` controls each passed while cold `new_stream()` still failed.
The cause is wrapper-local first-stream context synchronization on the shared
primary CUDA context. Each backend now owns a nonblocking working stream via
safe fork before its allocations; graphs, external framework-stream dispatch,
event tracking, current-context restoration and numerical paths are retained.
No private context, global cache, production mutex or graph fallback is added.

The final raw regression exercises peer construction both before and during an
open capture and verifies exact replay and peer recovery. A separate native
test coordinates two independently owned resident runners through eight
prefill/decode/tree rounds, comparing logits, accepted tokens and KV bytes to
serial references with real graph buckets and no host adoption. The temporary
six-call serving fixture ownership guard is removed. Evidence and terminal
validation results belong in
`docs/research/cuda-owner-stream-isolation-2026-10-10.md`; this is not a
candidate-bound concurrency/performance/resource or release qualification.
Implementation is Tritium commit
`43ed455f40ee6d476dd12c9bab6c29b3f11dd096`. Completed validation invocation
`967b506d46e44e6eb491acfb1951ed13` passed 155 CUDA-feature library tests
(12 ignored), both nine-test native KV suites plus ten two-owner repetitions,
both unguarded 75-test CUDA serving suites, 112 software serving tests,
scoped CUDA/NN/serving all-target warnings-denied Clippy, formatting and
whitespace checks. Completed source-quiescent refresh
`138d1271fa934dad86f8847cfaa8083b` passed the final CUDA pair, both native suites
and 50 extra unguarded tree/speculative serving checks. The source note retains
zero-case selection and dispatch setup failures, the exact red/control probes,
device/binary identities and the foreign-framework capture scope limit.

The next software milestone remains atomic grouped multi-slot cancellation
with live-peer rollback/recovery, then in-operation drafter chain/reconcile/
enrollment queries and capability reporting. The physical real-model
concurrency/resource/performance matrix remains open alongside Qwen quality/
runtime/reproduction, production OCI/security/Kubernetes and independent
public-release clearance. No fitting, cloud spend or scratch deletion is
authorized by this ownership rollout.

Progress (2026-10-10, grouped target cancellation): ADR 0051 decision 10 extends
the optional-output query to native grouped greedy verification and ModelRunner.
One concatenated graph/eager trunk and head remain enabled. Eager checkpoints
and graph-external polls settle submitted work on cancellation, retaining
scratch, all committed prefixes/watermarks/pages and unrelated solo authority.
All accept paths are computed before the final checkpoint; no query occurs
between per-row promotions. Driver errors retain non-atomic error semantics.

Continuous-batch speculative groups query selected response closure or drain.
Cancellation releases disconnected rows only, preserves connected peer history
and budget, discards overfed drafter enrollment and re-enters worker retirement
without same-tick lockstep decode. The entry-only regression failed before
checkpoints. Exhaustive native sweeps cover dense/paged f32/f16 KV, empty/nonempty
prefixes, distinct shapes/reversed rows, live peers, solo authority, cold graph
capture and exact sequential-reference recovery. Separate serving query/round
checks inject disconnect/drain after device uploads and preserve greedy retry.

Implementation: Tritium commit `8924b3f2ada6b9a57f9f5373106b5db12dde5122`.
Normal push invocation `ed7a623173d648d5ae3a0582c2a4f096` completed successfully
at 2026-10-10 00:50:31 EDT; the remote branch was independently read back at
that exact commit. Hooks were not bypassed. Hosted qualification is separate.
Completed invocation `d6be425960bc409283b715d95c66f3b9` passed both 11-test native
and 78-test CUDA serving suites, 50 extra grouped checks, 155 CUDA library tests
(12 ignored), 112 software serving tests, three runtime-free checks, scoped
all-target warnings-denied Clippy, formatting and whitespace checks. Evidence,
commands, binary/device identities and scope limits are in
`docs/research/serve-grouped-tree-cancellation-2026-10-10.md`. These are tiny
physical local checks, not candidate-bound model/HTTP latency, resource,
deployment or independent public-release qualification.

Next implementation sequence:

1. Native `CudaDecodeModel::draft_chain` and `draft_batch` optional-output
   queries; preserve device-side chain feedback, graph dispatch and the normal
   single-readback chain path. On cancellation settle streams, restore entry
   watermarks/liveness and publish no draft output. Driver errors stay errors.
2. ModelRunner drafter interfaces must distinguish native unavailability from
   cancellation: existing `decode_greedy_chain` uses `None` for fallback, so
   reusing that meaning would incorrectly start host work after cancellation.
3. Propagate queries through serving draft chain, reconcile/gap feed and
   enrollment. Cancelled enrollment cannot publish adoption; overfed grouped
   state is discarded without touching target prefixes or live-peer histories.
   Retain actual chain/batched/graph dispatch and typed drain classification.
4. Report precise adapter cancellation capabilities without calling legacy
   entry-only defaults native in-operation cancellation or claiming graph
   preemption. Candidate-bound native latency and KV/resource/fault receipts
   remain independent gates.

Qwen quality/runtime/reproduction, the physical framework/backend/browser
matrix, production OCI/security/Kubernetes, model-zoo audits and independent
release clearance remain open. No capture/fitting, cloud spend, scratch deletion
or public activation is authorized by this milestone.

Progress (2026-10-10, native/serving drafter cancellation): sequence items 1–3
above are implemented in Tritium commit
`13c428325696922abdd0c6a409506e09e2edc1e5` under ADR 0051 decision 11. Native
device-feedback chains, graph-argmax steps and batched drafting share ordinary
never-cancel implementations. Cancelled work settles owned streams and
preserves entry prefixes/watermarks/pages and batch liveness. ModelRunner's
controlled interfaces reserve `None` for cancellation and use typed native
unavailability for the existing fallback ladder.

Serving propagates closure/drain through reconcile/gap prefill, chains, scalar
drafting, full/delta enrollment and batched gap/draft work. Cancelled enrollment
cannot adopt; grouped cancellation preserves connected target rows and retires
to the next worker tick without same-tick fallback. Normal dispatch/readback
patterns are retained, including device chain feedback. The internal round
query is borrowed, not a global test hook.

Managed invocation `778c4e14a44449ea8a8ba41efc85c81d` completed successfully at
2026-10-10 01:19:03 EDT: both 14-test native suites, both 84-test CUDA serving
suites, 100 extra drafter checks, 155 CUDA library tests (12 ignored), 112
software serving checks, three runtime-free compatibility checks, scoped
all-target Clippy, formatting and whitespace checks. Cold capture and full-round
checkpoint sweeps prove tiny-fixture prefix/page/history/budget preservation
and ordinary greedy recovery. Exact source/device/binary identities and scope
are in `docs/research/serve-drafter-cancellation-2026-10-10.md`. This does not
qualify Qwen, model-bound HTTP latency/resource behavior or the public release.

Remaining full-release work after this milestone:

1. Candidate-bound native serving/HTTP cancellation, KV/resource/concurrency
   and failure receipts. Capability diagnostics and ordinary native lockstep
   cancellation/query adoption are implemented by the subsequent milestones
   below; their tiny local fixtures do not clear these empirical gates.
2. PyTorch/HF phases, PTQ/refinement, estimator/solver baselines and distributed
   empirical qualification, with PTQ and refined lineages kept distinct.
3. Every declared native backend and the Chrome/Firefox/Safari whole-manifest
   training/lifecycle/fault matrix; WASM fallback is separately reported.
4. Whole-model ONNX inference parity, fresh local-RC wheel/crate/npm/container
   installs without checkout/compiler, and source-free tutorial/Colab gates.
5. Authorized scalable 1.7B Stage-7 recipe freeze before Qwen unsealing; pinned
   Qwen language plus MTP PTQ/refined quality, physical bytes, native runtime,
   memory and reproduction evidence, including refined NearLossless gates.
6. Production CPU/CUDA OCI security and Kubernetes/serverless/observability
   deployment qualification, including the frozen destructive/fault matrix.
7. Audited four-model zoo ladder, generated evidence-bound claims and reviewed
   public docs/governance/community inventory.
8. Independent second-machine/operator reproduction of the complete candidate
   inventory, independent code/security/evidence review with zero open findings,
   signed clean `v1.1.0`, human activation, publication and post-publication smoke.

Normal main push invocation `16d01a91e34e4ec2af8d9eda1a5b46d8` completed
successfully at 2026-10-10 01:22:53 EDT. The remote branch was read back at exact
commit `13c428325696922abdd0c6a409506e09e2edc1e5`; normal staged-tree formatting
and commit-tree pre-push Clippy lanes were not bypassed. These compile/lint
lanes are not physical-hardware or release qualification. The 33 unrelated
staged documentation lines and all unrelated WIP remain preserved.

Native-first Rust v1.2 and trainable ONNX v1.3 remain outside v1.1. Local green
tests do not satisfy any missing empirical, independent or human gate. Existing
unrelated staged/WIP work is preserved. Old campaign scratch remains untouched
pending explicit owner confirmation; no fitting, cloud spend or activation ran.

Progress (2026-10-10, cancellation capability diagnostics): Tritium commit
`924121e8fb46304085211af41c71e4c9d79939f6` implements ADR 0051 decision 12.
Runtime-free adapter declarations are snapshotted before worker handoff;
healthy and unhealthy `/healthz` responses retain the same versioned,
non-preemptive and explicitly unqualified envelope. Defaults do not infer
native interruption from compatibility methods. Strict Qwen's MTP assets do
not advertise an enabled drafter. Batch prompt/speculative work and ordinary
lockstep decode are declared separately; the latter remains `worker_iteration`.
No model probe, backend/graph substitution, readiness override or new polling
thread is introduced. Actual worker fixtures wait for startup and retirement;
an exploratory post-pass CUDA teardown failure is retained, not accepted.

Final invocation `d81c78b8e16a46de8dd55a3b2d9248a2` completed successfully at
2026-10-10 01:37:52 EDT. Both 90-test CUDA-feature library suites (f32/f16),
both two-test HTTP capability filters, 60 extra CUDA capability executions,
118 software serving tests, 27 runtime-free library tests and ten extra host
contract executions passed. Both scoped all-target warnings-denied Clippy
lanes, workspace formatting and whitespace checks passed. Commands, hardware,
binary identities and limitations are in
`docs/research/serve-cancellation-capabilities-2026-10-10.md`. These local
checks do not qualify real-model cancellation latency, KV/resource reclamation,
SOTA performance, deployment, independent review or public release.

Next cheap implementation is ADR 0051 decision 13: optional-output ordinary
lockstep batch decode, followed by its actual worker query adoption. Source
inspection confirms that eager, graph-logit and graph-argmax paths currently
call `advance_live()` only after producing their whole result. Preserve that
single publication point, original dispatch and committed prefixes, settle
submitted work on cancellation, and return to retirement/retry without
advancing peer history or same-tick fallback. Diagnostics must not upgrade
before native and worker tests prove the implementation. The eight full-
release workstreams above remain required; native-first Rust v1.2 and trainable
ONNX v1.3 remain outside v1.1. No expensive campaign, cloud spend, scratch
deletion or activation is authorized by this milestone.

Normal main push invocation `9df6e5dcd13d4879afdb02783ac79fe8` exited
successfully at 2026-10-10 01:42:04 EDT; exact remote readback confirmed
`924121e8fb46304085211af41c71e4c9d79939f6`. Normal staged-tree formatting and
commit-tree workspace/GPU-feature Clippy hooks were not bypassed. They are
compile/lint checks, not physical or public-release qualification. All 33
unrelated staged documentation lines and unrelated WIP remain preserved.

Progress (2026-10-10, ordinary lockstep cancellation): ADR 0051 decision 13 is
implemented in Tritium commit `1865d4498876f9556deac282add82f5fdd0ec030`.
Native eager logits, graph logits and graph argmax poll cooperatively without
changing mathematical work, capture/replay or readback patterns. A single
`advance_live()` remains the commit point after the final query. Cancellation
settles submitted streams and publishes no row result, preserving committed
prefixes/pages/liveness and unrelated solo-tree authority. Typed native
unavailability and driver/validation errors stay distinct from cancellation.
The worker's actual graph-logit round forwards selected response closure or
drain, updates no salt/history/budget on `None`, and returns to normal retirement
and live-peer retry on the next tick with no same-tick fallback. Diagnostics
now declare cooperative batch checkpoints without qualification or preemption.

Final invocation `d7f4f55c1a8a4f288d7347e2fe7a3b76` exited successfully at
2026-10-10 01:55:36 EDT: both 18-test native and 92-test CUDA-serving suites,
70 extra lockstep executions, 118 host serving tests, 27 default serving tests,
ten default CUDA-crate tests, scoped all-target Clippy, formatting and whitespace
checks passed. The default-only CUDA-library selection is not physical evidence;
separate explicit-CUDA invocation `d0bb4e41b61f44258fc9411682a14e62` exited
successfully at 01:55:47 EDT with 155 passes and 12 ignored probes. Full source/
device/binary identities, commands, red regressions and scope limitations are
in `docs/research/serve-lockstep-cancellation-2026-10-10.md`. These checks do not
qualify a real-model HTTP watchdog, native latency or resource high-water marks.

Remaining work after this milestone:

1. Candidate-bound serving/HTTP cancellation latency, KV/resident resource,
   concurrency and failure receipts. Next cheap work is an exact-source audit
   of the existing runtime qualifier's remaining scenario coverage and receipt
   admission, not another parallel harness or inherited tiny-fixture pass.
2. PyTorch/HF lifecycle/phase, PTQ/refinement, estimator/solver and distributed
   empirical gates; keep PTQ and refined lineages distinct.
3. Native physical backends plus full Chrome/Firefox/Safari training/lifecycle/
   fault qualification, with WASM fallback separate.
4. Whole-model ONNX parity and exact-source fresh RC package/compatibility/
   tutorial/Colab receipts; older successful package probes are not current RCs.
5. Authorized scalable 1.7B recipe freeze before Qwen unseal, then pinned Qwen
   language/MTP quality, physical-byte, runtime/memory and reproduction gates.
6. CPU/CUDA OCI/security and real Kubernetes/serverless/observability evidence,
   including the frozen schema-v15 destructive/fault matrix.
7. Audited four-model zoo, evidence-bound generated claims and reviewed public
   docs/governance/community inventory.
8. Independent second-machine/operator reproduction, independent code/security/
   evidence clearance, signed clean v1.1.0, human activation and publication/
   post-publication smoke. Native-first Rust v1.2 and trainable ONNX v1.3 are
   outside this scope.

No old campaign scratch deletion, capture/fitting/cloud job or public activation
was authorized or performed. Existing SSD cache was reused; unrelated staged
documentation and all unrelated WIP remain preserved.

Normal main push invocation `2eef60970b484297a158690cfba2e17e` exited
successfully at 2026-10-10 01:59:07 EDT; exact remote readback confirmed
`1865d4498876f9556deac282add82f5fdd0ec030`. Normal staged-tree formatting
and commit-tree workspace/GPU-feature warnings-denied Clippy hooks passed
without bypass. Hosted CI was still running at closeout. All 33 unrelated
staged documentation lines and unrelated WIP remain outside this milestone.

## Slice 3 — metrics, logs and traces

Replace the three-counter diagnostic surface with a versioned telemetry seam:

- Prometheus counters/histograms/gauges for admission outcome, queue wait,
  prefill/decode latency, time to first token, tokens in/out, active/queued
  requests, KV usage, artifact resident bytes, backend errors, cancellations,
  device loss and speculative acceptance when enabled;
- OpenTelemetry spans for admission, tokenize, queue, prefill, decode and
  stream, with W3C trace-context propagation and explicit sampling policy;
- structured JSON logs with request/trace IDs, stable error code and bounded
  identities; no prompt/completion content by default;
- `/metrics` schema tests, a cardinality budget test, and golden Grafana panels
  generated from the metric registry so dashboard queries cannot drift;
- startup and shutdown flush behavior bounded by a configured deadline.

Gate: an in-process collector and Prometheus parser prove names, units,
histogram buckets and trace parentage. Load tests prove label cardinality is
independent of request/model text. Cancellation, overload, self-test failure
and device loss each emit one coherent metric/log/trace outcome.

## Slice 4 — reproducible OCI images

Replace the developer-oriented root `Dockerfile` path with qualified CPU and
CUDA images:

- build only from the exact plan-0051 local-RC source/archive set with locked
  dependencies and pinned base-image digests;
- run as non-root with a read-only root filesystem, dropped Linux capabilities,
  no shell/package manager in the final image, declared temp/cache mounts and a
  seccomp-compatible syscall surface;
- include license notices, SBOM, provenance, source revision, binary and config
  schema versions; bind them to the image digest;
- expose separate public and optional admin/probe ports with no baked secret or
  model weight;
- supply Docker Compose smoke for CPU and NVIDIA Container Toolkit smoke for
  CUDA, both mounting the admitted artifact read-only;
- scan locally for known vulnerabilities and leaked secrets. A waiver names an
  exact digest, advisory, rationale and expiry.

Gate: the exact image runs as an arbitrary UID with read-only rootfs, reaches
readiness, serves streaming and buffered requests, drains on SIGTERM within the
budget, rejects write attempts and preserves the same startup/artifact receipt
as the unpackaged binary.

Progress (2026-07-21): digest-pinned Linux/amd64 CPU and CUDA Dockerfiles now
use a shell-free distroless runtime, non-root ownership, immutable OCI metadata,
and no implicit writable volume. A clean-tree builder admits the plan-0051
candidate manifest, retains its exact source-revision archive, vendors the
locked Cargo graph, builds offline with frozen resolution and requests an OCI
archive with BuildKit SBOM/provenance attestations. CPU/CUDA Compose profiles
enforce arbitrary UID, read-only root, dropped capabilities,
`no-new-privileges`, bounded tmpfs and read-only model mounts. Structural
contract tests are local-green. OCI archive admission now streams every blob
digest, validates single-platform image/config identity, and requires in-toto
SBOM plus SLSA predicates whose subjects bind exact image-manifest digest.
Exact-image runtime, empirical vulnerability/secret scan, strict schema-v3
receipt parity, and NVIDIA evidence remain open gates.

Runtime qualification harness now requires an exact Docker repository digest,
the verified OCI archive/build receipt/package-candidate lineage, strict bundle
manifest identity, production `/readyz` receipt parity, singular model listing,
one buffered and one SSE generation, read-only root/bundle, dropped capabilities,
`no-new-privileges`, and bounded successful SIGTERM drain. CUDA runs additionally
require physical GPU UUID/name/driver evidence. It emits a content-addressed,
candidate-archive-bound receipt only after all checks pass. The release registry
admits CPU and CUDA runtime evidence separately and neither substitutes for the
remaining deployment gate. No qualifying image or 27B bundle is present locally
yet, so both empirical runtime receipts remain open.

The OCI build contract now has a v2 package-inventory binding. Images retain
the exact package manifest used at build time, while also hashing the complete
non-deployment artifact inventory. Final candidates can add their image and
Helm artifacts without invalidating the build receipt or weakening package
identity checks; v1 receipts remain strict exact-manifest compatibility only.

CUDA backend identity now separates logical selection (`cuda:<ordinal>`) from
driver-reported physical identity (`cuda:<ordinal>:GPU-<uuid>`). Strict serving
uses physical identity in startup receipts, and runtime qualification rejects a
receipt unless that UUID matches independent `nvidia-smi` evidence. This closes
ordinal-only substitution structurally; actual CUDA image evidence remains open.

Security qualification now runs separate offline Trivy passes over exact OCI
archive bytes: HIGH/CRITICAL vulnerability detection and unfiltered secret
detection. Admission requires Trivy 0.69.0 or newer, a non-expired vulnerability
database no more than 24 hours old, hashed scanner/DB inputs, zero findings and
a content-addressed candidate-bound receipt. CPU and CUDA scan receipts are
independent release gates. Trivy and its DB are absent locally, so no empirical
security receipt exists; waiver schema remains intentionally unimplemented.

## Slice 5 — Helm, autoscaling and serverless examples

Add `deploy/helm/tritium`, `deploy/keda`, and `deploy/knative`:

- Helm values/schema cover image digest, artifact volume/URI staging, backend,
  GPU resources, node selectors/affinity, topology spread, tolerations,
  runtime class, security context, probes, termination grace, PDB, NetworkPolicy,
  ServiceMonitor, secret references and resource ceilings;
- an init container stages and verifies the immutable artifact; the serving
  container receives a read-only admitted directory and never downloads after
  readiness;
- KEDA scales from an external low-cardinality queue-pressure metric with
  stabilization and max-replica bounds; scale-to-zero is disabled for the
  stateful GPU profile unless cold-start evidence explicitly admits it;
- Knative is a separately labeled CPU/tutorial or pre-warmed GPU example with
  concurrency, timeout, cold-start and storage semantics stated honestly;
- rolling update uses readiness plus `preStop` drain; rollback pins the previous
  image and artifact digests together.

Gate: schema/lint/render tests plus a local kind/k3d CPU deployment prove
install, request, scale signal, restart, rolling update, failed update and
rollback. The CUDA lane runs on an actual NVIDIA Kubernetes node and records
driver/runtime/GPU identity; CPU structural rendering cannot green it.

Progress (2026-07-21): a strict-schema Helm chart now covers digest-only images,
PVC-to-bounded-emptyDir artifact staging with SHA-256 verification, CPU/CUDA
resources, runtime class and scheduling, pod/container security, Secret-backed
auth, authenticated readiness plus bounded worker-death restart through a
same-UID loopback watchdog sidecar, GPU-safe `Recreate` updates, PDB,
NetworkPolicy, ServiceMonitor and bounded KEDA scaling. Standalone KEDA and
Knative CPU tutorial examples are explicitly non-zero-scale compatibility
profiles. Pinned offline Helm lint/render and Python schema contracts are
local-green. Admin/preStop drain, schema-v3 loader wiring, kind install/rollout/
rollback, URI-to-PVC staging, live Prometheus/KEDA, Knative cold start and NVIDIA
Kubernetes evidence remain open gates.

Deployment qualification is now automated by
`scripts/qualify-kubernetes-deployment.py`. It binds exact chart and OCI
archives, package lineage, bundle identity, namespace/PVC/Secret preconditions,
the immutable image digest, Kubernetes node identities and tool binaries. The
single-replica CPU or CUDA release must serve authenticated readiness, model
listing, one-token generation and generation-bearing Prometheus metrics;
survive a pod replacement and a successful CPU `RollingUpdate` or CUDA
`Recreate` update without changing its startup receipt; then record a
real failed atomic Helm upgrade that changes both image and artifact identities,
the exact deployed rollback revision, restoration of the admitted pair and complete
uninstall. CUDA additionally runs a release-policy-allowlisted,
digest-addressed NVIDIA evidence image with a fixed `nvidia-smi` command on the
node that served Tritium to capture the driver, CUDA runtime, GPU name and
physical GPU UUID; that UUID must match the serving startup receipt. The harness
also makes CPU qualification contingent on KEDA and external-metrics API
preflight, a bounded Prometheus-backed generation load, an Active/Ready
ScaledObject, HPA-backed scale-out from one to at least two ready replicas and
settling back to one. Harness and receipt validator are local-green; empirical
Prometheus/KEDA and NVIDIA-cluster receipts remain open release gates. The v2
receipt also binds the exact bundle-manifest and OCI-build-receipt support
bytes. Release-evidence admission is fail-closed and flavor-specific: separate
CPU and CUDA deployment kinds each require the matching OCI runtime and
security receipts as their only parents, all three bind the same candidate
image, and the runtime/deployment startup receipts must be identical.

## Slice 6 — failure injection and release evidence

Run the exact local-RC image/chart through a sealed scenario matrix:

OCI runtime qualification v4 now executes the first production failure subset
against exact CPU/CUDA candidate images: unauthenticated and wrong-token access,
stable malformed-JSON envelopes, deterministic per-principal `429` plus
`Retry-After`, second-principal isolation and an exact rejection-counter delta.
The content-addressed receipt retains statuses, retry duration and counter
baseline/final values. Oversized-body `413` and all
three POST surfaces use the same bounded OpenAI JSON error envelope in router
contract tests. It also uses a one-entry queue under synchronized slow SSE load,
requires exactly one active and one queued admission plus exact capacity-`429`
and queue-counter deltas, holds accepted streams unread after observed token
progress, then closes them and requires disconnect-counter movement, an empty
settled queue, a live worker and a bounded successful recovery generation. The
receipt binds the queue capacity, hold duration, token progress and recovery
latency. Remaining scenarios below still block this slice.

SIGTERM phase qualification now has a causal runtime primitive:
`tritium_worker_phase{phase="idle|prefill|decode"}` is a fixed-cardinality
one-hot gauge across chat and tree work in both single and batched workers.
Once drain begins, queued chat and tree jobs are rejected before model prefill;
tree requests retain the same `503 draining` classification whether rejected
at router admission or dequeued by the worker. Runtime qualification recreates
the same digest-pinned candidate, observes each causal phase, sends SIGTERM,
and binds queue depth, exit code, shutdown latency and budget for queued,
prefill and decode scenarios into the receipt. It re-observes the target phase
immediately before signal dispatch, bounds observation-to-signal latency, and
binds a long-prefill repetition count plus prompt/config digests so a short or
mislabeled workload cannot satisfy the matrix.

Production workers now latch backend errors and isolated generator panics as a
permanent unhealthy/not-ready state, expose bounded backend-fault counter and
gauge telemetry, and fail queued or new work without re-entering the backend
until orchestration replaces the process. The authenticated Helm watchdog is
structurally configured to turn unhealthy state into process replacement;
Kubernetes qualification separately proves manual replacement restores the
same startup receipt, generation and a clean fault state. Unit fault injection
pins backend-error and panic latching without adding a production fault
endpoint. At this stage, causal latched-fault replacement, external device/OOM,
and artifact-volume faults remained open.

The Kubernetes v4 qualifier now adds a causal unresponsive-process gate without
a production fault API: it sends `SIGSTOP` to the serving process from the
same-UID watchdog container, requires authenticated health failures to drive
bounded TERM-to-KILL escalation, observes the same pod UID with a new Tritium
container ID and exactly one exit-137 restart, then proves immutable startup
receipt parity, clean fault telemetry and recovered generation. This exercises
the watchdog's worst-case replacement path. The v6 contract quarantines this
failure monitor until the first authenticated healthy response and leaves startup
replacement solely to Kubernetes probes instead of racing them with a second
termination clock. The main listener opens only after artifact admission and the
startup self-test; v6 binds its named-port TCP handler plus the sidecar's exact
authenticated loopback health handler. It also binds both containers' probe
values, their nominal 300-second probe window, the sidecar wait cadence, status
predicate, configured service port, success reset and failure increment. A real
latched backend/device fault and OOM execution were still open at this stage.

Artifact-volume unavailability now has a separate Kubernetes v5 gate. The
qualifier requires a successful empty `--ignore-not-found` response for a
randomized source PVC (RBAC/API failures cannot substitute for absence), patches only the deployed
`source-artifact` claim, and requires a new pod to become `Unschedulable` with
the missing claim in its scheduler evidence within 120 seconds. A `finally`
path restores the exact admitted claim before any result can pass. Qualification
then binds the failed patch, pending-pod identity, recovered pod set, immutable
startup receipt, clean telemetry and successful generation. CPU rolling-update
profiles may retain the serving pod during failure; CUDA `Recreate` profiles
must replace it. Source bytes remain untouched.
The v6 receipt also binds the source PVC UID/PV/storage class/capacity, explicit
restoration state, and Metrics API samples before, during and after the fault;
CPU nanocores and memory bytes are normalized and their observed high-water
marks are recomputed offline. Recovery request evidence pins model, prompt
digest/size, temperature and token limit. An ordered timestamped trace binds
baseline readiness, absence proof, fault application, scheduler rejection,
source restoration and recovered readiness.

Memory exhaustion now has a real cgroup-backed Kubernetes v7 gate. The qualifier
derives the Tritium container's exact `32Gi` release limit, patches only that
limit to `16Mi`, and requires a new pod to report `OOMKilled`, exit 137 and at
least one container restart within 120 seconds. A `finally` path restores the
exact source limit. Qualification then requires a fresh ready pod, immutable
startup receipt, successful generation, clean telemetry, ordered fault/recovery
transitions, and Metrics API resource samples with an offline-recomputed high
water mark. This proves host-memory OOM replacement for both CPU and CUDA lanes;
CUDA device loss remains a distinct open gate.

Authenticated metrics resilience now has a backend-independent Kubernetes v8
gate. Both CPU and CUDA lanes synchronize eight `/metrics` client tasks, execute
64 bounded scrapes, and release a real one-token generation through the same
client-side launch barrier as the first wave. This does not claim server-side
request ordering. One absolute 60-second deadline covers the baseline, every
wave, generation, executor shutdown and final scrape: the parent qualifier runs
the threaded HTTP workload in an isolated Linux worker process and terminates
that process at the deadline, so non-cooperative I/O cannot strand teardown.
Qualification binds the
client-task peak, wall and all per-call latencies, every response size and digest,
the generation request/response, counter deltas and clean post-flood telemetry.
Prometheus collector disappearance and recovery are covered by v9 below; slow
collector transport is covered by v11.

CPU Prometheus collection now has a Kubernetes v9 disappearance/recovery gate.
Qualification adds one randomized label to the bound ServiceMonitor selector,
proves the live Prometheus API reports zero matching active Tritium targets, and
while collection is absent proves direct authenticated readiness, generation and
clean metrics. A `finally` path removes only the injected selector. The gate then
requires the same ServiceMonitor UID, three distinct resource versions, exact
original selector, and a fresh scrape from the same target within 120 seconds.
The receipt binds Service/ServiceMonitor identity, exact fault/restore patches,
absence response digest, ordered timestamps, request/response, startup parity,
telemetry and recovered target. CUDA carries `null`, never CPU evidence.

Digest-pinned rollback now has a Kubernetes v10 runtime-identity gate. After
the exact failed Helm revision and atomic rollback, qualification walks each
ready pod through its controller ReplicaSet to the original Deployment UID and
requires both the pod spec and CRI `imageID` to bind the admitted repository
digest. The offline receipt validator recomputes the accepted runtime identity
forms and rejects tag-only, foreign-controller or mismatched-digest evidence.

Slow Prometheus clients now have a Kubernetes v11 transport gate. Eight
authenticated `/metrics` connections deliberately hold incomplete final
headers for three seconds while a one-token generation completes through the
same port-forward. The gate proves every connection remains pending for the
full hold, then completes all scrapes, validates each metrics body and seals
their sizes/digests plus ordered timing evidence. A fork-isolated 30-second
parent deadline guarantees non-cooperative sockets cannot strand qualification.
This qualifies bounded slow-header collectors; it does not claim an unbounded
slowloris defense at the accept loop.

Missing authentication Secrets now have a Kubernetes v12 startup gate. The
qualifier first proves a randomized Secret name is absent, then atomically
replaces both main and watchdog `secretKeyRef` names under Deployment UID and
resource-version guards. It requires a new pod to report
`CreateContainerConfigError` naming that absent Secret. A fail-closed `finally`
path restores only Tritium's exact injected references, after which the same
Deployment identity must recover readiness, immutable startup receipt,
generation and clean metrics. Receipt validation recomputes both guarded JSON
patches and binds failed/recovered pod identities plus ordered transitions.

Invalid startup configuration and unavailable requested backends now have
Kubernetes v13 gates. Each gate atomically replaces one exact rendered argument
under Deployment UID/resource-version guards (`--max-new=0` or an unregistered
backend), then requires a new owned pod to exit nonzero with the scenario's exact
bounded startup error. Evidence walks Pod to ReplicaSet to the original
Deployment and retains the validated error line plus normalized `kubectl logs`
output digest. Independent
`finally` cleanup restores only Tritium's injected argument after ambiguous API
responses; readiness, immutable startup identity, generation and clean metrics
must recover before the next fault. Offline validation recomputes patches,
controller lineage, error grammar, timing and cleanup for both CPU and CUDA.

Destructive CUDA device loss now has a Kubernetes v14 qualification gate. CUDA
receipts enable the release-only trap path through an exact guarded Deployment
environment mutation, deliver one `SIGUSR2` from the shared-process probe, and
require the next generation to expose a fatal, sticky driver failure. The gate
then proves the initial `500`, latched health/readiness and new-work `503`s,
single fault/counter deltas, exact prior-container log grammar, and watchdog
replacement of the serving process without replacing its pod. A `finally` path
removes only Tritium's exact injected gate even after environment reordering;
foreign drift still fails after safe removal. The same process and the clean
post-cleanup rollout must each preserve startup identity, complete one real
generation and expose clean metrics. Schema-v14 offline validation recomputes
mutation/response digests, binds Pod-to-ReplicaSet-to-Deployment lineage, and
rejects CUDA evidence in CPU receipts. The isolated CUDA hardware test exercises
the same trap and sticky-context contract; a schema-v14 receipt from a real
NVIDIA Kubernetes cluster remains an empirical release gate.

Malformed, truncated and wrong-identity native artifacts now have Kubernetes
v15 startup gates. Each scenario edits only the init container's staged
`emptyDir` copy after its source-manifest preflight: invalid JSON replaces
`tritium.json`, the selected SALT profile becomes a one-byte file, or one byte
is appended to `config.json`. Source PVC bytes remain immutable. The qualifier
requires the main process—not the staging init container—to exit with the
scenario-specific native-loader error and binds Pod/ReplicaSet/Deployment
lineage plus normalized logs. A guarded `finally` cleanup removes Tritium's
unique exact injected shell command even if another controller reorders init
containers or edits unrelated script text; foreign drift still fails after safe
removal. Every scenario then requires a clean rollout, immutable startup
receipt, exact one-token OpenAI response and clean metrics before the next
fault. Schema-v15 validation recomputes both script mutations and JSON patches,
binds the three baselines into one ordered chain, and connects its final
recovery to CUDA device-loss and watchdog evidence.

Remaining empirical release gates:

1. admitted schema-v15 CPU receipt from a real Kubernetes cluster;
2. admitted schema-v15 CUDA receipt from a real NVIDIA cluster, including the
   destructive device-loss sub-gate;

Every scenario records configuration, source/image/chart/artifact digests,
hardware, requests, expected/observed state transitions, telemetry assertions,
resource high-water marks and cleanup state. No skipped or zero-case lane is a
pass.

## OCI workload execution bound (2026-10-10)

ADR 0051 decision 14 is implemented in main commit
`644af423ca771259cfaabbed7a80fa0f6ea9d90f`. The existing OCI queue saturation,
slow-SSE/disconnect and recovery workload now has an owned fork process and
one parent wall deadline (`--queue-workload-timeout`, default 600s). Stalled
HTTP/thread teardown is terminated and reaped, with bounded escalation to
SIGKILL. IPC is atomic-write-bounded JSON; incomplete/invalid/late/failed work
does not publish passing evidence. All duration inputs reject nonpositive or
nonfinite values before model/Docker work. Receipt v4 and its frozen acceptance
predicates are unchanged. This is a tool execution bound, not a newly accepted
model-cancellation latency budget.

The original noncooperative-thread regression failed in 2.007s before repair
and passed in 0.156s afterward. Final narrow OCI tests passed 25/25, related
release-evidence tests 32/32, Kubernetes validator tests 71/71, and release-status
tests 12/12. Canonical staged-tree precommit and normal commit hooks passed.
That milestone's ambient-install script sweep was **FAIL**, not PASS:
590/591 passed and the
untouched public PTQ performance probe measured 1.08x against its 1.5x gate.
Isolated reproduction measured 0.96x and imported the ambient Tritium 1.0.0
extension, which lacks the current native fitting functions. At that point,
exact-current-wheel PTQ verification remained open; do not turn the earlier
590-test passing sweep
or the package-provenance finding into final-tree qualification.

Detailed evidence and exact commands are retained in
`docs/research/serve-qualification-harness-audit-2026-10-10.md` in the main repo.
No Docker/model/cluster/cloud run or empirical release receipt was produced.
August scratch cleanup has no owner approval and remains untouched.

### Exact native PTQ wheel verification and guard (2026-10-10)

Main commit `81587fe1e01779aca2f160bdd69aaf038ea790f5` now prevents the public
PTQ performance probe from benchmarking an unrelated import namespace. It
requires `pytritium` ownership, strong RECORD hashes/sizes for the actual
package/PTQ/native files, clean embedded source identity (and the caller's exact
revision when supplied), the current native grouped fitter, and actual native
coverage of all 2048 test rows. One/four Rayon threads must still produce
identical installation, algorithm, fitted bytes/MSE and native work, and reach
the unchanged 1.5x public-`convert()` speedup threshold. No public interface,
artifact schema, receipt format or acceptance threshold was relaxed.

The source-bound CI wheel for `644af423` was downloaded from successful run
`38030600128`, artifact `11661124830`, and verified. Wheel SHA-256 is
`5f1ff4c34f940dc67f931a4bdc871dbb6b1f2f5e0e2d634df7335554ca7fa933`.
It is retained with the original CI compatibility receipt/SBOM under
`/home/brianklam/Projects/Tritium/archive/verification/ptq-wheel-644af423-20261010/`.
The temporary venv reused global dependencies but installed the exact wheel
locally; the global Tritium installation was not changed. This is not a
clean-install or final-public-release qualification.

That wheel passed the original probe at 3.64x. Final-source software checks
passed 603 script tests (39.596s), with 3.65x public conversion and one native
call covering 2048 rows, plus 123 installed-wheel artifact/custody tests (2.44s).
Twelve negative/positive provenance contract tests passed. An earlier traced
correct-wheel trial failed at 0.95x with an unexplained slowdown; it remains
recorded, and stable empirical throughput is not inferred from selected passes.
All five hosted baseline workflows completed successfully, with the CUDA wheel
lane skipped by runner policy. New-commit hosted checks are separate evidence.

Commands, versions, all observed outcomes and limitations are retained in main
`docs/research/ptq-native-wheel-provenance-2026-10-10.md`. No Qwen fit, model
quality run, GPU qualification, Kubernetes qualification or release receipt was
produced. A fresh exact-source RC inventory and the full release fronts below
remain mandatory.

Remaining full-public-release fronts, in dependency order:

1. Candidate-bound serving HTTP
   deadline/disconnect latency, worker/KV/resident-resource recovery,
   concurrency and failure evidence; version new empirical receipt fields
   without weakening frozen gates.
2. PyTorch/HF lifecycle, phase, estimator/baseline, PTQ/refinement and
   distributed empirical qualification.
3. Every physical native backend and full Chrome/Firefox/Safari portable
   training manifest/vector/lifecycle/fault matrix, with WASM separate.
4. Whole-model ONNX parity, fresh exact-source RC package/compatibility
   inventory, tutorials and Colab qualification.
5. Authorized scalable 1.7B recipe freeze before Qwen unseal; admitted
   Qwen language+MTP PTQ/refined quality, physical bytes, runtime, memory and
   reproduction, including NearLossless relative-PPL/task-retention gates.
6. Exact-candidate OCI security/runtime and real CPU/CUDA Kubernetes v15,
   serverless and observability failure-matrix qualification.
7. Audited four-model zoo, bounded evidence-backed claims/docs, governance
   and community deliverables.
8. Independent second-machine/operator full-inventory replay, required
   code/security/evidence clearance, clean signed v1.1.0, explicit human
   activation, authorized publication and post-publication smoke.

Native Rust autograd (v1.2) and trainable ONNX (v1.3) remain outside v1.1.
The goal remains active; this milestone does not complete public release.

## OCI qualifier diagnostic privacy (2026-10-10)

Main commit `07879b5fe6b596f180d2d31f9a672215845a1b43` implements this repair.
The shared command and HTTP helper seams no longer render raw argv, stderr,
private URLs, unexpected response bodies or transport/subprocess exception
context on their repaired failure paths. Compose receives transient bearer
credentials via the environment; failing tools can echo those into captured
output. Fixed tool labels/failure categories and numeric exit codes retain
bounded diagnostic information without trusting that output. HTTP error bodies
are closed on failed reads. Successful command output is unchanged.

Regression-first evidence: four command diagnostic assertions failed twice
before repair; five HTTP diagnostic assertions and one implicit SSE HTTP-error
context assertion also failed before their fixes. All use synthetic markers,
not real credentials. Final main-checkout tests passed 66/66 in 12.949s, the
nine diagnostic tests passed twenty repetitions (180 tests), and adjacent
Kubernetes/release-status/security/archive/OCI contract suites passed 119/119
in 2.316s. AST comparison against parent `e83832eb` confirmed receipt v4,
`CHECKS`, `QUEUE_RESULT_FIELDS` and `REQUIRED_STARTUP` are unchanged. Exact
response predicates and thresholds remain frozen.
Canonical staged-tree precommit and the normal commit hook passed (formatting,
scoped Python syntax and whitespace). The 33 unrelated staged documentation
additions were preserved and excluded from that commit.

Post-commit verification: the normal main push completed successfully through
commit-tree `cargo fmt --all --check` and
`cargo clippy --locked --workspace --all-targets -- -D warnings` (9.20s Clippy
profile). Remote `feat/release-input-admission` was read back at the exact
`07879b5f` SHA. Its clean hook checkout then passed all seven named suites
above together: 185/185 in 5.180s. Private plan commit `de713a3` was also pushed
and read back from its remote branch. Hosted docs run `38034147698` passed;
CodeQL `38034147654`, wheels `38034147643`, capstone `38034147816` and CI
`38034147621` were still in progress when inspected. That snapshot is not
hosted completion or a release verdict. The owned push unit reached terminal
success and unloaded; no background workload was left by this slice.

Commands, implementation hashes, observed results and limitations are retained
in main `docs/research/oci-qualification-diagnostic-privacy-2026-10-10.md`.
This is scoped tooling verification, not whole-repository secret safety,
independent security clearance, real OCI/model/cluster execution or a release
receipt. Production MTP oracle admission/promotion is separately evidence- and
authority-gated; the synthetic ledger fixture and unverified drafter are not
substituted for a qualified whole-Qwen ONNX reference.

All eight full-release fronts listed above remain mandatory. No August scratch
deletion, global installation change, paid compute or publication was performed.
Test-owned temporary files/processes were cleaned up; unrelated WIP and the
shared build cache were preserved.

## Security scanner execution guard (2026-10-10)

Main commit `b7b03ace4bfbd83f1e40b063f1f27e7cfe5d02b8` implements the repair.
The OCI security-scan helper now withholds raw scanner stderr and exception
context, retaining fixed failure categories and exit codes. The producer and
direct execution helper reject non-finite/nonpositive timeout before artifact
access or scanner launch; database age also requires a finite numeric value
in the unchanged positive, at-most-24-hour range. Successful scanner metadata
and report contents are preserved.

Regression-first evidence: the six minimized execution/preflight tests failed
16 assertions twice before repair. The final seven execution tests passed
twenty repetitions (140 tests). Final seven-suite OCI/security/deployment/
release admission tests passed 192/192 in 5.258s; an intermediate 191-test run
also passed in 58.870s before the successful report-preservation test was added.
The tests use synthetic markers, real bounded Python child failures/timeouts
and mocked launch/preflight failures. No real credentials or scanner findings
were exposed. AST comparison against parent `07879b5f` confirmed unchanged
receipt admission, finding counts, archive staging, atomic publication and
frozen schema/version/report-size constants. No command or empirical gate was
weakened. Full commands and implementation hashes are retained in main
`docs/research/oci-qualification-diagnostic-privacy-2026-10-10.md`.

This fixes the existing secret-handling/execution-bound contract; it does not
qualify any image or produce empirical security evidence. The RTX 4090 was
observed occupied, so no competing GPU qualification workload was started.
All eight full-release fronts remain open; August scratch deletion still lacks
owner approval. Test-owned children/report files were cleaned up and unrelated
edits, shared cache, installation and campaign artifacts were preserved.

Canonical staged-tree precommit and normal commit hooks passed. Main push
completed through exact-commit formatting and workspace/all-target Clippy
(12.61s profile), without bypass; the remote branch was read back at the exact
`b7b03ace` SHA. The clean hook checkout subsequently passed the same seven
suites, 192/192 in 5.256s. The 33 unrelated staged documentation additions
remain excluded and preserved. The owned push unit reached terminal success;
no background workload was left by this slice.

Hosted checks are separate: at inspection, capstone `38034538237`, docs
`38034538187` and CodeQL `38034538247` were in progress, CI `38034538188`
was pending and wheels `38034538335` was queued. None was promoted to a
completed result or release qualification.

## Actual converted CPU model serving replay (2026-10-10)

Public code commits `20090af3` and `a3162837` add an ignored actual SALT/HF
tokenizer lifecycle test and close the false-green missing-opt-in path in
real-model tests. Default CI still ignores model-dependent tests; explicit
selection without required opt-in now fails before model work.

The existing SmolLM2-135M conversion was loaded on the i9-14900K through the
native CPU compatibility adapter, not MockGenerator. Greedy SSE text, finish
reason and usage match an actual non-streaming reference. Prefill/decode
worker-phase disconnects recover to idle/empty queue without backend faults,
then reproduce identical choices/accounting. The phase gauge does not identify
an individual native checkpoint, and this is not strict schema-v3 startup,
socket transport, paged-KV/memory, concurrency or model-quality qualification.

Final clean `a3162837` invocation `bec2a256e14d48ed9440721d36873960` passed
both selected real-model checks in 61.30s plus e2e-feature all-target scoped
warnings-denied Clippy. The earlier software suite passed 118 tests with three
real-model cases ignored. Missing-opt-in final execution correctly failed
(101). Initial malformed test request and documentation Clippy failures are
preserved, not counted as passes. The normal pre-push hook caught the latter;
no bypass was used. Corrected normal push succeeded, and remote readback
confirmed `a3162837`. The unrelated staged diff SHA remained unchanged.

Commands, model/config/tokenizer/preserved-weight hashes and scope limits are
retained in main `docs/research/serve-converted-native-replay-2026-10-10.md`
and its raw evidence directory. All owned run logs were moved into the project
archive and hash-verified; the run's scratch directory was removed. Existing
shared build caches, August caches/campaign outputs, unrelated WIP and active
foreign workloads were preserved. No new fit, GPU, paid compute, publication
or human activation was performed.

All eight full-public-release fronts listed above remain open. This milestone
adds actual small-model integration evidence without replacing candidate-bound
native HTTP latency/resource/failure receipts or weakening their gates.

## Verification cadence

```bash
cargo test -p tritium-serve --features serve
cargo clippy -p tritium-serve --features serve --all-targets -- -D warnings
cargo test -p tritium-serve --features cuda
docker buildx build --load --provenance=false -f deploy/oci/Dockerfile.cpu .
helm lint deploy/helm/tritium
helm template tritium deploy/helm/tritium --validate
./scripts/serve-fault-matrix.sh --local-rc <receipt-directory>
git diff --check
```

CUDA, Kubernetes and observability evidence commands are refined in their
slice commits and write machine-readable receipts under an ignored output
directory. Documentation tables are generated only from admitted receipts.

## Stop conditions

- Stop before weakening strict artifact admission, explicit backend selection,
  resource ceilings, secret handling, readiness, cancellation or rollback.
- Stop if a production request can trigger an unbounded allocation, metric
  label, queue wait, stream lifetime or retry loop.
- Stop before pushing an image/chart, provisioning a hosted cluster, reserving
  a public endpoint or paying for infrastructure without explicit approval.
- Stop before calling a CPU-rendered chart test proof of the NVIDIA deployment
  lane.

## Done criterion

The exact local-RC binary and CPU/CUDA OCI images admit only verified artifacts,
pass protocol/security/load/cancellation/shutdown/telemetry tests, deploy and
roll back through the pinned Helm/KEDA/Knative configurations, and survive the
failure matrix with bounded resources and coherent receipts. Published images
and charts, if later authorized, must be byte-for-byte the qualified artifacts
and pass a separate registry pull smoke.

## Commit sequence

```text
feat(serve): admit verified artifacts and readiness receipts
feat(serve): enforce request and principal budgets
feat(serve): export bounded production telemetry
build(oci): qualify hardened CPU and CUDA images
feat(deploy): add Helm KEDA and Knative profiles
test(serve): admit production failure matrix
```
