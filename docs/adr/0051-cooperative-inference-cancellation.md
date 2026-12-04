# ADR 0051 — Cooperative inference cancellation with transactional Qwen rollback

Status: **IMPLEMENTED — STRICT, LEGACY/RESIDENT, BATCH PROMPT, TREE, SOLO/GROUPED TARGET, DRAFTER, LOCKSTEP AND CAPABILITY DIAGNOSTICS** (2026-10-10;
empirical qualification and public activation remain open)

Relates: ADR 0033, plan 0052, ADR 0050 and the polling-independent stream
deadline implementation.

## Context

The worker currently learns a disconnect/drain at queue dispatch or at the
first decoded token. Native prefill can perform every model layer before that
token callback. The strict Qwen runner already stages DeltaNet state and
provisionally appends full-attention KV; its existing transaction aborts and
rolls back on runtime or observer error. Cancellation must use this transaction,
not leave divergent layer cursors or masquerade as backend/device failure.

There is no existing Generator interface for polling cancellation before token
delivery. Creating fake token callbacks during prefill would change the wire
contract and conflate model phases.

## Decision

1. Add runtime-free `Generator::generate_cancellable(req, on_step,
   is_cancelled)` with a borrowed `Fn() -> bool`. The default retains source
   compatibility: it skips already-cancelled work and checks before token
   delivery, but cannot interrupt an arbitrary legacy prefill implementation.
   Native adapters override it to place cooperative checkpoints inside work.
2. The single-request worker calls that interface with receiver closure or
   drain as its cancellation query. The existing stream watchdog propagates
   deadlines by closing the receiver. No polling thread, async dependency,
   per-token relay, new buffer or public cancellation endpoint is introduced.
3. Add `Qwen35TextRunner::forward_cancellable(tokens, cache, is_cancelled)`.
   `Some(output)` means a committed forward, `None` means cancelled with no
   output and the original committed cache cursor/state restored. Runtime
   errors retain their existing `NnError`; cancellation is not a backend fault.
   Checkpoints cover entry, embedding completion, mixer/MLP boundaries,
   language-head entry and pre-commit completion. Existing forward/capture
   paths retain their observer ordering and numerical behavior.
4. The strict `QwenGenerator` polls before cache allocation and each decode
   iteration, uses controlled forward for prefill/decode, and drops its
   per-request cache on cancellation. `generate()` retains uncancelled behavior.
   Successful cooperative cancellation returns `Ok(())` without manufacturing
   tokens; the worker's existing terminal framing and fault accounting apply.
5. Extend the same optional-output contract to
   `ModelRunner::forward_cancellable(tokens, positions, is_cancelled)` and
   device-resident `CudaDecodeModel::prefill_cancellable`. Host cancellation
   restores each layer's entry KV checkpoint; device prefill keeps its original
   watermark and waits for already-submitted stream work before returning a
   successful cancellation. A driver failure during that wait remains an error.
   Single-token graph replay is not preempted: entry/post-replay checkpoints
   prevent publication and rewind the watermark when cancellation is observed.
   Backend dispatch and ordinary forward numerics remain unchanged.
6. `RunnerGenerator` uses controlled prefill and decode forwards,
   resets its request-owned runner/draft state on cancellation, and never
   emits a cancellation token. Speculative chains/tree and continuous-batch
   orchestration still need their own in-operation checkpoints; this rollout
   must not disable their existing dispatch to manufacture coverage.
7. Continuous-batch pending prompt chunks (ordinary admission, speculative
   admission and tree-session open) pass client closure or drain through that
   same native query. A cancelled chunk publishes neither chunk progress nor
   adopted KV. Retirement consumes the pending admission once, resets only its
   single-sequence staging state and releases only its reserved batch row.
   Existing live batch rows remain intact. Drain retains its existing typed
   classification; client disconnect does not fabricate a backend error.
   This does not claim in-operation cancellation of tree verification or a
   speculative decode round.
8. Add optional-output native tree verification for single-sequence greedy
   and host-logit verification and single batch-row greedy verification.
   Ordinary methods share the same implementation with a never-cancel query.
   Entry cancellation performs no work; once forward begins, single-sequence
   pending-tree authorization is invalidated as before. Eager forwards poll
   between launch groups; captured graphs remain enabled and are polled only
   outside capture/replay. Successful cancellation settles the producing
   stream before returning scratch to its owner and leaves committed KV
   watermarks unchanged. Greedy verification checks before promotion; cancelled
   logit verification cannot grant a pending-tree commit. Slot cancellation
   leaves other rows and unrelated single-sequence commit authorization intact.
   Driver failures remain errors. Grouped verification is extended separately
   in decision 10; in-operation drafter propagation is extended in decision 11.
9. Add source-compatible `Generator::open_tree_session_cancellable` and
   `tree_verify_cancellable` optional-output methods. Compatibility defaults
   avoid pre-cancelled entry only; they cannot undo arbitrary legacy work and
   do not claim in-operation cancellation. Native RunnerGenerator overrides
   use controlled prefill/tree verification. Cancelled entered session-open
   work retires its new session state; verification preserves the existing
   committed session for retry. Single-worker queries use response closure or
   drain. `None` during drain retains typed `Draining`; disconnected work is
   retired without an internal/backend fault or fabricated result. Speculative
   single-request loops pass the same query into target forwards/tree verifies
   and check before host acceptance commit. Existing drafting and grouped
   multi-slot dispatch remain enabled; their finer in-operation cancellation
   requires separate rollout and evidence.
   Continuous-batch tree jobs pass their response/drain query to the same
   native verification. Solo speculative cycles pass stream closure/drain to
   target forwards/verifications and retire request-owned target/draft state
   on cancellation, retaining existing drain framing. These changes must not
   switch grouped multi-slot verification to sequential or plain decode.
10. Extend optional-output cancellation to native grouped greedy verification
    and its ModelRunner facade. One query covers the selected group. A cancelled
    call returns `None` before any row is promoted, settles submitted stream
    work, retains reusable batch scratch, and preserves every committed prefix,
    watermark, page mapping and unrelated solo-tree authorization. Queries run
    at eager launch-group boundaries and outside graph capture/replay only.
    Build all accepted paths before the final checkpoint; never query between
    individual promotes, which could otherwise publish a partial group. Driver
    errors remain errors and are not promised atomic rollback. The continuous-
    batch caller queries drain or closure of any selected response; cancellation
    discards drafter enrollment and returns to worker retirement without a
    lockstep decode in the same tick. Live peers keep their target prefixes and
    re-enroll on retry. Grouped graph/eager dispatch remains enabled.
    A hidden BatchKv debug accessor reports captured grouped-tree bucket count
    so tests can distinguish real capture/replay from an eager substitution.

11. Add optional-output native drafter chain, graph-argmax step and batch
    drafting interfaces. Queries run outside capture/replay and between draft
    steps. Successful cancellation settles owned streams, publishes no draft
    output, and restores entry watermarks and batch liveness without changing
    committed prefixes/pages. Entered solo graph work invalidates pending tree
    authority as ordinary decode does; batch work preserves unrelated solo
    authority. Ordinary paths share never-cancel implementations and retain
    device chain feedback, graph dispatch and normal readback counts. Driver
    errors remain errors with existing partial-state semantics.
    ModelRunner's additive controlled step/chain interfaces use
    `ResidentOpError::Unavailable` for absent native support and `None` solely
    for cancellation. Existing methods keep their historical fallback contract.
    Serving forwards the query through draft reconcile/gap prefill, chain and
    per-step drafting, and batch enrollment/gap/draft work. Cancelled request-
    owned drafter reconciliation resets its state for retry; grouped cancellation
    drops enrollment without target promotion or same-tick fallback decode.
    Native unavailability may use the existing per-step/host ladder; observed
    cancellation must never enter that ladder or publish enrollment adoption.

12. Add runtime-free `Generator::cancellation_capabilities()` with a conservative
    source-compatible default and versioned `CancellationCapabilitiesV1` /
    `CancellationCheckpoint` declarations. Report generation, tree session-open,
    tree verification, model drafting, batch prompt, batch speculation and
    lockstep batch decode separately. Wire checkpoint values are `unknown`,
    `not_enabled`, `entry_only`, `entry_and_token_delivery`,
    `cooperative_boundaries`, `cooperative_if_available` and `worker_iteration`.
    Checkpoints describe configured implementation routes, not operation
    availability, dispatch selected for a request, hardware health or measured
    latency. Optional native tree/spec routes stay conditional; reporting must
    not lazily build/probe a resident model or force a backend/graph fallback.
    Default generation reports entry/token-delivery compatibility, default
    optional tree wrappers report entry-only and unreported hidden drafting
    stays unknown. Known strict Qwen and Runner adapters override this snapshot.
    Batched construction reports cooperative prompt/spec routes separately from
    ordinary lockstep decode's worker-iteration cancellation; it must not inherit
    an overall native-cooperative claim from the single-request adapter.
    Snapshot once before handing ownership to the worker. `/healthz` includes
    additive `cancellation` metadata in healthy and unhealthy responses:
    schema `tritium.cancellation-capabilities.v1`, the checkpoint map,
    `kernel_preemption=false`, and `qualification="not_assessed"`. This field
    neither grants readiness nor clears a receipt; existing HTTP/auth/admission,
    error and readiness semantics remain unchanged. Third-party declarations
    are descriptive, not trusted qualification evidence. Metadata methods must
    be cheap, side-effect-free, nonblocking and non-panicking. Whole-model
    latency, rollback/reclamation and failure gates remain independent.

13. Extend optional-output cancellation to ordinary
    native lockstep batch decode, including eager logits, graph logits and
    graph argmax. Ordinary methods share each controlled implementation with
    a never-cancel query; do not substitute eager, solo, sequential or host
    decode for the existing graph route. One query covers the whole submitted
    batch. Check entry before allocation/capture, poll between eager launch
    groups and head rows, and poll outside graph capture/replay only. Check
    after readback and before the one `advance_live()` commit; never query
    between row commits. Successful cancellation settles every submitted
    producing stream and returns `None`, publishing no output and preserving
    all entry positions/liveness, committed KV prefixes/page mappings and
    unrelated solo-tree authority. Writes beyond a committed prefix are
    provisional and overwritten on retry. Driver failures remain typed errors
    with existing non-atomic error semantics, not successful cancellation.
    The ModelRunner facade distinguishes absent native support from `None`.
    The worker's actual graph-logit call queries drain or closure of any live
    selected response. `None` publishes no salt/history/token/budget progress,
    latches no backend fault, and returns to normal retirement/retry on the
    next tick, never same-tick fallback. Entry state here is the decode-call
    state, after any successful admission earlier in that tick.
    Keep diagnostics at `worker_iteration` until native and worker adoption
    tests prove the route, then report `cooperative_boundaries` without
    changing the schema or removing the historical wire modes. A hidden
    BatchKv accessor exposes logit/argmax capture presence so a test can
    reject eager substitution. Tiny dense/paged f32/f16 checks must sweep entry,
    eager boundaries, cold graph capture and warm replay, verify exact prefix/
    page/liveness preservation and ordinary-reference recovery, and prove
    invalid inputs/errors remain distinguishable. Real selected-client/drain
    tests must preserve connected peer histories/budgets and release only
    retired rows. No qualification or kernel preemption follows from this
    software implementation; candidate-bound latency/resource gates remain.

14. Bound the existing OCI runtime qualifier's queue/slow-SSE/disconnect
    workload with an owned fork-isolated process and one absolute parent wall
    deadline. Add `--queue-workload-timeout` (600 seconds by default), distinct
    from each HTTP `--request-timeout`; all duration inputs must be positive
    finite numbers before Docker or model work. The budget covers startup of
    that worker, all HTTP/metric calls, the threaded flood, hold, disconnect
    cleanup, settlement and recovery. It is an execution bound, not an admitted
    model-cancellation latency threshold. Terminate and reap timed-out work,
    escalate to kill after a bounded grace, close IPC and publish no evidence
    from missing/malformed/failed/late workers. Keep response handles inside
    their owning child; process termination closes stalled sockets even when
    thread-pool teardown or a callback cannot cooperate. Fail closed where fork
    isolation is unavailable; this qualifier-host requirement does not remove
    any product backend/platform. Transport only bounded JSON evidence and
    sanitized errors, not pickled external data or bearer/prompt plaintext.
    OCI runtime receipt v4, its required checks, lineage and existing acceptance
    predicates remain unchanged. This fix cannot clear missing phase-specific
    HTTP deadline/disconnect, resource-baseline or concurrency receipts. Those
    empirical extensions need a separate versioned contract and measured data.

The query must be cheap, nonblocking and non-panicking. Invocation count is not
a public contract. Cancellation requested after the final checkpoint can race
with successful commit; this is cooperative cancellation, not an atomic
transaction with an external cancellation sender.

## Explicit scope and remaining rollout

The first rollout covers strict Qwen's transactional text runner and the
single-request Generator seam. It does not claim an already-running CPU/GPU
operation can be killed. Long individual projections/mixers can delay the next
checkpoint; physical cancellation latency must be measured, not inferred.

The full serving objective still requires candidate-bound qualification of
strict, legacy and device-resident adapter
checkpoint/reclamation behavior. In-operation drafter chain/reconcile/enrollment
propagation is implemented in decision 11. The compatibility
default alone does not qualify an adapter. Capability reporting is implemented
in decision 12 without granting qualification. Ordinary lockstep batch
in-operation cancellation is implemented in decision 13. Finer checkpoints,
candidate-bound KV/resource receipts and native CPU/CUDA latency remain open.
No kernel preemption is promised.

The legacy/device-resident extension passed separate host, serving and tiny
physical CUDA checks, recorded in
`docs/research/serve-legacy-cancellation-2026-10-09.md`. Its evidence is not
inherited from the first strict-runner rollout, and does not qualify real-model
latency/resources or the remaining orchestration gates.

## Verification

- A synchronized real worker with a cooperative Generator adapter must observe
  disconnect after prefill entry but before subsequent work; the next queued
  request recovers and no backend fault is latched. Drain uses the same query.
- Native tiny hybrid Qwen forwards cancelled at each observed checkpoint return
  no output, preserve committed cache state and recover exactly on the next
  forward. Exercise empty and nonempty caches, DeltaNet and full-attention KV.
- A never-cancelled controlled forward agrees bit-for-bit with ordinary forward;
  runtime errors remain distinguishable from cancellation.
- Default generators preserve normal output, avoid entry on pre-cancellation
  and suppress token delivery when cancellation arises during legacy prefill.
- Run named native runner tests, the complete serve suite, default-feature seam
  checks, scoped Clippy and formatting. Software fixtures do not qualify model
  quality, SOTA, GPU performance, resource high-water marks or public release.
- Pending chunk tests close real receivers or set drain during a native
  projection for every pending goal, with empty and committed prefixes. No
  cancelled output/progress may be published; native rollback is bitwise.
  Separate physical page-pool tests must prove retirement releases its row once
  without modifying another live row. CPU tests alone do not qualify this.
- Tiny physical native tree tests cover observed checkpoints on the existing
  graph and natural eager routes, greedy promotion, host-logit authorization,
  cold capture/replay recovery and dense/paged row isolation. Check both f32
  and f16 KV; preserve unrelated solo pending-tree authority during slot work.
  These fixtures do not qualify worker propagation, multi-slot cancellation,
  real-model latency/resources or the release candidate.
- Serving tree tests must prove real-worker response/drain query forwarding,
  typed drain and no fault latch, native committed-prefix rollback and exact
  recovery. Solo speculation must retain actual tree/graph/model-draft dispatch
  while exposing target checkpoints; sampled acceptance checks cancellation
  before host commit. Continuous-batch software checks must trigger cancellation
  inside a real target projection, not just before entry. Tiny physical checks
  cover f32/f16 KV and graph/eager routes under sequential worker ownership.
  Independent fixtures sharing a CUDA primary context/default stream can
  interfere with graph capture; test-only fixture lifetime isolation is not a
  production concurrency fix or a cross-model backend qualification.

- Grouped native tests sweep every observed checkpoint on graph/eager routes,
  dense/paged f32/f16 KV, empty/nonempty selected prefixes, distinct tree shapes
  and reversed row order. Cancellation preserves all selected prefixes, an
  unrelated live peer, pages and solo-tree authorization. Recovery must match
  sequential slot references bitwise. Cold-capture facade tests require real
  grouped graph buckets and no host adoption. Serving tests bind the selected
  response/drain query to submitted native work and exercise actual batched
  drafting, target cancellation, one disconnected-row release, live-peer
  history/budget preservation, enrollment discard and greedy-equivalent retry.
  These tiny fixtures do not qualify a candidate-bound HTTP watchdog, latency,
  resource or deployment release gate.

## Rollback

Implementation: Tritium commit `e440c337`; local software checks and remaining
qualification are recorded in
`docs/research/serve-cooperative-prefill-2026-10-09.md`. This identifies the
implemented first rollout, not human approval of the full serving/release gate.

Legacy/device-resident implementation: Tritium commit `77b5e657`, with separate
evidence in `docs/research/serve-legacy-cancellation-2026-10-09.md`. The final
checks include 20 host-trio and 20 legacy-adapter repetitions, plus five
separately completed required-device CUDA-pair repetitions using f32 KV. The
earlier combined repetition timeout is retained explicitly, not counted as a
CUDA or formatting pass. These local checks do not satisfy the independent
candidate-bound release gates.

Batch prompt-chunk implementation: Tritium commit `ea8325d5`, recorded in
`docs/research/serve-batch-chunk-cancellation-2026-10-09.md`. The call-site
regression failed twice before native query forwarding, then passed across
all pending goals, disconnect/drain and committed-prefix variants. The tiny
physical paged-KV retirement check proves one release, peer-byte preservation
and idempotence; all four checks passed ten repetitions with required-device
f32 KV. The full 109-test serve suite, scoped CUDA Clippy, two runtime-free
compatibility checks and formatting passed. This does not admit a real-worker
model/candidate-bound cancellation, resource or deployment qualification.

Revert worker/adapter use and both additive interfaces together before release.
The original `generate` and native `forward` remain available. Preserve frozen
deadline/cancellation qualification obligations; do not call fallback behavior
proof of native prefill cancellation or alter model/backend selection.

Native tree extension is recorded in
`docs/research/serve-native-tree-cancellation-2026-10-09.md`; the committed
implementation identity is bound in plan 0052. Original native tree methods
remain available and share numerical work with never-cancel queries. Roll back
tree call-site adoption and additive tree interfaces together if needed; retain
frozen tree cancellation/qualification obligations and graph/backend selection.

Serving tree and solo speculative target adoption: Tritium commit
`5ba8a79a5584d08c0df597abb2d296f481dceb8c`, recorded in
`docs/research/serve-tree-spec-cancellation-2026-10-09.md`. Real-worker query
dispatch and native serving adapters each have separate repeated red loops;
physical target/adapter sweeps retain actual graph/eager and model-draft routes.
The final managed invocation passed 112 serving tests, three compatibility
checks, 69 CUDA-feature checks across f32/f16 KV, scoped Clippy and formatting;
a separate f32 whole-lib run passed 75 tests. Short exploratory timeouts and
cross-fixture capture failures are retained explicitly. A test-only fixture
ownership guard is not a production fix for independently owned models sharing
the CUDA primary context/default stream. Grouped multi-slot, in-operation
drafter and candidate-bound empirical qualification remain open. Roll back
tree query interfaces and serving call-site adoption together; preserve frozen
deadline, fault classification, graph/draft dispatch and qualification gates.

Grouped target extension: Tritium commit
`8924b3f2ada6b9a57f9f5373106b5db12dde5122`, recorded in
`docs/research/serve-grouped-tree-cancellation-2026-10-10.md`. Separate
entry-only red and exhaustive grouped/native/serving checks bind decision 10.
Completed invocation `d6be425960bc409283b715d95c66f3b9` passed both 11-test
native suites, both 78-test CUDA serving suites, 50 extra grouped checks,
155 CUDA library tests (12 ignored), 112 software serving tests, three
runtime-free checks, scoped all-target Clippy, formatting and whitespace checks.
No candidate-bound latency/resource, HTTP watchdog, model or public-release
qualification is inherited. Roll back additive grouped query interfaces and
worker adoption together, retaining grouped dispatch, typed errors and frozen
release obligations. This milestone preceded the drafter extension below.

Drafter extension: Tritium commit
`13c428325696922abdd0c6a409506e09e2edc1e5`, recorded in
`docs/research/serve-drafter-cancellation-2026-10-10.md`. Decision 11 retains
native device-feedback chains, graph-argmax and batched dispatch, settles
cancelled work and distinguishes cancellation from native unavailability.
Serving propagates response closure/drain through reconcile, gap feeds,
enrollment and drafting without promoting cancelled work or entering fallback.
The borrowed internal round query permits full-round checkpoint tests without
global test hooks. Cold/warm native and serving checks recover against ordinary
greedy references; live-peer target history, budgets, prefixes and pages survive.

Completed invocation `778c4e14a44449ea8a8ba41efc85c81d` exited successfully at
2026-10-10 01:19:03 EDT. Both 14-test native suites, both 84-test CUDA serving
suites, 100 extra drafter checks, 155 CUDA library tests (12 ignored), 112
software serving checks, three runtime-free checks, scoped all-target Clippy,
formatting and whitespace checks passed. Device/binary identities, commands
and evidence limitations are retained in the source note. No empirical public-
release gate is cleared by these tiny local fixtures. Roll back controlled
native/facade interfaces and their serving adoption together, preserving
ordinary graph/draft dispatch, typed drain/errors and frozen release gates.
This drafter milestone preceded the capability diagnostics below. Candidate-
bound empirical qualification remains open. No old campaign scratch deletion
or new fitting/cloud job was authorized or performed.

Capability diagnostics (decision 12): Tritium commit
`924121e8fb46304085211af41c71e4c9d79939f6`, recorded in
`docs/research/serve-cancellation-capabilities-2026-10-10.md`. Snapshot-once
Generator declarations flow into every healthy/unhealthy `/healthz` response
without running inference, granting readiness or upgrading legacy defaults.
Strict Qwen's MTP assets do not imply an enabled model-draft route. Batched
generation and ordinary decode retain `worker_iteration`; prompt/speculative
routes are declared separately. A tiny actual worker fixture observes bounded
startup and model retirement before process teardown. An earlier post-pass
CUDA deinitialization error is retained and rejected as clean evidence.

Final invocation `d81c78b8e16a46de8dd55a3b2d9248a2` exited successfully at
2026-10-10 01:37:52 EDT: both 90-test CUDA-feature serving suites, both two-test
HTTP contract filters, 60 additional CUDA capability executions, 118 software
serving tests, 27 runtime-free library tests and ten additional host contract
executions passed. Both scoped all-target Clippy lanes, formatting and
whitespace checks passed. These local source/device/binary-bound checks do not
clear model-bound HTTP latency/resource, deployment or independent release
qualification. Roll back metadata declarations and health adoption together;
retain actual cancellation behavior, backend/graph dispatch, readiness and
frozen release gates.

Normal main push invocation `9df6e5dcd13d4879afdb02783ac79fe8` exited
successfully at 2026-10-10 01:42:04 EDT; the remote branch was read back at
that exact commit. Staged-tree formatting and commit-tree workspace/GPU-feature
warnings-denied Clippy hooks were not bypassed. Hosted CI and independent
empirical qualification remain separate obligations. This capability milestone
preceded decision 13's ordinary lockstep implementation below.

Ordinary lockstep implementation (decision 13): Tritium commit
`1865d4498876f9556deac282add82f5fdd0ec030`, recorded in
`docs/research/serve-lockstep-cancellation-2026-10-10.md`. Eager logits, graph
logits and graph argmax share controlled/ordinary native implementations with
one batch advancement point. Cancellation waits for submitted producing work,
returns no output and leaves entry positions/liveness, committed prefixes,
page mappings and unrelated solo-tree authority intact. The worker calls the
same tested internal round, forwarding selected-client closure/drain without
salt/history/budget progress, backend-fault fabrication or same-tick fallback.
Successful prior admission in the same tick remains outside this transaction.
Batch diagnostics now declare `cooperative_boundaries`; preemption stays false
and qualification stays `not_assessed`.

Completed invocation `d7f4f55c1a8a4f288d7347e2fe7a3b76` exited at
2026-10-10 01:55:36 EDT: both 18-test native suites, both 92-test CUDA-serving
library suites, 70 extra lockstep checks, ten runtime-free CUDA-crate tests,
118 software serving tests, 27 default serving tests, scoped CUDA/NN/serving
all-target warnings-denied Clippy, formatting and whitespace checks passed.
The CUDA-library command initially omitted its opt-in feature and is explicitly
not physical coverage. Supplement invocation
`d0bb4e41b61f44258fc9411682a14e62` exited successfully at 01:55:47 EDT with
155 CUDA-feature library passes and 12 explicitly ignored probes. The source
note retains native and serving red loops, an expanded-test namespace compile
failure, a zero-test exact selection and all scope limits. Tiny actual response/
drain queries and manually exercised retirement in the round fixture do not
qualify whole-model HTTP latency, resources, concurrency, deployment or release.
Roll back controlled native/facade interfaces and worker adoption together;
restore truthful declarations without changing frozen gates or graph dispatch.

Normal push invocation `2eef60970b484297a158690cfba2e17e` exited successfully
at 2026-10-10 01:59:07 EDT, and exact remote readback confirmed
`1865d4498876f9556deac282add82f5fdd0ec030`. Staged-tree formatting and
commit-tree workspace/GPU-feature warnings-denied Clippy hooks were not
bypassed. Hosted CI was still running at closeout; no hosted or independent
release pass is inferred from this local milestone.
