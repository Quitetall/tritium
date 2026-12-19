# 0061 — Qwen4 packed inference: ten implementation work orders

Status: **IN PROGRESS — step 1**, 2026-12-14. See [ADR 0196](../adr/0196-qwen4-inference-optimization.md),
[profile and runbook](../research/qwen4-t2-profile-2026-12-14.md) and
[the original pilot](0060-qwen4-benchmarks.md). This is a development queue,
not ten new commitments for Foundation or permission to run a release campaign.

## Dependency order and ownership

| ID | Deliverable | Requires | Can start separately |
|---|---|---|---|
| 1 | T2 profile and repeatable controls | Exact reader and artifact | CPU replay now, GPU when free |
| 2 | Derived deployment image and warm reuse | 1 load trace | Design cache keys now |
| 3 | Reuse exact conversation prefixes | 1 turn trace | State-machine tests now |
| 4 | **Separate migration:** cuTile/Oxide parity | Independent pinned control | Yes; blocks no inference work |
| 5 | Faster reference kernels and token loop | 1 device attribution | Microbenchmarks before integration |
| 6 | Smaller bit-exact T2 table | 1 gather trace | Codec work independent of 2, 3 and 5 |
| 7 | Verified MTP draft/accept | 3 reversible state, 9 draft data split | Oracle before GPU |
| 8 | Longer contexts and bounded scheduling | 3 isolation, QSA parity | Memory model and cancellation tests now |
| 9 | Quality audit, then targeted refinement | Frozen reference and splits | Audit now; repeat after numerical changes |
| 10 | Matched engine comparisons | 1 controls, 9 matched quality | Baseline inventory now; rerun per candidate |

Treat 1 → {2,3,5,6} → {7,8} as the runtime path, 9 and 10 as continuous
controls. Keep 4 in its own backlog with its own acceptance and no cross-track
commits. After each milestone record the comparison, decision (keep/revert/
unknown), next unblocked steps, and remaining release gates. Deliver changes
as small reviewed PRs to yellow. No promotion as a side effect of measurement.

## Measurement contract

- Reference = Qwen4-35B-A3B P2 + Q8 + T2, exact assembly and tokenizer,
  CUDA device 0, batch one, 2,048 context, greedy, thinking off, MTP off,
  stop IDs 248046/248044 excluded from usage. Keep the 34 requests, order,
  caps and scorer unchanged. Use additional disjoint workloads under a new
  protocol ID. Never silently change a prompt, remove a failure or pool regimes.
- Record UTC/run ID, source and overlay, binary/toolchain/driver/firmware,
  device UUID, power/clocks, competing processes, cache/staging state, input,
  payload and output hashes, flags, timeouts, failures and skipped paths.
  A file stamp is not a weight hash. Count unique disk bytes, required shared
  assets, persistent cache, peak conversion disk, host private RSS, file cache,
  VRAM including scratch and KV separately. Keep raw JSONL and traces off Git.
- Report time to first visible text from process start and request admission,
  inter-token p50/p95/p99, warm decode, prefill at fixed prompt lengths,
  output tokens / total request seconds, and request throughput at fixed load.
  Account for queueing, tokenization, uploads and synchronization. Distinguish
  GPU events from host elapsed time. Do not call a new process a disk-cold run.
- For development decisions freeze the primary metric and workload first.
  Alternate A/B/B/A, at least five blocks, fresh processes for load, separate
  first use and warm states. Compare paired block effects with 95% intervals;
  do not count repeated tokens as independent runs. Prefer a change only when
  the primary interval excludes no gain and no secondary latency or memory
  limit regresses by more than 3% without a recorded tradeoff. Repeat noisy
  results on a quiet device. These are engineering criteria, never replacements
  for the frozen release gates. Keep every counterexample.
- Correctness before speed: exact token IDs, stop reason, rendered prompt and
  usage for lossless changes, plus layer state, max logit error and forced-token
  checks. Predeclare floating-point tolerances and tie policy where exact math
  is impossible. Separate IDs and step 9 for any precision or quality change.

## Targets, not promises

On the same 4090, at matched context, generation policy and quality:

| Metric | Initial local observation | Next experiment goal | Stretch |
|---|---:|---:|---:|
| Warm count decode, tok/s | 157.68 | 200 | 300+ |
| Varied request output, tok/s | 97.44 | 150 | 220+ |
| Load, seconds | 227.04 | 20 then 10 on NVMe | <5 |
| Context, tokens | 2,048 | 32,768 | 131,072+ |
| Process VRAM, GiB sampled | 16.92 | 16 | 12 |
| Checkpoint + table, decimal GB | 32.33 | 29 | 24 |

Measure NVMe staging and cache creation separately. Expanded-context memory
targets need a new budget. None of these six goals implies another one.

## Work orders

### 1. Profile the exact artifact — in progress

Start with the [runbook](../research/qwen4-t2-profile-2026-12-14.md), then:

1. Replay all 34 responses. Compare direct, CLI, managed and HTTP on identical
   prompts; trace 1/2/4/8-turn sessions with fixed per-turn lengths and growing
   prefixes. Measure first token versus first visible text, caps and idle reload.
2. In the resident example time synchronized load, graph-enabled warm steps,
   row gathers and executor prefill. Keep eager launch attribution separate.
   Repeat at 16, 128, 512 and 2,048 tokens, both cycled and diverse ids. Collect
   VRAM, host RSS and co-residency. Preserve partial logs on refusal or timeout.
3. Add temporary timing spans around tokenizer/config, shard reads, D2 → B3
   repack, upload, allocations, module/JIT and graph capture. Record overlap
   and critical path, not the sum of concurrent tasks. Use Nsight Systems for
   copies, CPU gaps, streams and graph replay. Use Nsight Compute only on
   selected hot kernels for DRAM throughput, L2 hits, occupancy, registers,
   spills and stall reasons. Hardware counters require their own run; record
   unavailable permissions as unknown. Never attach to a user's live chat.
4. Exit: publish reproducible ranked startup, prefill and decode costs, stable
   output controls and a bottleneck hypothesis per experiment. One saved
   trace or an older BF16/INT8 breakdown is insufficient. Delete diagnostic
   instrumentation from production paths; retain offline tools and raw results.

### 2. Make an optional deployment image and keep the model warm

- Owner: checkpoint loader/packer in `tritium-nn`, inventory in `tritium-ai`.
  Measure the current loader on the original device and a byte-identical NVMe
  staging control first. Separate disk relocation from layout improvements.
- Reuse the existing D2 → B3 packer. Propose a versioned, immutable, aligned
  derivative with tensor directory, bounds, checksums and explicit storage
  for scales, Q8 shared experts/mixers, BF16 head, preserved tensors, T2,
  tokenizer and source dependencies. Key reuse by content and format,
  packing ABI, architecture and applicable kernel/driver compatibility.
- Write to a private temporary file under a byte cap, validate and publish
  atomically. Handle concurrent opens, interrupted writes, truncated and
  stale images, disk exhaustion, alignment, integer overflow and invalid
  offsets before mapping. Map read-only; benchmark bounded double-buffered
  staging, pinned uploads and overlap separately. Keep JIT caching a distinct
  experiment. Reuse existing managed residency and TTL before building more.
- Exit: compare every packed tensor and metadata, forced logits, greedy chat,
  first and subsequent opens, build cost, extra storage, RSS and VRAM. Show
  amortization by number of loads. A cache miss uses the *same* canonical
  model, never a different precision. Disable/remove the derivative on failure.

### 3. Reuse conversational state without leaking it

- Owner: `tritium-ai` Session → Qwen worker and `tritium-nn` resident state.
  Start in one direct session. Record exact rendered token IDs including
  role markers, assistant terminator and thinking mode. Do not infer a prefix
  from string equality or assume a sampled token has entered the cache.
- Inventory and version all state: position, attention KV, DeltaNet recurrent
  matrices and convolution history, PLE hash/conv history, QSA when enabled.
  Reuse only a proven identical consumed prefix. Feed the suffix, preserve
  the last-token head convention, and commit on successful completion.
  Use a bounded checkpoint or reset and replay on divergence.
- Test turn 1/2/4/8 against full replay at every boundary, user cancellation,
  interrupted streams, retry, clear, system changes, transcript restore,
  stop/length limits, eviction, unload and alternating clients. No cross-user
  reuse. Managed or HTTP reuse needs a verified isolation key; no wire change
  under the freeze.
- Exit: identical tokens, usage and finish, measured reduction in prefills and
  follow-up p95, bounded memory per session. Disable reuse, invalidate state
  and replay from history on any uncertainty.

### 4. Independent migration lane only — CUDA Oxide and cuTile

This number preserves the ten-step inventory. **It is not an inference
optimization milestone or prerequisite.** Track this in the migration PRs;
do not import the experimental toolchain here.

- Start from the isolated Oxide parity harness, not production dispatch.
  Pin compiler, toolkit, device code, launch ABI, target, buffers, shape and
  alignment. Residual addition and EAT-O are controls, not inference proof.
  Select one real inference shape at a time. Assess SIMT for irregular
  packed decode and tiled implementations for regular batched projections.
- Match same-stream ordering, graph capture, accumulation, ownership and
  synchronization. Include odd sizes, tails, guard regions, zero lengths,
  invalid inputs, sanitizer runs, deterministic oracles, driver JIT and
  generated-code inspection. Track compilation time separately.
- Exit per port: correctness and memory safety, paired interval within the
  preregistered parity band (initial exploratory ±3% per representative
  shape), plus separate stock vs port end-to-end tests. A faster out-of-band
  result is a separate finding to reproduce, not automatic parity. Keep
  production builds and the reference unchanged pending a dispatch decision.
  Revert the port alone. Use the four-cell comparison in ADR 0196 if a
  reference optimization lands during the port.

### 5. Optimize the measured token loop on the reference backend

- Owner: CUDA resident executor, `tritium-nn` host gather and Qwen worker.
  Rank by step 1 **on T2**, not historical BF16 timing. Derive an upper
  bound from measured fractions before each change. Separate batch-one
  bandwidth from batched prefill throughput.
- First test eliminating temporary PLE clones, staging-buffer allocations,
  redundant copies and synchronizations. Measure hot and unseen n-gram rows
  and full prompt gather. Only investigate GPU hashing/hot-row caching if
  the host remains critical. Do not put the whole table in VRAM by default.
- Independently test fused HyperConnection reductions/mixing, BF16 head +
  deterministic first-maximum selection, routed packed expert reuse and
  DeltaNet projections. Preserve the full-logits oracle. Reprofile existing
  graph replay, operation count, launch gaps, register pressure, occupancy,
  achieved bandwidth and spills. Do not infer DRAM throughput from disk bytes.
- Exit each candidate: parity on real shapes, extreme values and ties,
  memcheck, graph-on vs eager equivalence and a paired wall-time gain.
  Keep the faster reference path per shape, with explicit fallback. Never
  change compiler and algorithm in the same experiment.

### 6. Compact the T2 table losslessly

- Owner: format and PLE readers. Preserve independent random row access.
  Start with five trits per byte per plane: 26 bytes × 2 plus four scale
  bytes = 56 B/row, 8,960,200,704 B total. This saves 1,920,043,008 B versus
  68 B/row, leaving **30.41 GB** with the current 21.45 GB checkpoint.
  The 29 GB goal needs another lever. Neither size is a measured speedup.
- Specify a new codec ID and canonical padding; reject invalid digits, unused
  codes, malformed geometry, nonfinite scales and mismatched manifests.
  Compare independent row packing with indexed block/entropy schemes including
  offsets, padding, read amplification and skewed lookup distributions.
- Exit: exhaustive old/new row bit comparison (including scales), all MMLU
  reference rows through native gather, prompt and logits parity, cold/hot
  p95 and full on-disk accounting. Preserve the D2 artifact and select it on
  rollback. No silent reinterpretation of an existing tensor.

### 7. Verify speculative decoding with the Qwen4 MTP drafter

- Owner: model conversion, draft executor and verification loop. First inventory
  the actual Qwen4 draft weights, shared embeddings/head and positional state.
  Pin a dense teacher and a full-precision draft control; establish one-token
  oracle parity before converting the draft into a separately identified child.
  Missing draft support is blocked, not a license to reuse earlier Qwen receipts.
- Start at K=1 then try 2/4/8. Verify with the unmodified target. Commit only the
  accepted prefix and required target token; restore KV, recurrence, PLE, QSA and
  positions on rejection. Test rejection at each index, full acceptance, EOS,
  budget, cancellation, divergence and retries. Never stream provisional tokens.
- Exit: exact greedy target outputs, acceptance by position, accepted tokens
  per verify, draft/verify/restore cost, TTFT, memory and positive net end-to-end
  speedup across the frozen prompt mix. If no gain disable drafting; do not
  report acceptance rate alone as acceleration. Sampling needs a separate design.

### 8. Extend context and bounded serving

- Owner: QSA, runtime admission and serving. Start from the existing
  [QSA experiment](../research/qwen4-qsa-2026-12-09.md), not a larger allocation
  behind the dense 2K limit. Validate selection, ties, compressed blocks,
  history and chunk boundaries against the pinned indexed reference on GPU.
  Test 2047/2048/2049 and 2051/2052, then 4K/8K/16K/32K and only then 128K.
- Model bytes per sequence for KV, indexer, recurrent state, PLE, scratch,
  graphs, prefix snapshots and draft. Admit only when measured headroom covers
  worst case. Evaluate retrieval and answer quality at each length; allocation
  alone is not support. Do not change the public 2K limit under ADR 0193.
- Separately exercise 1/2/4/8 clients, queue caps, chunked prefill fairness,
  SSE/backpressure, head-of-line delay, cancellation, disconnects, idle unload,
  resource recovery and no state bleed. Start serial; add scheduling/batching
  only against a measured bottleneck. LAMU follows standalone checks.
- Exit per bucket: correct reference behavior, no OOM or stale state, bounded
  p95/p99 time-to-first-visible, inter-token and queue latency, goodput and
  rejection counts under a frozen arrival trace. Roll back to the previous
  admitted bucket and serial scheduling. Require approval for exposed changes.

### 9. Audit weaknesses before changing weights

- Owner: evaluation and conversion. Keep original MMLU, pilot, parity and
  failure data unchanged. The 2,850-question experiment was a dequantized
  forward. Re-score exact answer letters with native packed logits and the
  same prompt IDs. Check both BF16 controls, paired flips, subject breakdowns,
  KL and routing agreement. Do not train on those examples.
- Add disjoint validation for exact formatting, executable code in a sandbox,
  chat consistency, long retrieval, structured outputs, reasoning, refusals,
  stopping and truncation. Repeat capped failures with larger budgets as a
  separate diagnostic only. Compare identical prompting, tools and thinking
  settings; changes to caps do not repair failed results.
- Freeze held-out Qwen4 train/calibration/validation/test digests before
  refinement. Use a sensitivity sweep to select one intervention at a time:
  third planes for selected experts, precision allocation, scale-only fitting,
  low rank, then distillation if authorized. Keep PTQ and refined tracks
  distinct. Each immutable child binds its parent, one explicit operating
  level, updated tensors, recipe, physical bytes and rollback path.
- Exit: replay the unchanged parent, per-task deltas and uncertainty at equal
  cost, no hidden dense fallback. Apply all six plan 0043 tasks (MMLU,
  ARC-Challenge, HellaSwag, BoolQ, GSM8K, MATH), perplexity and teacher
  metrics under Qwen4 preregistration. Retain dominated results, return to
  parent on regression. Formal quality stays unknown without independent proof.

### 10. Compare matched engines, then decide what to ship

- Owner: benchmarking and release evidence. Inventory actual architecture
  support in llama.cpp, ExLlama and other candidate engines. Require an actual
  run, not a format label. Pin executable, backend, model origin, tokenizer,
  quantizer, prompt IDs, EOS, context, KV precision, offload map, graph flags,
  batch, concurrency and power. Local Q4_K_M was requantized from Q8: keep
  it explicitly separate from an original Q4. Audit Q8 and the BF16 ceiling.
- Match physical budgets including tables, shared assets, runtime caches,
  host offload, KV and optional MTP. Run prefill-heavy, decode-heavy, chat
  and realistic mixes. Publish fixed-token and natural-stop results separately.
  Compare greedy non-speculative first, then matched speculative runs. Track
  startup, memory, tail latency, goodput and energy per delivered token.
- Exit: compare quality/latency/size frontiers with paired uncertainty and
  failures. Unsupported engines are UNKNOWN, not losses. Include the full
  applicable reference matrix from plan 0043, frozen evidence, independent
  second-machine reproduction and owner sign-off before any superiority or
  release claim. If incomparable, publish the limitation rather than a ranking.

## Handoff and stop rules

The first decision after profiling is whether reads, D2 repacking, transfer
or module setup dominates time to useful output. Run the cheapest discriminating
control next; the wall-clock attribution does not yet distinguish them. No
optimization or migration lands by default. Retain compatibility fallbacks
and rollback tests in every PR. Stop on drift, resource pressure, missing
capabilities, mismatch or unapproved cost. Never evict another user's model
or change permissions to obtain a measurement.
