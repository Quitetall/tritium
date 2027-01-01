# Paper IV · Sparse CUDA Rust and adaptive serving

## Figure and claim boundaries

Diagram the frozen base, packed correction, compact evidence, block IDs
and dense gradient separately. Place device correctness beside the
[training results](plasticity-frontier.md). The training experiments ran
on CPU. The device experiment establishes arithmetic parity for one
update kernel. Neither establishes accelerated end-to-end fine-tuning.

## Packed sparse carry

The research kernel lives in `benches/oxide-parity/sparse/sparse.rs`.
It reads a dense FP32 gradient and host-supplied FP64 uniform draws.
One thread owns a D2 byte (four trits). Each unique u32 block ID selects
256 coordinates, with one signed byte of residual per active coordinate.
No inactive state is required. The correction array itself spans the
whole model. The CPU compact comparison instead uses active int8 trits
and 64-bit indices. Keep those byte budgets separate.

For each coordinate, floor the scaled gradient plus draw after clipping
to ±1024. Subtract this integer from 128 times the old trit plus the old
residual and saturate to ±255. Emit +1 at or above 64, −1 at or below
−64 and zero otherwise. Store the difference from 128 times that trit.
Unique IDs and valid packed codes are host preconditions.

| Build or run | Outcome |
|---|---|
| CUDA Oxide and ptxas, SM75/80/89 | Each used 21 registers, zero spill loads or stores |
| RTX 4090, SM89 | Exact packed bytes and residuals after each of 42 steps |
| Physical SM75 and SM80 | Unmeasured |
| Training integration, sanitizer, speed and production dispatch | Open for this kernel |

For each of 1, 3, 4, 5, 41, 1,014 and 4,056 active blocks use six steps,
seed 31, reversed even IDs and untouched odd gaps. Include half-steps,
extreme finite gradients and random values. Compare all bytes to the
Rust reference after each launch. One launch attempt stopped at
`foreign compute change` before dispatch. The monitored retry waited
for five low-use checks. Only this small correctness test ran on the GPU.

## Adaptive serving

With the existing adaptive-v2 candidate, the CUDA-enabled release test
binary built and the host boundary test passed. It checked the base,
layer shapes, expert maps, 53,479,424 extra bytes including slot maps, and
the normal loader's refusal of the candidate. This is the weight-error
plan, distinct from the new [joint plan](joint-allocation.md).
The CUDA cancellation and deterministic replay test was enumerated.
It requires an idle device without a uniform prepack or MTP profile.
Keep the production restriction in place through execution, physical
memory accounting, quality review and the serving acceptance decision.

## Reproduction

Read the local receipts in
`/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228`.
The device and parity source is in e61ced6f, based on c7f640c7.
Each launcher records the starting HEAD. Match the working source hashes
and PTX hashes in device.log and host.log before reproducing. Use
device.sh, host.sh, guard2.py and parity2.log for the exact flags,
admission and results. Use service.sh, preflight.cmd and service.log for
the release test and image identity checks. Run from the checkout root
with the pinned CUDA Oxide tree, backend and Rust images as in those
receipts. The parity probe requires the guarded hardware reservation.

```sh
TRITIUM_OXIDE_TARGET=sm_89 bash crates/tritium-cuda-kernels/device.sh \
  "$OXIDE_TREE" "$OUT" sparse "$PWD/benches/oxide-parity/sparse/sparse.rs"
ptxas -v -arch=sm_89 "$OUT/ptx/sparse.ptx" -o "$OUT/asm.cubin"
cargo build --locked --offline -p tritium-cuda --release --features cuda --example oxide_parity
"$PARITY_BIN" sparse "$OUT/ptx/sparse.ptx"
"$SERVICE_TEST_BIN" --ignored check_adaptive_serving_boundary
python scripts/ada_performance.py probe
```

## Throughput ledger · 2026-12-28

Across the initial probe and 325 scheduled samples, all 326 reported
other compute clients. Zero admitted BitNet, Qwen4 serial, adaptive or
calibration. No new tok/s, latency or physical memory result is available.
The 150 tok/s Qwen4 35B A3B and 800 tok/s BitNet targets remain open.
The sampler exited after the CPU replay. No benchmark is queued.

Keep probe.json, window-*.json, watch.sh and watch.exit in A. A quiet
sample is only the first check. Use the existing guarded performance
runner with the shared lock, image identities, model hashes, repeated
admission and live monitoring. For Qwen4 require at least 22,000 MiB
free for serial and 22,450 MiB for adaptive or calibration, plus the
host and service checks in scripts/ada_performance.py. Run cancellation
and replay on the validated candidate separately. Do not compare the
contended parity probe to a quiet generation run.

## Resident conversation reuse and QSA diagnostics · 2026-12-31

Development measurements on RTX 4090, Qwen4-35B-A3B P2 + Q8 + T2/B3,
32K served window. See ADR 0208. Local evidence directory
`Tritium/keep/qwen-practical-0101` under the artifact root. Each launcher
has a matching log and exit status. The timings include whole HTTP responses,
including tokenization and short greedy generation. They do not estimate
decode throughput. Concurrent builds, filesystem caching and fixed ordering
confound timing. Preserve the failures described below.

### Figure A · Matched session extension

Run `python scripts/qwen4-session.py --port PORT --rounds 2` on a dedicated
server. The first prototype (session1, d98f4c25 plus dirty build 43b96011)
and f48c401a (pack1, pinned prepack with overlap) had the same token counts.
For pack1, 4,137 of 4,156 tokens reused, whole follow-ups 95 and 83 ms.
Cold replays 5.514 and 5.524 s. Identical responses, including a different
owner. Edits and owner changes had zero hits. Tool follow-ups reused
211 of 234 tokens and reproduced ZINC-782. A single prepack startup took
20.24 s vs 24.43 s on the earlier build. No controlled load speedup claim.
At 128 rows (chunk128) cold replays were 5.682 and 5.715 s. Retain 256.
Build1 failed a golden because a placeholder template advertised reuse.
Restrict capability discovery to the pinned template. Build2 passed.

With --restore, restore1 (f48c401a plus dirty build 8e68c367) inserted a
different short conversation before each extension. Decrypted restores took
385 and 299 ms including generation, matching cold answers. Startup with
content hashing took 39.32 s. Writes continue on the serial worker after
the final token. Include the next request's queue delay when comparing.
Prototype stored 278,491,328 bytes for the final slot. The later probe saves
only populated QSA blocks and live tail entries. No default disk caching.

### Figure B · Locality, precision and phase times

Use `cargo test -p tritium-serve --release --features qwen4-long --test qwen4_practical -- --ignored --nocapture`
under GPU admission with Q pointing at the checkpoint. diag1 at 7520e705
failed before measurement because the repeated input left a three-token
suffix. diag2 includes the longer fixture in f3fb01a2. Binary hash starts
1a39b2ab. Test 4,097 prefix tokens followed by 32 teacher-forced positions
per input. Restored logits matched every bit. Chunks 256, 128 and 64
produced equal logits. Probe only the last indexed layer's consecutive
decode selections. Round existing FP32 prefix KV symmetrically in groups
of 64, restore independently per arm and leave subsequent rows FP32.

| Input | Adjacent overlap / 63,534 | INT8 mean KL | INT4 mean KL | Top-1 matches per arm / 32 |
|---|---:|---:|---:|---:|
| Repeated word | 61,139 | 0.0000074 | 0.0000549 | 32 |
| Rust | 52,599 | 0.0010951 | 0.0070589 | 30 |
| Prose | 52,483 | 0.0017008 | 0.0073844 | 32 |

These are software rounding tests. No packed capacity or speed inference.
Repeat with all layers, multi-document contexts, repeated random order
and the host tier before sizing a cache. A 256-token profile at position
3,841 attributed 149–153 ms of 350–352 ms to experts across these three
inputs. Measure grouping by expert before changing the production kernel.
Full timings including export and per-phase breakdown are in diag2.log.

### Figure C · Installed service and cancellation

LAMU e6960233 with Tritium f3fb01a2, same GPU, 32K, no disk cache.
Run scripts/qwen4-session.py --lamu --port 8020 --model MODEL --rounds 2
with the authenticated local API. In installed1 the 4,324-token follow-up
took 142 and 123 ms vs 5.778 and 5.808 s cold, four output tokens each.
Engine counter deltas were 4,305 on extension and 379 on the first tool
follow-up (live-metrics). Cross-owner times were 5.798 and 5.814 s.
This measures repeated-text turns with exactly preserved histories.
Real edits, changed injected context and normalized tool syntax can miss.
LAMU's cache_prompt flag describes a separate llama.cpp facility.

For cancel1 disconnect during the first 1,024 submitted positions of
30,025, then immediately request a short completion. It finished in
1.693 s with zero reused tokens. These are submission counters rather
than completed CUDA work. final1 failed the legacy drain test. f3fb01a2
preserved existing unscoped terminal handling, and final2 passed.
The worker cancels between batches. Client progress UI remains open.

### Follow-up experiments

The existing q4r_group_experts launch groups routed slots in items of up
to eight and the uniform P2 path processes pairs. Measure item occupancy,
projection bandwidth and occupancy at wider tile sizes. Compare 128 and
256 rows in randomized order. Kernel profiles include instrumentation
and do not justify a fixed tile winner. The two initial ada_performance
probes denied serial, adaptive, calibration and BitNet. Preserve the 2K
MTP gate until rollback covers QSA and longer contexts. A complete agent
study still needs grammar-constrained decoding and end-to-end task scores.

### Figure D · Device reuse inside a mapped-host batch

Using 2e0634b9, repeat the mapped and reverse launchers with
TRITIUM_QWEN4_QSA_ANCHOR=0 and 1, same pinned overlapped prepack, 262,144
allocated tokens. Compare answer, input digest, prompt length and generation
length before timing. The two codes appear before and after the filler.
Both settings recovered ruby and navy in all cases. Each cell shows whole
seconds in the initial order then the reverse order.

| Filler | Tokens | Original stage | Reuse first query |
|---|---:|---:|---:|
| Repeated word | 4,182 | 12.79 / 11.99 | 7.59 / 7.51 |
| Serving contract | 4,944 | 18.00 / 16.26 | 9.69 / 9.20 |
| Rust | 4,291 | 13.89 / 12.71 | 8.01 / 8.30 |
| Longer prose, reverse run only | 14,730 | 49.04 | 36.62 |

The indexer selects in ascending order, so a binary search of the staged
first query can serve a later row without rereading the mapped source.
The copy remains on the model stream. No independent prefetch stream or
cross-batch cache. Keep this opt-in pending logit checks and measurements
at real 128K and 1M positions. All three target images passed ABI and
assembly checks. Physical testing is Ada only.

### Figure E · Grouped expert schedule

At 1958b0d7, groups.sh used qwen4_practical on the same 4090 and model
with TRITIUM_QWEN4_EXPERT_GROUP swept 8, 4, 2 in that order. Each size
ran the same 256, 128 and 64 row chunks. For each input the nine full
logit digests were identical over all 32 teacher-forced steps. At 256
rows, prefill plus export in ms for groups 8 / 4 / 2 was 5495 / 5551 /
5949 on repeated text, 5703 / 6357 / 6425 on Rust, and 6423 / 6405 /
6309 on prose. Retain eight. A single fixed-order pass with background
builds is insufficient to select an automatic policy.

### Agent pilot

At b735400d with LAMU e6960233, agent1 ran scripts/qwen4-agent-check.py
--lamu --port 8020 --model MODEL on the 32K GPU tier. Five of five
synthetic cases passed in one run. File, search and listing selected the
right schema, supplied exact arguments and used a randomized simulated
result. The arithmetic turn abstained. The untrusted file case reproduced
the code without an extra call. This is a small smoke test, not a security
or reliability guarantee. No filesystem tool was granted or executed.
Strict generation, real repository task completion, long-context MTP and
a client-visible progress bar remain open. probe3 again denied both quiet
decode workloads. The 150 and 800 tok/s targets remain unmeasured here.

See [native KV, stream scheduling and indexed MTP](qwen4-kv-2026-12-31.md) for the follow-up experiments.

[Elastic KV, windowed MTP, DMA, mixed precision and the Strata pilot](qwen4-elastic-2027-01-01.md) extend the serving experiments.

[Ring-buffer MTP, physical reclamation and matched Strata traces](qwen4-ring-2027-01-01.md) continue Paper IV.

[Compressed heads, four-stream fusion and GPU feedback](qwen4-feedback.md) extend Paper IV.

[Parallel vocabulary cutoff and paired projections](qwen4-bandwidth.md) continue Paper IV.

[Integer screening, joint DeltaNet and P2 staging](qwen4-integer.md) extend Paper IV.
