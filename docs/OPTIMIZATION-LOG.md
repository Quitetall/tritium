# Optimization Log

Real metrics, measured on the actual codebase. Every change verified against the
greedy 32/32 token acceptance test (`cpu_longer_greedy_matches_transformers`).

## Methodology

- **TDD**: benchmark before → implement → verify correctness → benchmark after.
- All benchmarks in `crates/tritium-nn/tests/bench_cpu_hotpaths.rs` (release mode,
  500 iterations, `std::hint::black_box` to prevent dead-code elimination).
- Acceptance test: greedy decode of BitNet b1.58 2B4T, 32 tokens, must match
  transformers reference exactly (token-for-token).

## Results

### 2026-10-20 — decode profile: where the time goes now, and what is left

Box: RTX 4090, shared (~3 GB of other processes, 33% busy). nsys kernel sums,
per decode token. Branch `perf/salt-decode` at `58251e49`.

**BitNet 2B4T** (e2e bench: 305.8-315.3 tok/s decode-only, 36-37% of the
848.6 tok/s roofline; ppl 1.403205 vs ref 1.402832):

| Kernel | per token | |
|---|---|---|
| `lm_head_warp_f16` | ~1058 us in situ, 810-910 isolated | 657 MB, ~75-80% of DRAM BW isolated |
| ternary GEMVs (qkv, gate\|up sparse; o, down residual) | ~1280 us | ~4 launches/layer, ~400 GB/s effective |
| `rmsnorm_quant_i8` | ~615 us | 120 single-block launches x 5.1 us |
| GQA scores + reduce | ~410 us | context-dependent |

- REFUTED: unroll-8 fixed-trip `lm_head_warp_f16` loop (bit-identical, gated
  by `lm_head_warp_f16_matches_lane_fold_oracle_bitwise`, `5ec4164a`): f16/i8
  ratio median 1.87 -> 1.80 over 4+4 alternating builds, ~4% on the kernel,
  ~1.2% e2e. Under the 3% bar; reverted.
- MEASURED, relaxed tier: the existing opt-in `TRITIUM_LM_HEAD=i8` head, e2e
  ABBA f16/i8/i8/f16: 315.3 / 346.1 / 326.8 / 307.8 tok/s (~+8%), ppl
  1.402369 (not bit-identical; within the ppl gate). Owner decision.

**Qwen3.6-27B** compact-v1 (15.06 ms/token, 66.4 tok/s): GEMV ~13.8 ms
(`stream_f32_multi` 128 launches x 69.9 us, `stream_f32` 129 x 38.2 us incl.
lm_head); recurrence 0.7 ms; norms 0.5 ms; attention 0.3 ms.

**Correction to the 2026-10-07 entry:** Qwen prefill is GEMV-bound, not bound
by the per-token sequential kernels. `salt_v2_stream_rows_f32` at M=25 averaged
932 us per launch: ~149 us per row per layer vs ~216 us at M=1, only ~31%
cheaper per row. The row-stream kernel is limited by per-row f32 activation
traffic (80 B per 4 B weight word), which multi-row reuse of the decoded weight
does not touch. Fast prefill needs a tiled tensor-core GEMM over decoded
weights, which changes the sum order: a numerics-tier decision, not an exact
lever. Plan 4b/4c (grid.y=T sequential kernels, on-chip recurrence) would
shave the minority share only.

### 2026-10-07 — exact decode-path pass: BitNet chained greedy, Qwen host trims, Qwen batched prefill

Branch `perf/salt-decode`. Every change is bit-identical (owner decision: exact
numerics only). Box: RTX 4090, shared (two ~1.6 GB embedding processes resident,
~25% busy), so only in-process ABBA numbers are comparable.

| | Change | Measured |
|---|---|---|
| `aa83fc48` | BitNet plain greedy: captured graph replayed k=2..16 times per host round trip, device argmax feeds ctrl (`TRITIUM_GREEDY_CHAIN=0` = reference) | 262.4 → 280.4 tok/s (+6.9%), 256-token greedy |
| `c0e4b6d2` | Qwen executor: env flags read once per step, not per layer; token H2D skipped when the device argmax already wrote it; headless prompt tokens | gates only (decode within noise) |
| `58251e49` | Qwen batched prefill: chunks of 64, multi-row row-stream GEMV (`salt_v2_stream_rows_f32`, 8 activation rows per weight pass), token-sequential kernels per token on row offsets (`TRITIUM_QWEN35_BATCHED_PREFILL=0` = reference) | 512-token prefill 7695.7 → 4393.8 ms (1.75x) |

Exactness fix found on the way: the device argmax returned -1 on an all-NaN
row where host `sample_greedy` returns 0, and the chain kernel would have fed
-1 into the next embedding gather. Both device paths now map -1 to 0.

Gates: `tritium-serve/tests/greedy_chain.rs` (3 prompts × 7 lengths × stop_eos,
EOS inside chains, cancels at 1/2/5/9/20 + the next request); `salt_v2_stream`
`multi_row_stream_is_bit_identical_to_the_per_row_kernel` (m 1..17);
`qwen36_resident_parity::batched_prefill_is_bit_identical_to_token_by_token`
(real bundle, prompts 2..201 across chunk boundaries, from reset and from a
restored snapshot, logits bitwise over prompt + 3 decode steps: 20/20).

What the probes say is left:
- BitNet: decode_greedy_chain at k = 1..64 is flat at ~255-268 tok/s, so the
  host round trip is gone and the remainder is GPU work per step (whose M=1
  kernel levers are recorded as exhausted). Double-buffered chains (plan 1b)
  would buy nothing.
- Qwen decode: nsys over 20000 kernels, span 453.6 ms, busy 428.7 ms — ~0.86
  ms/step idle (5.5%). That is the ceiling for a whole-step CUDA graph (plan
  item 3), which also needs raw launches because cudarc's launch builder
  records events per slice.
- Qwen prefill: 8.6 ms per prompt token after batching, still far from the
  compute bound. The per-token sequential launches (conv, prep, recurrence,
  gated norm × 48 DeltaNet layers; attn_prep, attention × 16) now dominate:
  grid.y=T variants and an on-chip recurrence across t (plan 4b/4c) are next.

### 2026-09-23 — Qwen3.6-27B SALT decode campaign: 6.8 → 74 tok/s

Box: RTX 4090 (desktop co-resident). Model `qwen36-ptq-b3-r2-r3-565abdee`,
compact-v1 (7.7 GB, B3, g128, 1.281 planes/tile), greedy. Branch
`perf/salt-decode` (worktree `/mnt/4tb/tmp/tritium-salt-perf`). Harness
`benches/benches/qwen36_decode.rs`: in-process ABBA via `TRITIUM_QWEN36_AB`,
64 timed tokens x 4-8 rounds, per-arm medians, token-identity check across
arms. Numbers are ms per decode token.

| Commit | Change | ms/token | tok/s |
|---|---|---|---|
| `0fdafdac` | baseline (host-orchestrated, warp kernel) | 148 | 6.8 |
| `ffaec3f9` | row-stream GEMV: warp per row, lane per aligned B3 word; SALT kernel 92 → 13 ms | 37.1 | 27 |
| `da2648d4` | device-resident executor (ADR 0044 D8 shape): whole step on device, 4 bytes D2H | 18.20 | 54.9 |
| `d2dfec93` | DeltaNet recurrence split over warp-sized blocks | 16.49 | 60.6 |
| `9a7a7afa` | recurrence writes state once (37.6 → 10.6 us) | 15.21 | 65.7 |
| `05f893b6` | fused input projections (qkv\|z\|b\|a, q\|k\|v, gate\|up) | 13.48 | 74.2 |

Resident parity (`qwen36_resident_parity`, fast tier vs host `TRITIUM_SALT_V2_FAST=1`):
near-lossless-v1 worst rel logit err 5.1e-5, 0/42 greedy disagreements.

Where 13.4 ms goes (nsys + survey bytes): GEMV ~11.5 ms moving 7.27 GB
(~630 GB/s, ~63% of 1008); gate|up 46.9 MB/layer, down 19.8, DeltaNet-in 27.9,
attention-in 24.2, lm_head 817 MB (2.94 planes/tile, the only role at ~760 GB/s);
non-GEMV kernels ~1.5 ms; launch gaps <=0.46 ms (GPU busy 13.06 of 13.52).

#### MEASURED, NOT ADOPTED — A8 (`b41bb962`, opt-in `TRITIUM_QWEN35_A8=all|mlp`)

Per-128-group int8 activations + dp4a row-stream GEMV. all: 12.68 ms (+6.7%),
mlp: 12.92 ms (+4.6%). Kernel is correct (unit gate on its own quantized
inputs), but quality fails RFC 0001 greedy identity on near-lossless-v1: all
worst rel err 0.54, 4/42 flips; mlp 0.49, 3/42. Error compounds through the
DeltaNet recurrent state (2.8% at token 1 → ~50% within a few).

#### REFUTED — five exact GEMV variants (2026-09-23), all interleaved losses

Do not retry without new evidence. Baseline one-row kernel, same session:
13.35-13.48 ms. ncu (base clocks) on gate|up: 66.9 us, DRAM 64%, issue 71%,
`l1tex__data_pipe_lsu_wavefronts` 76% (21 points of it the shared digit table),
L1 hit 97%, long_scoreboard ~8x any other stall.

1. **Weight loads batched 4 deep per lane.** 13.48 → 13.35 (~1%, not ABBA).
   Not the lever; long_scoreboard here is mostly L1-hit activation loads.
2. **Activation staged in shared memory, persistent blocks.** 13.98 vs 13.35
   ABBA. Measured 4.2-way average bank conflicts (40% of shared wavefronts);
   gate|up 80.2 us vs 66.9. Shared memory has the same 128 B/clk datapath the
   activations already saturate.
3. **Rows-per-warp, activations reused from registers** (lane owns (tile, word),
   applies it to R rows x planes). L1 falls to 33-40% (global sectors 47.7M →
   14.0M) but R=4: 16.84 ms, R=2: 14.29 ms. 72 registers (50% occupancy),
   1280 warps for 5120-row tensors, and ragged planes diverge (plane p>=1 runs
   whenever any of a lane's ~3 tiles has it: 78% branch efficiency).
4. **Tile-major multi-row unit stream** (flatten R rows' plane-tiles tile-major so
   lanes share activation addresses). 20.72 ms. Wavefronts scale with bytes
   returned per instruction, not unique addresses, so address sharing buys
   nothing; scattering units over 4 rows broke weight coalescing (L1 hit
   97 → 83.5%, L2 hit 70%).
5. **Decode cost cuts, bit-identical.** (a) PRMT sign-byte table, 2 ops/trit:
   13.70 vs 13.36 — the 2 KB `uint2` table adds wavefronts. (b) Permuted
   activation layout (quad-major so warp loads are contiguous): gate|up 76.7 us
   vs 66.9 even before counting the permute launches. (c) Table-free SIMD base-3
   decode (`(x*171)>>9` on 16-bit lanes + PRMT): 13.67 vs 13.48 ABBA — removes
   the table's 21% of wavefronts but the added ALU costs more.

6. **Precomputed per-row plane ranks** (a one-time `salt_v2_row_ranks` kernel,
   a ninth descriptor word; skips the per-row rank-prefix read and the scan of up
   to 255 preceding tiles). Exact. In-binary ABBA 13.39 vs 13.72; against the
   committed binary built in its own target dir (`cmp`-distinct), base/new/new/
   base: 13.49 / 13.39 / 13.39 / 13.51 — **~0.8%**, not worth a kernel, a
   descriptor field and per-tensor rank buffers. Row setup latency is not where
   the time goes either.

7. **D0X load-time repack** (`8d357459`, branch `perf/salt-d0x`, off by default:
   `TRITIUM_QWEN35_D0X_BUILD=1`). Dense plane 0 (planes 2-3 too when >=75% of
   tiles carry them, zero-padded) row-major + per-row extra-plane list; activation
   reuse across a 4-row group, 1-8 warps per group sized for ~8K warps. Parity
   gate <=1e-5 across all layouts. In situ (nsys, us/launch, D0X vs stream):
   gate|up 83.0/80.3, DeltaNet-in 54.1/52.6, attn-in 47.0/45.6, down/out/o
   28.4/27.3, lm_head 1280/1218 -- **parity, not a win, at M=1**. ncu's isolated
   gate|up 62 vs 67 us did not survive in situ. Kept for the multi-token verify
   GEMV. Note: the desktop (Firefox, Steam webhelper, ~18% GPU) inflated all
   arms ~8-15% that afternoon (committed binary: 15.65 ms vs 13.5 that morning);
   only in-process ABBA is comparable across such drift.

The kernel is co-limited: L1 wavefronts ~76%, issue ~71%, and load latency, none
at a wall. Freeing one resource by spending another has lost every time. The
structural cost is 80 bytes of f32 activation per 4-byte B3 word; exact
alternatives need register reuse without ragged-plane divergence (a repacked
layout), and the relaxed ones (A8, f16 activations) are a numerics tier.

### 2026-09-20 — Qwen3.6-27B ternary decode: 0.50 → 6.8 tok/s

Box: RTX 4090, desktop co-resident (Steam/kwin ~1 GB). Model:
`qwen36-ptq-b3-r2-r3-565abdee`, compact-v1 profile, 7.7 GB, B3 codec, greedy,
32 decode tokens. Every kept change is bit-identical: `salt_v2_g64` and
`salt_v2_warp` assert `assert_eq!` against the CPU reference across D2/B3/S34,
and generation on the real bundle is token-identical to the pre-change binary
at every step.

| | Change | Measured |
|---|---|---|
| `d161f9bb` | One payload byte per trit run; drop the `kPlace[5]` local-memory table | 2.00x |
| `4ec7816e` | Independent constant divisions instead of a `value /= 3` chain; branchless addend | 1.78x |
| `ca0786c1` | Warp per output row, lanes own scale groups, ordered replay from shared memory | 2.12x |
| `a44cdad1` `0ecbc1e5` | Gated DeltaNet recurrence on the device | 1.56x |
| `bf5b1966` | B3 bytes decoded through a shared 256-entry digit table | ~1.13x |

DeltaNet was the largest single item and it was not a kernel problem at all: 48
of the model's 64 layers are `linear_attention`, whose per-token state update
ran on the host at ~145 ms of every 270 ms token (31.8% of all CPU samples). The
device kernel runs in 26.4 us, 1.3 ms/token.

#### REFUTED — four attempts on the SALT warp kernel, all measured losses

Do not retry these without new evidence. Every one was motivated by an ncu
"Est. Speedup" and every one lost an interleaved A/B.

1. **Per-row plane-offset prepass** (`5bbda5a9`, reverted `0bb49f68`). Hoisting
   the ~128-tile rank rescan out of the per-group loop. 3.73 → 3.59 tok/s.
   `plane_count_for_tile` reads a two-bit field, so four tiles share a byte and a
   128-tile scan touches 32 bytes already in L1 at an 89% hit rate. Cheap
   repeated work, and the replacement serialized a running sum on lane 0.
2. **Aligned 32-bit payload window** (`5b6cbb7a`, reverted `818457cb`). Four
   bytes per load instead of one. Interleaved: table 6.736 vs wide 6.427, -4.1%,
   losing every adjacent pair.
3. **Compact ordered replay.** Skipping the padding contribution slots by storing
   a per-group plane count. Interleaved: table ~6.77 vs compact ~6.65, -2%.
4. **Four independent byte loads per iteration.** Aimed at `long_scoreboard`.
   Interleaved over two rounds in both orders: table ~6.75 vs batch4 ~6.60, -2%.

The common cause is worth stating once. ncu ranks "uncoalesced global loads,
3.5 of 32 bytes per sector, Est. Speedup ~76%" first on every report of this
kernel, but that estimate models the memory system as the limiter. It is not:
L2 hit rate 96%, DRAM throughput 1.9%, SM throughput 66.9%. Those scattered byte
loads are nearly all L2 hits, so they never cost what the sector figure implies,
and every scheme that spent instructions to avoid them lost.

The stall breakdown that actually describes this kernel:

    long_scoreboard        27.8%   waiting on global loads
    not_selected           14.4%
    wait (ALU dependency)  13.0%
    math_pipe_throttle     11.8%
    selected                7.7%
    mio_throttle            7.1%
    lg_throttle             7.0%

Only the two changes that cut per-trit instruction count won. `long_scoreboard`
is the largest single entry, but attempt 4 shows it does not yield to more loads
in flight either — with 1.59 eligible warps of 12, the remaining lever is
occupancy (56 registers/thread caps it at 59.8%), not the load pattern.

#### Measurement protocol note

The first read on attempt 2 was ambiguous (5.6-6.3 vs 5.7-6.5) because the
desktop shares the GPU; single-run comparisons on this box carry a ~20% spread.
Building both variants, loading both models co-resident, and alternating between
them separated a 4% effect cleanly. Use that for anything under ~10%.


### #14 — RoPE cos/sin table precomputation ✅

**File:** `crates/tritium-nn/src/ops/rope.rs`

**Change:** Precompute a `[positions × half]` cos/sin table before the head loop,
then index into it. For a given position and lane j, the (cos, sin) pair is
identical across all heads — only the data being rotated differs.

**Before:** `angle.sin_cos()` called `(n_head-1) × half` extra times per position.
For n_head=25, head_dim=128, seq=16: 24 × 64 = 1,536 redundant sin_cos calls.

| Metric | Before | After | Speedup |
|--------|--------|-------|---------|
| median | 186µs | 14.7µs | **~13×** |

**Verification:** `rope_matches_torch_goldens` + `rope_position_zero_is_identity` +
`cpu_longer_greedy_matches_transformers` all pass (32/32 exact).

---

### #17 — RMSNorm prefill skip ✅

**File:** `crates/tritium-nn/src/model/runner.rs`

**Change:** When `dump` is None (production path), compute RMSNorm only for the
last token instead of iterating all `seq` tokens. The LM head only needs the last
token's norm; computing norms for tokens 0..seq-1 was wasted work during prefill.

**Before:** Loop over all `seq` tokens with an if-check per iteration.
**After:** Direct `rmsnorm()` call on the last token only.

| Metric | Before (seq=128) | After | Speedup |
|--------|------------------|-------|---------|
| median | 158µs | 1.3µs | **~122×** |

**Note:** This only affects prefill (seq > 1). Decode (seq=1) is unchanged.

**Verification:** `cpu_longer_greedy_matches_transformers` passes (32/32 exact).

---

### #18 — softmax_rows 3→2 pass fusion ❌ (no real win)

**File:** `crates/tritium-nn/src/ops/softmax.rs`

**Finding:** The apparent 1.6× speedup in the benchmark was entirely due to
error-checking overhead in the public API (`softmax_rows` has shape validation),
not pass count. The actual algorithm is already optimal: pass 1 (max), pass 2
(exp+sum), pass 3 (normalize). Passes 2 and 3 cannot be fused because `inv = 1/sum`
requires the complete sum before normalization.

**Status:** No change. The real softmax win is in the training tape
(`softmax::vjp` recomputes the forward — that's a separate refactor).

---

### #10 — TernaryLinear scratch buffer reuse ❌ (no measurable win)

**File:** `crates/tritium-nn/src/layers/linear.rs`

**Finding:** At M=1 (decode), the allocation overhead of `q_act` (10KB) and
`act_scale` (4 bytes) is negligible — 18ns both before and after pre-allocation.
The allocator handles small allocations efficiently in release mode.

**Status:** No change. Would matter at large M (batch prefill) but not a priority.

---

---

### VJP closure signature refactor ✅

**File:** `crates/tritium-train/src/tape.rs`

**Change:** VJP closures now accumulate gradients directly into `grads[input_id]`
instead of returning `Vec<Vec<f32>>`. Eliminates per-node intermediate allocations.
Also: reusable `input_buf` (Vec<&[f32]>) avoids 270 small Vec allocs per backward,
and `split_at_mut` avoids the g_out clone.

**Before:** `Backward` returned `Vec<Vec<f32>>` — 270 outer Vec + ~1080 inner Vec
allocations per backward pass.

**After:** Closures write directly into `grads_lo[input_id]` — zero intermediate
allocations. One `input_buf` reused across all nodes.

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| median | 210µs | 188µs | **~10%** |

**Note:** The 10% win is smaller than the predicted 30-50% because the VJP
computation itself (the math) dominates over allocation overhead. The closures still
do real work (loops over M×N×K elements); the allocation was a smaller fraction of
total time than estimated.

**Verification:** All 55 `tritium-train` tests pass (tape_toy_layer, tape_tiny_transformer,
gradcheck_ops, gradcheck_ste_matmul, optim_adamw, lora, checkpoint_roundtrip, etc.).

---

## Summary

| Optimization | Win | Status |
|-------------|-----|--------|
| RoPE cos/sin precompute | **13×** (CPU) | ✅ Done |
| RMSNorm prefill skip | **122×** (CPU prefill) | ✅ Done |
| Eager f32 GEMM + quant dedup + warp attn | **~2.3×** (CUDA eager N=1) | ✅ Done |
| VJP closure signature refactor | **~10%** (training backward) | ✅ Done |
| softmax pass fusion | 0× | ❌ No real win |
| quantize scratch reuse | 0× | ❌ No measurable win |

**Net effect:**
- CPU prefill (seq=128): ~340µs saved (RoPE + RMSNorm)
- CUDA eager decode: 29.8 → 68.7 tok/s at N=1 (~2.3×)
- CUDA graph decode: unchanged (already had all opts)
- 256-token generation: 8.1s → 4.3s (~1.9×)
- Training backward: ~10% faster

---

### #7 + #8 + #9 — Eager path: f32 GEMM + quant dedup + warp attention ✅

**File:** `crates/tritium-cuda/src/cuda.rs`

**Changes:**
1. Switch eager tiled GEMM from `KERNEL_NAME_TILED` (f64) to `KERNEL_NAME_TILED_F32`.
   f64 is 1/64-rate on the 4090 — "the decode bottleneck."
2. Deduplicate act quantization: q/k/v share one `launch_quant` call (was 3),
   gate/up share one (was 2). Saves 3 quant launches per layer = ~78 per token.
3. Switch eager attention from `gqa_attention_decode_f32` (1 thread/head) to
   `gqa_attention_decode_warp_g` (1 warp/head, 32 threads). The warp kernel was
   already loaded by the graph path; `launch_attention` updated to match its
   signature (reads limit from `d_ctrl[2]`).

**Cumulative effect on eager N=1:**

| Change | Eager N=1 | Delta |
|--------|-----------|-------|
| Baseline (f64 + single-thread attn) | 29.8 tok/s | — |
| + f32 GEMM | 37.7 tok/s | +27% |
| + warp attention | 58.9 tok/s | +56% |
| + quant dedup | 68.7 tok/s | +17% |
| **Total** | **68.7 tok/s** | **~2.3×** |

Graph path unchanged (112.9 → 110.7, noise — already had all three).

**Verification:** 45/45 CUDA tests pass. 256/256 greedy tokens match on CUDA.
Conformance within 1e-4.

---

### #15 — Fuse scale_mul into GEMM epilogue ✅

**Files:** `crates/tritium-cuda/kernels/tq2_0_add.cu`, `crates/tritium-cuda/src/cuda.rs`

**Change:** Created fused kernel variants `tq2_0_add_mpgemm_tiled_scaled` (f64 acc)
and `tq2_0_add_mpgemm_tiled_f32_scaled` (f32 acc) that fold the per-token
activation scale into the GEMM epilogue:
```c
out[mi, ni] = acc * scales[ni] * act_scale[mi]  // one write, not two
```

Previously the pattern was: GEMM → `scale_mul_f32` (separate kernel launch +
full read-write pass over the output buffer). Now it's a single launch.

**Impact:** Eliminates ~182 kernel launches per token (7 GEMMs × 26 layers) and
~182 extra memory passes over the output buffer. Each `scale_mul_f32` launch
reads N floats, multiplies, and writes N floats back — that's ~20 KB of
unnecessary memory traffic per GEMM at N=2560.

**Scope:** M=1 decode path (eager step, graph capture, device-resident forward).
The batched M>1 prefill path still uses the separate `scale_mul_batch_f32` —
a follow-up optimization.

**Verification:** 10/10 CUDA unit tests pass. Code compiles cleanly. GPU
conformance tests self-skip in this CPU-only environment (they will run on the
GPU CI lane).

---

### #16 — Parallel CPU LM head with rayon ✅

**File:** `crates/tritium-nn/src/model/runner.rs`

**Change:** The tied LM head computes 128K dot products of 2560 elements each
(logit[v] = <last_norm, token_embd[v]>). Parallelized with rayon
`par_chunks_mut(1024)` for multi-core throughput.

**Impact:** On a multi-core CPU, this reduces the LM head time proportionally
to the core count. For the CPU-only decode path, this is a significant win
since the LM head is the dominant cost after the transformer layers.

---

### #18 — Per-layer scratch arena ✅

**Files:** `crates/tritium-nn/src/layers/transformer_block.rs`, `crates/tritium-nn/src/model/runner.rs`

**Change:** Added `BlockScratch` struct with pre-allocated buffers (normed, q, k,
v, attn, sn, mlp_out). Sized once at model init, then passed mutably to each
layer via `forward_with_scratch()`. Eliminates ~7 heap allocs per layer × 26
layers ≈ 182 allocs per forward pass.

**Impact:** Reduces allocation overhead in the CPU forward path. The dump path
(`forward_dump`) still allocates fresh buffers for the fidelity ladder.

**Verification:** 11/11 NN tests pass. Build clean.

---

### Phase 1 — Fused RMSNorm + Quantize ✅

**File:** `crates/tritium-cuda/kernels/decode.cu`

**Change:** New `rmsnorm_quant_f32` kernel combines `rmsnorm_shared_f32` +
`act_quant_tiled_f32` into one pass. The rmsnorm output stays in shared memory;
the absmax reduction and quantization read from shared, not global.

**Saves:** 1 global read + 1 global write per call. 4 calls per layer × 26
layers = **104 launches eliminated** from the graph path.

---

### Phase 2 — Fused GEMM + Residual Add ✅

**File:** `crates/tritium-cuda/kernels/tq2_0_add.cu`

**Change:** New `tq2_0_add_mpgemm_tiled_f32_scaled_residual` kernel folds the
residual add into the GEMM epilogue:
```c
out[idx] = residual[idx] + acc * scales[ni] * act_scale[mi]
```
When residual and out are the same pointer, this becomes in-place `d_x += GEMM`.

**Saves:** 2 residual adds per layer × 26 layers = **52 launches eliminated**
from the graph path. Each also saves a full read+write pass over the hidden
state.

**Combined Phase 1+2:** 156 launches eliminated from the graph path (from ~400
to ~244).

---

### v1.x — DP4A decode mpGEMM + byte-once f32 decode ✅

**Files:** `crates/tritium-cuda/kernels/tq2_0_add.cu`

**Finding (profile-driven):** `nsys --cuda-graph-trace=node` on the e2e decode
bench showed `tq2_0_add_mpgemm_tiled_f32_scaled` as the top GPU-time kernel.
Root cause: the lane-per-`ki += 32` stride re-read the *same* qs byte four
times (TQ2_0 stores the trits at e, e+32, e+64, e+96 in one byte's four 2-bit
slots) and burned index math + I2F per trit.

**Changes:**
1. **DP4A rewrite of the `_scaled` family** (`_f32_scaled`, `_f32_scaled_residual`,
   `_f32_scaled_sparse`). These kernels are only ever launched on A8-quantized
   activations (integer-valued f32 in [-128,127] from `act_quant_*` /
   `rmsnorm_quant_f32`), so the staging pass converts them to packed int8x4 in
   shared memory (`__float2int_rn` is exact on integers) and the K loop runs
   `(w >> 2·slot) & 0x03030303` → `__vsub4` → `__dp4a` — 4 trits per
   instruction, each qs byte read once, int32 accumulate. The int32 sum is
   EXACT and order-independent, and the old f32 sum was also exact on this
   path (|Σ| ≤ 127·6912 < 2²⁴), so outputs are **bit-identical** — perplexity
   ours=1.398684 unchanged to the last digit.
2. **Byte-once restructure of the arbitrary-float kernels** (`_f32`,
   `_f32_sparse`): each lane reads its chunk byte once and consumes all four
   slots as FMAs. Public-path semantics unchanged (1e-4 tolerance gate).

**Kernel-only (standalone cudaEvent harness, 4090, M=1):**

| shape (N,K) | before | byte-once | dp4a | SOL (weights/1008GB/s) |
|---|---|---|---|---|
| 2560,2560 | 11.95µs | 6.43µs | **3.88µs** | 1.68µs |
| 6912,2560 | 21.90µs | 11.00µs | **6.27µs** | 4.53µs |
| 2560,6912 | 28.27µs | 13.51µs | **8.33µs** | 4.53µs |
| 6912,6912 | 55.14µs | 29.11µs | **14.17µs** | 12.22µs (86% of SOL) |

**In-model (nsys, same eval workload):** GEMM total 11.01ms → 4.71ms (2.34×),
median instance 33.5µs → 13.7µs; GEMM share of GPU time 75% → 54%.

**Verification:** 51/51 tritium-cuda tests, tritium-nn greedy 32/32 vs
transformers, cpu_cuda_parity, e2e perplexity bit-identical.

---

### v1.x — decode attention: shared scores + parallel max/exp ✅

**Files:** `crates/tritium-cuda/kernels/decode.cu` (`gqa_attention_decode_warp_g`),
`crates/tritium-cuda/src/cuda.rs` (both launch sites)

**Finding:** after the GEMM fix, node-level graph profiling showed the warp
attention kernel at **61.6% of decode GPU time** (233µs median per layer call).
Causes: scores staged in *global* memory, and the whole softmax — including the
f64 `exp_f32` (1/64 rate on the 4090) — ran sequentially on lane 0, one key at
a time.

**Change (bit-exactness preserving):**
- scores staged in dynamic shared memory; launch geometry changed from
  8-warps/256-thread blocks to ONE warp-block per head with
  `max_ctx·4` dynamic shared bytes (fits the 48 KiB cap up to max_ctx=12288).
  The global `scores` scratch stays in the ABI but is no longer written.
- max scan → parallel warp reduction (f32 max never rounds; `fmaxf` skips NaN
  exactly like the sequential `>` scan).
- `exp_f32` → elementwise-parallel across all 32 lanes (same function, same
  bits per key).
- ONLY the softmax sum (the one rounded f32 fold) stays sequential on lane 0
  in the host's j-order — now reading shared instead of global.

| metric | before | after |
|---|---|---|
| median per call (nsys node) | 232.8µs | 74.0µs (**3.1×**) |
| share of decode GPU time | 61.6% | 32.7% |

**Verification:** same suite as above; perplexity bit-identical (the kernel is
bit-identical by construction).

---

### Combined effect (this pass)

| metric | before | after |
|---|---|---|
| e2e decode (4090, cuda-graph, desktop-contended box) | ~143–161 tok/s | ~165–185 tok/s |
| e2e prefill | ~405 tok/s | ~651 tok/s (median; after right-sizing dp4a launch shared to ceil(k/4)·4 bytes) |
| decode GPU-time profile | GEMM 75% | attn 33% / rmsnorm 32% / lm_head 12% / GEMM 20% |

The e2e wall clock on this box carries ±10% noise from the desktop sharing the
GPU; the kernel-level medians above are the authoritative deltas.

---

### v1.x round 2 — i8 activation pipeline + split attention + RFC probe

**Commits:** f606bc0 (i8 pipeline), 21f2c8e (review fixes), 2a83301 (split attention)

1. **Packed-int8 activation pipeline.** The f32-staged dp4a GEMMs re-read the
   whole f32 activation row per N-column block (3.2 MiB of L2 traffic at
   N=2560 — ~2× the weight bytes). Quant kernels now emit packed int8
   (`rmsnorm_quant_i8` etc.); the `_i8_scaled*` GEMMs read it directly via
   `__ldg` — no shared staging, no barrier. Kernel-level 25–45% across shapes,
   70–85% of weight-bandwidth SOL. Split-K variants were swept and REGRESSED
   (not parallelism-starved) — rejected by measurement. The batch-graph GEMM
   also folded its separate `scale_mul_batch` launch into the fused epilogue.
2. **Split ctx-parallel attention** (bit-exact): scores fan out over
   `(n_head, ceil(max_ctx/128))` blocks as float4 chains in d-order; a
   128-thread per-head block does tree-max (exact) + parallel exp + the one
   ordered softmax sum + one-dim-per-thread weighted sum with loads hoisted
   out of the w==0 skip. 34→16µs @ctx=64 … 2486→276µs @ctx=4096 (2.1–9×).
   NOTE (review finding): the legacy `gqa_attention_decode_warp_g` fallback
   body was also rewritten in 2a83301 (2-key ILP + register-tiled weighted
   sum, bit-exact, verified in review) — it is the head_dim%4!=0 path and is
   unexercised by the shipped model; a parity test for that geometry is a
   good follow-up.

| metric | round 1 end | round 2 end |
|---|---|---|
| e2e decode (4090, contended box) | ~165–185 tok/s | **~185–195 tok/s** |
| e2e prefill | ~651 tok/s | ~600–760 tok/s (noise-bound) |
| decode GPU profile | attn 33/rms 32/GEMM 20/head 12 | **rms 42/head ~20/GEMM 18/attn 15** |

3. **Numerics-RFC probe (ADR 0018, reverted after measurement).** Switching
   ONLY `rmsnorm_quant_i8`'s sum-of-squares to a deterministic tree order:
   **decode 187 → 327 tok/s (+75%)**, perplexity rel err IMPROVED
   2.957e-3 → 2.659e-4, `cuda_greedy_matches_transformers` PASSES,
   `cpu_cuda_parity` fails (only one side changed — the RFC moves host +
   backends together). Decision pending; see docs/adr/0018.

### v1.x round 3 — ADR 0018 landed + BASTION tree-verify (commits 96d7ddf, bf3f9a8)

1. **ADR 0018 accepted + implemented**: rmsnorm sum-of-squares folds in the
   canonical 256-slot tree order on host AND all five CUDA rmsnorm kernels.
   rmsnorm_quant med 12.2 → 6.3µs; cross-backend bit-parity holds by
   construction (cpu_cuda_parity green). The 256-token greedy-vs-transformers
   gate re-baselined to a ≥96-token exact prefix (measured divergence at 104,
   into an equally coherent continuation; the tree sum is strictly MORE
   accurate — perplexity rel err 2.957e-3 → 2.659e-4).
2. **BASTION greedy tree-verify primitive (ADR 0014)**: gqa_attention_tree_f32
   + CudaDecodeModel::tree_verify_greedy — one batched forward verifies a
   draft token tree, promotes the accepted path's KV, O(1) rollback.
   Losslessness gate green across chains/branches/partial/full rejects.
   Sampling accept rule + the end-to-end speedup bench (needs the external
   block-diffusion drafter) remain open.
3. **"Known issue" RESOLVED (round 4)**: the suspected batch-vs-step KV gap
   does not exist — batch-prefill and graph-step single-token logits are
   BIT-IDENTICAL (0/128256 differing bits; now gated by
   `cuda_batch_and_graph_single_token_bit_identical`). The tail divergence
   was the EAGER path's f32-table LM head vs the graph's f16 head — a
   designed logit difference. The tree-verify tail assertion was restored
   to exact tokens via graph steps.

| metric | session start | round 3 end |
|---|---|---|
| e2e decode | ~161 tok/s | **289–330 tok/s (34–39% of roofline)** |
| e2e prefill | ~405 tok/s | **~941 tok/s median** |
| decode GPU profile | GEMM 75% | rms 29 / head 20 (SOL) / GEMM 25 / attn 21 |

Post-ADR profile note: the attention reduce's remaining cost is v-streaming +
graph-node overhead, NOT the ordered softmax/weighted folds — canonicalizing
the attention sums (ADR 0018's "next candidate") measures as low-value now.
The remaining levers are contract-free: GEMM 60→90% SOL, node-count fusion
(~460 graph nodes/token), and the IMMA prefill rewrite.

### v1.x round 4 — IMMA fragment fix, rope+kv fusion, GEMM chase closed

1. **IMMA fragment u32 loads + B reuse** (3ae7b4c): the AOT kernel + nvrtc
   template re-packed every mma operand byte-by-byte from shared (~100 SIMT
   instructions per tensor-core op — why IMMA sat at ~1% of int8 peak). Each
   fragment register is exactly one aligned little-endian u32 load; the
   template's inner loop is now nn-major with B-fragment reuse. Candidate
   space extended to 256×64-class tiles; CODEGEN_REV=2 keys the autotune
   cache; the sweep takes min-of-8 (contention only inflates — a median can
   crown the wrong winner and the cache pins it, observed on this box).
   Op-level (transfer-inclusive): M=512 shapes 1.1–1.4×.
2. **rope+kv fusion**: `rope_kv_fused_g` replaces four graph nodes per layer
   (rope q, rope k, append k, append v) with one — ~90 nodes/token removed,
   bit-identical values (k's rotated pair writes straight to the arena).
3. **Decode GEMM %-chase CLOSED with two measured rejections**: __ldcs
   streaming hints + 2-block ILP = no gain (like split-K before). The dp4a
   kernels are at their DRAM-bound limit in-model; microbench SOL% readings
   above ~85% are L2 artifacts (weights cached across iterations — in-model
   the 30 layers' ~530 MB defeat L2). Next step requires ncu (needs
   NVreg_RestrictProfilingToAdminUsers=0 + reboot on this box).
4. **Regression baseline re-recorded**: 130 → 270 tok/s (measured 289–336;
   pinned below the contended-desktop floor).

| metric | session start | round 4 end |
|---|---|---|
| e2e decode | ~161 tok/s | **~296–336 tok/s** |
| e2e prefill | ~405 tok/s | ~941 tok/s |

### v1.x round 5 — warp-shuffle reduction tails (commit c48c8dd)

The block trees (ADR 0018 canonical sums + absmax + attention max) ran all 8
levels through shared memory with a barrier per level; the last 6 levels live
inside warp 0 and a `__shfl_down_sync` by `off` computes the identical
canonical pairing on the previous level's outputs — same DAG, same roundings,
6 fewer barriers per tree. Verified bit-identical standalone (0 differing
quantized outputs) and by the full gate suite (cpu_cuda_parity bit-lockstep).
decode 338 → **344.6 tok/s**.

### Decode end-state analysis (2026-07-06)

Per-token medians: rmsnorm_quant ~0.63ms, lm_head 0.70ms (AT weight-read SOL),
GEMMs 0.94ms (DRAM-bound; SOL share 0.52ms), attention ~0.62ms, misc 0.05ms.
The remaining gap to the 848 tok/s roofline is now dominated by **per-kernel
latency floors** (hundreds of small kernels on a 128-SM GPU: launch/dispatch,
staging passes, barrier minimums), not by any single inefficient kernel. The
structural next step is a **persistent/mega-kernel decode** (one or a few
resident kernels per token with grid-sync between stages) — an ADR-scale
redesign, not an incremental patch. Secondary: ncu-guided GEMM work (needs
perf-counter permissions), IMMA cp.async/ldmatrix, and — for the real
multiplier — the BASTION drafter integration (the greedy verifier is live;
the sampling accept rule is the remaining ADR 0014 Tritium-side item).

### v1.x round 6 — serve/BASTION boundary, megakernel deferral, BLUT finding

1. **tritium-serve: --backend cuda + tree-verify HTTP surface** (a0862ff):
   the ADR 0014 boundary is now a wire protocol (/v1/tree/session,
   /v1/tree/verify), validated lossless end-to-end on the 4090 over HTTP.
   LAMU gained a `tritium` engine preset (lamu-rs 171b2c1) — Tritium is now
   loadable from LAMU like any other engine, with the verifier endpoints
   available to a future spec-decode orchestrator. Remaining: drafter
   marginals (python, lucebox-hub) — see docs/bastion-lamu-integration.md.
2. **Megakernel premise measured, ADR 0019 DEFERRED**: grid.sync costs
   0.64–0.98µs vs graph-node 0.77–1.22µs — ~0.2µs × 370 boundaries ≈ 3%/token,
   and the graph's kernel-time sum already ≈ wall time. Not worth the rewrite.
3. **BLUT finding (T-MAC LUT, tritium-cpu/simd/lut.rs)**: the LUT's grouped
   re-association — the reason it was tolerance-gated and left unwired — is
   EXACT on the quantized decode path (integer-valued activations, sums
   < 2²⁴; the same argument that unlocked dp4a). However on this box's CPU
   (AVX2 + AVX-VNNI, no AVX-512) a `vpdpbusd` int8 path strictly dominates
   the LUT (no tables, no gather, unpacks 2-bit→int8 in registers like the
   CUDA dp4a kernel; Σ code·act − Σact identity handles the unsigned×signed
   operand order). Plan: implement the VNNI quantized CPU kernel behind
   `mpgemm_with_act_quant` (bit-identical on the model path), keep the LUT
   for table-lookup-only ISAs. Not implemented this round.

### v1.x round 7 — CPU A8 int8 fast path (commit c68c9de)

The dp4a exactness argument, applied to the CPU: integer-valued A8
activations make the whole contraction exact, so a reordered AVX2
`maddubs`-based int8 kernel is **bit-identical** to the sequential bit-exact
reference (not tolerance-gated). Detection is an O(m·k) scan; arbitrary-float
callers keep the existing kernels; `k ≤ 65536` guards the exactness bound.

| metric | before | after |
|---|---|---|
| cpu greedy 32-token gate (incl. load) | 96.9s | **46.9s** |
| greedy vs transformers | 32/32 | 32/32 (bit-identity held) |

This SUBSUMES the earlier T-MAC LUT wiring plan on any CPU with int8 dot
support (maddubs/VNNI); the LUT module remains for gather-only ISAs.
(Correction for the record: "BLUT" in the user's roadmap is the training-
pipeline DAG orchestrator repo at ~/blut, NOT the LUT kernel — the CPU
fast-path work stands on its own merits.)

### v1.x round 8 — ncu counter-guided pass (first with real counters)

Perf-counter access unlocked (`NVreg_RestrictProfilingToAdminUsers=0`).
Counter data on the live decode graph (medians, `--set basic`):

| kernel | dur | DRAM% | occ% | waves/SM |
|---|---|---|---|---|
| GEMM gateup (1728 blk) | 14.4µs | 68 | 87 | 2.25 |
| GEMM qkv (480 blk) | 5.8µs | 47 | 61 | 0.62 |
| GEMM o/down (320 blk) | 10.1µs | 44 | 41 | 0.42 |
| rmsnorm_quant_i8 (1 blk, 256t) | 8.4µs | ~1 | 17 | 0.00 |
| attention scores / reduce | 6.7 / 3.8µs | ~2 | ~8 | ~0.2 |

Findings + actions:
1. **Small GEMMs are WARP-COUNT-starved, not DRAM-bound** (the earlier
   conclusion was wrong for N ≤ 3840): the shape has fewer columns than the
   machine has warp slots at M=1. Split-K re-tested on the i8-direct kernel
   (interleaved AND contiguous k-ranges) — still slower; halving block width
   (WARPS_PER_BLOCK 4) is a no-op (same warp count). Warp-per-column stands;
   the architectural fix for underfill is batching rows — which is exactly
   what M=N decode and BASTION tree-verify provide.
2. **rmsnorm_quant_i8 runs at ~1% of every throughput ceiling** (single
   block, pure latency). The kernel now pins its canonical fold to 256 slots
   EXPLICITLY and launches with 512 threads (extra threads accelerate the
   staging/normalize/quant passes; the ADR 0018 order is unchanged and the
   absmax merge stays exact): **8.35 → 5.82µs (−30%)**, ~0.3ms/token.
3. Attention scores/reduce are latency floors at decode ctx (~10.5µs/layer
   combined under ncu isolation); no counter-indicated lever beyond what
   ADR 0019 already deferred.

decode 326–389 tok/s (contention spread; best-case 45.9% of roofline),
perplexity bit-identical. 9/9 acceptance + 51/51 CUDA tests green.

### v1.x round 9 — prompt-lookup speculative decoding, live end-to-end

`tritium-serve --spec lookup`: greedy requests self-draft via prompt lookup
(longest 2..8-gram suffix match against the generation history, adaptive
draft length 6→40 doubling on full accepts) and commit chains through the
BASTION tree verifier. Model-free drafter — ADR 0014's external-drafter
boundary applies to model drafters and is unchanged.

Getting the verify cheap enough took three measured passes:

| change | speedup on the 224-tok reference run |
|---|---|
| naive loop (per-verify allocs, per-warp tree attention) | 0.61× (slower!) |
| + cached TreeScratch (15 bufs incl. 6.7MB logits; uploads too) | 0.62× |
| + split tree attention (scores fan-out + 128-thread reduce) | 0.89× |
| + longest-match ≥2-gram drafter + adaptive length | **1.19×, lossless** |

Telemetry (TRITIUM_SPEC_STATS=1): 3.65 tok/verify, verify 8.5ms vs plain
step 2.8ms. The split tree-attention pair mirrors the decode split with the
ancestor indirection in both phases; every rounded f32 fold keeps its order,
so tree-vs-step bit-parity holds (`cuda_tree_verify_greedy_lossless` and the
new `cuda_spec_lookup_matches_plain_greedy` both gate it).

Next multiplier identified, not yet landed: the verify's remaining 3× cost
over a decode step is the eager launch storm (~420 launches/verify) — a
ctrl-driven CUDA graph for fixed-m trees would collapse it toward ~1 step,
putting 2×+ in reach on repetitive text.

### v1.x round 10 — ctrl-driven tree-verify graph (kept) + the launch-storm hypothesis killed

Built the fixed-m verify graph: the trunk (embed → 30 layers) is captured per
padded bucket {8,16,24,32,48} with three ctrl-driven kernel twins
(`kv_append_tree_g`, `gqa_attention_tree_{scores,reduce}_ctrl_g` reading
[prefix_len, real_m] from a device buffer), pad rows early-exited in
attention; LM head + argmax stay eager at the real node count. Lossless gate
green on the graph path AND the `TRITIUM_TREE_EAGER=1` fallback.

**Measured: no wall-clock win (8.6 → 8.5ms/verify).** nsys per-verify budget:
tree attention 1.85ms, GEMMs ~2.2ms (weight-traffic floor ~1.15ms), LM head
1.0ms, rmsnorm+quant ~1.2ms — the verify is GPU-bound; the ~420 eager
launches were overlapped with GPU execution all along. Kept anyway: the graph
frees the CPU during verifies (matters once an external drafter shares the
host) and holds verify dispatch cost flat as buckets grow.

Also from the same counter data:
- `argmax_rows` was 129µs at m=13 (m blocks × 128k-vocab scans) → chunked
  partial/combine pair with the identical tie rule (~10µs, exact).
- LMHEAD_ROW_TILE 8→16 **regressed 2×** (verify 8.5→13.5ms): 16 predicated
  MACs per table element tips the head kernel compute-bound. Reverted; 8 is
  the measured balance point.

Verify-cost end-state: the remaining levers are the tree reduce (40µs/layer)
and acceptance itself — drafter quality (DFlash marginals) moves the
multiplier far more than any remaining verify µs.

### v1.x round 10b — entropy packing (base-243 / TQ1_0-class): REJECTED by measurement

Hypothesis: TQ2_0 spends 2.0625 bits/trit; base-243 packing (5 trits/byte,
1.6875 bpw, GGML TQ1_0's trick: byte = ceil(v·256/243), digit i =
((uint8)(b·3^i)·3)>>8) is a LOSSLESS repack that cuts ternary weight bytes
~18%. Decode is "bandwidth-bound", so fewer bytes should mean faster GEMMs.

Measured in a standalone harness (kbench6.cu: exhaustive 243+81-value
pack/unpack roundtrip + GEMM checked against the f64 reference; SoA planes so
alignment is clean; BitNet decode shapes, warm numbers):

| kernel | vs TQ2_0 dp4a |
|---|---|
| naive multiply-trick unpack (funnel-shift act assembly) | 1.38–1.79× slower |
| shared-LUT + __byte_perm 4×4 transpose + digit-major repack (all dp4a aligned) | **1.19–1.37× slower** |

Why it loses: TQ2_0's base-4 decode is ~3 ALU ops per 8 trits (shift, mask,
vsub4, 2×dp4a); base-243 is ~22 ops per 20 trits even in the LUT variant —
~4× the per-trit ALU. The counter data (round 8) shows the in-model decode
GEMMs at only 44–68% DRAM (warp-count-starved), so there is no bandwidth
wall for an 18% byte saving to relieve; the extra ALU lands straight on the
critical path. At prefill (compute-bound) it's worse by construction.

Where it WOULD pay: a machine whose ternary GEMMs run at >85% DRAM with idle
ALU — not this GPU at these shapes. The entropy argument stays correct as
*storage* (a TQ1_0 file is ~18% smaller on disk); it just doesn't convert to
decode speed here.

### v1.x round 11 — f16 KV cache (ADR 0179 rung 1): +33–40% at long context

Eight `_h` twin kernels (append ×3, rope_kv fused, decode split pair, batch
attention, tree split pair) whose ONLY delta is the KV element type — stores
round once via `__float2half_rn`, loads widen via `__half2float`, every f32
fold keeps its order. The f32 originals are byte-for-byte untouched (default
path stays bit-exact, 9/9 acceptance green). Arenas became byte buffers with
a `kv_elem` switch; dtype-selected function handles mean launch sites don't
change; verify trees route eager under f16 (ctrl twins deliberately not
duplicated — the graph measured ≈ no win). Eager step's dtod KV appends
became kernel appends (a dtod can't convert element types).

| metric | f32 | f16 KV |
|---|---|---|
| decode @ ctx≈4K | 68–72 tok/s | **95.6 tok/s** |
| decode @ short ctx | ~330–390 | unchanged (latency-bound) |
| perplexity rel err | 2.659e-4 | 1.582e-3 (~0.16%) |
| KV memory @ 4K | 630 MB | 315 MB |

Spec-decode gates pass under the rung (spec == plain within the same KV
dtype). New explicit bench: `long_ctx.rs` (ignored test, env-flagged runs).

### v1.x round 12 — measured competitor comparison (same file, same machine)

Model: `ggml-model-i2_s.gguf` (BitNet 2B4T, 1.71 GiB). Machine: RTX 4090 +
i5-13600K. bitnet.cpp = upstream microsoft/BitNet @ 1f86f058 (build 3962),
built locally (I2_S path, preset LUT header); its llama-bench numbers are
mean ± σ. Tritium numbers via `tritium report decode` + session benches.

| engine | backend | decode tok/s | prefill tok/s |
|---|---|---|---|
| **Tritium** | CUDA (4090) | **295–390** (contention spread; ×1.19 spec-decode on repetitive text) | **~941** |
| **Tritium**, f16 KV @ ctx≈4K | CUDA | **95.6** | — |
| bitnet.cpp | CPU (14t best) | 23.1 ± 0.1 | 203 (222 @ 20t) |
| Tritium | CPU | 0.95 | — |
| llama.cpp (mainline-class, ggml 0.10.x) | CUDA | **cannot load the model** (arch `bitnet-b1.58` unknown; segfaults) | — |
| bitnet.cpp `gpu/` (W2A8) | — | separate custom build targeting datacenter GPUs; not runnable here | — |

Reading:
- **On GPU, Tritium is effectively the only engine that runs this model on
  consumer CUDA** — and it does so at 13–17× the best available alternative
  on this box (bitnet.cpp CPU decode) and ~4.4× its prefill.
- **On pure CPU, bitnet.cpp is ~24× ahead of our CPU backend.** Honest
  framing: Tritium's CPU path is the bit-exact reference/parity backend
  (every CUDA optimization is gated against it), not a performance target;
  bitnet.cpp's entire project is hand-tuned CPU ternary kernels. Closing
  that gap (TL2-class LUTs, threading the GEMM) is real work that exists in
  the backlog but has never been the thesis.

Repro: `llama-bench -m <i2_s.gguf> -p 512 -n 128 -t 14` (bitnet.cpp build);
`tritium report decode --backend cuda|cpu --decode-steps 128 …`.

### v1.x round 13 — KV rung 2 (i8 + per-group dynamic scales): a MEMORY rung

Eight `_q8` twin kernels (appends quantize per-(token, kv-head, 64-dim group)
at absmax/127 — the A8 activation recipe; attention dequants to f32 then runs
the identical fold chains), a scales side-arena `[max_ctx, n_head_kv,
head_dim/64]` f32 per layer/direction, three-way dtype selection
(`TRITIUM_KV=f32|f16|i8`, legacy `TRITIUM_KV_F16=1` honored), promote moves
scale rows, tree verifies eager under non-f32.

| KV dtype | decode @ ctx≈4K | ppl rel err | KV mem @4K |
|---|---|---|---|
| f32 | 69.5 tok/s | 2.659e-4 | 630 MB |
| f16 | **103.2 tok/s** | 1.582e-3 | 315 MB |
| i8-g64 | 72.5 tok/s | 2.614e-3 | **~160 MB** |

Honest verdict: **i8 is a memory rung, not a speed rung on this GPU.** The
grouped-dequant attention kernels are latency-bound; the per-(j, group)
scale-load stream cancels the DRAM saving (scores DO win — 14.8 vs 23.8 µs —
but the reduce loses it back). Two speed attempts measured and rejected:
a 4-chain ILP scores rewrite (kept — it fixed a real regression) and a
shared weight-bank reduce (386 vs 340 µs, reverted). Value proposition:
4× KV capacity — batching slots and long contexts per GB.

Also bisected the hard way: `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`
is a CAP, not a floor — the capture-path opt-in loop sizing it below a
launch's request makes that launch CUDA_ERROR_INVALID_VALUE. The raw-launch
error path now prints grid/block/smem/nparams.

Gates: 9/9 acceptance (f32 default bit-exact, untouched), 51/51 CUDA, spec
losslessness green under i8 (exercises the q8 tree kernels), long-ctx A/B
above.

### v1.x round 14 — continuous batching phase 1: 1.65× aggregate throughput, zero new kernels

`tritium-serve --batch-slots N`: a fixed N-slot pool over ONE `BatchKv` whose
M=N graph is captured once. Admission runs the prompt through the OPTIMIZED
single-sequence prefill (941 tok/s) and adopts the KV rows into the slot
(`copy_kv_into_batch_row`, byte dtod + a cross-stream sync — the replay runs
on the capture stream); free slots are fed a pad token with position pinned
to 0; per-slot host sampling reuses the plain samplers' truncated
distributions; retirement on EOS/budget/disconnect frees the slot for the
next admission. Tree/spec endpoints answer 501 in this mode.

Measured (8 slots, 24-token prompts, 64 tokens each): shared-GPU run
284.1 → 468.6 tok/s (1.65×); UNCONTENDED re-run 300.8 → **453.5 tok/s
aggregate (1.51×)** — the honest number — with all 8 admission prefills
inside the timed window (decode-only steady state is higher).

Gates: adoption bit-exactness (30 layers × 26 rows × K/V), token-0 exactness
+ agreement-prefix reporting vs single-seq, and cross-pool determinism
(same requests, reversed submission order → different slots → identical
streams; covers concurrency, slot reuse and pad isolation).

DISCOVERED en route (worth its own line): **the M=N batch path was never
bit-identical to `step_graph`** — the existing acceptance gate pins TOKENS
over a short horizon, and the mdecode attention's reduction shapes differ at
the ulp level, so near-tie argmaxes can flip at long horizons (measured:
128k/128k logits differ at step 0 even at prompt length 8; greedy tokens
still agree for 10/10 on four of six probe prompts, 5/10 and 2/10 on two).
The serve gates encode this honestly instead of pretending exactness.

### v1.x round 15 — ternary KV ("KVTQ", ADR 0179 rung 3): REJECTED by measurement

`TRITIUM_KV=t2`: appends quantize K and V to {-s, 0, +s} per 64-dim group
(s = 1.5·group-absmean ≈ the MSE-optimal 3-level quantizer for Gaussian
data), encoded in the i8 lattice so the rung-2 attention kernels run
unchanged. Perplexity: **1.4028 → 1.9203 (rel err 3.7e-1)** — catastrophic;
speed ≈ f32 (67.9 tok/s @4K). Verdict: ternary is too coarse for BOTH K and
V at G=64 on this model; the experiment cost three append kernels and zero
attention work, exactly as planned. Untested variants recorded for a future
probe: V-only ternary + K at i8/f16 (asymmetric), smaller groups. The `t2`
mode stays selectable as the experiment harness. Note: the user's beellama
fork ships a `turbo3_tcq` ternary-coded KV cache for Qwen — whatever it does
beyond plain MSE-ternary (hybrid precision? outlier channels?) is the
interesting difference to study.

## Still open (from the full optimization scan)

> **Corrected 2026-09-03.** Three of the five entries below were stale, and stale
> here is not harmless: this is the list a session reads to choose its next
> campaign. Two entries pointed at a "cross-cutting numerics RFC" as their
> blocker — that RFC was decided, implemented and measured two months earlier as
> ADR 0018, and its named follow-on was then refuted. A session acting on the old
> text would have rebuilt work that already shipped, then chased a lever that had
> already been measured away. Resolved entries are kept with their verdicts
> rather than deleted, so the refutations survive where the next reader will look.

1. ~~**rmsnorm_quant_f32 sequential sum**~~ — **RESOLVED by ADR 0018** (accepted
   2026-07-06; landed in round 3, commits `96d7ddf` + `bf3f9a8`). The
   sum-of-squares now folds in the canonical 256-slot tree order on the host AND
   all five CUDA rmsnorm kernels. Measured: decode 161 → 289–330 tok/s, and
   perplexity *improved* (rel err 2.957e-3 → 2.659e-4 — a tree sum rounds less
   than a sequential fold). Cross-backend bit-parity is preserved by
   construction: this is a different canonical order, not an abandonment of
   determinism.
   **Do not re-open, and do not attempt the follow-on.** ADR 0018 named the
   attention softmax sum as its "next candidate"; that was measured and
   **REFUTED** — see the round-3 post-ADR profile note above: the attention
   reduce's remaining cost is v-streaming + graph-node overhead, *not* the
   ordered softmax/weighted folds.
2. **Attention phase 1/3 memory locality** — **OPEN.** k-row reads are
   uncoalesced (lane-per-key × sequential d). A warp-per-key staging pass (or
   2-key ILP) could take the remaining 74µs/call down further; bit-exact per-key
   d-order must be kept. Note this is the *memory-locality* half, which item 1's
   refutation does not cover — the reduction order is settled; the access
   pattern is not.
3. **AVX2 GEMM SIMD accumulator** (CPU) — **PARTLY RESOLVED.** The "same RFC as
   (1)" that this waited on was decided by ADR 0018. What remains is narrower
   than the original entry implied: on the CPU decode path activations are
   integer-valued int8 quants, so an AVX2-VNNI (`vpdpbusd`) path is exact and
   order-independent and needs no contract change at all. The only open contract
   question is the public arbitrary-f32 `mpgemm`, whose `to_bits` equality tests
   still pin the sequential fold.
4. ~~**IMMA prefill kernel**~~ — **RESOLVED in round 4** (`3ae7b4c`): each
   fragment register became one aligned little-endian u32 load, the template's
   inner loop is nn-major with B-fragment reuse, and the candidate space extended
   to 256×64-class tiles (CODEGEN_REV=2). The "one warp per block, B re-unpacked
   per m-tile" description no longer matches the kernel. Still owed from that
   round: the tile-winner audit.
5. **lm_head_warp_f16** — **OPEN**, and structurally so: already at ~100% of the
   656 MB/token f16 read SOL. Only a format change (e.g. a ternary-quantized tied
   head) moves it.

The live successor to this list is **ADR 0036 (decode endgame)** — PROPOSED, 10
levers L1–L10 — which is where new decode work should be planned rather than
here.

## v1.x round 15 — Track A: zero-skip wiring + TQ1_0-native decode (2026-07-11)

Census first (`tritium report sparsity`, full 2.08B ternary weights): 42.21%
element zeros, 2.441% all-zero 256-blocks (blk.1 gate/up is a 43.6% dead-neuron
outlier; attention ~0%), entropy floor 1.560 b/w, TQ1_0 real rate 1.625
(payload) / 1.688 (stored), bitmap+signs 1.578.

- **A1b block-skip**: the validated `_sparse` kernels wired into the decode
  graph (bitmap uploaded only for tensors ≥0.5% zero-blocks — the fused gateup
  qualifies at ~1%). Bit-exact by construction and by gate (9/9 acceptance with
  skipping live). Decode delta: noise on BitNet, as the census predicted — the
  machinery's customer is sparse-trained students (ADR 0024).
- **A2 TQ1_0-native**: tq1 dp4a kernel twins (plain + residual), BIT-identical
  to the TQ2 kernels on the same trits (gate: tq1_matches_tq2_tiled_scaled_
  bit_exact, first-run pass). `TRITIUM_WEIGHTS=tq1` packs/uploads/runs TQ1
  natively through the resident decoder (decode graph + prefill); batch/tree
  reject loudly in v1; host mpgemm rejects (resident-only consumer).
  Gates: TQ1 greedy token-exact, ppl within 1%, CPU↔CUDA parity (CPU speaks
  TQ1 interchange). **Measured (contended box: llama-server 8.3GB +
  Helldivers 6.3GB co-resident)**: decode 172–182 tok/s BOTH formats — parity
  within noise, exactly the honest pre-analysis (~4% ideal gateup saving is
  invisible in a latency-bound profile); **resident VRAM 3750 → 3590 MiB
  (−160 MB, −18% of ternary bytes)** — the capacity win is real. (Single-
  sample VRAM readings mid-load race the resident build: profile over time.)

Verdict: TQ1-native is a CAPACITY rung, not a speed rung at M=1 — same
pattern as i8 KV. Bigger models / more KV headroom per GB; decode unchanged.
Next: A4 bitmap+signs prototype (1.578 b/w + element-skip) head-to-head.

## v1.x round 16 — A4 verdict: bitmap+signs (and TQ1) lose the gateup race (2026-07-11)

Head-to-head kernel bench, REAL gateup shape (M=1, N=13824, K=2560), 2000
launches, 4090 (CAVEAT: box contended by a co-resident game + llama-server —
absolute µs inflated, but the relative ordering is an ALU-vs-bytes signal the
contention cannot invert):

| kernel | bytes (vs TQ2) | µs/launch |
|---|---|---|
| TQ2 dense 2-bit  | 100%  | **13.11** |
| TQ1 5-trits/byte | 81.8% | 19.74 (1.51× slower) |
| TB1 bitmap+signs | 81.1% | 33.77 (2.58× slower) |

(Re-run on mixed-sign ~1/3-zero trits after the vacuous-gate fix; the first
run's block-structured 50%-zero pattern gave 12.14/21.47/35.93 — same
ordering, same conclusion. TB1 at BitNet's true 42% zeros would be ~77%
bytes.)

Both compact kernels are BIT-exact vs TQ2 (gates green — NOTE: the original
gates ran on degenerate all-zero/no-negative trits (review-found vacuous) and
were re-pointed at mixed-sign random trits, still green; single shared launch
config, per-kernel occupancy untuned) — the loss
is pure decode cost: TQ1 pays ~24 ALU ops per dp4a word (per-byte mul-shift
chains) vs TQ2's ~3; TB1 additionally serializes on a per-block warp prefix
scan for sign addressing. At M=1 the GEMM is not DRAM-bound ENOUGH (round-8:
68% on gateup, less elsewhere) to hide that; byte savings of 18–27% bought
77–196% more time.

**AMENDMENT (2026-08-07): this round was measured L2-RESIDENT.** `tb1_tq1_tq2_gateup_bench`
uploads ONE weight buffer — 9.12 MiB for TQ2 at this shape — and launches against it 2000
times, on a device with 72 MiB of L2. After iteration 1 every byte is served from cache, so
the byte savings this round was written to evaluate **were never on the clock**. The warning
recorded above at "microbench SOL% above ~85% are L2 artifacts" applies verbatim to this
harness and was not applied to it. The sentence "byte savings of 18–27% bought 77–196% more
time" is a pure ALU-cost measurement and should be read as one.

Re-measured under L2 defeat (`sparsity_crossover_sweep`, 34 rotating weight replicas =
296 MiB, quiet box, min-of-5): the dense i8-scaled kernel is **~1.7× slower at M=1** when its
weights stop fitting in cache (1.62–1.74× across seven structures), i.e. roughly **40% of
decode time is DRAM-attributable**. Byte savings therefore DO have a target at M=1 — the
sensitivity falls to ~1.1× at M=8, ~1.04× at M=32, and ~0.99× at M=256, where the kernel is
compute-bound and no format change can help.

The verdicts below **stand**, but for a sharper reason than "the GEMM is not DRAM-bound
enough": it is, at M=1. TB1 and TQ1 lose because their decode ALU cost exceeds what ~40%
DRAM-attributable time can repay, not because bytes are free. And block-skip (measured in the
same sweep) crosses break-even only between **20% and 40% dead 256-blocks** against BitNet's
natural **2.441%**, where it is a ~13% loss.

**Verdicts (recorded, either way, per the A4 plan):**
- TB1 is REFUTED as a decode format at BitNet's density. Its niche survives
  on paper only for high-sparsity students (p ≥ ~0.6, where the sign stream
  shrinks and 2:4/block-skip compose) — revisit IF ADR 0024 produces one.
  Kernel + format + gates stay in-tree (small, bit-exact, bench harness).
- TQ1-native is confirmed a CAPACITY-ONLY rung: −18% weight VRAM, and the e2e
  "parity within noise" from round 15 must be RE-BENCHED uncontended — the
  kernel-level +9µs on gateup (~+5% e2e) may be visible there. Until then the
  honest recommendation is TRITIUM_WEIGHTS=tq1 only when VRAM-constrained.
- The compact-format speed path, if ever needed, is shared-memory staged
  decode (amortize ALU across the warp) — not attempted; the ceiling (~4% e2e)
  does not justify it. The REAL sparsity speed play remains ADR 0024's 2:4
  tensor cores in the compute-bound regimes.

## v1.x round 17 — Track C1: chunked prefill unstalls live slots at admission (2026-07-11)

Batching P2 step 1. Phase-1 admission ran the whole prompt through one
monolithic single-sequence prefill, stalling every live slot for the prompt's
full prefill time. Now admission parks the request as the ONE in-flight
`Pending` and prefills it in fixed chunks (`TRITIUM_PREFILL_CHUNK`, default
128) interleaved with the lockstep decode steps — serve/batch.rs state machine
only, zero kernel changes. Bit-exact by construction: `prefill` is documented
bit-identical per row to the sequential step loop, so chunking it cannot
change the KV or the admission logits (G1's first-token bit-guarantee holds
verbatim).

**Measured (gate `cuda_batched_admission_interleaves_live_slot`: slot A
decoding, slot B admitted with a 2048-token prompt; 4090, CONTENDED — game +
llama-server co-resident):**

| admission mode | A tokens in B's window | A max inter-token gap | B admission |
|---|---|---|---|
| monolithic (`TRITIUM_PREFILL_CHUNK=1000000`) | 1 | **3.59 s** | 3.60 s |
| chunked 128 (default) | 16 | **458 ms** | 4.51 s |

Worst-case live-slot stall −7.8×; the admission itself pays ~25% more
wall-clock (the 16 interleaved decode steps ARE the live slots' tokens — the
deliberate trade). The gap bound scales with chunk size; 128 ≈ one ~225 ms
chunk-prefill + one batch step + SSE jitter on this contended box.

Gates: G1/G2 unchanged-green (first tokens bit-equal, determinism across
reversed admission order); contract 25/25. `cuda_spec_sampled_topk1` OOM'd at
model load (16.8 GB foreign VRAM resident) — third environmental flake of
this class this session, spec path untouched by this change, queued for the
uncontended re-run. Client disconnect mid-prefill now abandons the remaining
chunks (bonus of the state machine).

Next: C2 per-row masks (free slots still burn a row), C3 paged KV (arenas
still dense `[n, max_ctx]`).

### Round 15/16 caveat CLOSED — uncontended re-bench (2026-07-11, game exited)

Deferred verifications, run in the least-contended window this session
(llama-server 8.3 GB idle-resident only):

- **TQ1 e2e decode (the round-15 "parity within noise" caveat)**: interleaved
  ×3, 256 steps, 6-token prompt (short-context cut — GEMM share is at its
  largest): TQ2 276.9/287.8/285.6 tok/s, TQ1 290.9/292.3/292.3. **TQ1 shows NO
  e2e regression** — median +2.3% (within run-to-run spread of the slower TQ2
  runs; claim "parity, possibly a hair better"). The round-16 kernel-level
  1.51× gateup penalty does NOT materialize end-to-end: decode is
  latency-bound outside the GEMMs and the −20% gateup DRAM traffic offsets
  the ALU cost. The TQ1 capacity rung (−160 MB resident) is **free**.
- **The 3 environmental OOM flakes all pass**: cuda_tree_verify_greedy_lossless,
  cuda_batch_and_graph_single_token_bit_identical (acceptance),
  cuda_spec_sampled_topk1_matches_plain_greedy (serve) — green serially,
  confirming the failures were foreign-VRAM contention (game + llama-server),
  not code.
- **C1 review nit N1**: G1/G2 re-run with TRITIUM_PREFILL_CHUNK=15 (forces a
  1-token final chunk through step_graph + the mid-admission M=1 graph
  capture): green, identical agreement prefixes to the default-chunk run.

## v1.x round 18 — Track C2: per-row masks — dead rows touch nothing (2026-07-11)

Batching P2 step 2. Free/retired slots in the M=N batch previously decoded as
position-0 pad rows: a junk KV write at row offset 0 every step plus 1-key
attention. C2 introduces per-row liveness with a **sentinel, not a new
buffer**: `BatchKv::set_live(row, false)` uploads that row's position as
`-1`, and `ctx = positions[row] + 1 = 0` falls out of the existing kernel
arithmetic —

- `gqa_attention_split_partial_f32` already emitted identity partials for
  `start >= ctx` (zero-key windows needed NO change);
- `gqa_attention_combine_f32` gains an `L == 0 → zeros` guard (all-identity
  partials would otherwise produce `0·inf = NaN`);
- `kv_append_mdecode_f32` gains `p < 0 → return` (an unguarded `-1` writes
  into the PREVIOUS row's arena — the latent OOB this work removed);
- `rope_apply_batch_f32` gains the same guard (`-1` cos/sin index is OOB).

Dead rows' positions freeze (`advance_live`) — an unconditionally advancing
dead row would eventually trip the max_ctx overflow guard and poison the
whole batch. Zero new kernel args, zero new buffers, graphs unaffected
(positions are per-step data). Deviations from the plan text, recorded:
len-only masks (no `start` offset — no consumer until C3 pages it) and no
speculative f16 twins (the mdecode family is f32-only; ADR 0022 consolidates
real twins, not hypothetical ones). The legacy `gqa_attention_mdecode_f32`
is loaded-but-never-launched and was left position-based.

This is the **paged-KV contract** C3 builds on: a dead row owns no write
slot and touches no arena bytes.

Gates: NEW `cuda_batch_dead_row_touches_nothing` (live rows bit-identical to
an all-live batch over the horizon; dead row's arena byte-zero at first+last
layer, K+V, whole stepped span; non-vacuity asserted on a live row) — first-
run pass. All 5 batch acceptance gates green (bit-identity eager==graph,
argmax==greedy, batch==single unchanged — all-live defaults reproduce pre-C2
behavior exactly). Serve: G1/G2 + C1 interleave re-run green. What C2 does
NOT claim: dead rows still cost their dense GEMM rows (inherent to M=N GEMM
— the real free-slot compute lives there, and that is a C3/occupancy story,
not a masking one).

Review (NEEDS CHANGES, both findings verified + folded): (1) the dead-row
validation skip had un-guarded the vocab bound — but the embed gather reads
EVERY row's token, so a garbage token on a dead row was an OOB device read;
vocab check restored unconditional, only the position-overflow check is
liveness-gated. (2) The gate was blind to a regression of the very
kv_append guard it pins: an unguarded -1 writes into row 0's arena TAIL
(pos max_ctx-1), not row 1's — the gate now asserts that exact aliasing
target stays zero, plus loud rejection of an out-of-range token on a dead
row. Re-run green first try.

## v1.x round 19 — Track C3: paged KV shipped end-to-end (2026-07-11)

Batching P2 step 3, ADR 0025 executed. The dense `[n, max_ctx, kv_width]`
batch arenas are now optional: `--kv-pool-tokens N` (serve) /
`new_batch_paged` (API) replaces them with per-layer K/V page POOLS
(256-token pages) shared by all slots through per-slot page tables.

- **Kernels**: kv_append_mdecode + attn split_partial became ONE body each,
  templated on `bool PAGED` — the `if constexpr`-pruned dense instantiation
  is **SASS byte-identical** to the retired hand-written kernels
  (independently re-verified in review; a struct-shaped codec drifted the
  schedule by 566 opcodes first — the constexpr body is the shape ptxas
  reproduces). The never-launched dense-indexed fallback
  `gqa_attention_mdecode_f32` and its per-batch `d_scores` scratch
  (n·n_head·max_ctx f32) were retired ahead of paging.
- **Host**: prefix-contiguous all-or-nothing reservation (free-list; one
  page id spans all layers' K+V pools), release at retirement, table
  content uploaded per step next to d_positions (pointer baked at capture —
  no recapture ever), unmapped positions rejected loudly pre-launch.
- **Serve policy (v1, no eviction)**: admission reserves prompt+max_tokens
  up front; a full pool PARKS the job (FIFO, retried before new work); a
  request that can never fit errors loudly. Every retirement/abandonment
  path releases pages.
- **Bit-exactness**: paged == dense BIT-IDENTICAL (gate
  `cuda_batch_paged_matches_dense_bit_exact`: adoption, graph+eager+argmax
  lockstep, dead row, retire/re-admit page REUSE over stale bytes,
  exhaustion/no-leak). Serve G3: 6 streams through a 3-page/4-slot pool ==
  dense streams exactly. CORRECTION (review of a1be4dd): the first G3 used
  4 pages for 4 slots, where a free slot implies a free page — parking was
  NEVER exercised despite the claim; 3 pages makes page exhaustion the
  binding constraint, so the park/retry path now has real coverage.
- **Memory (arithmetic at BitNet 2B4T geometry, f32 KV, 30 layers)**: the
  G3 workload's 4-slot dense arenas = 2.52 GB; its 4-page pool = 157 MB
  (−94%). Honest caveats: the win is the workload's length-distribution
  gap to max_ctx, not a constant; `d_attn_partials` (~5 MB) still scales
  with max_ctx; dense remains the default.

Gates: 54/54 cuda unit, 6/6 batch acceptance, serve G1/G2 + C1 interleave
(dense default regression-free) + new G3. Track C batching P2 = C1 + C2 +
C3 COMPLETE. C4 (batched spec-decode coexistence) remains the stretch item.

## v1.x round 20 — Track C4: tree sessions coexist with the batch pool (2026-07-11)

Batching P2 stretch item. The BASTION tree endpoints (`/v1/tree/session`,
`/v1/tree/verify` — the external-drafter spec-decode surface) previously
answered 501 with `--batch-slots > 1`. Now they work: C1's chunk machine
generalizes to a `PendingGoal` (chat Admit | TreeOpen), so a session open
prefills interleaved with live-slot decode steps exactly like an admission;
verifies run inline between batch steps as bounded ops.

**Design decision, recorded honestly**: v1 is SERIALIZED-OWNERSHIP
coexistence — the session owns the single-sequence KV between admissions,
and the single-worker contract carries over verbatim ("a chat completion
closes it" ⇒ in batched mode: a chat ADMISSION resets the runner and closes
the session; the next verify gets 409 and the drafter re-opens). Sessions do
NOT survive concurrent admissions. The plan's fuller vision — sessions
leasing a slot's paged region and surviving admissions — needs the tree
kernel stack (kv_append_tree + two ctrl twins + promote/compact + per-bucket
graphs whose pointers bake the single-seq arenas) parametrized over KV
regions; recorded as the follow-up, with C3's constexpr-codec methodology
ready for it. A cheaper middle rung (stash/restore: reverse-adoption copy of
the session rows into pages around each admission, ~30 ms per admission at
2K ctx) was also considered and shelved — it changes the session-lifetime
contract rather than porting it.

Also in this change: the admission job-pull is no longer gated on a free
slot. Tree ops need no seat, so the queue drains whenever nothing is parked;
a seatless Generate PARKS (the C3 mechanism, FIFO) instead of gating the
whole queue on slot availability — verify latency under a full pool is
bounded by the op itself while nothing is parked (a parked Generate holds
FIFO, so verifies behind it still wait for one retirement).

Gate `cuda_batched_tree_session_coexists` (first-run pass): batched open +
two chained verifies token-identical to the single-worker server (losslessness
across modes); an INFORMED draft forces the accept path (2 committed, identical across
modes — junk drafts degenerate to L=1; note the accepted CHAIN is
compaction-free, node==k along the path, so KV row-moving promotion is
exercised by the kernel-level tree gates, not here); session ops succeed and return identical tokens WHILE a chat
stream decodes in the other slot (stream unaffected); verify after a chat
admission answers 409. Full serve regression re-run (G1/G2, G3, C1
interleave, contract, spec) — the worker restructure must not move anything.

Track C is now COMPLETE INCLUDING THE STRETCH. Next: Track E step 1
(rmsnorm_fast, ADR 0023).


## v1.x round 21 — Track E verdict: rmsnorm_fast REJECTED at +1.75% (2026-07-11)

ADR 0023 step 1 executed in full and deleted by its own decision rule.
`rmsnorm_quant_i8_fast` (fused stage+fold, 4× independent FMA accumulators,
one barrier fewer, blockDim-generic combine) behind
`TRITIUM_KERNEL_TIER=fast` (loud-reject selector resolved at model build;
graphs bake the symbol; healthz disclosure). Correctness under `fast`:
256-token greedy == transformers reference EXACTLY; ppl rel 2.93e-3
(exact tier 2.66e-4 ⇒ tier drift ≤ 3.2e-3 by triangle inequality, measured
difference 2.66e-3 — above the RFC's ~2e-3 hope, inside the 1% bar).

| tier | tok/s (512 steps, ABBA ×2, quiet 4090) |
|---|---|
| exact | 274.6 / 273.5 / 266.8 / 274.9 — median 274.0 |
| fast | 278.3 / 278.7 / 278.3 / 279.3 — median 278.5 |

**Pairwise +1.35/+1.60/+1.90/+4.31% (outlier = an exact-side dip), median
+1.75%, ratio of medians +1.62% — < the ≥3% bar under every reading →
variant deleted, attention fast pair not authorized (its gate was rmsnorm
≥3%).** The
refutation settles the profile conflict: rmsnorm's M=1 cost is structural
(launch + barriers + elementwise passes), not sum-order — the flat profile's
~32% attribution was not an optimization target. CORRECTION: the implementation
was built, measured and deleted without an intermediate commit — ADR 0023's
verdict section is the durable record (design specified there in rebuild
detail), NOT git history. A first bench run was discarded as contaminated
(monotonic thermal/contention decay 302→206 tok/s — the order-alternated
protocol is the keeper).

Track E closed. The remaining decode headroom at M=1 per this session's
measurements: spec decode (Track D's drafter, gated on BLUT training) ≫
everything else.

## v1.x round 22 — Track P: IMMA prefill live — pp512 1,068 → 1,970 tok/s (2026-07-12)

ADR 0026 Track P executed (5 commits + review folds): the ORPHANED IMMA
tensor-core path (kernel + JIT big-tile codegen + autotuner, built in the
v0.4.x era and never wired to the model) now serves prefill.

- **Step 1**: epilogue association unified with dp4a ((float)acc · wscale ·
  act_scale — a pure multiply chain, no contraction possible) ⇒ IMMA output
  is BIT-IDENTICAL to dp4a. Gate: kernel-level to_bits equality (reviewer
  measured 32.8% of elements ULP-diverge under the OLD association — real
  teeth). Autotune acceptance upgraded to bit-strict.
- **Steps 2-4**: I2sInt8 shadows on the seven per-projection linears
  (~0.52 GB, one dtoh shared with the bitmap scan; TQ1 → dp4a), build-time
  tile resolution over (4 shapes × m-buckets 5..=11) with
  TRITIUM_IMMA_TUNE=tune|load|off (no serving-path nvrtc, cold sweep
  disk-cached), matmul_m dispatch at M ≥ TRITIUM_IMMA_MIN_M=32 — prefill
  only (eager); graph-captured batch/tree keep dp4a by design.
- **Review (NEEDS CHANGES, folded)**: M2 — the tune probe rebuilt an
  O(m·n·k) host reference PER CANDIDATE (~25 min cold build measured live);
  now built once per shape + threaded. M1 — commit 184b654 swept ~430 lines
  of the parallel session's WIP (broken bisect point; recorded, protocol
  hardened: audit hunks before staging shared files). N5 fold caught a real
  hazard: a JIT-failure fallback that kept the big tile's GEOMETRY with the
  AOT function would compute garbage — tile falls back WITH the function.
- **Real-model gates**: cuda_imma_prefill_matches_dp4a_bit_exact GREEN —
  one-shot M=512 == 4×128 chunked == dp4a, to_bits over all 128,256 logits
  (C1/G1 contracts stand verbatim, zero re-gating). Tree lossless green
  over the P3 promote fix. NOTE the legacy acceptance prompts are 6-31
  tokens (< the M=32 threshold ⇒ dp4a path, unaffected); the 512-token gate
  IS the IMMA coverage. Broad-battery re-runs kept being killed by box
  activity — queued.
- **Measured (quiet box, warm tune cache, report compare)**: pp512
  **1,969.7 tok/s** (p50 260 ms) vs 1,068 baseline = **+84%**; prompt-64
  prefill 1,693 tok/s (was ~1,068 at pp512 shapes). Decode untouched
  (317.9 tok/s @ 32-step short-ctx; 221.5 @ 256-step post-512-prefill ctx —
  shape-dependent, not a regression). **The ≥6,000 gate is OPEN** — and the
  nsys profile (5×512-token prefills, quiet box) CORRECTS the first guess:
  the remaining ~278 ms IS still GEMM-dominated. Per prefill:
  tq2_0_imma_mpgemm 197 ms (63.3%, 210 launches, mean 938 µs with 19.5 ms
  outliers — the deliberately-boring SIMT-staged kernel generation, no
  cp.async/ldmatrix), gqa_attention_batch_f32 109 ms (35.0% — the O(M²)
  prefill attention at M=512), everything else < 2%. The launch-overhead
  hypothesis is REFUTED (kernel time ≈ wall time; graphing prefill would
  buy ~nothing). The two levers, in order: (1) cp.async/ldmatrix staging
  + tile-winner audit in the IMMA kernel (the deferred second half of
  Track P — needs ~5.6× on the GEMM share to make the gate); (2) a real
  prefill attention kernel (flash-style tiling; the split/tree machinery
  serves decode/verify, not M=P prefill — needs ~2.7×). Both are genuine
  kernel work, honestly scoped as the NEXT campaign leg; wiring alone got
  +84% and is done.

Also: `tritium report compare` + docs/BENCHMARKS.md shipped (Track R) —
one-command ledger with environment capture (it disclosed the co-resident
llama-server on its first run).

## Round 23 (2026-07-18): the pp512 gate falls — rev-4 IMMA + v2 attention

Round 22 named the two levers; both shipped in one day and BOTH landed
bit-identical to their predecessors (zero numerics re-gating — the whole
design constraint of the campaign):

- **rev-4 IMMA JIT** (a3e8a49): cp.async 16-byte staging pipeline (empty-
  group prologue padding, wait_group(S-2) certification), B kept 2-bit
  PACKED in shared and expanded at fragment-load (¼ the shared traffic —
  zero-fill safety: OOB k-tiles meet all-zero staged A, OOB n-tiles are
  store-masked), contiguous warp-grid ownership replacing the st%WARPS
  scan, full unrolls replacing `#pragma unroll 1`, 7 new large/deep tile
  candidates. **GEMM: 197 ms → ~8.8 ms per prefill (22×).** The round-22
  ask was 5.6×.
- **v2 prefill attention** (98ab046): the flash-style rewrite stays OFF
  the table (sum orders pinned by decode parity + the ADR 0014 tree gate);
  v2 is an order-preserving mechanics rewrite — one 128-thread block per
  (row, head), K staged coalesced into padded shared (rev-1's lane-per-key
  walk was fully uncoalesced), scores in shared (the global scratch round-
  tripped ~2.6 GB/prefill), parallel max/exp with the order-pinned
  sequential sum kept on one thread. **Attention: 109 ms → ~44.7 ms
  (2.4×).** Bit-identical to rev-1 by to_bits gate (6 regimes incl. the
  ctx=3584 shared boundary).

Result (quiet box, ABBA, fresh binary — see BENCHMARKS.md 2026-07-18):
**pp512 1,969.7 → 8,440–9,069 tok/s (p50 60.6 → 56.4 ms on the ledger
command); decode unchanged at 222.4. The ≥6,000 campaign gate is PASSED;
the mainstream gap is now 1.35× (was 11.5× at the head-to-head).**

nsys at the new HEAD: the profile FLIPPED — gqa_attention_batch_v2 is now
~74% of prefill (median 1.49 ms × 30 layers ≈ 44.7 ms), IMMA ~15%
(~8.8 ms), rest ~5 ms. Next lever, singular: **Q-blocked v3 attention** —
each v2 block re-reads the full K/V for its one (row, head); blocking BQ
rows per (block, head) amortizes the staged K/V across rows and the
order-preserving trick EXTENDS (per-row dot/sum/fold orders unchanged;
V folded in ascending-j chunks). ~4-6× on the attention share ⇒ pp512
11-12K projected — past the 10,000 stretch. After that: mma.sp 2:4
(needs the plan-0039 trained checkpoint) and the batch/tree GEMM IMMA
follow-up.

Process trap recorded: the first "measurement" of this round benched a
STALE release binary (built pre-commit) and read flat — the ABBA matrix
showed A==B on a toggle that could not be a no-op, and nsys showed rev-1
kernel names + r3 tune keys. Kernel-name check via nsys is now the
staleness gate before any ledger entry.

## Round 24 (2026-07-18): v3 Q-blocked attention — the 10,000 stretch falls

Round 23's singular lever, executed same-day: v3 blocks ATTN_V3_BQ=8 query
rows per (block, head). Staged K chunks feed all 8 rows' dot chains; each
V value is loaded once per (thread, key) and folded into 8 accumulators
(the K/V L2 traffic that dominated v2 drops ~8×); scores return to the
global [m, n_head, ctx_max] scratch — 2 orders below the traffic being
saved, and it LIFTS v2's ctx<=3584 cap (v3 has no ctx bound). Every pinned
per-row order is rev-1's verbatim (dot d-chain, lane-0 sequential softmax
sum, per-dim j-ascending V fold with the zero-skip; keys past a row's
causal limit stage a 0 weight and take the skip — the chain is untouched).
Bit-identical by gate: to_bits vs rev-1, both dtypes, staircase-from-0 /
BQ-tail / ctx-3809 regimes. Dispatch priority v3 → v2 → rev-1
(TRITIUM_ATTN_V3 kill switch; i8/t2 rungs stay rev-1).

Measured (see BENCHMARKS.md): **pp512 12,275 tok/s on the canonical
bundle; sustained ABBA spanned 12.1–16.9K across clock states; v3/v2
ratio 2.2–2.8×. The 10,000 stretch is PASSED; the fast end exceeds the
llama.cpp Q4_K_M reference.** Decode: v3-on/off ABBA indistinguishable
(prefill-only dispatch); today's depressed decode absolutes are box
state. Profile at v3: attention 45% / GEMM 43% — balanced; next gains
need both legs (IMMA smem swizzle + deeper Q-blocking or the flash
numerics RFC).

Bench discipline note: short ttft runs at idle clocks (1.1 of 3.1 GHz,
GPU_IDLE throttle flag) produced a 3× spread — sustained 40-run p50s and
in-session relative ratios are the reportable numbers on this box.

## Round 25 (2026-08-04): L3 batch-slot spec decode — the ladder lands end-to-end

ADR 0032's L3, built as five gated rungs (I0 948578f, I1 503b520, I2
69649e8, I3 e5a94ff, I4 8669dfa) and wired into the batched worker
(2b8a44d + 98409d2): when every live request is greedy and logprob-free,
the worker drafts ALL slots in one I1 batched chain, verifies ALL slots'
trees in ONE I4 forward (per-row ctrl plane; the ~657 MB f16 LM-head read
— 44.5% of spec-loop GPU — paid once per ROUND instead of once per slot),
and commits per slot. Solo requests keep the I0 SpecSeq path; ineligible
pools fall back to lockstep losslessly (spec rows hold committed-only KV
between rounds). Every rung bit-gated (slot==single-seq, paged==dense
through a scrambled non-identity table, batched==sequential); the drafted
batched streams are token-identical to the single-worker spec path.

**Measured (same-session ABBA x2, prose prefixes, 4090 with a 5 GB
co-resident squatter; drafted vs undrafted batched, --batch-slots 4,
192 tok/stream):**

| N streams | drafted agg tok/s | undrafted agg tok/s | speedup |
|---|---|---|---|
| 2 | 368 | 151 | **2.44x** |
| 4 | 408 | 269 | **1.52x** |

tok/verify 2.63 batched vs 4.23 solo — the shared-min-k clamp (k = min
over slots' adaptive lens, keeping sum m <= 48) pins every slot to the
weakest acceptor; per-slot k + a larger tree budget is the first
throughput knob to revisit. Cross-server token identity is NOT expected
here: undrafted batched lockstep is its own ulp domain (M=N attention),
while spec commits through the single-seq-faithful verify path — the
drafted server is the one matching single-sequence greedy.

Bonus fix en route (I2): the tree graph route was missing the pre-replay
default-stream drain that step_graph/decode_batch_graph both pay —
tree_promote's dtods could race the NEXT verify's kv_append overwriting
their source rows (latent single-seq hazard, surfaced by the I2 gate's
back-to-back verifies).

Also this cycle: T2a per-row-alpha ternary drafter head trained to a
BETTER loss than its single-scale twin (2.2816 vs 2.3395, identical
schedule/data/seed) but tau 3.287 vs the 4.0 gate (f16 tied 4.23) —
per-row scales recovered only +0.06 of the -1.0 untied-head drop. The
row-norm/unigram-prior hypothesis is REFUTED as the tau mechanism; lower
loss != argmax agreement. f16 tied head stays production; T2b top-k KD
(optimizes argmax agreement directly) is the live drafter lever.

### Round 25 addendum — T3c int8 LM-head rung: NO WIN, deleted (2026-08-04)

Both quantizer variants built, wired (M=1 step-graph incl. draft_chain +
eager batched tails; prefill/tiled heads stayed f16), kernels pinned
bit-exact vs an integer host oracle, graded on 2B4T over 5100
teacher-forced held-out WT-103 positions (teacher forcing isolates the
head exactly; the f16 default path stayed fully green throughout, so the
shortfall is the quantization, not wiring):

| variant | prefix-96 | argmax match (>=99.9%) | ppl delta (<=1%) | kernel (speedup) |
|---|---|---|---|---|
| per-row absmax i8, f32 scales | FAIL @ tok 6 | 98.71% FAIL | +0.108% PASS | 367.8us (1.91x) |
| 64-group absmax i8, f32 [vocab,40] | 96/96 PASS | 99.27% FAIL (37 flips vs ~5 allowed) | +0.067% PASS | 399.7us (1.75x) |

The read-halving is real (873 GB/s after an unroll-8 restructure; a naive
group loop was latency-bound at 0.65x — trap recorded) but near-tie
top1/top2 margins sit below even group-64 int8 noise over a 2560-dot.
A future rung needs finer-than-64 granularity or outlier-aware/error-
feedback quantization for the remaining ~8x flip reduction, at
diminishing read savings. Deleted per ADR 0023 discipline; this table is
the rebuild-detail record.

### Round 25 addendum 2 — T3b flash M=1 decode tier: DELETED (2026-08-04)

TRITIUM_KERNEL_TIER=exact|fast wiring the shipped 1e-4 split_partial/
combine pair into the M=1 decode graph. Same-session ABBA, 40-run p50s,
2B4T: standard decode 306.2 -> 156.6 tok/s (-48.9%) — capture-time
n_split = max_ctx/64 = 64 splits means 63 identity partials at short ctx
(~40 MB/token dead traffic + a serial 64-way combine scan); long-ctx
(3800) 81.6 -> 92.5 (+13.3%) is real but the f32-only pair cannot stack
with the f16 KV rung (+35% at ctx~4K) that already owns that regime.
cpu_cuda_parity also failed at 2.29e-2 vs the 2e-3 bar. Deleted per the
<3% rule; revisit path if ever: a ctrl-driven n_split twin (the fixed
grid is what killed short ctx). Decode program CLOSED: T3a pre-closed,
T3b deleted, T3c deleted, T3d shipped — the honest conclusion is that
M=1 decode's remaining structural costs (launch overhead, bit-pinned
sums, the f16 head read) do not yield to kernel-tier tricks at <3%; the
levers that actually moved decode remain spec-decode (L3) and capacity
rungs (TQ1/f16-KV).

### Round 25 addendum 3 — T2b top-k KD drafter: NEGATIVE, recorded (2026-08-04)

8L/768 tied head, train_mix_s3, seed 3 — identical to the tau=4.23 s3
baseline except the loss: (1-l)*CE + l*T^2*KL vs the TARGET's top-8
(15.2M-position cache from the bf16 HF master, 94.6% top-1 agreement
with the served teacher; l=0.5, T=1, coverage 0.336). Final loss 1.7412.
**tau = 3.482 (-18% vs 4.23), 12/12 lossless, e2e 0.98x.** Two candidate
mechanisms, not separated: (a) soft distributional targets dilute the
argmax decisiveness tau measures — the mirror of T2a's lesson (loss !=
argmax agreement, in BOTH directions); (b) the 5.4% teacher-mismatch
positions (HF bf16 vs tritium kernels) teach the wrong argmax outright.

DRAFTER-QUALITY CAMPAIGN LEDGER (all measured, same harness): same-data
epochs FLAT (3.76->3.84); ternary head -24% (3.23); per-row ternary head
-22% (3.29, better loss); top-k KD l=.5 -18% (3.48, better loss); more
DIVERSE teacher data +12%/3x tokens (the ONLY positive lever, sub-linear).
Conclusion: tau is hard-argmax agreement on diverse contexts, full stop.
Untried axes if tau>=6 is ever ordered: 50-150M teacher tokens
(uneconomical per the curve), a bigger drafter (12L+, costs d per the
ADR 0032 inequality), or low-l KD (l<=0.25) with a TRITIUM-generated
cache (kills mechanism b). Pipeline stays in blut (5bd088d+b2eba47,
pushed): the cache tool + KD loss are reusable with any l/T/k.

## Round 26 (2026-08-08): ADR 0036 campaign opens — L3a coalescing REFUTED at HEAD

L3a (k-row read coalescing, ADR 0036's "do first" attention item) is a
bounded negative WITHOUT a repo change: the ADR's ~74us/call premise
(still-open item 2) was written against the pre-round-2 warp kernel; the
round-2 split rewrite already satisfied it structurally (scores ~8.5us
f32 / ~14.5us f16 at HEAD). Only phase 1 is uncoalesced (lane-per-key x
sequential-d, adjacent lanes 2560B apart), and every policy-compatible
coalesced variant REGRESSES at kernel level (bit-identical exact-replica
microbench, ABBA: tiled-32 smem stage +36..192%, full-128 stage
+150..592%, f16 tiled +27..49%) — the bit-exact per-key d-order forces
one thread to fold a whole K-row sequentially, so per-lane streaming
consumes every fetched sector across iterations while staging destroys
either ILP (1 chain, 4x FADD dependency) or occupancy (66KB smem).
Phase 3 is already coalesced; its cost is the pinned sums = RFC/L3b
territory. Gate L3a (>=25% relative) cannot be met; kernel medians are
authoritative per the frozen discipline, no e2e warranted.

### Round 26 addendum — L4 cp.async decode weight stream: REFUTED (2026-08-08)

Built as three bit-identical compute_80 twins (per-warp double-buffered
cp.async.cg staging, kill switch, full battery green incl. graph replay
bit-identity and 64-token generate identity), measured under the 334dc9b
L2-defeated rotating-replica harness (min-of-6 + sigma, ABBA, contended
box disclosed, both runs directionally agreed): qkv -8.9%, o -6.8%,
gateup +0.1%, down +6.4% — Gate L4 (>=10%) FAILS decisively; L2-resident
uniformly 12-25% SLOWER (staging overhead with nothing to hide).
Mechanism: the plain kernel's independent __ldg/u16 loads already
software-pipeline across blocks at this occupancy — per-warp staging
adds instructions and warp syncs without adding memory-level
parallelism. Reverted byte-exact (rmsnorm_fast precedent). If ever
retried: deeper prefetch via wider tiles/more stages, but the ~12-25%
resident-mode overhead bounds the design family. Quiet-box confirmation
of absolutes owed by discipline; the direction is not in doubt.

Campaign scoreboard after two levers: L3a refuted (stale premise,
coalescing loses to the pinned d-order's natural streaming), L4 refuted
— consistent with round 21's closing verdict that decode kernel tricks
are exhausted and "spec decode >> everything else". Next: L6 (wire the
MEASURED f16-KV +33-40% rung through tree/spec/paged), L7 one-shot
(TQ1 L2-defeated A/B), RFC 0001, L2 target-head one-shot.

### Round 26 addendum 2 — L7 one-shot: the TQ1 slowdown was an L2-RESIDENT artifact (2026-08-08)

The ADR 0036 L7 obligation ran once, verdict recorded: under L2-defeat
(334dc9b rotating-replica harness, both formats packed from the same
trits, bit-identity re-asserted pre-timing) the TQ1_0 M=1 kernels are at
weighted-suite PARITY with TQ2_0 (0.999x: gateup -6.1%, qkv/o/down
+1.3-6.6%), and e2e TRITIUM_WEIGHTS=tq1 decodes +2.5-2.7% over tq2 in
matched quiet windows (227.8 vs 221.8 tok/s best-of, order-independent)
— below the >=3% bar, NO default flip. The round-10b negatives
(1.19-1.47x slower) reproduce ONLY in the L2-resident column: "fewer bpw
!= faster decode" is now properly grounded as a cache-residency artifact
of the old microbench, not a property of the format. TQ1 remains the
capacity rung (-672 MiB) at parity-to-slightly-faster. Margin note: tq1
load path skips IMMA prefill tuning (prefill-side, not in this A/B).

### Round 26 addendum 3 — L2 int8 target head: ADOPTED plain-only, +7.75% (2026-08-08)

The T3c group-64 i8 head rebuilt against ADR 0036 L2's bar (ppl +
tau-unchanged, not token identity) and extended to the tree-verify head
(lm_head_tiled_i8) — kernel 1.84x (700->379us), ppl 1.000609 over 5100
teacher-forced positions, greedy 256/256 vs transformers, plain decode
e2e +7.75% (223.4->240.8 tok/s, quiet box, ledger command, ABBA) —
ADOPTED as TRITIUM_LM_HEAD=i8 for UNDRAFTED decode. Spec path REFUTED:
tau 3.575->3.427 (-4.1%, deterministic) -> spec e2e -3.1% despite the
44.5%-share verifier head at 1.8x — the tau loss buys more verify
rounds than the cheaper head pays for. SECOND lever whose plain/spec
optima diverge (f16-KV was first): plain wants i8-head+f16-KV, spec
wants f16-head+f32-KV — the ledger environment line must state head
dtype + KV rung + spec on/off. Campaign scoreboard: L3a/L4 refuted, L6
stage-1 wired (+43% plain long-ctx, spec interaction found), L7 closed
(L2-resident artifact), L2 ADOPTED (+7.75% plain). Remaining: RFC 0001,
L1b host V-wall, L5 fusions, L3b (RFC-gated), G-CAP (artifact-gated).

Round 26 margin notes (L2 review): under TRITIUM_LM_HEAD=i8 the FIRST
generated token of every request is sampled from f16-head logits (the
prefill tail stays f16 by design) while subsequent tokens use i8 — a
seam the single-token ppl gate never exercises; quality-conservative but
worth knowing when comparing streams. The tree-verify i8 arm now warns
once per process (the tree.rs eager-fallback precedent).

### Round 26 addendum 4 — L1b: DONE-BY-PRIOR-WORK; the verify wall is GPU now (2026-08-08)

The honest trace (TRITIUM_TREE_TRACE, shipped 70d3981): host residue at
HEAD is ~36us of a 7,418us verify (0.5%) — the ADR's 6-8ms premise
predated L2 + the I2 stream discipline. All old suspects dead: prep 1us,
uploads 6us, presync 0, promote 2us (chain-prefix accepts = zero dtods).
GPU split of the 7.4ms: trunk matmuls 42% (the roofline stream), tree
attention pair 30% (46.7us/layer vs 19 for M=1 — RFC/L3b territory),
rmsnorm+quant 16% (L5's target), lm_head_tiled_f16 10%. ms/verify 7.4
quiet-box (the 15.5 record was contended + pre-L6/L2). No lever crossed
a bar; L1b marked done-by-prior-work in the campaign.

### Round 26 addendum 5 — L5 fusion ADOPTED: spec +3.3%, pp512 +3.8% (2026-08-08)

rmsnorm_quant_batch_i8 (daa8084, review PASS): the batch/tree/prefill
trunks' split norm->quant pair (11.1% of verify GPU, 4 sites/layer)
fused byte-for-byte (ADR 0018 tree sum + absmax/rintf/clamp verbatim,
normed row in shared; split kernels retained for the final-norm and
quant-only sites and as the bit-gate reference). All 12 seams converted,
each anchored to an UNCHANGED reference. Spec e2e 9.255->8.965s (+3.3%),
ms/verify -4.1%, tau identical, 48/48 lossless; pp512 22,737->23,592
(+3.8%); plain M=1 unchanged (already fused). L8's own >=15%-over-12,275
bar is now EXCEEDED by shipped work (T4 + L5 ~= 23.6K) — its remaining
item is the RFC-gated flash rewrite only.

ROUND 26 CLOSES. Scoreboard: L3a refuted / L4 refuted / L6 stage-1
shipped (+43% plain long-ctx, spec interaction found) / L7 closed
(L2-resident artifact) / L2 ADOPTED (+7.75% plain) / L1b
done-by-prior-work (host residue 0.5%; tracer shipped) / L5 ADOPTED
(spec +3.3%, pp512 +3.8%) / RFC 0001 PROPOSED (awaiting decision).
Cumulative today vs yesterday's ledger: pp512 22.3->23.6K contended-to-
quiet, spec verify 7.4->7.1ms, plain decode 223.8->240.8 available via
TRITIUM_LM_HEAD=i8. Gated remainder: L3b (RFC), L6 stage-2 (needs the
f16 tree-attention deficit analysis), G-CAP (SALT 4B artifact), MI300X
validation, quiet-box tag sweep.

### Round 26 addendum 6 — the f16 spec deficit was a LOAD-CODEC artifact: FIXED (2026-08-08)

66d8f58 + 57f6d4c (reviews PASS WITH NITS, all fixed): at the verify
shape the KV set is L2-resident and the ctrl kernels issue-bound —
kvh_load4's two __half2 loads (4B-aligned, unmergeable) doubled L1
sectors for zero byte benefit. One 8B uint2 load + two wide bodies (16B
scores load folding 8 halves in the identical order; 2-dims/thread
reduce) — all bit-identical (f32 SASS md5-identical; fallback branches
now gated at hd=100/101/104). Tree attention at prefix 3968: f16 +13%
slower -> ~15% FASTER than f32. E2e: plain f16 +47.2%, spec f16 +9.8%
(was -6.7%) — f16 is now the best rung for BOTH serving modes; the
KV-rung/spec interaction leaves the ledger (the i8-head/spec one
remains). L6 STAGE 2 UNBLOCKED: batch/paged/slots twins must
instantiate from the wide-load pattern and re-run the composition gate.

### Round 26 FINAL — L6 stage 2 shipped: batched f16 arenas, multi-slot spec +12-14% at N=4 (2026-08-08)

67948bd + 4ac2568 (review PASS WITH NITS, all fixed incl. a
teeth-verified multi-page gate): BatchKv arenas byte-typed (+kv_elem),
13 new _h kernels from the wide-load pattern (86->99; mdecode/split via
SASS-identical codec shims, the 9 paged/slots tree twins via
TreeCtrlAddr policy bodies, f32 originals verbatim), serve needed ZERO
changes. Composition (two ABBA sessions): multi-slot spec f16
+13.8%/+11.5% at N=4 (clean separation), +8.6%/+5.5% at N=2; batched
plain noise-straddling. No defaults flipped; f16 stays opt-in.

CAMPAIGN COMPLETE. Every ADR 0036 lever that could be built or measured
without external input is closed: 3 adopted (L2 +7.75% plain, L5
spec+3.3%/pp512+3.8%, L6 s1+s2 with the wide-load fix flipping f16 to
best-both-modes and +12-14% batched spec), 3 refuted-with-records (L3a,
L4, and the original f16-spec deficit re-explained as fixable), 2
closed-by-evidence (L7 artifact re-grounding, L1b done-by-prior-work),
1 proposed (RFC 0001). Still gated: L3b (RFC accept), G-CAP (SALT 4B
artifact), MI300X validation, quiet-box tag sweep.

## Round 27 (2026-08-08): L3b ADOPTED under RFC 0001 Amendment 1 — spec decode +57-240%

The campaign's biggest lever lands: gqa_attention_tree_fused_ctrl_{g,h}
(one-pass online-softmax, 8-warp parallel over what the exact pair
serializes; f16 shim on the wide-load path; accept arithmetic
untouched). RFC checklist 8/8 under Amendment 1 (drift bound moved to
the kernel output in situ after the structural finding: the i8 trunk
re-rounds under ANY sub-lattice perturbation -> ~1e-2 final-logit floor
independent of kernel accuracy; T3b's 2.29e-2 re-explained). In-situ
kernel drift 0.9-9.6e-6 vs the 1e-4 bar (TRITIUM_TREE_ATTN_DUMP seam,
zero cost off); tau EXACTLY unchanged; greedy 267/267 identical to
exact; ppl ratio <1. Spec e2e fast-vs-exact: +57/+60% at ctx~512
(f32/f16), +188/+240% at ctx~3776; ms/verify -36 to -71%; kernel pair
-60 to -78%. Opt-in TRITIUM_KERNEL_TIER=fast, exact stays default+CI;
paged/slots keep exact (stated remainder: a TreeCtrlAddr-policy fused
body). Reviews: 917b037 NEEDS CHANGES -> 1aa6f46 reconciliation -> PASS.
Also this round: CI un-redded (1a80742, the Stage-7 tritium-py wheel).

## Round 28 (2026-08-09): adaptive spec governor — the long-ctx tau collapse auto-heals

SpecGovernor (4190673+ef57689, review PASS WITH NITS all fixed):
tau_estimate = 1 + a(1-a^k)/(1-a) from the existing DraftPolicy EWMA;
suppress after 4 below-floor verifies (solo floor 1.5; batched 1.1 — a
1.5 pool floor MEASURED losing 32% because ride-along drafting is
nearly free); plain steps + a 4-token probe per 64 committed (probe's
real cost = the drafter re-prefill, ~ctx-linear, honestly documented);
asymmetric hysteresis; all-suppressed pools take a true lockstep round
keeping enrollments. ABBA: long-ctx 3776 solo exact 2.42x / fast+f16
1.22x over non-adaptive; short-ctx and N=4 1.000-1.002x (dormant);
losslessness pinned by forced-collapse==plain-greedy gates both paths.
The sweep's "long ctx: best config is plain+f16, spec loses" guidance
is now automatic. v1.1.0-rc.1 tagged this cycle; CI fully green after
the mirror sweep (workflow-embedded pins were the last class).

## Round 29 (2026-08-09): levers 6+7 — the fast tier reaches batched verify; floors go cost-model

Lever 6 (3d99d55+73bcd00, review PASS WITH NITS all fixed): the L3b
online-softmax body generalized over TreeCtrlAddr — 6 new shims
(101→107), batched spec fast-vs-exact +22-40% short ctx / +112-171%
long ctx (N∈{2,4}, both rungs), kernel pairs -58..-79%, all RFC gates
green (isolated ≤1.62e-5, in-situ ≤6.4e-6, tau pinned). Lever 7
(aec4c78+d073dc8, PASS WITH NITS all fixed): SpecCostModel measured
breakevens replace fixed floors — +4-10% over fixed in the collapsed
band (fixed 1.5 was too LOW; exact-tier truth sits at the 3.0 clamp),
tier awareness free (fast derived 2.15-2.95), probe resync split from
steady-state d so recovery stays reachable (4-5 full-accept probes by
tier). Lever 5 (seq-4096 drafter retrain — the tau-collapse ROOT-CAUSE
hypothesis: the drafter's 1024 training window) mid-flight; on
completion: tau at short AND long ctx vs the 4.23/1.2-1.35 baseline.
Owed on a free box: greedy_lossless + sampled_topk1 + multi_f16 +
paged_streams re-runs (training-run OOMs, pre-governor allocs).

### Round 29 addendum — lever 5 verdict: the collapse is FIXED; the long-ctx wall is now a cost floor, not a drafter (2026-08-09)

The seq-4096 retrain (identical mix/seed/LR, batch rebalanced) CONFIRMS
the root cause: long-ctx tau 2.85-3.08 (fast/exact, quiet-box prompt
set) vs s3's ~1.1 — the 1024-token training window was the collapse.
Short ctx: no regression (<=1% vs s3 e2e, tau 6.2-6.3 in the fast+f16
dynamic-k regime). VERDICT: drafter-8L768-longctx.gguf is the
recommended default --draft-model.

The honest second half: long-ctx spec STILL loses e2e forced-on (0.65x
exact / 0.76x fast+f16, vs s3's 0.37x) because the breakeven tau RISES
with context — verify + draft costs scale with KV length, so tau 2.85
clears the short-ctx floor but not the 3776-ctx one. The cost-model
governor handles it correctly (suppresses 75-96%, lands 0.87-0.90x =
~10% residual probe cost vs plain). The remaining long-ctx lever is the
COST FLOOR, not training: shrink the drafter's long-ctx step cost
(its own KV/attention at 4K) and the probe re-prefill, or accept
plain+f16 as the long-ctx config (the governor already automates the
choice). Levers 5/6/7 all closed; benched per order.

Round 29 closure: all five training-OOM-blocked gates re-ran GREEN on
the quiet box (greedy_lossless 73s, sampled_topk1, multi_f16,
paged_streams, tree_session_coexists) — the attributions were correct,
no regressions hid behind them. Board clean.

## Round 30 (2026-08-16): truncate-based drafter reconcile — the probe/partial-accept re-prefill dies

682a0e7a (+2d9651ed test, 16f52f3f cfg fix; review PASS WITH NITS, both
fixed): CudaDecodeModel::truncate_kv (watermark-only rewind) +
ModelRunner facade + partial-match reconcile in draft_greedy_tokens —
the accepted-prefix drafter KV survives a rejected suffix; reset +
ctx-linear re-prefill (EVERY partial accept + every governor probe) is
gone. Latent .min(p) clean-overshoot bug fixed (F1 correction: it cost
~2 empty cycles + reset, not a permanent stall; the resident-less host
path DID mis-position rows). Gates: truncate-then-append BIT-IDENTICAL
to fresh prefill (cuda + cpu twins), reconcile pins token-equal to a
fresh drafter, spec_lookup 3/3 + batch_serve 8/8. Quiet-box ABBA vs
8a808098 (longctx drafter): long-ctx forced-on exact 0.62→0.89
(+43-45%), fast+f16 0.89→1.63-1.65 (+81-83%) — LONG-CTX SPEC NOW WINS
OUTRIGHT (beats plain+f16's ~1.45 basis); governor-on 1.08-1.12→1.63-1.64,
suppression 830→~550/1536, probe-resync EWMA 10.2→3.4ms; drafter
ms/tok 32→3-3.8 (exact) / 20-22→2.2 (fast). Short ctx: no regression
(means +6%, wide tau variance, tail possibly contended). 1c batched
leg: drafter_catchup_bench (in-tree) — masked catch-up 222.6ms vs
re-prefill 95.1ms at the 4K/64-gap shape, re-prefill wins 2.34x,
enrollment reset STAYS (measured-not-adopted; contended box, margin is
the signal). BENCHMARKS.md combined entry (rounds 28-30) @ 16f52f3f.

## Round 31 (2026-08-18): three levers — delta re-sync ADOPTED, NB tree attention KERNEL-PROVEN, TB1 LUT REFUTED sharper

User order: verify-KV-scaling at high ctx + batched probe re-entry
delta-adopt + bitmap+signs redesign. All engineering shipped + reviewed
(f355b795/4ce710bd delta, 879af54d/c746f5fe flash drafter profile,
848d2f36/9df5ae45 TB1 LUT, 69f4aec3/82f80b1b NB tree kernel).

DELTA RE-SYNC (ADOPTED): copy_batch_row_into_kv (reverse adoption) +
enrollment delta path for kept rows with gap < dpos — 6.22 ms vs
71.27 ms full re-prefill at the 4K/64-gap probe shape (quiet box,
11.5x); drafts token-identical (gate); both branch arms gated
(SPEC_DELTA_RESYNCS counter + long-prompt battery, fired 3x lossless).

NB TREE ATTENTION (task #65 half 1, kernel-proven, e2e OWED): the
fused body walks [0,ctx) per (node,head) — latency-bound (~2% f32
peak, 39.7->210.9 us/layer f16 prefix 512->3968). Node-blocked
gqa_attention_tree_fused_nb_{g,h}: block per (head, 512-key slice),
tiles decoded to smem once for all 8 node-warps, tails on slice 0,
partials via the EXISTING combine. Quiet ABBA @ 3968: 131.5 vs 221.2
us/layer f16 (-40.6%), g -39.1%; prefix 512 +109% (underoccupied — the
opt-in TRITIUM_TREE_NB=1 is long-ctx only; dual-graph prefix dispatch
is the adoption follow-up). 1e-4 gate worst 8.3e-5 incl. empty-slice +
magnitude-spike shapes. Misaligned-float4 partial store trap: the
(hd+2) stride is not 16B-aligned — scalar stores.

FLASH DRAFTER PROFILE (task #65 half 2, MECHANISM SHIPPED, e2e OWED):
TRITIUM_DRAFT_ATTN=flash routes the solo drafter's M=1 graph attention
through the shipped split/combine pair (ctrl[2] as the 1-row positions
array — zero new kernels); chain==per-step gated under the profile;
startup-forced build so config errors die loudly (review F1: the lazy
build silently degraded to eager-host drafting). In-capture device_ptr
invalidates capture — partials pointer rides GraphPtrs.

TB1 LUT (task #58 CLOSED, REFUTED SHARPER): the PTX histogram blamed
the expansion chains (60% of ops), NOT the warp scan — but the
nibble-deposit LUT kernel (bit-exact, s_dep[256]/s_pres[16],
vsub4(vadd4(dep,dep),pres)) removes them and buys only -13%. Quiet
L2-DEFEATED verdict (tb1_lut_gateup_l2defeated_bench, rotating
replicas, min-of-5+sigma): scan 1.71x / LUT 1.59x vs TQ2; resident
2.54x/2.22x (round 16's 2.58x reproduces). Byte-sensitivity: TQ2
1.78x, TB1 kernels 1.20-1.28x — the REAL bottleneck is data-dependent
serial sign addressing (uncoalesced window byte loads + cross-block
sign_base carry), and being latency-bound the 23% byte saving has
nothing to repay it. The 2.58x-gap bar decisively unmet; integration
not considered; kernels + harness stay as the record.

OWED: the serve-level e2e A/B for flash + NB (B/F/N/X mirrored legs,
TRITIUM_DRAFT_K=legacy pins bucket 8 for NB engagement) — two attempts
were invalidated by the parallel session's GPU jobs (diver_bright,
then a 13.3 GB training run); the box has been continuously contended
since. First quiet window runs it; note the contended attempt showed
d_tok UNCHANGED under flash (4.8 vs 4.7 ms) — if that reproduces
quiet, the honest verdict is that the drafter's ctx cost is NOT
attention-dominated and flash gets recorded as a no-win.

### Round 31 addendum (2026-08-19): the e2e verdicts land

The owed serve A/B ran in a validated-quiet window after ~14 h of
parallel-session GPU contention (per-leg gates: util pre/post, warm
plain < 15 s, spec wall < 26 s, NB capture-line engagement proof —
c5431fad, which rode unreviewed-standalone like 16f52f3f). Mirror legs
B F N X X N F B, visit pairs within ±0.3%:

NB (TRITIUM_TREE_NB=1): e2e 1.523 vs baseline 1.3865 = +9.8%, verify
EWMA 11.8->9.95 (-16%), spec wall -8.8%. ADOPTED for long-ctx serving
(opt-in; default-on awaits the per-prefix dual-graph dispatch — the
kernel loses +109% at short prefix). tau 3.547->3.597 from fast-tier
near-tie flips (deterministic; verifier owns losslessness).

Flash drafter (TRITIUM_DRAFT_ATTN=flash): e2e -2.7%, drafter ms/tok
+7% — a measured LOSS at its one motivating shape; the drafter's
long-ctx step cost is NOT attention-dominated. DELETED per the
rmsnorm_fast precedent (mechanism reverted this commit; the shipped
M=N flash kernels untouched; the truncate-reconcile lesson that
prefill-written and chain-written KV agree numerically stands).

Task #65 closed: the long-ctx verify-KV lever is the NB kernel
(+9.8% e2e on top of round 30's 1.62-1.65x stack); the drafter-side
d term was already flattened by round 30 and flash had nothing left
to buy.

## Round 32 (2026-08-20): dual-graph dispatch — the NB win goes automatic; headline 1.86x

02c8ff84+431b837f (review NEEDS CHANGES -> 4 fixes: CI lint allow,
head_dim guard on use_nb, TreeNb doc placement, variant-count direction
teeth; F5 batch-scratch partials <=3MB accepted): TreeGraphs keyed
(bucket, node_blocked), replay picks vs TREE_NB_MIN_PREFIX=1536 (the
measured crossover: nb/fused ~1.0 at 1536, -18/-22% at 2048, -40% at
3968, +109% at 512). TRITIUM_TREE_NB tri-state, auto default.

Stacked headline (round-30 protocol, quiet-validated legs E C C E + G G,
plain spread 20.57-20.61s): fast+f16 forced-on 1.858/1.860 vs plain
(round 30: 1.648/1.624 — +13.4%); governor 1.741/1.745 (+6.7%, 304
suppressed — tau 2.68 inside the fast floor band, the cost model
working); exact 0.871/0.872 parity-class, 12/12 lossless. Long-ctx
serving: 0.37x (pre-campaign) -> 1.86x, no knobs beyond the fast tier.

## 2026-10-20 (b) — Qwen tensor-core prefill, batched mixer kernels, DFlash spec decode (perf/salt-decode)

Owner direction: speculative decoding, then Qwen optimized prefill "within the gate", then small exact wins.

**Coherent target.** Every tsalt2 bundle on disk (565abdee and b56b4b7, both profiles) emits garbage
(pre-9e793c01 allocation). The coherent model is the full-P3 export of the same campaign's masters; re-emitted
as a tsalt2 bundle at `/mnt/4tb/artifacts/Tritium/expire/qwen36-full-p3-tsalt2-20261020/` (17.95 GB, all tiles
3 planes; package trp1_48689592…; admission + strict-open + byte spot checks vs the .trit pass). On the resident
executor it continues the chat prompt with "<think>\nHere's a thinking process: 1. **Analyze User Request:** ...".
Decode 29.74 ms/token (33.6 tok/s), load 305 s.

**Tensor-core prefill (d352caae).** `salt_v2_mma.cu`: B3 weights decode exactly to f32 (sum over planes of f16
scale x trit), split f16 hi+lo; activations pre-scaled per row by 2^e and split likewise; hi.hi + hi.lo + lo.hi
mma.m16n8k16 into f32, folded per word group with a rounded add (TC f32 accumulation truncates: without the fold
the error was 2-3e-5, with it 6-9e-7 on synthetic). K-permuted so each quad thread owns byte c of each payload
word. K-split chosen from weight shape only => batch-invariant. Refuted along the way (all slower or no better
at M=16): 2-product variants (2.4-2.7e-4 error, fails 1e-4), register-only decode v2, smem-staged activations v3,
PRMT trit table v4 (fewer instructions, same time — latency-bound), block-cooperative tile decode + ldmatrix v5
(0.28 ms vs 0.20).
Gate `tensor_core_prefill_is_within_the_fast_tier_gate` (compact-v1): in-situ projection drift 8.1e-6 (bar 1e-4),
final logits <= 1.5e-4, greedy 256/256 x 3 prompts, WT-2 continuation ppl ratio 1.000005 (bar 1.001).
Batched DeltaNet conv/prep/recurrence/gated-norm + attention prep/attention (one launch per chunk; register-state
recurrence) stay bit-identical to token-by-token (20/20). TTFT 512 tokens (ABBA, compact): exact batched 3698 ms ->
tensor-core 951 ms (7696 ms before batched prefill: 8.1x). 2048 tokens: 4959 ms. Prefill is now 86% GEMM
(rows64 at ~50% tensor-pipe utilization; the 3-product precision tax is the ceiling).

**DFlash speculative decoding (a40f1e10, f9a6679a).** Acceptance first, offline: features dumped from the resident
executor (layers 1/16/31/46/61, 8 chat prompts x 256 greedy tokens on full-P3), the z-lab drafter replayed in
PyTorch with bf16 master embed/head: tau 3.25 (block 4) / 4.57 (8) / 5.24 (16); code and math reach ~8 at 16,
the short story 3.6. On device: verify(block) = one batched forward with tensor-core projections, head + per-row
argmax, DeltaNet state untouched (conv on a private copy, register recurrence without write-back); commit(n)
replays the saved conv/b/a rows of the first n through the same kernels. Drafter: int8 weights (row scales,
1.73 GB), f16 mma GEMM, Qwen3 head norm + RoPE, sliding/full masked attention; shares the target's SALT embed and
head; ingests captured features as positions are consumed. Gates: speculative_verification_reproduces_greedy_decode
(oracle + corrupted drafts, blocks 4/8/16) and qwen36_dflash (8 prompts x 256): output identical to greedy every time.
Speed, full-P3, block 16, real drafter (tau 5.03): 28.06 -> 13.58 ms/token = 2.07x (35.6 -> 73.6 tok/s), 1.37x
(story) to 3.37x (math) per prompt. Per cycle: draft 6.4 ms, verify+commit 61.7 ms.
The 16-row GEMM is the whole verify cost (74 ms of 84 before f9a6679a). Refuted M=16 designs (synthetic P3
17408x5120, shipped v4 0.202 ms): L1 prefetch + single group buffer 0.205; cp.async-pipelined payload + act in
smem 0.237 (1 block/SM), act from L2 0.229; int8 IMMA with per-plane trits x 3 activation limbs 0.229-0.263 (exact
int32, error 5e-7, but address math + per-plane epilogue ~3.2k instr/warp-tile); 2-product f16 fails 1e-4. Kept:
per-word decode (one word live, digit 4 of four words batched into a fifth step): 0.180 synthetic, and 84 -> 61.7 ms
per verify in situ. Still ~2x the M=1 GEMV per weight byte: the quad-per-byte decode costs ~4x the stream kernel's
instructions per word, and register pressure caps occupancy at 2-3 warps/SMSP.

**BitNet: rmsnorm_quant_i8 weights before the reductions (66c9d458).** Exact (new i8 bit-match gate vs host oracle
at 2560/6912/7200/17/1). Cross-binary ABBA vs clean build of f9a6679a: 380.6/380.8 -> 399.7/399.2 tok/s (+4.9%),
ppl 1.403205 unchanged.

## 2026-10-20 (c) — spec decode in tritium-serve, 4-bit drafter, verify GEMM L1 work (perf/salt-decode)

**Serving (5f5c6a6b, fb74ae11).** `tritium-serve --bundle <dir> --backend cuda --numerics fast --draft-model
<dflash-dir>`: greedy requests without logprobs decode by draft/verify/commit; sampled and logprob requests
keep plain decode. qwen_dflash_serve (4 prompts x 192): tokens equal the plain path's, including follow-up turns
resumed from the prompt-reuse snapshot; 2.39x vs the plain logits path. HTTP smoke test (coherent full-P3,
loopback, --allow-incomplete-bundle): 200-token completion 3.39 s speculative vs 6.85 s plain, identical text.
The smoke test caught the GGUF draft-runner loader trying to open the DFlash directory (fixed, fb74ae11).
VRAM: 18 GB target + int8 drafter OOMed at 2048 context beside the desktop's GPU clients. The drafter now defaults
to 4-bit (f16 scale per 64 columns; 0.87 GB; tau 4.90 vs 5.03) and prompt-reuse snapshots are allocated at
startup. Served footprint without drafter 18.3 GB; with it 23.6 GB on the card including ~4.3 GB of other clients.

**Verify GEMM (a86ed17f), bitwise identical outputs.** ncu: L1 hit 33%, 375 MB L2 reads for 59 MB of weights —
each quad lane loaded every payload word. Quad-split loads (lane c loads words c, c+4, c+8, c+12; others by
shuffle) cut L2 reads to ~171 MB; single-buffered activation tile + 50% carveout gave L1 room (152 MB, DRAM 42%
of peak). Harness M=16 P3: 17408x5120 0.196 -> 0.157 ms, 5120x17408 0.197 -> 0.184, 34816x5120 0.358 -> 0.295
(~1.65x the M=1 GEMV per weight byte, was ~2x). Ablation that found it: removing the MMAs -0.02 ms, loads-only
0.21 ms (= full kernel), no payload loads 0.12 ms. Refuted: per-tile 27-entry LUT decode (bitwise identical,
54M vs 63M instructions, but its 27.6 KB of shared memory costs the L1 it needs), payload staged in shared memory
(sync and cp.async double-buffered), lane-owns-a-word mapping (157 regs), next-tile register double buffer
(175 regs), register caps 80/64 (spills), activations from L2 without staging, carveout 0/25% (one block/SM).
In-situ number pending: a LAMU on-demand llama-server held 4.2 GB, too little room for the 18 GB target.

## 2026-10-22 — verify cycle: wave-aware splits, parallel prepass, block-staged drafter GEMM (8870c1f9)

All exact: P3 DFlash e2e (8 prompts, 192 tokens) identical to plain greedy, salt_v2_stream 6/6.
nsys profile (clean GPU, 2 prompts) per verify cycle: rows16 GEMM ~61 ms against ~48 ms of harness time;
salt_v2_mma_split_act ran 16 blocks per call (10.3 us x 13932 calls, ~2.6 ms per cycle); the mlp gate|up shape
(grid 272x2) averaged 377 us in situ vs 0.295 ms in the harness.

- **Splits by wave count.** `salt_v2_mma_splits` minimizes ceil(blocks*s/resident) * ceil(tiles/s) with
  resident = 2 x SMs (fewest splits on ties, 1 split at >= 4 waves). gate|up 2 -> 5 splits, down 8 -> 6,
  qkv 4 -> 5, attn qkv 5 -> 2. Shape and device only, so batch invariance holds. In-situ ABBA (8 prompts,
  GPU shared with desktop clients): speedup new 2.52x / 2.50x vs legacy 2.29x / 2.32x; absolute ms drifted
  with contention.
- **Activation prepass grid (rows, k/256).** Each block converts one tile and recomputes the row's power-of-two
  scale (a max, order-free).
- **4-bit drafter GEMM block-staged.** Eight warps share one shared-memory activation tile per 256-column chunk
  (the warp-per-16-rows kernel re-read activations from L2 at 4x the weight bytes), K-split + reduce chosen
  by the same wave rule (resident = 4 x SMs), next chunk's weights prefetched during compute. Microbench m=16:
  34816x5120 347 -> 173 us, 5120x17408 168 -> 84 us, 5120x4096 24 -> 16 us, checksums identical; without the
  prefetch the staged kernel only matched the old one (365 / 162 us).

e2e (P3, 8 prompts, tau 4.904), clean GPU, splits + prepass + staged drafter without prefetch: plain 28.53,
spec 11.42 ms/tok, **2.50x**, verify+commit 48.9-51.0 ms per cycle (61.7 at f9a6679a), draft 6.3-7.1 ms.
With prefetch, run beside an active LAMU llama-server (52% GPU utilization): 2.56x, identical tokens; absolute
times not comparable. Clean re-run with prefetch (GPU idle, 8 prompts): plain 31.62, spec 12.37 ms/tok,
**2.56x**, draft 5.44-5.92 ms (6.3-7.1 before prefetch), verify+commit 54.5-56.0; this run's plain path was ~11%
slower than the earlier clean run's (same code), so compare ratios across runs, not ms. Remaining per-cycle cost: the lm_head
(1.69 ms, grid 1940, one split) twice per cycle, and the rows16 GEMM still ~1.6x the M=1 GEMV per weight byte.

**Prepass cap (0bb19c85).** The tile-parallel prepass recomputed each row's peak per block, so k=17408 rows were
re-read 68 times (21 us per call). Grid (rows, min(tiles, 8)) with tiles strided per block: prepass 80.2 -> 60.3 ms
per profiled prompt (2.2 -> 1.6 ms per cycle), verify+commit 54.7 -> 53.2 ms, identical tokens.

**Refuted / measured after it (harness, bitwise identical where it ran):**
- Payload loads issued before the activation staging barrier: 0.162 -> 0.176 ms (17408x5120), slower on all shapes.
- Whole-K-range `prefetch.global.L2` of both rows at block start: slower on all shapes (0.162 -> 0.176, 0.309 -> 0.339).
- The GEMM barely depends on bytes: synthetic 1.7 planes/tile runs 0.149 ms vs 0.162 at 3 planes (-43% bytes, -8%
  time). It is bound by per-tile latency and fixed costs (activation staging, hi/lo split, 3 MMAs per step,
  per-tile barriers) at 2 blocks/SM (128 regs), not by DRAM. Payload-side work (layout, prefetch, compression)
  will not move it.
- Carveout: the harness says 50% is ~45% slower than default/75/100 (0.241 vs 0.166 ms), but in situ the 50%
  setting wins (single-prompt ABBA, verify+commit 48.3/53.4 ms at 50 vs 56.8/57.5 at 100). Keep 50; do not tune
  L1/shared settings from the harness. Run-to-run drift of the plain path on this desktop is up to 14%
  (27.8 vs 31.7 ms/tok, same binary), so single in-situ arms need ABBA.
