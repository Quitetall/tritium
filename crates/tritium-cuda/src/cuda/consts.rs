//! Kernel entry-point symbols, launch-geometry constants and embedded PTX
//! for the CUDA backend (P2a split: move-only from `cuda/mod.rs`; every
//! symbol must match its `extern "C"` twin in the `.cu` sources).

/// Kernel entry point — must match the `extern "C"` symbol in the `.cu` file.
/// (cudarc 0.19 keys modules by the returned [`CudaModule`] handle, not by a
/// registered module name, so only the function symbol is needed.)
pub(super) const KERNEL_NAME: &str = "tq2_0_add_mpgemm";
/// The decode-oriented tiled add-only kernel (v0.30 WF-A): one warp per output,
/// one block per row with the activation row staged in shared memory.
pub(super) const KERNEL_NAME_TILED: &str = "tq2_0_add_mpgemm_tiled";
/// f32-accumulate tiled GEMM for the v0.3.2 graph (perf) path — f64 is 1/64-rate on the
/// 4090, the decode bottleneck. Not bit-exact; perplexity-gated.
pub(super) const KERNEL_NAME_TILED_F32: &str = "tq2_0_add_mpgemm_tiled_f32";
pub(super) const KERNEL_NAME_TILED_SCALED: &str = "tq2_0_add_mpgemm_tiled_scaled";
/// DP4A fused-scaled decode GEMMs (v1.x): consume PACKED INT8 activations (the
/// `_i8` quant kernels' output) read directly from global — no shared staging.
/// Exact int32 accumulate; bit-identical to the old f32 fold on this path.
pub(super) const KERNEL_NAME_TILED_I8_SCALED: &str = "tq2_0_add_mpgemm_tiled_i8_scaled";
pub(super) const KERNEL_NAME_TILED_I8_SCALED_RESIDUAL: &str =
    "tq2_0_add_mpgemm_tiled_i8_scaled_residual";
/// Sparse-aware f32-tiled kernel: same as `tiled_f32` but accepts a per-row
/// zero-block bitmap to skip all-zero 256-trit blocks.
pub(super) const KERNEL_NAME_TILED_F32_SPARSE: &str = "tq2_0_add_mpgemm_tiled_f32_sparse";
/// Sparse-aware fused-scaled i8 dp4a kernel: same as `tiled_i8_scaled` but
/// A2: TQ1_0-native decode GEMM twins (entropy-dense weights read natively).
pub(super) const KERNEL_NAME_TQ1_TILED_I8_SCALED: &str = "tq1_0_add_mpgemm_tiled_i8_scaled";
pub(super) const KERNEL_NAME_TQ1_TILED_I8_SCALED_RESIDUAL: &str =
    "tq1_0_add_mpgemm_tiled_i8_scaled_residual";
/// with bitmap skip for zero blocks.
pub(super) const KERNEL_NAME_TILED_I8_SCALED_SPARSE: &str =
    "tq2_0_add_mpgemm_tiled_i8_scaled_sparse";
/// SALT multi-plane accumulate (v0.4.0): sums `Σ_p scale_p·tmatmul(t_p)` over `T`
/// stacked TQ2_0 planes, reading each block's f16 scale. Matches
/// [`tritium_format::dequant_salt_row`] → fp32 matmul within 1e-4.
pub(super) const KERNEL_NAME_SALT: &str = "salt_mpgemm_tiled_f32";
/// The IMMA int8 tensor-core prefill kernel (v0.30 WF-A part 2): one warp per
/// 16×8 output tile, `mma.m16n8k32` int32 accumulate, ternary weights in the
/// [`TernaryFormat::I2sInt8`] tile interleave.
pub(super) const KERNEL_NAME_IMMA: &str = "tq2_0_imma_mpgemm";
/// On-device per-token int8 absmax activation quant (W1.58A8), the first step of
/// the fused `mpgemm_with_act_quant` override.
pub(super) const KERNEL_NAME_ACT_QUANT: &str = "act_quant_int8_per_token";
/// The device-resident RMSNorm decode kernel (v0.3.1) — bit-matches the host
/// `tritium_nn::ops::rmsnorm` (ADR 0018 canonical tree sum-of-squares, no FMA).
pub(super) const KERNEL_NAME_RMSNORM: &str = "rmsnorm_f32";
/// The device-resident RoPE decode kernel (v0.3.1) — bit-matches the host
/// `tritium_nn::ops::rope_apply` (precomputed f64→f32 trig, f32 rotation, no FMA).
pub(super) const KERNEL_NAME_ROPE: &str = "rope_apply_f32";
/// The device-resident softmax decode kernel (v0.3.1) — matches
/// `tritium_nn::ops::softmax_rows`; only `expf` may differ from host libm by ~1 ULP.
pub(super) const KERNEL_NAME_SOFTMAX: &str = "softmax_f32";
/// Residual add `x += y` (exact f32 add).
pub(super) const KERNEL_NAME_RESIDUAL: &str = "residual_add_f32";
/// Embedding-table row gather (exact copy).
pub(super) const KERNEL_NAME_EMBED: &str = "embedding_gather_f32";
/// Tied LM head `logits[v] = <h, embd[v]>` (sequential dot, bit-matches host).
pub(super) const KERNEL_NAME_LM_HEAD: &str = "lm_head_f32";
/// GQA attention, M=1 decode (v0.3.1) — matches `ops::gqa_attention`; dots/weighted
/// sums bit-match, the inline softmax `expf` differs ≤3 ULP.
pub(super) const KERNEL_NAME_ATTN: &str = "gqa_attention_decode_f32";
/// Flash-decoding (split-KV) attention pair — the low-N occupancy fix.
pub(super) const KERNEL_NAME_ATTN_SPLIT_PARTIAL: &str = "gqa_attention_split_partial_f32";
pub(super) const KERNEL_NAME_ATTN_COMBINE: &str = "gqa_attention_combine_f32";
/// Keys per split-KV attention chunk. Fixed (not ctx-dependent) so the captured
/// graph's grid `n·n_head·ceil(max_ctx/CHUNK)` is valid for every decode step.
// WIRED BY: mimo 2.5 pro — split-KV attention into M=N decode (plans/0001)
pub(super) const ATTN_SPLIT_CHUNK: usize = 64;
/// On-device int8 activation quant for the tiled (TQ2_0) decode GEMM (v0.3.1) —
/// bit-matches `ops::quantize_activation_int8` (int8 kept as f32 + per-token scale);
/// its rmsnorm-fused sibling folds the sum in the ADR 0018 canonical order.
pub(super) const KERNEL_NAME_ACT_QUANT_TILED: &str = "act_quant_tiled_f32";
pub(super) const KERNEL_NAME_RMSNORM_QUANT: &str = "rmsnorm_quant_f32";
/// i8-emitting siblings of the two quants above + the batch quant (v1.x): same
/// math, `q_out` is packed int8 for the `tiled_i8_scaled*` dp4a GEMMs. The f32
/// originals stay for the public host-facing quant helpers.
pub(super) const KERNEL_NAME_ACT_QUANT_TILED_I8: &str = "act_quant_tiled_i8";
pub(super) const KERNEL_NAME_RMSNORM_QUANT_I8: &str = "rmsnorm_quant_i8";
pub(super) const KERNEL_NAME_ACT_QUANT_BATCH_I8: &str = "act_quant_batch_i8";
/// Fused batch rmsnorm + i8 quant (ADR 0036 L5): the norm→quant seam of the
/// batch/tree trunk collapsed into one kernel, bit-identical to the
/// `rmsnorm_batch_f32` → `act_quant_batch_i8` pair it replaces at every
/// norm-then-quant site. The split kernels stay for the final output norm
/// (no quant) and the sub-norm-absent quant-only sites.
pub(super) const KERNEL_NAME_RMSNORM_QUANT_BATCH_I8: &str = "rmsnorm_quant_batch_i8";
/// Threads for the `rmsnorm_quant_i8` launches. The kernel pins its canonical
/// fold to 256 slots explicitly, so extra threads (ncu: the kernel is
/// single-block latency-bound at ~1% of every throughput ceiling with 256)
/// legally accelerate its elementwise passes. Must be a multiple of 32, ≥ 256,
/// ≤ 1024 (`s_red[1024]`).
pub(super) const RMSNORM_QUANT_THREADS: u32 = 512;
/// Per-token activation-scale fold `out *= act_scale` (v0.3.1) — the device half of
/// the W1.58A8 dequant the host applies after the GEMM.
pub(super) const KERNEL_NAME_SCALE_MUL: &str = "scale_mul_f32";
/// BitNet squared-ReLU FFN gate `g = relu(g)² ⊙ u` (v0.3.1) — bit-matches the host
/// `mlp` gating loop (`r = g.max(0); g = r*r*u`).
pub(super) const KERNEL_NAME_RELU2_GATE: &str = "relu2_gate_f32";
/// v0.3.2 graph variants reading the per-token control block (token/pos/cache_len).
pub(super) const KERNEL_NAME_EMBED_G: &str = "embedding_gather_f32_g";
pub(super) const KERNEL_NAME_ROPE_G: &str = "rope_apply_f32_g";
pub(super) const KERNEL_NAME_KV_APPEND: &str = "kv_append_f32";
/// f16-KV twins (ADR 0020 rung 1): selected into the SAME function handles at
/// build when the model runs with `TRITIUM_KV_F16=1`, so launch sites don't
/// change. Suffix `_h` = `__half` KV element type; math identical.
pub(super) const KERNEL_NAME_KV_APPEND_H: &str = "kv_append_h";
pub(super) const KERNEL_NAME_KV_APPEND_BATCH_H: &str = "kv_append_batch_h";
pub(super) const KERNEL_NAME_ROPE_KV_FUSED_H: &str = "rope_kv_fused_h";
pub(super) const KERNEL_NAME_ATTN_SCORES_H: &str = "gqa_attention_scores_h";
pub(super) const KERNEL_NAME_ATTN_REDUCE_H: &str = "gqa_attention_reduce_h";
pub(super) const KERNEL_NAME_ATTN_BATCH_H: &str = "gqa_attention_batch_h";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_H: &str = "gqa_attention_tree_scores_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_H: &str = "gqa_attention_tree_reduce_h";
pub(super) const KERNEL_NAME_KV_APPEND_Q8: &str = "kv_append_q8";
pub(super) const KERNEL_NAME_KV_APPEND_BATCH_Q8: &str = "kv_append_batch_q8";
pub(super) const KERNEL_NAME_ROPE_KV_FUSED_Q8: &str = "rope_kv_fused_q8";
pub(super) const KERNEL_NAME_ATTN_SCORES_Q8: &str = "gqa_attention_scores_q8";
pub(super) const KERNEL_NAME_ATTN_REDUCE_Q8: &str = "gqa_attention_reduce_q8";
pub(super) const KERNEL_NAME_ATTN_BATCH_Q8: &str = "gqa_attention_batch_q8";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_Q8: &str = "gqa_attention_tree_scores_q8";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_Q8: &str = "gqa_attention_tree_reduce_q8";
pub(super) const KERNEL_NAME_KV_APPEND_T2: &str = "kv_append_t2";
pub(super) const KERNEL_NAME_KV_APPEND_BATCH_T2: &str = "kv_append_batch_t2";
pub(super) const KERNEL_NAME_ROPE_KV_FUSED_T2: &str = "rope_kv_fused_t2";

/// Fused q-RoPE + k-RoPE + K/V append for the decode graph (v1.x): one launch
/// replaces four, bit-identical values (see the kernel doc).
pub(super) const KERNEL_NAME_ROPE_KV_FUSED: &str = "rope_kv_fused_g";
/// Warp-per-head GQA attention for the graph (v0.3.3 perf) — bit-identical to the
/// one-thread `_g` kernel (parallel across keys/output-dims, no reduction reorder).
/// v1.x: legacy/fallback — the split scores+reduce pair below is preferred when
/// `head_dim % 4 == 0` (float4 K rows); this stays for other geometries.
pub(super) const KERNEL_NAME_ATTN_WARP: &str = "gqa_attention_decode_warp_g";
/// Split decode attention (v1.x): ctx-parallel scores fan-out + per-head 128-thread
/// softmax/weighted reduce. Bit-identical to the warp kernel (no f32 sum reordered);
/// measured 2×–9× over it across context lengths. `SCORE_CHUNK` mirrors decode.cu.
pub(super) const KERNEL_NAME_ATTN_SCORES: &str = "gqa_attention_scores_g";
pub(super) const KERNEL_NAME_ATTN_REDUCE: &str = "gqa_attention_reduce_g";
/// BASTION tree-verify attention (ADR 0014): batch attention where row `i`
/// attends the shared prefix + its ancestor slots instead of a contiguous range.
pub(super) const KERNEL_NAME_ATTN_TREE: &str = "gqa_attention_tree_f32";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES: &str = "gqa_attention_tree_scores_g";
pub(super) const KERNEL_NAME_KV_APPEND_TREE: &str = "kv_append_tree_g";
pub(super) const KERNEL_NAME_ARGMAX_PARTIAL: &str = "argmax_rows_partial_f32";
pub(super) const KERNEL_NAME_ARGMAX_COMBINE: &str = "argmax_rows_combine_f32";
/// L1' chained-draft glue kernel (ADR 0032): advances the decode control
/// block from the device argmax between graph replays.
pub(super) const KERNEL_NAME_DRAFT_CHAIN_ADVANCE: &str = "draft_chain_advance";
/// Max tokens per device-side draft chain (the DraftPolicy cap is 40).
pub(super) const DRAFT_CHAIN_MAX: usize = 64;
/// Keep in sync with `ARGMAX_CHUNKS` in decode.cu.
pub(super) const ARGMAX_CHUNKS: usize = 16;
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_CTRL: &str = "gqa_attention_tree_scores_ctrl_g";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_CTRL: &str = "gqa_attention_tree_reduce_ctrl_g";
/// f16-KV ctrl tree-verify twins (ADR 0036 L6): the single-seq tree graph
/// route on the accepted f16 rung — same ctrl contract, __half KV element.
pub(super) const KERNEL_NAME_KV_APPEND_TREE_H: &str = "kv_append_tree_h";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_CTRL_H: &str = "gqa_attention_tree_scores_ctrl_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_CTRL_H: &str = "gqa_attention_tree_reduce_ctrl_h";
/// RFC 0001 fast-tier fused tree attention (ADR 0036 L3b): one-pass
/// online-softmax replacement for the ctrl scores+reduce pair, selected at
/// graph capture only under `TRITIUM_KERNEL_TIER=fast`. NOT bit-exact —
/// RFC-bounded (kernel ≤1e-4 vs the exact pair). Lever 6 extends the family
/// over the paged/slots routes (one templated body over `TreeCtrlAddr`;
/// the `_paged`/`_slots[_paged]` names below).
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_CTRL: &str = "gqa_attention_tree_fused_ctrl_g";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_CTRL_H: &str = "gqa_attention_tree_fused_ctrl_h";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_NB: &str = "gqa_attention_tree_fused_nb_g";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_NB_H: &str = "gqa_attention_tree_fused_nb_h";
/// Node-blocked tree partials: prefix keys per slice (keep in sync with
/// decode.cu's TREE_NB_SLICE) and the one-node-per-warp bucket cap.
pub(super) const TREE_NB_SLICE: usize = 512;
pub(super) const TREE_NB_MAX_NODES: usize = 8;
/// Prefix length at/above which the dual-graph dispatch replays the
/// node-blocked capture instead of the fused-ctrl one (measured crossover
/// 2026-08-20: nb/fused 1.016/0.992 at prefix 1536, −18/−22% at 2048,
/// −40% at 3968; +109% at 512 — below this the fused body's m·n_head grid
/// occupancy wins).
pub(super) const TREE_NB_MIN_PREFIX: usize = 1536;
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_CTRL_PAGED: &str =
    "gqa_attention_tree_fused_ctrl_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_CTRL_PAGED_H: &str =
    "gqa_attention_tree_fused_ctrl_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_SLOTS: &str = "gqa_attention_tree_fused_slots_g";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_SLOTS_H: &str = "gqa_attention_tree_fused_slots_h";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_SLOTS_PAGED: &str =
    "gqa_attention_tree_fused_slots_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_FUSED_SLOTS_PAGED_H: &str =
    "gqa_attention_tree_fused_slots_paged_h";
/// Threads per fused-tree-attention block — keep in sync with
/// `TREE_FUSED_THREADS` in decode.cu.
pub(super) const TREE_FUSED_THREADS: u32 = 256;
/// The fused kernel's lane→quad map caps head_dim at 4·32 (host guard).
pub(super) const TREE_FUSED_HDMAX: usize = 128;
/// I3 paged tree-verify twins (ADR 0025 page table; ctrl word 2 = the slot's
/// table offset `row · tstride` instead of a KV row base).
pub(super) const KERNEL_NAME_KV_APPEND_TREE_PAGED: &str = "kv_append_tree_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_CTRL_PAGED: &str =
    "gqa_attention_tree_scores_ctrl_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_CTRL_PAGED: &str =
    "gqa_attention_tree_reduce_ctrl_paged_g";
/// I4 batched-slots tree-verify twins: per-ROW i32[3] ctrl
/// `[prefix_len, local_node_or_-1, word2]` — one forward verifies MANY slots'
/// concatenated trees, amortizing the lm_head table read N-wide (ADR 0032).
pub(super) const KERNEL_NAME_KV_APPEND_TREE_SLOTS: &str = "kv_append_tree_slots_g";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_SLOTS: &str = "gqa_attention_tree_scores_slots_g";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS: &str = "gqa_attention_tree_reduce_slots_g";
pub(super) const KERNEL_NAME_KV_APPEND_TREE_SLOTS_PAGED: &str = "kv_append_tree_slots_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_PAGED: &str =
    "gqa_attention_tree_scores_slots_paged_g";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_PAGED: &str =
    "gqa_attention_tree_reduce_slots_paged_g";
/// ADR 0036 L6 stage 2: f16 twins of the paged/slots tree-ctrl kernels —
/// batch/paged/slots verify on the f16 rung (wide-load bodies, 66d8f58).
pub(super) const KERNEL_NAME_KV_APPEND_TREE_PAGED_H: &str = "kv_append_tree_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_CTRL_PAGED_H: &str =
    "gqa_attention_tree_scores_ctrl_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_CTRL_PAGED_H: &str =
    "gqa_attention_tree_reduce_ctrl_paged_h";
pub(super) const KERNEL_NAME_KV_APPEND_TREE_SLOTS_H: &str = "kv_append_tree_slots_h";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_H: &str = "gqa_attention_tree_scores_slots_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_H: &str = "gqa_attention_tree_reduce_slots_h";
pub(super) const KERNEL_NAME_KV_APPEND_TREE_SLOTS_PAGED_H: &str = "kv_append_tree_slots_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_PAGED_H: &str =
    "gqa_attention_tree_scores_slots_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_PAGED_H: &str =
    "gqa_attention_tree_reduce_slots_paged_h";
pub(super) const KERNEL_NAME_ATTN_TREE_REDUCE: &str = "gqa_attention_tree_reduce_g";
/// Keys per scores-block — keep in sync with `SCORE_CHUNK` in decode.cu.
pub(super) const ATTN_SCORE_CHUNK: usize = 128;
/// Threads per reduce block — keep ≤ its `s_red[256]` scratch and a power of two.
pub(super) const ATTN_REDUCE_THREADS: u32 = 128;
/// Shared-staged rmsnorm for the graph (v0.3.4 perf) — bit-identical to rmsnorm_f32
/// (same ADR 0018 canonical tree order, just reading a shared stage instead of global).
pub(super) const KERNEL_NAME_RMSNORM_SHARED: &str = "rmsnorm_shared_f32";
/// f16-`token_embd` warp LM head for the graph (v0.3.4 perf) — bit-identical to the f32
/// warp head (f16 is the GGUF's native precision), halves the 1.3 GB/token table read.
pub(super) const KERNEL_NAME_LM_HEAD_WARP_F16: &str = "lm_head_warp_f16";
/// ADR 0036 L2 opt-in int8 head rung (`TRITIUM_LM_HEAD=i8`): i8 table +
/// per-64-group f32 scales at half the f16 read. NOT bit-identical to the f16
/// head — ppl/τ-gated (OPTIMIZATION-LOG round-25 addendum).
pub(super) const KERNEL_NAME_LM_HEAD_WARP_I8: &str = "lm_head_warp_i8";
/// Batched (row-tiled) twin of the i8 head — the tree-verify / batched-graph head.
pub(super) const KERNEL_NAME_LM_HEAD_TILED_I8: &str = "lm_head_tiled_i8";
/// v0.3.6 batched (M>1) prefill kernels — process the whole prompt in one forward.
pub(super) const KERNEL_NAME_RMSNORM_BATCH: &str = "rmsnorm_batch_f32";
pub(super) const KERNEL_NAME_EMBED_BATCH: &str = "embedding_gather_batch_f32";
pub(super) const KERNEL_NAME_ROPE_BATCH: &str = "rope_apply_batch_f32";
// (act_quant_batch_f32 remains in decode.cu but has no host consumer since the
// batch paths moved to the i8 quant + dp4a GEMMs — see KERNEL_NAME_ACT_QUANT_BATCH_I8.)
pub(super) const KERNEL_NAME_SCALE_BATCH: &str = "scale_mul_batch_f32";
pub(super) const KERNEL_NAME_KV_APPEND_BATCH: &str = "kv_append_batch_f32";
pub(super) const KERNEL_NAME_ATTN_BATCH: &str = "gqa_attention_batch_f32";
/// v2 order-preserving prefill attention twins (one block per (row, head),
/// shared-staged K + shared scores; bit-identical to the rev-1 batch kernels).
/// The host-side dispatch bounds below MUST mirror decode.cu's
/// `ATTN_V2_HDMAX` / `ATTN_V2_MAX_CTX` / `ATTN_V2_THREADS` defines.
pub(super) const KERNEL_NAME_ATTN_BATCH_V2: &str = "gqa_attention_batch_v2_f32";
pub(super) const KERNEL_NAME_ATTN_BATCH_V2_H: &str = "gqa_attention_batch_v2_h";
/// Max head_dim the v2 attention kernel's shared K stage is sized for.
pub(super) const ATTN_V2_HDMAX: usize = 128;
/// Max context (causal_offset + m) the v2 attention kernel's shared score
/// buffer holds; larger prefill launches fall back to the rev-1 kernel.
pub(super) const ATTN_V2_MAX_CTX: usize = 3584;
/// Threads per v2 attention block.
pub(super) const ATTN_V2_THREADS: u32 = 128;
/// v3 Q-blocked prefill attention twins (BQ query rows share each staged
/// K/V chunk; scores in the global scratch, so NO ctx bound — only the
/// head_dim <= ATTN_V2_HDMAX cap applies). Values below MUST mirror the
/// decode.cu `ATTN_V3_*` defines (pinned by test).
pub(super) const KERNEL_NAME_ATTN_BATCH_V3: &str = "gqa_attention_batch_v3_f32";
pub(super) const KERNEL_NAME_ATTN_BATCH_V3_H: &str = "gqa_attention_batch_v3_h";
/// Query rows per v3 attention block.
pub(super) const ATTN_V3_BQ: usize = 8;
/// Threads per v3 attention block (Track T4 round-3 tune: 256 — one query
/// row per warp in phases 1/2 + doubled staging bandwidth — beat 128 by
/// 1.12x at pp512 shapes; per-row pinned orders untouched).
pub(super) const ATTN_V3_THREADS: u32 = 256;
/// v0.3.7 batched M=N decode (N concurrent sequences, per-sequence KV).
/// The direct M=N attention (`gqa_attention_mdecode_f32`) was retired in ADR
/// 0025 step 2 — the split partial+combine pair is the only batch attention
/// (a loaded-but-never-launched dense-indexed fallback would have silently
/// bypassed paging).
pub(super) const KERNEL_NAME_KV_APPEND_MDECODE: &str = "kv_append_mdecode_f32";
/// ADR 0025 paged-KV twins: kv pools + per-slot page table instead of the
/// dense `[n, max_ctx, kv_width]` arenas.
pub(super) const KERNEL_NAME_KV_APPEND_MDECODE_PAGED: &str = "kv_append_mdecode_paged_f32";
pub(super) const KERNEL_NAME_ATTN_SPLIT_PARTIAL_PAGED: &str =
    "gqa_attention_split_partial_paged_f32";
/// ADR 0036 L6 stage 2: f16 twins of the batched M=N decode's KV kernels
/// (byte batch arenas on the f16 rung; scalar-per-lane loads coalesce, see
/// the decode.cu body doc).
pub(super) const KERNEL_NAME_KV_APPEND_MDECODE_H: &str = "kv_append_mdecode_h";
pub(super) const KERNEL_NAME_KV_APPEND_MDECODE_PAGED_H: &str = "kv_append_mdecode_paged_h";
pub(super) const KERNEL_NAME_ATTN_SPLIT_PARTIAL_H: &str = "gqa_attention_split_partial_h";
pub(super) const KERNEL_NAME_ATTN_SPLIT_PARTIAL_PAGED_H: &str =
    "gqa_attention_split_partial_paged_h";
/// Tokens per KV page (ADR 0025). MUST equal decode.cu's KV_PAGE_TOKENS —
/// the paged==dense bit-equality gate breaks instantly on a mismatch.
pub const KV_PAGE_TOKENS: usize = 256;

/// v0.3.8 on-device sampling for the batched decode graph.
pub(super) const KERNEL_NAME_LM_HEAD_TILED_F16: &str = "lm_head_tiled_f16";
pub(super) const KERNEL_NAME_ARGMAX_ROWS: &str = "argmax_rows_f32";
/// v0.50 (ADR 0007) f32 training backward kernels for the ternary matmul.
pub(super) const KERNEL_NAME_TRAIN_FWD: &str = "ternary_matmul_forward";
pub(super) const KERNEL_NAME_GRAD_A: &str = "ternary_matmul_grad_a";
pub(super) const KERNEL_NAME_GRAD_W: &str = "ternary_matmul_grad_w";
pub(super) const KERNEL_NAME_GRAD_S: &str = "ternary_matmul_grad_s";
pub(super) const KERNEL_NAME_PROJECTED_GRAD_A: &str = "tq2_projected_grad_a";
pub(super) const KERNEL_NAME_PROJECTED_GRAD_A_F16: &str = "tq2_projected_grad_a_f16";
pub(super) const KERNEL_NAME_PROJECTED_GRAD_WEIGHT: &str = "linear_grad_projected_weight";
pub(super) const KERNEL_NAME_EXTERNAL_PACK: &str = "tq2_pack_from_master_scale";
pub(super) const KERNEL_NAME_EXTERNAL_PACK_F16: &str = "tq2_pack_from_master_scale_f16";
pub(super) const KERNEL_NAME_EXTERNAL_FORWARD: &str = "tq2_projected_linear_forward";
pub(super) const KERNEL_NAME_EXTERNAL_FORWARD_F16: &str = "tq2_projected_linear_forward_f16";
/// Tiled f32 forward for the framework-external path: stages the activation row in shared
/// memory and reuses it across every warp, removing the untiled kernel's O(M) weight re-reads.
pub(super) const KERNEL_NAME_EXTERNAL_FORWARD_TILED: &str = "tq2_0_add_mpgemm_tiled_f32_bias";
/// fp16 twin: autocast (including a bf16 autocast, which casts to fp16) never reaches the f32 path.
pub(super) const KERNEL_NAME_EXTERNAL_FORWARD_TILED_F16: &str = "tq2_0_add_mpgemm_tiled_f16_bias";
pub(super) const KERNEL_NAME_EXTERNAL_GRAD_MASTER: &str = "linear_grad_master_ste";
pub(super) const KERNEL_NAME_EXTERNAL_GRAD_MASTER_F16: &str = "linear_grad_master_ste_f16";
pub(super) const KERNEL_NAME_EXTERNAL_GRAD_MASTER_AUTOCAST: &str =
    "linear_grad_master_ste_autocast";
/// ADR 0027 Track A: resident per-row multi-plane SALT quantization.
pub(super) const KERNEL_NAME_SALT_QUANTIZE_FWD: &str = "salt_quantize_forward";
/// ADR 0027 Track A: fused resident AdamW parameter/moment update.
pub(super) const KERNEL_NAME_ADAMW_STEP: &str = "adamw_step";
/// Grouped SALT with optional per-group Hadamard rotation (the fixed fitter: 10786x -> 1.74x fp).
pub(super) const KERNEL_NAME_SALT_QUANTIZE_GROUPED: &str = "salt_quantize_forward_grouped";
/// The balanced-ternary ladder fitter — `s_p = s0*3^-p`, one anchor per group instead of T
/// scales, and O(T) per weight instead of a per-plane residual pass.
pub(super) const KERNEL_NAME_SALT_QUANTIZE_GROUPED_GEOMETRIC: &str =
    "salt_quantize_forward_grouped_geometric";
/// Lever 5: block-wise int8 AdamW (signed-int8 m, sqrt-space uint8 v) — mirrors `Int8AdamW`.
pub(super) const KERNEL_NAME_ADAMW_STEP_8BIT: &str = "adamw_step_8bit";
/// Lever 5: AdamW on a bf16 master with stochastic rounding — mirrors `tritium_train::bf16`.
pub(super) const KERNEL_NAME_ADAMW_STEP_BF16_MASTER: &str = "adamw_step_bf16_master";
/// Lever 5: stochastically round an f32 buffer onto the bf16 grid in place (bf16-master validation).
pub(super) const KERNEL_NAME_SR_ROUND_TO_BF16GRID: &str = "sr_round_to_bf16grid";
/// ADR 0027 Track D: master-to-compact-plane pack and fused packed contractions.
pub(super) const KERNEL_NAME_SALT_PACK_TRAINING: &str = "salt_pack_training";
pub(super) const KERNEL_NAME_SALT_TRAINING_FORWARD: &str = "salt_training_forward";
pub(super) const KERNEL_NAME_SALT_TRAINING_GRAD_A: &str = "salt_training_grad_a";
pub(super) const KERNEL_NAME_SALT_TRAINING_FORWARD_EXACT: &str = "salt_training_forward_exact";
pub(super) const KERNEL_NAME_SALT_TRAINING_GRAD_A_EXACT: &str = "salt_training_grad_a_exact";
pub(super) const KERNEL_NAME_SALT_TRAINING_FORWARD_EXACT_TILED: &str =
    "salt_training_forward_exact_tiled";
pub(super) const KERNEL_NAME_SALT_TRAINING_GRAD_A_EXACT_TILED: &str =
    "salt_training_grad_a_exact_tiled";
pub(super) const KERNEL_NAME_SALT_TRAINING_EMBED: &str = "salt_training_embed_gather";
/// plan 0043 P2.2 device-resident glue ops (elementwise fwd/bwd + grad accumulate).
pub(super) const KERNEL_NAME_SILU_FWD: &str = "silu_forward";
pub(super) const KERNEL_NAME_SILU_BWD: &str = "silu_backward";
pub(super) const KERNEL_NAME_EW_MUL_FWD: &str = "ew_mul_forward";
pub(super) const KERNEL_NAME_EW_MUL_BWD: &str = "ew_mul_backward";
pub(super) const KERNEL_NAME_EW_ADD_FWD: &str = "ew_add_forward";
pub(super) const KERNEL_NAME_ACCUMULATE: &str = "accumulate";
/// plan 0043 P2.3 device-resident training RMSNorm (sequential order, mirrors ops::norm).
pub(super) const KERNEL_NAME_RMSNORM_TRAIN_FWD: &str = "rmsnorm_train_forward";
pub(super) const KERNEL_NAME_RMSNORM_TRAIN_INV: &str = "rmsnorm_train_inv";
pub(super) const KERNEL_NAME_RMSNORM_TRAIN_GRAD_X: &str = "rmsnorm_train_grad_x";
pub(super) const KERNEL_NAME_RMSNORM_TRAIN_GRAD_W: &str = "rmsnorm_train_grad_w";
/// plan 0043 P2.4 device-resident attention glue (softmax/mask/rope/reshape/gather/xent).
pub(super) const KERNEL_NAME_SOFTMAX_FWD: &str = "softmax_forward";
pub(super) const KERNEL_NAME_SOFTMAX_BWD: &str = "softmax_backward";
pub(super) const KERNEL_NAME_CAUSAL_MASK_FWD: &str = "causal_mask_forward";
pub(super) const KERNEL_NAME_CAUSAL_MASK_BWD: &str = "causal_mask_backward";
pub(super) const KERNEL_NAME_ROPE_APPLY: &str = "rope_apply";
pub(super) const KERNEL_NAME_SLICE_COLS_FWD: &str = "slice_cols_forward";
pub(super) const KERNEL_NAME_COPY_INTO_COLS: &str = "copy_into_cols";
pub(super) const KERNEL_NAME_TRANSPOSE_FWD: &str = "transpose_forward";
pub(super) const KERNEL_NAME_EMBED_GATHER_FWD: &str = "embed_gather_forward";
pub(super) const KERNEL_NAME_EMBED_GATHER_BWD: &str = "embed_gather_backward";
pub(super) const KERNEL_NAME_EMBED_GATHER_BWD_SEGMENTED: &str = "embed_gather_backward_segmented";
pub(super) const KERNEL_NAME_SOFTMAX_XENT_BWD: &str = "softmax_xent_backward";
pub(super) const KERNEL_NAME_TOPK_KD_BWD: &str = "topk_kd_backward";
pub(super) const KERNEL_NAME_SCALE_CONST: &str = "scale_const";
pub(super) const KERNEL_NAME_BIAS_FWD: &str = "bias_forward";
pub(super) const KERNEL_NAME_BIAS_BWD: &str = "bias_backward";
pub(super) const KERNEL_NAME_BIAS_BWD_F16: &str = "bias_backward_f16";
pub(super) const KERNEL_NAME_RELU2_FWD: &str = "relu2_forward";
pub(super) const KERNEL_NAME_RELU2_BWD: &str = "relu2_backward";
pub(super) const KERNEL_NAME_MSE_FWD: &str = "mse_forward";
pub(super) const KERNEL_NAME_MSE_BWD: &str = "mse_backward";
pub(super) const KERNEL_NAME_SOFTMAX_XENT_FWD: &str = "softmax_xent_forward";
pub(super) const KERNEL_NAME_TOPK_KD_FWD: &str = "topk_kd_forward";
pub(super) const KERNEL_NAME_STE_FWD: &str = "ste_surrogate_forward";
pub(super) const KERNEL_NAME_STE_BWD: &str = "ste_surrogate_backward";
pub(super) const KERNEL_NAME_LSQ_FWD: &str = "lsq_forward";
pub(super) const KERNEL_NAME_LSQ_BWD_WEIGHT: &str = "lsq_backward_weight";
pub(super) const KERNEL_NAME_LSQ_BWD_ALPHA: &str = "lsq_backward_alpha";
pub(super) const KERNEL_NAME_HESTIA_FWD: &str = "hestia_relax_forward";
pub(super) const KERNEL_NAME_HESTIA_BWD_WEIGHT: &str = "hestia_relax_backward_w";
pub(super) const KERNEL_NAME_HESTIA_BWD_TAU: &str = "hestia_relax_backward_tau";
pub(super) const KERNEL_NAME_HESTIA_BWD_TAU_PARTIAL: &str = "hestia_relax_backward_tau_partial";
pub(super) const KERNEL_NAME_HESTIA_BWD_TAU_FINALIZE: &str = "hestia_relax_backward_tau_finalize";
pub(super) const KERNEL_NAME_FSQ_FWD: &str = "fsq_forward";
pub(super) const KERNEL_NAME_FSQ_BWD: &str = "fsq_backward";
pub(super) const KERNEL_NAME_SALT_BOUNDED_FWD: &str = "salt_quantize_forward_bounded";
pub(super) const KERNEL_NAME_SGD_STEP: &str = "sgd_step";
pub(super) const KERNEL_NAME_CAUTIOUS_ADAMW_PREPARE: &str = "cautious_adamw_prepare";
pub(super) const KERNEL_NAME_CAUTIOUS_ADAMW_APPLY: &str = "cautious_adamw_apply";
pub(super) const KERNEL_NAME_MUON_STEP: &str = "muon_step";
pub(super) const KERNEL_NAME_CONV1D_FWD: &str = "conv1d_forward_portable";
pub(super) const KERNEL_NAME_CONV1D_BWD: &str = "conv1d_backward_portable";
pub(super) const KERNEL_NAME_CONV2D_FWD: &str = "conv2d_forward_portable";
pub(super) const KERNEL_NAME_CONV2D_BWD: &str = "conv2d_backward_portable";
pub(super) const KERNEL_NAME_ATTENTION_FWD: &str = "attention_forward_portable";
pub(super) const KERNEL_NAME_ATTENTION_BWD: &str = "attention_backward_portable";
/// Plan 0043 Stage 6: direct scalar-correct SALT V2 D2/B3/S34 execution.
pub(super) const KERNEL_NAME_SALT_V2_EXACT: &str = "salt_v2_forward_exact";
/// Prefill-oriented shared-activation SALT V2 kernel.
pub(super) const KERNEL_NAME_SALT_V2_TILED: &str = "salt_v2_forward_tiled";
/// Plan 0043 Stage 6: exact selected-row reconstruction for token embeddings.
/// Warp-per-row SALT V2 forward: one warp owns an output, lanes own scale groups.
pub(super) const KERNEL_NAME_SALT_V2_WARP: &str = "salt_v2_forward_warp";
/// Warp-per-row SALT V2 forward with a shuffle tree-reduce instead of the
/// exact kernel's ordered replay. Close, not bit-identical.
pub(super) const KERNEL_NAME_SALT_V2_WARP_FAST: &str = "salt_v2_forward_warp_fast";
/// Row-streaming SALT V2 GEMV: a warp reads its row's plane-tile words coalesced.
pub(super) const KERNEL_NAME_SALT_V2_STREAM: &str = "salt_v2_stream_f32";
/// Several row-stream projections of one input in one launch.
pub(super) const KERNEL_NAME_SALT_V2_STREAM_MULTI: &str = "salt_v2_stream_f32_multi";
/// Grouped expert row-stream GEMV over one stacked MoE tensor.
pub(super) const KERNEL_NAME_SALT_V2_STREAM_EXPERTS: &str = "salt_v2_stream_f32_experts";
/// Multi-row (prefill) twin of the fused row-stream GEMV.
pub(super) const KERNEL_NAME_SALT_V2_STREAM_ROWS: &str = "salt_v2_stream_rows_f32";
/// Token-grouped expert twin of the multi-row row-stream GEMV (Qwen4 MoE prefill).
pub(super) const KERNEL_NAME_SALT_V2_STREAM_ROWS_EXPERTS: &str = "salt_v2_stream_rows_experts";
/// Activation rows one `salt_v2_stream_rows_f32` block applies a weight word to
/// (its `kStreamRowsMax`); grid.y covers more.
pub(super) const SALT_V2_STREAM_ROWS_MAX: u32 = 8;
/// Tensor-core SALT V2 GEMM: activation rows -> permuted f16 hi/lo halves.
pub(super) const KERNEL_NAME_SALT_V2_MMA_SPLIT_ACT: &str = "salt_v2_mma_split_act";
/// Tensor-core SALT V2 GEMM over at most 16 activation rows.
pub(super) const KERNEL_NAME_SALT_V2_MMA_ROWS16: &str = "salt_v2_mma_rows16_f32";
/// Tensor-core SALT V2 GEMM over at most 64 activation rows.
pub(super) const KERNEL_NAME_SALT_V2_MMA_ROWS64: &str = "salt_v2_mma_rows64_f32";
/// Int8 tensor-core SALT V2 GEMM over at most 16 activation rows (fused split).
pub(super) const KERNEL_NAME_SALT_V2_IMMA_ROWS16: &str = "salt_v2_imma_rows16_f32";
/// Version 2 of the int8 GEMM (`TRITIUM_SALT_MMA_SMALL=imma2`): the activation
/// split into fragment-ordered int8 limbs, once per launch.
pub(super) const KERNEL_NAME_SALT_V2_IMMA2_SPLIT_ACT: &str = "salt_v2_imma2_split_act";
/// Version 2 of the int8 GEMM over at most 8 activation rows.
pub(super) const KERNEL_NAME_SALT_V2_IMMA2_ROWS8: &str = "salt_v2_imma2_rows8_f32";
/// Version 2 of the int8 GEMM over at most 16 activation rows.
pub(super) const KERNEL_NAME_SALT_V2_IMMA2_ROWS16: &str = "salt_v2_imma2_rows16_f32";
/// Ordered sum of the tensor-core GEMM's K-split partials.
pub(super) const KERNEL_NAME_SALT_V2_MMA_REDUCE: &str = "salt_v2_mma_reduce";
/// Activation rows the 64-row tensor-core GEMM takes per launch.
pub(super) const SALT_V2_MMA_ROWS_MAX: u32 = 64;
/// Warps (of sixteen weight rows each) per tensor-core GEMM block.
pub(super) const SALT_V2_MMA_WARPS: u32 = 8;
/// Per-128-group int8 activation quantizer for the A8 row-stream GEMV.
pub(super) const KERNEL_NAME_SALT_V2_QUANT_ACT: &str = "salt_v2_quant_act_g128";
/// A8 (int8 activation, dp4a) row-stream GEMV.
pub(super) const KERNEL_NAME_SALT_V2_STREAM_I8: &str = "salt_v2_stream_i8";
/// Fused multi-tensor A8 row-stream GEMV.
pub(super) const KERNEL_NAME_SALT_V2_STREAM_I8_MULTI: &str = "salt_v2_stream_i8_multi";
pub(super) const KERNEL_NAME_SALT_V2_GATHER: &str = "salt_v2_gather_rows";
/// One Gated DeltaNet recurrent state update for every head of one token.
pub(super) const KERNEL_NAME_DELTANET_STEP: &str = "qwen35_deltanet_recurrent_step";
/// The DeltaNet recurrence over several tokens with the state in registers
/// (128-wide key heads only); bit-identical to that many single steps.
pub(super) const KERNEL_NAME_DELTANET_ROWS128: &str = "qwen35_deltanet_recurrent_rows128";
/// Destructive release-qualification kernel. Never used by model dispatch.
#[cfg(feature = "device-loss-qualification")]
pub(super) const KERNEL_NAME_QUALIFICATION_POISON: &str = "tritium_qualification_poison_context";
/// Row-tile of [`KERNEL_NAME_LM_HEAD_TILED_F16`] — keep in sync with `LMHEAD_ROW_TILE` in decode.cu.
pub(super) const LMHEAD_ROW_TILE: u32 = 8;
/// Threads per block for `act_quant_int8_per_token` — must match the kernel's
/// `ACT_QUANT_THREADS` (its shared reduction is sized for this, a power of two).
pub(super) const ACT_QUANT_THREADS: u32 = 256;
/// CUDA threads per block for the 1-D launch grid (simple kernel).
pub(super) const THREADS_PER_BLOCK: u32 = 256;
/// Threads per block for the shared-activation SALT V2 prefill kernel.
pub(super) const SALT_V2_TILED_THREADS: u32 = 128;

/// Shared-memory budget for the warp kernel's ordered contribution slots. 48 KiB
/// is the per-block default; going past it needs an opt-in the launch avoids.
pub(super) const SALT_V2_WARP_SHARED_BYTES: u32 = 48 * 1024;
/// Most warps a warp-kernel block may carry (256 threads).
pub(super) const SALT_V2_WARP_MAX_WARPS: u32 = 8;
/// The warp kernel's block-wide B3 digit table: every byte value, five radix-3
/// digits each at two bits, as `u16`.
pub(super) const SALT_V2_B3_TABLE_BYTES: u32 = 256 * 2;
/// Warps per block for the row-streaming SALT V2 GEMV.
pub(super) const SALT_V2_STREAM_WARPS: u32 = 8;
/// The A8 kernels' block-wide byte -> five-int8-trits table: 256 `u64`s.
pub(super) const SALT_V2_B3_INT8_TABLE_BYTES: u32 = 256 * 8;
/// Warps per block for the tiled kernel — each warp computes one output column,
/// so a block covers this many `N` at once (8 warps = 256 threads). ncu note
/// (2026-07-07): the small decode GEMMs run at 0.42–0.62 waves / 44–48% DRAM —
/// warp-count-starved by the shape itself (N columns < machine warp capacity
/// at M=1). Halving block width (4 warps) changes nothing (same total warps),
/// and three split-K variants measured slower; the architectural fix for the
/// underfill is batching rows (M=N decode / BASTION tree-verify), not a finer
/// launch geometry.
pub(super) const WARPS_PER_BLOCK: u32 = 8;
/// Largest `K` the tiled kernel accepts: it stages `K` f32 activations in shared
/// memory (`K * 4` bytes = 32 KiB at the cap), comfortably under the 48 KiB
/// default dynamic-shared budget and covering every BitNet shape (max K = 6912).
pub(super) const TILED_K_MAX: usize = 8_192;
/// Largest `M` routed to the tiled (decode) kernel. Above this the problem is
/// prefill-shaped and the one-thread-per-output kernel is the better default
/// until the IMMA tensor-core kernel lands (WF-A part 2).
pub(super) const TILED_M_MAX: usize = 64;

/// The PTX produced by `build.rs` (`nvcc -ptx`). Embedded at compile time so the
/// backend needs no PTX file on disk at runtime.
pub(super) const TQ2_0_ADD_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/tq2_0_add.ptx"));
/// The IMMA prefill kernel + the on-device act-quant kernel, compiled by `build.rs`
/// to a SECOND PTX target at `compute_80` (the `mma.m16n8k32` int8 shape needs
/// sm_80+, above the add kernel's sm_75 floor). Embedded the same way.
pub(super) const TQ2_0_IMMA_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/tq2_0_imma.ptx"));
/// The device-resident decode kernels (v0.3.1), compiled `--fmad=false` so they
/// reproduce the host f32 ops bit-for-bit. Embedded the same way as the others.
pub(super) const DECODE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));
/// The v0.50 training backward kernels (gA/gW/gs), compiled `--fmad=false` so they
/// match the host CPU vjp oracle bit-for-bit. Embedded the same way as the others.
pub(super) const TRAIN_GRAD_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/train_grad.ptx"));
/// Direct SALT V2 D2/B3/S34 kernel, compiled with FMA contraction disabled.
pub(super) const SALT_V2_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/salt_v2.ptx"));
/// Tensor-core SALT V2 GEMM PTX (compute_80).
pub(super) const SALT_V2_MMA_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/salt_v2_mma.ptx"));
/// DFlash speculative drafter kernels PTX (compute_80).
pub(super) const DFLASH_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/dflash.ptx"));
/// Gated DeltaNet recurrent-step PTX.
pub(super) const QWEN35_DELTANET_PTX: &str =
    include_str!(concat!(env!("OUT_DIR"), "/qwen35_deltanet.ptx"));
/// Qwen3.5/3.6 resident decode kernels PTX.
pub(super) const QWEN35_DECODE_PTX: &str =
    include_str!(concat!(env!("OUT_DIR"), "/qwen35_decode.ptx"));
/// Qwen4 MoE routing, expert SwiGLU and combine kernels PTX.
pub(super) const QWEN4_MOE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/qwen4_moe.ptx"));
/// Qwen4 resident decode kernels (`kernels/qwen4_resident.cu`).
pub(super) const QWEN4_RESIDENT_PTX: &str =
    include_str!(concat!(env!("OUT_DIR"), "/qwen4_resident.ptx"));

/// Boolean env knob: unset/`0` = off, `1` = on; anything else warns loudly
/// (once per read site invocation) and reads as OFF — presence-detection is
/// banned because `FLAG=0` turning a knob ON is the opposite of what every
/// user expects (P2-9, CLI audit 2026-08-20).
/// Like [`env_flag_on`], but for an optimization that is on unless disabled.
///
/// Unset reads as on; `0` turns it off. Any other value warns and reads as on, so
/// a typo cannot quietly disable a default.
pub(super) fn env_flag_default_on(name: &str) -> bool {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        Ok(v) => {
            eprintln!("tritium-cuda: {name}={v:?} — use 1 or 0 (unset = 1); reading as 1");
            true
        }
        Err(e) => {
            eprintln!("tritium-cuda: {name}: {e}; reading as 1");
            true
        }
    }
}

pub(super) fn env_flag_on(name: &str) -> bool {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        Ok(v) => {
            eprintln!("tritium-cuda: {name}={v:?} — use 1 or 0 (unset = 0); reading as 0");
            false
        }
        Err(e) => {
            eprintln!("tritium-cuda: {name}: {e}; reading as 0");
            false
        }
    }
}
