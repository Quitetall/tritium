# 0214 · Qwen4 integer screening and decode scheduling

Opt-in extensions of [0213](0213-qwen4-bandwidth.md) for the long
CUDA build. Unset the variables and restart to return to prior behavior.
No new CLI, HTTP or persisted model format. Keep prefill, full logits
and verification on their existing head paths.

* TRITIUM_QWEN4_SCREEN=dp4a packs signed INT8 weights once and quantizes
  the final 2048-element input once per greedy decision. A warp computes
  an integer dot for each vocabulary row. The maximum absolute sum is
  2048 × 127² = 33032192, within signed 32 bits. Reduce as integers before
  applying the input and row scales. Preserve the parallel maximum of
  lower bounds and original BF16 evaluation of every possible winner.
* For a weight row w, input x and reconstructions W and X, split the
  residual as (w−W)·x + W·(x−X). Use the prior minimum of L1 and L2
  bounds for the first part and ||W||₂ ||x−X||₂ for the second. Retain
  the screening margins and inflate both new norms by 1.001. Tiny,
  extreme or nonfinite input peaks outside the supported range force
  full refinement. Keep equal scores. The auxiliary allocation adds
  one float per row and 1028 words for activation codes and statistics
  over the parallel screen. These experiments do not certify all FP32
  edge cases.
* TRITIUM_QWEN4_FUSE_DELTA=1 dispatches one grid over adjacent QKV and
  Z output ranges for aligned 8192×2048 and 4096×2048 Q8 projections.
  Each warp writes one row with the original dot and scale order. Use
  the raw input as before for Q8 and retain corrections and rotation
  behavior for other formats. The recurrent output projection depends
  on intermediate states and stays separate.
* TRITIUM_QWEN4_STAGE_P2=1 stages a 512- or 2048-element activation
  once per block of adjacent expert rows. Read packed words with a streaming
  cache hint. Restrict dispatch to verified uniform two-plane B3 gate
  and down matrices. Preserve the G128 scale boundary inside word six
  and avoid any activation read for the padding of word twelve.
  Each block stays within one slot because both row counts are divisible
  by the selected warp count. No change to the stored planes or their order.

The retained DP4A implementation represents X as two signed-byte
planes with scales sx and sx/252. The second quantizes the residual
of the first. Each packed weight word feeds two independent integer
accumulators. Use the measured residual after both planes in the bound.
The one-plane control remains in the CPU test and experiment history.

When staging is enabled, TRITIUM_QWEN4_P2_WARPS selects two, four,
eight (default) or sixteen adjacent rows per block. All threads
participate in both the input copy and the trit lookup table barrier.
