# 0212 · Fixed-count Qwen4 feedback and decode experiments

Opt-in diagnostics extending [0211](0211-qwen4-ring.md). No new HTTP
parameters, executable flags, profile admissions or changes to the
default execution policy. Unset experimental variables to revert.

* TRITIUM_QWEN4_SCREEN=tight preserves the BF16 matrix and adds a signed
  byte per weight plus three floats per row. Intersect the existing
  L1 input times maximum residual interval with the Cauchy–Schwarz
  residual interval. Use the existing margin of 0.0001 times peak weight
  per column, rounded up to 0.0046 times peak for 2048 columns in L2,
  and multiply by 1.001 for reduction slack. Fall back to the wider
  estimate for tiny or overflowing input norms. Unusable bounds make a
  row unconditional. Keep equality at the largest lower bound and
  recompute survivors using the original lane order and BF16 weights.
  Full logits and verification stay exhaustive. This compresses the
  screening pass and costs extra resident memory. Do not qualify exact
  equivalence from sampled argmax agreement alone.
* TRITIUM_QWEN4_HC_FOUR=1 combines the four stream partials and evaluates
  four independent BF16 dot products together per output column. Reuse
  each rank-256 activation and retain the original stream order for the
  sigmoid-weighted reduction. Limit to 2048-wide four-stream decode.
* TRITIUM_QWEN4_EXPERT_GROUP=auto sets a prefill group limit from chunk
  occupancy. Round twice the mean assignments per expert up to a power
  of two, capped at eight. Size the work list over all possible chunk
  lengths because changes in grouping make the bound nonmonotonic.
* TRITIUM_QWEN4_QSA_TILE=4 batches four indexed value reads before
  accumulating in original order. Bit 28 of the magnitude of the
  half-attention KV count selects the path. Keep the scalar remainder.
* The qwen4-feedback feature provides fixed-count greedy generation
  through prepare_feedback and feedback_steps. The 35B profile requires
  a BF16 embedding, 16 order-two and order-three heads in total and a
  B3 table with 160003584 rows. Copy the table into a private pinned
  snapshot, validate selected records, invalidate on table replacement.
  A graph consumes one device token, updates the raw history and absolute
  position, runs the model and writes the next token. The CPU submits
  launches and retrieves IDs at the chunk boundary. No per-token host
  decisions. The final output is pending and the host history is advanced
  only through consumed tokens. Reset after a CUDA or record error.
  This diagnostic intentionally generates through EOS. Interactive use
  still needs stop, cancellation, admission and streaming semantics.
