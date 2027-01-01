# 0213 · Qwen4 decode bandwidth trials

These are opt-in CUDA Rust scheduling experiments on the long build.
They extend [0212](0212-qwen4-feedback.md) without changing generation
defaults, files, HTTP, CLI or qualification. Unset the switches to revert.

* TRITIUM_QWEN4_SCREEN=parallel uses the existing tight signed-byte
  screen. Reduce the lower bounds in 1024-row blocks and finish over
  the 243 maxima. Store these in a separate suffix so no block overwrites
  another block's inputs. Preserve equality, nonfinite handling and the
  original BF16 survivor pass. Full-logit callers remain exhaustive.
* TRITIUM_QWEN4_DELTA_PAIR=1 assigns two adjacent Q8 rows to each warp
  in single-token DeltaNet projections. Reuse the aligned activation
  loads and preserve the original 16-term dot and scale accumulation
  order. Other widths, odd row counts, misaligned inputs and prefill
  retain the existing dispatch.
* TRITIUM_QWEN4_HC_PAIR=1 shares each block's normalized activation tile
  across sixteen output rows for four-stream, rank-256, width-2048
  hyper-connections. Row counts are 260 with injection and 256 without
  it. Only block zero writes state and normalized output per stream.
  The two independent BF16 chains keep the original lane assignment.
  The existing HC_FOUR experiment concerns the separate up projection.

Use the ignored feedback_parity diagnostic with QKV_PHASES=1 for four
extra instrumented steps after each prompt. These timings always include
the exhaustive head. Compare the compressed head using greedy runs.
Check the IDs and the next-step full logit hash against an unmodified
configuration as well as the per-process reference.

TRITIUM_QWEN4_SCREEN=once also uses the parallel cutoff. A single warp
computes both input norms with the original lane order. Reserve two
additional floats after row metadata. Stream order makes the norms
visible to all screening blocks without a block-local barrier. Each
executor owns its buffers. HC paired rows use aligned vector loads of
four activations at a time from the 2048-element shared array.

TRITIUM_QWEN4_HC_WARPS sets the up-projection block size in warps.
TRITIUM_QWEN4_DELTA_WARPS controls the ordinary one-row Q8 DeltaNet
decode projection. Each accepts 2, 4, 8 (default) or 16. The paired
DeltaNet implementation always uses eight warps. HC down retains its
fixed RMS reduction, independent of the up-projection geometry.
