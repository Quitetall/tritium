# 0211 · Bounded draft history and reclaimable Qwen4 KV

Experimental extension of 0210. Preserve the static tier and existing
profile semantics by default. All changes below are opt-in.

* In the long build, TRITIUM_QWEN4_MTP_RING=1 with a bounded draft window
  stores the draft in window + 3 slots when this saves space. ctrl[0] is
  absolute for RoPE, ctrl[1] carries the shifted token, ctrl[2] is the
  visible length minus one and ctrl[3] holds capacity. Write modulo
  capacity and read in time order. Three spare slots protect the history
  across provisional writes and rejection at depth three. Sliding no
  longer changes captured addresses. The target keeps its full context.
  A pinned version 2 profile must explicitly set ring=true for ring use.
* Set TRITIUM_QWEN4_ELASTIC=1 and TRITIUM_QWEN4_RECLAIM=1 together
  for identification and launch on the GPU tier through 131072. The initial free-memory floor above 32K becomes 19500 MiB.
  This prices startup only. Before submitting a turn, reserve backing for
  the prompt and completion limit with 1 GiB headroom. Concurrent CUDA
  allocators can still race the free-memory check. On reset, synchronize
  before unmapping complete suffix allocations. Keep virtual addresses
  and reject trims during provisional verification. A reused live prefix
  retains backing. No snapshot restore or host tier for this launch mode.
* TRITIUM_QWEN4_KV=k8v4r applies a 32-wide Hadamard transform to values
  before four-bit quantization and inverts after attention. Same footprint
  as k8v4. It changes logits. Do not mix KV representations in a session.
* TRITIUM_QWEN4_FUSE_SHARED=1 combines compatible shared Q8 down projection
  and expert mix. Leave other geometries on the original path.
* replay_rows stages known inputs and reads back predictions once. This
  diagnostic measures teacher forcing only. It cannot generate arbitrary
  new continuations without a host embedding and PLE lookup.

Unset experimental variables to revert.
