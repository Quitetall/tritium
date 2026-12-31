# 0209 · Experimental packed KV, staged prefetch and indexed verification

Proposed extension of 0208. All three paths are off by default. Operator
settings apply at startup and identify time. Keep the default device
admission floors. No release or benchmark thresholds change.

* TRITIUM_QWEN4_KV=int8 on qwen4-long stores 32 signed codes and one FP16
  scale per group. The KV-head argument's high bit marks packed writes.
  Negative KV heads mark packed reads and negative staging width selects
  mapped INT8 source rows. Host staging expands to FP16. The QSA index
  stays FP32. No disk snapshots in this mode.
* TRITIUM_QWEN4_QSA_ASYNC=1 implies first-query reuse for mapped prefill.
  A transfer stream waits on the anchor and stages later rows while
  compute consumes the first. A negative attention head count skips row
  zero for the remaining launch after the join. Profile and singleton
  paths stay serial. Deactivate both async and anchor to restore baseline.
* TRITIUM_QWEN4_VERIFY_QSA=1 together with TRITIUM_QWEN4_VERIFY=1 admits
  FP32 indexed verification through 8192. Save each incomplete block's
  tail, restore on rejection and replay the committed rows to regenerate
  their hidden states. Completed blocks beyond the cursor are overwritten
  before use. Draft KV and attention scratch follow the admitted capacity.
  Version 1 profiles remain 2048-only. Version 2 requires an exact context
  and the existing signed-off performance and memory gates. No automatic
  profile promotion. Unset the experimental variables to roll back.
