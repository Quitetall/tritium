# 0210 · Qwen4 elastic KV, windowed draft and bulk append

Experimental extension of 0209. All switches are opt-in. Unset them and
restart to revert. No automatic admission, release or speed gate changes.

* TRITIUM_QWEN4_ELASTIC=1 reserves stable CUDA virtual ranges on the device
  QSA tier. Map physical pages through the next position before prefill,
  verification or decode. Preserve the high-water mark across resets and
  release on unload. The advertised context remains a hard cap. KV grows
  without moving graph pointers or reloading weights. Keep the full tier
  admission floor so another model cannot claim future growth. A mapping
  failure returns an error before dispatch. No disk snapshots. Host KV
  still uses pinned allocations.
* TRITIUM_QWEN4_MTP_WINDOW selects 256 through 8192 cells up to the target
  context. Preserve absolute positions and bound only draft attention
  reads and score scratch. Draft storage remains linear. Use eager plans
  once the window moves. Target QSA verification can run through 32768
  with this bound and both verification flags. Version 2 timing profiles
  must match context and window. No profile is supplied.
* TRITIUM_QWEN4_KV=k8v4 uses INT8 keys, symmetric signed four-bit values
  and an FP16 scale per 32 entries for both. Prep KV bit 30 and bit 30
  of the magnitude of negative read counts select packed values. The
  index stays FP32. A negative stage width encodes the same format.
* TRITIUM_QWEN4_HOST_DMA=1 redirects mapped prefill writes to chunk-local
  scratch via prep bit 29. Copy each contiguous K and V span to mapped
  memory before attention on the same stream. Decode keeps direct writes.
  Profiling keeps direct writes so its kernel-only time excludes DMA.

The script-free comparison test uses fixed public token IDs. Keep the
Q8 host runner, packed Tritium CUDA and Strata CUDA results separate.
