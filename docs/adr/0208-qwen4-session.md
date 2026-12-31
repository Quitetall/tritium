# 0208 · Qwen4 session extension and progress

Proposed additive engine contract for 0200 and 0207. Advertise session_prefix
on the pinned Qwen4 long build. The trusted local manager may send a fresh
opaque tritium_session (64 hexadecimal digits), scoped to an authenticated
conversation. This hint confers no authority. A direct caller must supply a
random handle per conversation and isolate its endpoint. Never log the key.
Only one previous serial turn survives. Exact full-token extension and a
matching resident position are mandatory. A miss runs the entire prompt.
Omit the field to disable. Count actual skips in tritium_tokens_reused_total.
The prefill gauges report submitted positions including reuse and prompt
length. Submission is not a CUDA fence. Disconnect signals the CUDA thread
between submitted batches. Already submitted work can finish. The optional
TRITIUM_QWEN4_PREFILL_CHUNK caps batched rows within allocated capacity.
Keep admission floors, precision and MTP admission unchanged.

## Optional encrypted slot

On Unix the long build may opt into one encrypted slot in an existing
private TRITIUM_QWEN4_SNAPSHOT_DIR with a dedicated random 32-byte key
(hex via TRITIUM_QWEN4_SNAPSHOT_KEY from a secrets manager). Leave unset
by default. Do not share the directory between processes. Only the pinned
T2 model path through 32K without a draft is in scope. Use a trusted flat
checkpoint directory. The initial content hash covers the checkpoint,
source config, tokenizer, template and executable. It adds cold load time.
The existing caller hint binds the slot to a conversation, so restarting
LAMU rotates the scope. Never reuse a session ID across principals.

After an eligible completed turn of at least 2048 consumed tokens, seal
a single image with ring ChaCha20-Poly1305 and a fresh random nonce.
Atomic replacement needs room for two images on disk. Reserve an extra
4 GiB host RAM for transient copies. Authentication or prefix mismatch
is a cache miss. Rebuild PLE history from authenticated tokens and
restore DeltaNet, PLE convolution, QSA and populated KV through fixed
executor-owned ranges. No mapped KV or draft state. The format is
experimental, version-bound, has no migration and can be discarded.
Disable by unsetting the directory and restart to clear in-memory state.
The slot persists until overwritten or removed by its owner.

Nested tool arguments now check required properties, additionalProperties,
array items and length, primitive types, const and enum when present.
Strict schemas and grammar-constrained decoding remain outside this subset.

Scoped requests interrupted by a drain before the first token receive the
existing server draining error without latching a backend fault. Unscoped
requests retain ADR 0051 terminal framing. The optional QSA probes require
an exclusive executor, read the last indexed decode layer or simulate
rounding populated FP32 rows in place. They are diagnostic APIs only.

For mapped KV only, TRITIUM_QWEN4_QSA_ANCHOR=1 populates the first
query's staging rows on the device before the remaining queries launch.
Every following query binary-searches those sorted indices and reads a
matching row from device memory or falls back to the original mapped row.
Same-stream ordering keeps writes ahead of reads. No cross-layer or
cross-request state. The signed stage stride selects this second pass.
Default off pending broader parity and timing.

TRITIUM_QWEN4_EXPERT_GROUP selects 1, 2, 4 or 8 slots per expert
work item in batched prefill. The default remains 8. Allocate and bound
the launch queue with the same group limit as the grouping kernel.
Compare hashes across group sizes before accepting any schedule change.
