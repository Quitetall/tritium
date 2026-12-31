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
