# 0207 · Experimental Qwen4 serving tiers and function calls

Proposed implementation of [0200](0200-tritium-serve-engine-contract.md)
§§4–5. The optional qwen4-long build adds a digest-pinned CUDA Rust
module to the normal bundle. Keep dense serving through 2,048, QSA
with FP32 KV through 32,768 and QSA with FP16 KV through 131,072.
Above that, map page-locked host FP16 K/V and let the attention kernel
read only selected rows. Keep the indexer and FP32 arithmetic on device.
Stage the selected rows once for all query heads. Host allocations are owned by the resident executor and must outlive
all GPU work. Refuse insufficient resources and never substitute a
smaller window. No speculative draft outside its measured profile.

Use the pinned Qwen4 template for function schemas, assistant calls and
tool results. Emit OpenAI tool_calls only after validating complete
function records. The engine never runs a tool. Preserve other model
contracts. Qualify each tier separately before claiming release readiness.
