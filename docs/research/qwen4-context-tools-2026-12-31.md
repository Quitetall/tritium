# Qwen4 in LAMU on RTX 4090, 2026-12-31

Experimental serving check for the complete Qwen4-35B-A3B P2 + Q8 + T2/B3
checkpoint. See the [setup and limits](../../crates/tritium-serve/README.md#qwen4-long-context-and-native-function-calls).
Build with qwen4-long. CUDA Rust FP16 launches passed signature checks and
ptxas on SM75, SM80 and SM89. Only the 4090 ran these requests.

## Retrieval

Tritium fe731357, LAMU 341ba6c. Set context, load and POST a user message
to LAMU /v1/chat/completions with max_tokens 16. Begin with “The secret
color is sapphire. Remember it.”, a newline, then repeat “ hello” 32,000,
130,600 or 1,048,000 times. End with a newline and “What is the secret
color? Answer with only the color.” Read usage.prompt_tokens and the actual
response. Use the GPU tier for the first two and offload for the last.

| Window | Prompt tokens | KV | Reply |
|---:|---:|---|---|
| 32,768 | 32,215 | device FP32 | sapphire |
| 131,072 | 130,815 | device FP16 | sapphire |
| 1,048,576 | 1,048,215 | mapped host FP16 | sapphire |

The last request took about 86 minutes wall time including polling.
The 1M load used 20 GiB pinned host KV and LAMU reported 18,764 MiB
resident VRAM. The index stayed on device. A 16,615-token control also
returned sapphire. An earlier interrupted standalone trial produced HTTP
200 with empty content and zero completion tokens. It is excluded. The
earlier LAMU build reported the GPU tier cap as n_ctx_train even on
offload. Check the loaded n_ctx and actual prompt usage. LAMU 12b58271
reads trained_max and the additional window budgets from Tritium 8a219103.

This is one repeated-text needle per window. It establishes neither
natural-document quality nor dense parity at 1M. The synthetic FP32
baseline at 1742e276 matched host index selection on 4,093/4,093 sparse
rows and greedy predictions on 30,717/30,717 sparse positions at 32K.
Run the ignored qsa_indexer and qsa_resident_ CUDA tests with
TRITIUM_QWEN4_QSA_CONTEXTS=1024,2047,2048,2049,2051,2052,4096,8192,16384,32768.

## Native calls

On the 32K build above, request lookup_station with a required string
station, ask for Ottawa, and verify auto, required and named choices
return a function call with station Ottawa. Return a simulated tool
result containing code ZINC-782 and the original tool_call_id. Qwen4
included ZINC-782 in its next answer. Indexed SSE argument reassembly
also passed. The client supplied the result. No external tool executed.
This does not qualify arbitrary schemas or call reliability across tools.

## Installed follow-up

With Tritium 8a219103 and LAMU 12b58271, set context to 1k and load.
The same test with 500 repetitions used 715 prompt tokens and replied
“Sapphire”. Usage showed n_ctx 1024 and n_ctx_train 1048576. The same
tool loop passed. A separate lamu ask arithmetic prompt returned 4,
and terminal chat answered a daytime sky question with blue. The first
terminal automation timed out reading continuous redraws before sending
the prompt. Bounding the drain fixed the harness. Verified the 128K
and 1M FP16 labels, then restored GPU 32K and unloaded. The long trials
precede this metadata update and were not repeated on these binaries.
