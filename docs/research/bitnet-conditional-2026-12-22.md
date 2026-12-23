# BitNet 2B4T on identical token histories

## Finding

The same I2_S file led to different first tokens on Tritium CPU and the
pinned Microsoft engine. The architecture selection matters. In the
[Microsoft llama.cpp submodule](https://github.com/isHuangXin/llama.cpp/blob/390c307752ab78fd8189f359d6954c9ba1be74af/src/models/bitnet.cpp#L133)
the b1.58 class inherits the BitNet graph. Its feed-forward function
uses SiLU. Tritium uses squared ReLU for this model. In a separate local
build, changing only the feed-forward activation to squared ReLU brought
the reference token from sixth to first place. The respective deficits
were 1.7821 logits for the original and zero for the intervention.
The latter now leads the runner-up by 5.1731.

The [measured traces](../experiments/bitnet/conditional-20261222)
cover one prompt, three modes and three CPU configurations. Each uses
the six IDs for “The capital of France is” and the same 256-token
Transformers continuation. Free prefix stops before the first mismatch.
Free and forced matches count equal positions out of 256. In the forced
pass the engine consumes the reference token regardless of its prediction.
PPL includes the five in-prompt transitions plus 256 continuation tokens.
The reference is 1.402832. All three engines produced identical winners
across full-prompt and step-by-step teacher forcing within each engine.

| CPU configuration | Free prefix | Free matches | Forced matches | Forced top five | PPL |
|---|---:|---:|---:|---:|---:|
| Tritium | 105 | 105 | 255 | 256 | 1.403621 |
| Microsoft, pinned unmodified source | 0 | 14 | 165 | 223 | 4.600447 |
| Same binaries except relinked activation | 23 | 26 | 253 | 256 | 1.399812 |

Tritium missed only position 105 in the forced continuation (zero based).
It picked 2626 over 6625 by 0.00759. Subsequent free generation had a
different history. The modified external model missed positions 23, 36
and 109. The first gap was 0.01749. The intervention isolates much of
the discrepancy on this example. It provides no assurance of equivalence
on other inputs or general model quality. Do not attribute its results
to an unmodified upstream build. The CUDA graph, CPU backend, regular
CUDA forward and Microsoft GPU W2A8 path are separate experiments.

## Reproduction

Use the [Rust clients](../../benches/oxide-parity/gemv/README.md#cpu-comparison-and-identical-histories)
with the following identities. Run the command below to check the saved
histories without a GPU or model.

```sh
python3 -B benches/oxide-parity/gemv/conditional.py docs/experiments/bitnet/conditional-20261222/*.jsonl
```

- The Tritium base was `05afb611206c7c1db40461eac3b988f51115ad5d`.
  The executable included the new example in this change. The SHA256
  of the formatted example is `318496858e938fc0776910dec49b8fe594c4609c38a29bb50db155080c62a4fa`.
  Use release mode with RAYON_NUM_THREADS=4 and OMP_NUM_THREADS=1.
- The GGUF SHA256 is `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`.
  Tokenization is excluded. The pinned metadata warns about a missing
  pre-tokenizer. The [reference IDs](../../tools/reference/bitnet_accept.json)
  have file SHA256 `8c1627d72fe84a0672ce446dc2d2d5457cafbb02627057baab02459befb2ab0a`.
- Microsoft BitNet `0b341e582afbf9e1011f24744b554c96a3477eb5` used
  submodule `390c307752ab78fd8189f359d6954c9ba1be74af`. Build the
  llama-bench target with CMake Release, clang and clang++ 23.1.5,
  GGML_CUDA=OFF, GGML_NATIVE=ON, GGML_OPENMP=ON, BITNET_X86_TL2=OFF
  and LLAMA_BUILD_COMMON, LLAMA_BUILD_TOOLS and LLAMA_BUILD_EXAMPLES
  enabled. Use OMP_NUM_THREADS=14 and OMP_DYNAMIC=FALSE for the clients.
  On an isolated copy replace the sole `LLM_FFN_SILU` in
  `3rdparty/llama.cpp/src/models/bitnet.cpp` with `LLM_FFN_RELU_SQR`
  and relink only the external library. Keep I2_S and the same submodule
  headers. Record both library hashes with the results.
- For local provenance see condBuild1, condCpu1, mscpuCheckout,
  mscpuBuild1, mscpuTrial1, mscpuDiagnostic1, r2external2, msR2diag1
  and condAudit1 in oxide-complete-1222. The original external probes
  used a standalone C++ client, separate from the training and inference
  libraries. Raw scores and timings include the compiler and host effects
  of these runs.

## Exclusions

On the shared i9-14900K the unmodified external CPU timing client recorded
1.2442 tokens/s cold and 8.3398, 9.7680 and 9.4538 after warmup. The
old client is in the Tritium base revision. Severe host contention and
the activation mismatch exclude all four samples from speed rankings.
The diagnostic's per-step times include host logit delivery and exclude
the score analysis.

A separate llama.cpp build at `841b0c287c4d92a90a6b4dd26bb44b3ae759ff78`
rejected the GGUF tensor type 36 as the removed IQ4_NL_4_4 code.
Its BitNet converter rejected `model.layers.0.mlp.ffn_sub_norm.weight`.
See llamaBitCheck. Those failures supply no throughput comparison.
No release, performance or SOTA claim follows from these observations.

## Client replay

The new Rust client replayed both external libraries with identical
model bytes, input IDs and settings. msrustReplay1 and msrustReplay2
matched all 773 positions, ranks, winners and targets per library.
The largest absolute difference in any reported score, margin, gap or
negative log probability was below 8e-15 after decimal serialization.
The two builds reproduced the same client SHA256
`60d1d0790032e8456e04d7538c05f4d06276ee52cb6ffc1d08c60746f8e7983f`.
The original shared library SHA256 was
`bdf87f09f6b705fa79d42dbe159ce9feb8d066c43100ba3e4c6fa8e2bc04c56b`.
The local intervention produced
`1efb54525254eef25ac6d786aed26ad6854e2c820d192e02a39a622ef115ddf7`.
The client generates bindings in its external build directory and uses
the pinned submodule header. The comparator has no role in Tritium's
CUDA build.

msrustTiming also replayed the original four-generation timing mode.
It matched 14 positions on every pass. Raw rates were 8.0274, 10.9473,
11.7615 and 9.4508 tokens/s on the contended host. The difference
between the two timing runs is not attributed to either client.
