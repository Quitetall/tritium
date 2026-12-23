# BitNet 2B4T on the Microsoft GPU runner

The six warm requests had a median rate of **343.78 tokens/s**,
ranging from 342.20 to 347.31. All seven generations had identical IDs.
Only the first two matched the beginning of the Transformers continuation.
At the third position the engine emitted 578 and the reference emitted
12366. This is a diagnostic of the [pinned Microsoft implementation](https://github.com/microsoft/BitNet/tree/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu)
on one workload. The [Tritium result](../ada-head-20261223/README.md)
used another format and a different continuation. These rates cannot
establish a speed ranking at matched quality.

## Measurement

On 23 December 2026, run `msHardware23` / `msRef23a` at Tritium
`6942ffdd34f3b22496e37e5d39c5f48cbe462437` used one desktop RTX 4090
(24,564 MiB, driver 620.85.02), one sequence, the six fixed
[prompt IDs](../../../../tools/reference/bitnet_accept.json), greedy
argmax, CUDA graphs and a fixed 256-token continuation. The driver set
the stop ID to −1 so the stop check still ran on each step. It did
not change any external source. Prompt tokenization and text decoding
are excluded. One warmup precedes the six samples. Timing wraps
`FastGen.generate_all` through device synchronization, including its
Python setup, per-token stop checks and answer conversion. Phase stats
come from the upstream runner. Its first prediction is part of prefill.

| Quantity | Observation |
| --- | ---: |
| Model build, loading and graph capture, once | 42.32 s |
| First post-capture request | 243.62 tok/s |
| Warm prefill, median | 7.315 ms |
| Warm 255-step decode, median | 346.37 tok/s |
| Warm complete request, median | 343.78 tok/s |
| PyTorch peak reserved | 7,308 MiB |
| Sampled peak process memory | 7,806 MiB |

The Tritium worktree also contained an unrelated Qwen4 device experiment
(diff SHA-256 `d07396d79f54f981972739be3ab4f1028e575484c661755ed44af071a6f1b7a9`).
The standalone Microsoft client read only the pinned reference IDs
from Tritium. No Tritium kernels were loaded.

The monitor required an available GPU before launch and checked GPU
process ownership during the run. It detected no competing compute in
69 in-process samples. The median one-minute host load was 42.27.
CPU overhead, the two weight representations, graph boundaries, the
external runtime and the divergent tokens are all potential confounders.
The Tritium benchmark uses a different timing boundary around prefill and
decode. Process-wide power samples include model loading and compilation,
so they cannot support an inference energy comparison.

## Reproduce

The [saved requests](microsoft.jsonl) contain all seven measurements
and all generated IDs. The [client](../../../../benches/oxide-parity/gemv/ms_gpu.py)
checks these independently of the external build. From the Tritium root
with stock Python, run

```sh
python3 -B benches/oxide-parity/gemv/ms_gpu.py report docs/experiments/bitnet/external-gpu-20261223/microsoft.jsonl
python3 -B -m unittest scripts.tests.test_bitnet_ms_gpu
```

The original standalone driver had SHA-256
`439785f4b7190365cc9c3891decb4f9016d119b185bd9520fc7e0e0a22d7babd`.
The checked-in client reproduces its call boundaries. Input file SHA-256
is `8c1627d72fe84a0672ce446dc2d2d5457cafbb02627057baab02459befb2ab0a`.
The trace has SHA-256
`98ff741fac169fcc588cdf62efe5193097d36c1c1dfc0a16fea3caefface4aa4`.

For a new run use an independent external environment. MS is the pinned
Microsoft checkout, BF16 points to the BF16 safetensors file, OUT is
fresh scratch outside both repositories and CLIENT is the absolute
path to the client above. Install the external dependencies there. The
run used Python 3.14.10, PyTorch 2.11.0+cu130, xFormers 0.0.35 from the
CUDA 13.0 index and toolkit 13.5.79. The wheel reports a 2.10.0+cu130
build. The earlier CUDA 12.8 wheel failed to load and was discarded.
The local environment differs from the upstream example. Use a build
slot, enough disk for intermediate checkpoints and an uncontended GPU.
The following build is specific to the external control.

```sh
export PYTHONPATH="$MS/gpu" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=2 CUDA_VISIBLE_DEVICES=0
cd "$OUT"
mkdir bitnet_kernels checkpoints
ln -s "$MS/gpu/tokenizer.model" tokenizer.model
nvcc -std=c++17 -Xcudafe --diag_suppress=177 --compiler-options -fPIC \
  -lineinfo --shared "$MS/gpu/bitnet_kernels/bitnet_kernels.cu" -lcuda \
  -gencode=arch=compute_80,code=compute_80 -o bitnet_kernels/libbitnet.so
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 "$MS/gpu/convert_safetensors.py" \
  --safetensors_file "$BF16" --output checkpoints/model_state.pt --model_name 2B
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 "$MS/gpu/convert_checkpoint.py" \
  --input checkpoints/model_state.pt
python3 -Bu "$CLIENT" benchmark "$OUT/run.jsonl"
python3 -Bu "$CLIENT" replay "$OUT/run.jsonl" "$OUT/history.json"
python3 -B "$CLIENT" report "$OUT/run.jsonl" "$OUT/history.json"
```

Replay checks every winner on the engine's own history. It then forces
the 256 reference IDs, including a repeated score pass, and substitutes
the prefill model on individual decode steps as a diagnostic. Only the
latter two histories score the reference. The scored sequence includes
five in-prompt transitions. The dense substitution is excluded from
upstream throughput. Keep the earlier [CPU activation study](../../../research/bitnet-conditional-2026-12-22.md)
separate. Both GPU paths use squared ReLU.

## Artifacts

| File | Size in bytes where applicable | SHA-256 |
| --- | ---: | --- |
| Source BF16 model.safetensors | | `529637ff6dab1f5890767356928693f69ffe61d3b6040a43de9306b37bfd5ae1` |
| External tokenizer.model | | `82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55` |
| model_state.pt intermediate | | `ca1fb72050cc8e60cded6b346e2ef00d0d35ce854f2455998223367d192eb723` |
| model_state_fp16.pt prefill | 5,482,389,778 | `00d839fb76e8368e02fcf904c544d2b624ff6eb909253dac2aee4828cbc53b51` |
| model_state_int2.pt decode | 1,835,349,474 | `ab24fb6cc92573fb97be1e6af66badc5b864974ebc20e9e89facb9545edf2ca9` |
| External libbitnet.so | | `22671a395767614b793ac7011bf13b82f1f09e026f09636ca066afdeb57c3341` |

The names for the two checkpoints come from the external converter.
The external runner sets its default floating dtype to BF16. Its W2A8
kernel is external benchmarking code. This comparison adds no compiler,
Python dependency or device image to Tritium's production implementation.
