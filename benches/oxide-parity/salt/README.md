# SALT execution layouts

Measure unpacking, FP32 dot products and paired rows independently of
checkpoint fitting. The canonical input is unchanged. The output of each
packer lives only in process memory. Never point a device-image installer
at these standalone experiments.

## Controls

Each CUDA Rust entry has the same seven-argument launch contract. A warp
owns one output row and up to two input rows. It walks 20-trit windows in
the existing B3 plane order. Two partial sums split each window at eight
digits, including the scale boundary at column 128. The short final window
has sixteen real digits. The independent Rust CPU reference starts from
unpacked digits and repeats that order without device intrinsics.

| Layout | Payload bytes per 256 columns | P2 bits per weight with FP16 scales |
|---|---:|---:|
| B3, plane first | 52 × P | 3.50 |
| B3, interleaved 32-bit words | 52 × P | 3.50 |
| Paired base nine | 104 for P2 | 3.50 |
| D2 | 64 × P | 4.25 |
| D2 signed DP4A | 64 × P | 4.25 |

The byte count includes neutral padding. Each plane adds four scale
bytes per tile. These totals exclude any container or index, memory
alignment and runtime descriptors. Base nine uses one little-endian
u16 for five pairs. It saves no space relative to two B3 bytes.
It changes which digits are fetched together. The DP4A case consumes
separate signed int8 inputs. Compare with the corresponding host
reference only. Never time it as an equivalent FP32 workload.

The four-plane cases are experimental and synthetic. The current SALT
allocation map supports one to three nonzero planes. This harness cannot
create a P4 checkpoint. Full-model measurements need separate admission.

## Offline verification

Use a build slot, a fresh external OUT directory and the
[pinned Oxide setup](../../../crates/tritium-cuda-kernels/README.md).
MODEL is a local P2 + Q8 mixers checkpoint with individual layer files.
CACHE points to the pinned [B3 expert image](../../../docs/adr/0197-qwen4-local-expert-prepack.md).
Python needs NumPy. Run from the repository root.

```sh
src=benches/oxide-parity/salt
rustc --edition=2024 -O --test "$src/reference.rs" -o "$OUT/tests"
"$OUT/tests"
rustc --edition=2024 -O "$src/reference.rs" -o "$OUT/reference"
bash benches/oxide-parity/device.sh "$CUDA_RUST" "$OUT" layouts "$PWD/$src/layouts.rs"
ptxas -v -arch=sm_89 "$OUT/ptx/layouts.ptx" -o "$OUT/layouts.cubin"
python3 -B "$src/test_layouts.py"
python3 -B "$src/compare.py" "$OUT/reference" --cpu --model "$MODEL" \
  --image "$OUT/ptx/layouts.ptx" >"$OUT/host.jsonl"
python3 -B "$src/verify_host.py" "$OUT/host.jsonl" "$CACHE"
```

The host tests cover all 59,049 five-pair words, malformed or padded
digits, the impulse response and short tails. Each real probe uses
expert zero at the recorded layer, with a synthetic activation. The
verifier checks the B3 and scale SHA-256 digests against independently
prepared expert bytes. Packer timings are Python diagnostics.

## Free-device checks

Run on an otherwise idle RTX 4090. Keep the complete reports and
hardware trace. The checker compares every output bit and guard at
four and eight warps per block. The timing harness checks direct and
captured launches against the scalar oracle, then rotates and reverses
the order over 30 measured graph replays after two warmups. Each graph
contains 64 copies of one projection. These small repeated operands can
remain cached. Results measure graph nodes, without expert routing or
full-model inference.

```sh
for tool in memcheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 42 python3 -B "$src/compare.py" \
    "$OUT/reference" --image "$OUT/ptx/layouts.ptx" --model "$MODEL" >"$OUT/$tool.jsonl"
  python3 -B "$src/verify_host.py" "$OUT/$tool.jsonl" "$CACHE"
done
python3 -B "$src/timing.py" "$OUT/reference" "$OUT/ptx/layouts.ptx" "$MODEL" >"$OUT/time.jsonl"
```

For the December 23 measurements see the
[paired Ada results and input digests](../../../docs/experiments/salt/layouts-20261223/README.md).
