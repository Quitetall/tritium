# Quickstart

## First conversation

Use a checkout containing the Foundation commands on Linux x86-64. Install
with Cargo and put Cargo's bin directory on PATH. The default CLI runs BitNet
on CPU. For NVIDIA, [install the matching kernel bundle](#enabling-a-gpu-backend)
first, then add `--features cuda` to the install command.

```sh
cargo install --locked --path crates/tritium-cli
tritium doctor
tritium pull bitnet:2b
tritium run bitnet:2b "Hello"
tritium chat bitnet:2b
```

`pull bitnet:2b` downloads a pinned GGUF, checks its SHA-256 and registers
the alias. Already have the file? Replace the pull step with
`tritium add bitnet:2b ./ggml-model-i2_s.gguf`. The tokenizer is in the GGUF.
An existing path also works anywhere you see an alias. Registration stores
paths under `$XDG_CONFIG_HOME/tritium/models` (default `~/.config/tritium/models`).
`tritium list` shows the aliases. `tritium remove NAME` forgets a registration
and leaves the files in place.

In chat, try `/help`, `/info`, `/stats` and `/context`. Use `/retry` for the last
completed turn. Ctrl+C interrupts an answer. `/clear` starts over and
`/system TEXT` resets with new instructions. `/save FILE` creates a new **plain
text JSON** transcript containing messages and local model metadata, never KV
state. Keep it private. `/load FILE` checks the artifact and context. Exit with
Ctrl+D or `/exit`. For scripts, pipe a prompt to `run` or pass it as an argument:

```sh
tritium run bitnet:2b "Hello" --max-tokens 32 --json
tritium serve bitnet:2b
```

Use the [serving guide](serving.md) to send a request or reuse the model in
another process. Text or JSON goes to stdout and diagnostics go to stderr.
On the first CUDA run, BitNet can spend time testing kernel configurations
before the first token. To skip that search, try
`TRITIUM_IMMA_TUNE=load tritium run bitnet:2b "Hello"`. See the
[environment reference](environment.md) for the tuning policies.

## Load an existing Qwen4 model

Use a **Tritium two-plane checkpoint** of Qwen4-35B-A3B, optionally with Q8
mixers and shared expert. A dense Hugging Face download alone will not work.
Keep the checkpoint's manifest, preserved weights and 40 layer shards together.
The referenced source directory supplies config, generation settings,
`tokenizer-compat/` (tokenizer JSON, tokenizer config and chat template) and
the BF16 n-gram table. If the source moved, pass `--source DIR` to `add`.
For an existing file-backed INT8 table, add `--ple-int8 DIR` at registration.
An experimental checkpoint declaring `ple-t2-v1` already includes its
two-plane n-gram table, `ple-t2.safetensors`. Register that checkpoint
as-is, without an INT8 override. The source config and tokenizer are
still needed. Check for `+ T2` in the format reported by `show`.

```sh
tritium add qwen4 /path/to/qwen4-35b-a3b-ternary-ptq
tritium show qwen4
tritium chat qwen4 --device cuda --context 2048
```

`show` checks metadata and dependencies without loading GPU weights. `verify`
reads the full inventory, including source shards when using the BF16 table.
Compare its BLAKE3 inventory digest with a trusted value via
`tritium verify NAME --expected DIGEST`. A digest by itself does not prove origin.
Generation requires CUDA, at least 18 GiB free VRAM and sufficient host memory.
The source template defaults to thinking off. Use greedy decoding and stay
within the displayed context limit, including the requested new tokens.

## Python

In an activated virtual environment with maturin, run
`maturin develop --release --locked -m crates/tritium-py/Cargo.toml` from the
checkout. Torch is optional for inference.

```python
import tritium as tt

with tt.load("bitnet:2b") as model:
    chat = model.chat()
    for chunk in chat.stream("Hello", max_tokens=32):
        print(chunk.text, end="", flush=True)
    print(chunk.result.finish_reason)
```

For a single response use `model.generate("Hello").text`. Call `model.chat()`
again for a fresh conversation. `tt.open(name).info()` inspects a checkpoint,
`tt.list_models()` shows aliases, and `tt.doctor()` checks the installation.
See the [QAT tutorial](tutorial-pytorch-qat.md) for PyTorch training.

## Rust

Add a single path dependency on `crates/tritium-ai` in your project. Enable
its `cuda` feature for direct GPU execution. No Python or HTTP server is required.

```rust,ignore
use tritium_ai::Model;

fn main() -> tritium_ai::Result<()> {
    let model = Model::load("bitnet:2b")?;
    println!("{}", model.generate("Hello")?.text);
    Ok(())
}
```

## Existing deployment and tool interfaces

The standalone `tritium-serve` binary remains available for explicit deployment
profiles. The following container example assumes the legacy Hub cache layout
from `tritium pull microsoft/bitnet-b1.58-2B-4T-gguf`.

### Docker

The repo ships separate hardened CPU/CUDA definitions under `deploy/oci`
(pinned build image → shell-free distroless runtime,
model as a bind mount):

```sh
(
set -e
test -z "$(git status --porcelain=v1 --untracked-files=all)" # exact developer source
revision=$(git rev-parse HEAD)
created=$(git show -s --format=%cI HEAD)
docker build -f deploy/oci/Dockerfile.cuda \
  --build-arg SOURCE_REVISION="$revision" --build-arg SOURCE_CREATED="$created" \
  -t tritium-serve .
docker run --rm --gpus all --user 10001:10001 --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  -p 127.0.0.1:8080:8080 \
  -e TRITIUM_AUTH_TOKEN=change-me \
  -v ~/.cache/tritium-models:/models:ro \
  tritium-serve --model /models/microsoft--bitnet-b1.58-2B-4T-gguf/ggml-model-i2_s.gguf \
  --backend cuda --host 0.0.0.0
)
```

The explicit non-loopback bind makes the `-p` mapping reachable and therefore
requires the token; the server refuses to start without it.

Release candidates use `scripts/build-oci-candidate`, which additionally
requires a clean tree, vendors the locked dependency graph, disables build
network access, requires an HTTPS `TRITIUM_OCI_BUILDER_ID`, and emits a semantic
SPDX/SLSA-v1-attested OCI archive plus exact CycloneDX transport inventory. See
`deploy/oci/README.md`.

## Building from source

Tritium builds with Cargo only — no CMake. The default build is CPU-only;
the CLI includes local HTTP serving. The Rust facade alone does not enable the
HTTP stack. GPU backends and framework adapters have their own feature flags.

## Build and test

```sh
cargo build                       # CPU-only foundation + cpu backend
cargo test -p tritium-core        # reference math + roundtrip
cargo test --workspace --exclude tritium-py   # the full default-feature suite
```

`tritium-py` is excluded from `cargo test` because it is a PyO3 extension module
(a `cdylib` with no cargo tests) — it is exercised via maturin + pytest, not
`cargo test`.

## The `tritium` CLI

The `tritium` binary (crate `tritium-cli`) is the quickest way to poke at a
model and the backend registry. Build and run it with `cargo run -p tritium-cli
-- <subcommand>`, or build it once with `cargo build -p tritium-cli` and run
`target/debug/tritium`.

```sh
cargo run -p tritium-cli -- --help
```

The subcommands:

### `pull`

Download a GGUF from the HuggingFace hub into `~/.cache/tritium-models`
(override with `TRITIUM_MODEL_CACHE`). One `.gguf` in the repo → pulls it;
several → lists them and asks for `--file`; interrupted downloads resume on
re-run (HTTP Range on the kept `.part` file).

```sh
tritium pull microsoft/bitnet-b1.58-2B-4T-gguf
tritium pull bartowski/SmolLM2-135M-Instruct-GGUF --file SmolLM2-135M-Instruct-Q4_K_M.gguf
```

### `inspect`

Parse a GGUF container and print a summary of its version, metadata,
architecture, alignment, and tensor table. A missing, short, or corrupt file
prints a clean error and exits non-zero rather than panicking.

```sh
tritium inspect model.gguf
```

### `list-backends`

Enumerate every backend the runtime discovered, with its capabilities. Because
backends self-register through the `linkme` `BACKENDS` slice (see
[Architecture](./architecture.md)), the `cpu` backend always appears; building
the CLI with `--features cuda` links `tritium-cuda` and makes a `cuda` device
appear too.

```sh
tritium list-backends
```

### Evidence logs

CLI commands emit a bounded `tritium.cli.command` event in `summary` mode by
default. The canonical JSONL event is written to stderr; `--evidence off`
disables it, and `--evidence-out <PATH>` writes an immutable new file instead
(an existing path is never replaced). `full` records start and completion;
`det` uses logical time and requires a caller-stable `--run-id`:

```sh
tritium --evidence full --evidence-out run.jsonl inspect model.gguf
tritium evidence verify run.jsonl
tritium evidence view run.jsonl
```

These initial CLI events contain only the command name and success status, not
arguments or a semantic plan fingerprint. Use `--evidence-out` for a clean
JSONL file; stderr can also contain diagnostics. Deterministic CLI lifecycle
replay is not model-run determinism.

Verification checks canonical encoding, event digests, per-span chains, and the
run root. It does not qualify model quality, performance, hardware, or release
claims; those require their own evidence and independent gates.

### `generate`

Load a GGUF model and greedily decode tokens from a **reproducible JSON file of
input token IDs**. Generation is greedy (the deterministic decode strategy) and
stops at the EOS token (default `128001`, the LLaMA-3 end-of-text token used by
BitNet 2B4T).

```sh
# tokens.json holds e.g. [1, 128000, 9906]
tritium generate --model model.gguf --tokens tokens.json --max-new 16
```

Flags: `--max-new <N>` (default 16), `--eos <ID>` (default 128001),
`--greedy <bool>` (only `true` is accepted — sampling lives in
`tritium-serve`'s OpenAI API).

### `report`

Emit reproducible benchmark/validation reports. Subcommands:

- `report decode` — decode-only throughput after prefill.
- `report ttft` — time-to-first-token / prefill latency.
- `report parity` — CPU-vs-CUDA greedy parity.
- `report salt` — SALT bpw/error report for a flat JSON fp32 matrix.

Each takes `--format {both,json,table}` so reports are machine-readable.

```sh
tritium report decode --model model.gguf --tokens tokens.json \
  --backend cpu --decode-steps 8 --warmup 1
```

### `quantize`

SALT-quantize an fp `.safetensors` model to a SALT bundle (`.tslb`) or a GGUF
container. `--bpw` is the single accuracy↔size knob (`1.585` = all base ternary …
`~4.75` at T=3); see [Quantization](./quantization.md).

```sh
tritium quantize --input model.safetensors --output model.tslb --ladder itf --bpw 2.0
```

### Optional seekable transport

Compress an already-packed artifact for storage or range-friendly transfer:

```bash
tritium transport pack model.tslb model.tslb.trns
tritium transport inspect model.tslb.trns
tritium transport unpack model.tslb.trns model-restored.tslb
cmp model.tslb model-restored.tslb
```

TRNS v2 selects raw, canonical Huffman, or byte-rANS independently for each
chunk, and `inspect` reports their counts. Transport compression is not runtime
quantization: logical fixed-codec bytes remain the resident denominator.
Compressed bytes must not be used for VRAM, bpw, or kernel-throughput claims.

> The exact subcommand surface is defined in `crates/tritium-cli/src/main.rs`; if
> a flag here ever drifts, that file is the source of truth.

## Enabling a GPU backend

Follow the [CUDA Rust bundle guide](https://github.com/Quitetall/tritium/blob/yellow/crates/tritium-cuda-kernels/README.md)
for your checkout. Install the matching bundle or set
`TRITIUM_CUDA_IMAGES` to its absolute images directory before building
the CLI. A CUDA consumer verifies the complete set of Rust images at
build time. It needs the NVIDIA driver at runtime. Neither step needs
NVCC. For a desktop RTX 4090 with the matching unpacked SM 89 bundle,
run the following from the repository root.

```sh
export TRITIUM_OXIDE_TARGET=sm_89
export TRITIUM_CUDA_IMAGES=/absolute/path/to/images
cargo build --locked --release -p tritium-cli --features cuda
```

On a free, compatible Linux GPU, use `just nvcc-free` and
`just cuda-runtime` to check the compiler and driver paths with
`strace`. The second command reports the physical GPU and PTX target
separately. Run the full CUDA suite as well.

```sh
cargo test --locked --release -p tritium-cuda --features cuda -- --test-threads=1
```

When moving a binary between machines, check the
[build inputs](environment.md#cuda-rust-build-inputs). Replace any
obsolete per-module overrides with one matching bundle. Rebuild if
the destination is below the embedded image's compute capability.

The cross-platform `tritium-wgpu` backend (WGSL over Vulkan) and the
`tritium-wasm` backend follow the same feature-gated pattern — see
[Backends](./backends.md).
