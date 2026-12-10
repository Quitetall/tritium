# Qwen4-35B-A3B task benchmark harness (2026-12-05)

Status: **built and unit-tested on CPU, not yet run on the GPU.** Nothing here was
measured on the RTX 4090. Rates used in the estimates come from earlier logs and are
cited; where a rate was never measured, the text says so.

KL against bf16 says how far a checkpoint moves the logits. It does not say whether the
model still answers questions, solves problems or writes working code. This harness
adds those tasks for the bf16 model, its ternary PTQ checkpoints and the GGUFs.

## Parts

| Piece | File |
|---|---|
| CLI (`fetch-data`, `mmlu-prepare`, `mmlu`, `mmlu-merge`, `run`) | `scripts/qwen4-task-bench.py` |
| Library: datasets, prompts, scoring, HumanEval sandbox, llama-server client | `scripts/qwen4_bench.py` |
| Chat sanity set (20 prompts, 3+ multi-turn, 3+ long) | `scripts/data/qwen4-chat-sanity.jsonl` |
| Resident-executor generator (JSONL in, JSONL out) | `crates/tritium-nn/examples/qwen4_generate_jsonl.rs` |
| KL evaluator: deterministic reference, noise-floor stream, fp32 logits | `scripts/qwen4-ptq.py evaluate` |
| CPU tests | `scripts/tests/test_qwen4_task_bench.py` |

Datasets (official HF parquet files, no credentials, SHA256 manifest `SHA256SUMS`) live
in `/mnt/2tb/datasets/qwen4-bench/` (4.0 MB): `mmlu/test.parquet` (14,042 rows),
`mmlu/dev.parquet` (285, the 5-shot examples), `gsm8k/test.parquet` (1,319),
`humaneval/test.parquet` (164). `fetch-data` recreates them. They are read only with
pyarrow; the only code ever executed from them is a HumanEval candidate plus its test,
inside the sandbox.

## Why MMLU is layer-streamed and generation is not

bf16 is 70 GB: it fits neither the 24 GB GPU nor the 62 GB of RAM (often 15 GB free).
`qwen4-ptq.py evaluate` therefore loads one decoder layer at a time and pushes *all*
sequences through it. That is fine for a single forward over many sequences (MMLU,
perplexity, KL), because the weights are read once per pass.

Autoregressive generation needs a full forward per generated token. In bf16 each step
would re-read ~70 GB from the HDD. Observed layer loads in
`round2-full/evaluate.log` are 13-28 s for a ~1.75 GB layer, 60-130 MB/s, so one
step is **9-20 minutes** of I/O. Batching every GSM8K prompt (250) into each step still
takes one step per output token: 512 steps = **77-170 hours** for GSM8K alone, and the
per-sequence recurrent and KV state must be parked too. A single sequence of 250 tokens
is 37-83 hours. This is infeasible, so there is no bf16 generation backend.

Instead the generation reference is **llama.cpp on the Q8_0 GGUF**. The error study
(`error-floor/README.md`) puts it at the bf16 noise floor: Python Q8_0 round trip
KL 0.043 / top-1 94.2% against a floor of 0.039 / 94.4%, llama.cpp Q8_0 KL 0.0516 /
93.64% against a floor of 0.0398 on the same half window. Ternary checkpoints run on the
resident Rust executor. For ternary and bf16 the MMLU numbers come from the same
layer-streamed pass, so the bf16 row is real.

## Noise floor and determinism

Two bf16 runs of the same forward differ by KL ~0.039 / top-1 94.4% because the MoE sum
scatters expert outputs with bf16 `index_add_` atomics and the router amplifies it.
So every comparison here is printed next to that floor.

* The bf16 **reference** stream runs under `torch.use_deterministic_algorithms(True,
  warn_only=True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` (set at the top of both
  scripts, before CUDA initializes). The error study showed this makes the forward
  bit-reproducible (KL 0 between two deterministic runs). The ternary streams run
  deterministic too (`--deterministic`, default on). If an op without a deterministic
  implementation is hit, PyTorch warns (`warn_only`) instead of failing; look for
  `UserWarning: ... does not have a deterministic implementation` in the log.
* The **noise-floor** stream is a second bf16 stream on default kernels
  (`bf16-nondet`, `--noise-floor`, default on). Its KL / top-1 / PPL against the
  deterministic reference is printed beside every config.
* Logits are **fp32** (bf16 hidden after the head mixer, `lm_head` upcast, TF32 off),
  where `evaluate` used a bf16 `mixed @ lm_head.T`.

`evaluate` keeps all existing report keys and adds `deterministic_reference`,
`logits_dtype`, `noise_floor` (same shape as a config entry: `overall`, `by_source`) and
`per_layer[i].noise_floor`. `--no-deterministic --no-noise-floor` restores the old
behaviour apart from fp32 logits. The old key names (`mean_kl_bf16_to_ternary`,
`perplexity_ternary`) are kept for the noise entry too.

## Usage

`PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python`, `S=scripts/qwen4-task-bench.py`.
The scripts import `tritium.torch.*` without the compiled extension if it is missing.

### MMLU (log-likelihood of the answer letter)

Prompt: the standard `The following are multiple choice questions (with answers) about
<subject>.` header, optional dev examples (`--shots`, 0-5), the question, `A. ... D. ...`
and `Answer:`. The score is the argmax of the logits of ` A` ` B` ` C` ` D` at the last
real token. No chat template (base-style likelihood). Variable lengths are sorted and
packed into chunks that are right-padded to their longest member; the model is causal,
so padding after the last real token cannot change that token's logits (a CPU test on a
tiny random model checks this against unpadded single-item runs).

Per config the report has accuracy and its standard error, per-subject accuracy,
and against the deterministic reference at the answer position: mean KL over the full
vocabulary, top-1 agreement, KL over the renormalised four letters, letter agreement,
and the paired flips (`right_to_wrong`, `wrong_to_right`). The noise-floor stream gets
the same numbers; it is printed with `<- noise floor`. Paired flips are the sharper
signal: with 2,850 items the accuracy standard error alone is ~0.9 points.

```sh
# CPU: items, tokens, and the PLE rows they hash to (one sequential pass over the 41 GB table).
$PY $S mmlu-prepare --out $D/mmlu-all --per-subject 50            # add --shots 5 for 5-shot
$PY scripts/qwen4-ptq.py ngram-rows --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/mmlu-all/mmlu-tokens.pt --out $D/mmlu-all/mmlu-ngram-rows.pt
for k in 0 1 2 3; do $PY $S mmlu-prepare --out $D/mmlu-s$k --per-subject 50 --shard $k/4; done
# GPU: one pass over the bf16 weights per shard; reference + noise floor + every --ternary.
for k in 0 1 2 3; do
  $PY $S mmlu --tokens $D/mmlu-s$k/mmlu-tokens.pt --ngram-rows $D/mmlu-all/mmlu-ngram-rows.pt \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-mixed-p3-l11-23 \
    --label p2 mixed --report $D/mmlu-s$k.json
done
# CPU: combine
$PY $S mmlu-merge --reports $D/mmlu-s?.json --out $D/mmlu.json
```

Streams live in host RAM between layers: `padded_tokens x 4 x 2048 x 2 B` per stream
(`mmlu-prepare` prints it; the cap-50 set is 322,010 padded tokens = 5.3 GiB per
stream, so 5 streams are 26 GiB). The run refuses to start above `--max-host-gib`
(24). With about 15 GB of RAM free, use shards (4 shards: 1.3 GiB per stream) or fewer
checkpoints per run. A shard re-reads the weights; reference and noise-floor are
recomputed per shard, so shards are still paired. The full test set is
`--per-subject` omitted: 1.74 M real tokens, 459 chunks, longest prompt 1,012 tokens
(0-shot). 5-shot with 20 per subject is 1,100 items, 614 k padded tokens, longest 1,969.

### GSM8K, HumanEval, chat sanity

Chat-templated with the HF tokenizer in `/mnt/2tb/models/qwen4-35b-a3b/tokenizer-compat`,
`reasoning_effort=off` (the template then emits `<think></think>` and the model answers
directly; set `--reasoning-effort high` to allow thinking, any text up to the last
`</think>` is dropped before scoring, and raise the token budgets). Greedy. Stops on
`<|im_end|>` (248046) or `<|endoftext|>` (248044).

* **GSM8K**: zero-shot CoT, the question plus an instruction to end with `#### <number>`;
  exact match of the extracted number (`####`, else `\boxed{}`, else the last number)
  with the gold number. First `--gsm8k-limit` (250) test problems, 512 new tokens.
* **HumanEval**: pass@1 greedy on all 164, 768 new tokens. The reply's code block (the
  one defining the entry point) is appended to the prompt (so helpers and imports
  survive), then `check(entry_point)` runs in the sandbox.
* **Chat sanity**: 20 prompts; a sample passes only if it terminated with an end token,
  is not a repetition loop (a block repeating >= 4 times over >= 12 words, or zlib
  ratio < 0.08), is non-empty, and satisfies its own checks (`contains_all`,
  `contains_any`, `not_contains`, `regex`, `min_words`, `max_words`, case-insensitive).
  Summary has failed-check counts.

```sh
# CPU: tokenize, write tasks/ (shared by all backends) and print the time upper bound.
$PY $S run --stage prepare --out $R
# GPU, resident executor, per ternary checkpoint (build once, release):
priority-build cargo build --release -p tritium-nn --features cuda --example qwen4_generate_jsonl
$PY $S run --backend rust --out $R --rust-bin target/release/examples/qwen4_generate_jsonl \
    --checkpoint /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq --ple iq4nl \
    --ple-gguf /mnt/2tb/models/qwen4-35b-a3b-q8_0-gguf
# GPU, llama.cpp reference (starts llama-server, kills it at the end; or pass --llama-url):
$PY $S run --backend llama --out $R --llama-server-bin /mnt/4tb/tmp/tritium-worktrees/llama.cpp-qwen4/build/bin/llama-server \
    --gguf /mnt/2tb/models/qwen4-35b-a3b-q8_0-gguf/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
# CPU: rescore any run directory
$PY $S run --stage score --out $R --label-run <dir name> --backend rust
```

Per run the directory `$R/<label>/` holds `all.requests.jsonl`, `all.raw.jsonl` (Rust) or
`all.outputs.jsonl`, `<task>.outputs.jsonl`, `<task>.samples.jsonl` (per-sample
score, finish reason, text) and `summary.json`. Runs are **resumable**: the Rust example
skips ids already in `all.raw.jsonl` (a torn last line is ignored) and the llama client
skips ids already in `all.outputs.jsonl`; just rerun the same command. All tasks of a run
go through one model load / one server session. `--ple exact` reads the bf16 PLE table
from the source checkpoint (exact, but random reads on the HDD, never timed here);
`--ple iq4nl` holds the Q8_0 GGUF's IQ4_NL table in RAM (about 11 GB, lossy; the oracle test
has it as `qwen4_gguf_ple_table_in_memory`; it cost top-1 80/83 and a 5.05 worst top-20 gap
there). `--ple int8 --ple-int8 /mnt/2tb/models/qwen4-35b-a3b-ple-int8` reads the per-row int8
table (relative error 0.0065, `qwen4-ple-int8-2026-12-05.md`) by `pread`, with no resident copy:
the preferred choice while host RAM is shared. llama-server defaults are the error study's
`-ngl 99 --n-cpu-moe 20 --load-mode none -t 16` plus `-c 8192 -np 1`; for Q4_K_M use
`--n-cpu-moe 12`. `--concurrency N` with `-np N` runs N requests at once; greedy
completions with several slots may differ in the last bits from `-np 1`.

### Sandbox

HumanEval candidates run as `python -I -B` in a fresh temp directory with: a wall-clock
timeout (the process group is killed), `RLIMIT_CPU`, `RLIMIT_AS` (2 GB), `RLIMIT_FSIZE`
(16 MB), no core files, and `RLIMIT_NPROC` set to the machine's current task count plus
128 (it counts threads and applies only to the candidate's tree). On this machine
`bwrap --unshare-all` works, so the candidate sees only a read-only `/usr`, a tmpfs `/tmp`
and its work directory, in new pid/ipc/uts/net/user namespaces (checked: no `/home`,
`connect()` gives "Network is unreachable"). Fallbacks, in order: `unshare -rn` (no
network, but the filesystem is visible) then rlimits only (no network isolation, recorded
as `isolation` in every sample and in the summary). A candidate passes only if it exits
0 and prints a per-run random nonce after the tests, so an early `sys.exit(0)` fails.
The tests cover a passing, a failing, a hanging and an early-exiting snippet, the memory
limit, no network and no `/home`.

## GPU time estimates

Assumptions and their sources:

* **Resident executor** (commit message of #103, bf16 PLE, warm): decode 144 tok/s (#102
  says 135-148); batched prefill 636 tok/s at 2,048 tokens (430-655 for shorter
  prompts). Model load and the PLE table were not timed; load is assumed 3 min (about
  21 GB from the HDD) and an IQ4_NL table read a few minutes more. Expected output lengths
  assumed 250 (GSM8K), 200 (HumanEval), 150 (chat) tokens.
* **Layer-streamed** (`round2-full/evaluate.log`, error-floor pass logs): 1,104 s for
  65,536 tokens with ref + 1 config (layer loads 13-28 s, overlapped); passes with 6-8
  configs take 1,560-2,230 s. Fitting `T = base + k x per-stream` gives about 160 s per
  stream per 65,536 tokens (2.4 ms per token) and a base of 7-10 minutes (HDD
  weight stream). The MMLU engine does the same per-layer work per stream.
* **llama.cpp Q8_0** (`error-floor/llama-q8_0.log`): the KL run (32 x 2,048 tokens,
  `--n-cpu-moe 20`, under heavy host load) took 87 min, so **prompt processing is about
  12.6 tok/s**. Decode with `--n-cpu-moe 20` was **never measured**; 20 tok/s is an
  assumption. Q4_K_M with `--n-cpu-moe 12` was estimated at 1-1.5 h for the same KL pass
  but not completed.

Token counts (real, from `run --stage prepare`): GSM8K-250 30,013 prompt tokens, up to
128,000 new; HumanEval-164 32,308 prompt, up to 125,952 new; chat-20 1,774 prompt, up to
2,400 new.

| Job | Per model, expected | Worst case | Notes |
|---|---|---|---|
| MMLU, cap 50/subject, 0-shot (322 k padded tokens) | +13 min per ternary config | | shared: reference + noise floor = 26 min, plus the HDD floor of ~7-10 min per shard (4 shards: 4 x ~16 min with 5 streams, **~65-75 min total** for ref + noise + 3 configs) |
| MMLU, 5-shot, cap 20/subject (614 k) | +25 min per config | | shared 50 min; ~2 h total for 5 streams |
| MMLU, full test, 0-shot (1.74 M) | +71 min per config | | ~6 h for ref + noise + 3 configs; only for a final run |
| GSM8K-250 + HumanEval-164 + chat-20, resident executor | **~17 min** (load 3 + prefill 1.8 + decode 98 k tokens / 144 = 11.4) | ~35 min (every request hits its budget: 256 k tokens) | per ternary checkpoint; +IQ4_NL table load if `--ple iq4nl` |
| Same, llama.cpp Q8_0 | **~2.8 h** (prefill 64 k / 12.6 = 85 min; decode 98 k / 20 = 82 min) | ~4.5 h | decode rate is an assumption; `--gsm8k-limit 100` cuts it to ~1.9 h |
| Same, llama.cpp Q4_K_M | ~2 h | | unmeasured, scaled from the Q8_0 numbers |
| `qwen4-ptq.py evaluate`, 65,536 tokens, ref + noise + K configs | ~18 + 3 + 2.7 K min | | the noise-floor stream adds ~3 min to the old run; fp32 logits add seconds |

The resident executor needs about 20.6 GB of the 24 GB and llama.cpp Q8_0 about 21 GB,
so no two GPU jobs can overlap; run them one after another.

## Order of GPU runs

1. `qwen4-ptq.py evaluate` for the KL table (optional; it is the existing job with the
   floor next to it).
2. MMLU shards (reference + noise floor + all ternary checkpoints in each pass).
3. One resident-executor `run --backend rust` per ternary checkpoint.
4. `run --backend llama` on the Q8_0 GGUF, then optionally Q4_K_M.

## What is and is not verified

Verified on CPU (30 pytest cases): the sandbox, scoring and extraction, prompt building,
the dataset loader, length packing, answer-position KL/agreement, the MMLU engine on a
tiny random Qwen4 (reference + noise stream, right-padding invariance, shard merge),
`qwen4-ptq.py evaluate` on the same tiny model (new report keys), the whole generation
pipeline against a fake llama-server (prepare, generate, resume, score, summary), and the
Rust example's argument, request and resume parsing (`cargo test -p tritium-nn --features
cuda --example qwen4_generate_jsonl`). The Rust example builds and passes clippy with and
without the `cuda` feature.

Not verified, because they need the GPU: the Rust example's generation loop and the IQ4_NL
swap on a real checkpoint (it reuses the calls from `qwen4_ternary_oracle.rs`), real
`llama-server` flags and response fields (`/completion` with a token-id prompt,
`stop_type`, `return_tokens`), and any throughput. The first real run should use small
settings (`--gsm8k-limit 5 --humaneval-limit 5 --chat-limit 3`, a single MMLU shard of a
`--per-subject 2` set) to check the reply fields before the long runs.

The Q8-mixer checkpoint is read through `read_ternary_layer` / `dequantized_overrides`
exactly as `evaluate` does, so it needs no change here once those understand it; the
resident executor needs matching support for it.
