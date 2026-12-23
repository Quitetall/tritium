# Qwen4 file-backed PLE gathers

A 131,072-row, eight-way FIFO cache and a 243-entry B3 digit table
reduced the median warm CPU time spent gathering the rows used in
2,824 decode steps from 43.51 to 8.40 ms. Reversing the process order
gave 60.14 to 9.68 ms. Both are shared-host measurements. These numbers
exclude inference, request handling, model load and hashing. They cannot
establish generation throughput or a time-to-first-token improvement.

## What changed

In the original direct-mapped cache two common n-grams could evict each
other indefinitely. Comparing eight full tags admits collisions without
mixing up records. Fills can be out of order. A repeated row does not
take another slot or advance the replacement cursor. An x86-64 set
occupies 616 bytes, compared with 640 bytes for eight individual records.
The maximum Linux allocation falls from 10 MiB to 9.625 MiB. Small tables
round up to whole sets. Non-Linux platforms still bypass the cache.
The table holds packed bytes only. Each gather still checks the file
stamp and range. The lock is released during reads and decoding.

For the B3 codec, the lookup table returns five independent FP32 trits.
Each trit still participates in two original scale products and one sum.
The last pair of trits must be semantic zero. The decoder rejects
nonfinite scales and reserved codes before publishing new cache entries.
D2 has the same validation and arithmetic as before.

## Paired replay

The [replay](../../../../crates/tritium-nn/examples/qwen4_ple_replay.rs)
reads token IDs. The local P2 + Q8 + T2/B3 trace has 34 requests, 2,970
prompt tokens, 2,832 completion tokens and 26 terminal stops. All 34
output streams including any stop IDs matched the verified full-model
token hashes. One decoded response required a different segmentation
than ordinary re-encoding. The last decision of every request is not fed.
Each pass reads (2,970 + 2,832 + 26 − 34) × 16 = 92,704 rows. Every
resulting FP32 byte contributed to the same BLAKE3 digest in all passes.

Each process repeats the same workload six times, retaining the first
pass separately. The reported warm values take the median of passes
1–5 per process, then the median over eight processes. Each file
contains four mirrored blocks. New processes start with an empty row
cache. The OS page cache is shared and was never flushed.

| Order | Arm | First prefill ms | First decode ms | Warm prefill ms | Warm decode ms |
| --- | --- | ---: | ---: | ---: | ---: |
| [ABBA](passes.csv) | A, direct | 68.61 | 267.53 | 53.65 | 43.51 |
| ABBA | B, eight ways + lookup | 72.67 | 287.44 | 7.45 | 8.40 |
| [BAAB](reverse.csv) | A, direct | 101.68 | 452.86 | 87.97 | 60.14 |
| BAAB | B, eight ways + lookup | 101.98 | 453.35 | 8.78 | 9.68 |

Warm decode and prefill both improved in both orderings. In the first
ordering, empty-cache time increased. Load averages ranged from 40 to 54.
An independent syscall trace counted 39,770 then 10,413 positioned
56-byte reads per pass in A. In B it counted 38,890 then 179. Counts
were constant across all five warm passes. These are file reads, which
can hit the OS cache. They do not count SSD transactions.

## Rejected serial read change

[Single-token scheduling](single.csv) retained the new cache and decoder
but read misses serially for up to 16 rows. The first decode pass fell
from 285.37 to 87.24 ms under high CPU pressure. A further [paired
comparison](pair.csv) against the original used the same trace. Both
experiments reused pages read earlier.

We checked [16 additional traces](fresh.csv) of 512 single-token inputs
each. Each new trace generated random n-grams across different
regions of the real table. The two arms alternated which one ran first.
The first process took a median 1,531.84 ms with parallel reads versus
4,090.45 ms with serial reads. For the second process, the figures fell
to 15.07 and 10.28 ms. Page residency, other disk traffic and timing
differ across traces. This was a shared-machine diagnostic. We retained
the existing parallel miss path to avoid serializing cold lookups.

## Reproduce

Use the same checkpoint and a JSONL trace of objects with nonempty
`prompt_ids` and `output_ids`. Include final stop IDs. For a control
copy only the replay example into a clean worktree at
`6942ffdd34f3b22496e37e5d39c5f48cbe462437`. Build the two versions in
separate slots or in succession. This replay uses no device.

```bash
export RAYON_NUM_THREADS=8 CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_INCREMENTAL=0
cargo run --release --locked -p tritium-nn --features tokenizer \
  --example qwen4_ple_replay -- "$CHECKPOINT" "$TRACE"
cargo test --locked -p tritium-nn --features tokenizer qwen4_ternary --lib
python3 -B docs/experiments/salt/ple-cache-20261223/verify.py
```

The extra traces used Python `random.Random(8623498 + i)`, i = 1 through
16. Draw 514 integers with `randrange(100, 248000)`. Use one for the
prompt, then 513 decisions. The final decision is excluded as above.

Linux x86-64, i9-14900K, rustc 1.98.0. Source and input SHA-256 values
follow. The table has 8,960,200,800 bytes. Private IDs and model files
stay local. The measured table output digest is in every timing row.

| Input | SHA-256 |
| --- | --- |
| Qwen4 checkpoint manifest | `442fab5f1eefafce1d9005c89ec7b4483d1ea166df7b3e348917fd82de319e1c` |
| T2/B3 PLE table | `f8ac607e2fa4283ff98e5131cec9733aae8701b204ccb0f41ffcdd8f9b531f8c` |
| Rendered workload source | `186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14` |
| Reference responses | `d763971db2b981b4f7d61ac67fb3217cd37981b9aa4eaa5b31918fc0933d0e67` |
| Serial token trace | `bfcb6b3f5f94468f07317acddea7f8df305e06d6a29365a051197b0e23aac6ff` |
| Decoder and cache source, B | `f9b0de6fcd77eb12bde0faea74097493577c56183fc988b5500470e54e1d3b83` |
| Replay source | `e36b3fe1276fbea7fee2bb62c2875479868043884a917122635b10223002a79d` |
| A binary | `f35afd899377cdc6674bb01b99733fbd37a17886c88d036e3efa490d5bf76072` |
| B binary | `f45f7e7dcc79bcb2adfaec753e594df3be5a775d51d1b55da683972de2f81300` |
| Rejected serial binary | `322559ed2e55ccfbfdaf76daeaabf55b36abcc713b5c936a4b9e7c52851513ee` |

The local evidence directory `keep/oxide-complete-1222` includes
`pleExact23`, `pleExact23b`, `pleExact23c`, `pleCalls23`, `pleSerial23`,
`plePair23b` and `pleFresh23`. The initial count check incorrectly
expected 92,688 rows and stopped. Correcting the arithmetic to 92,704
preserved the binaries and all inputs. An initial serial comparison
failed to parse a shell expression before running. See the local ledger
for the retokenized development trial and its limits.
