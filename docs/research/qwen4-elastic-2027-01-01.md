# Paper IV · Elastic context and windowed verification

Local development probes, RTX 4090, 40-layer Qwen4-35B-A3B P2 + Q8 +
T2/B3, [ADR 0210](../adr/0210-qwen4-elastic.md). Run directory under
the artifact root is Tritium/keep/qwen-elastic-1231. Each launcher has
a .sh, .log and .exit. The first build stopped on a shadowed Rust
variable, fixed in diag2. GPU tests ran individually under gpu-lease with
pressure monitoring. Display clients and overlapping builds invalidate
quiet performance qualification. Physical Ada only. CUDA Rust images
assembled and passed launch signature checks on SM75, SM80 and SM89.

## Figure I · Physical backing versus logical context

Run the ignored qwen4_practical cache_logits test as in checks.sh with
CTX=131072. The first diagnostic (binary SHA256 prefix 29e19776, parent
1424c032 plus implementation in 6634eee0) requested physical KV for the
prefix, retained mappings on reset and extended them when needed. On FP16
with TRITIUM_QWEN4_ELASTIC=1 the device KV payload grew from 0 to 80 MiB
at 2,049 tokens then 120 MiB at 4,097. Static FP16 took 2,560 MiB. Compare
with analysis.py checks.log. All four logit hashes matched, 128 positions
total. The live graph probe growth.sh at 6634eee0 grew from 40 to 80 MiB
during decode after token 2,048 and reproduced eight decisions on reset.
These are mapped KV bytes only. The index, scratch, weights and tier
admission still follow the selected maximum. Host pages remain eager.

| Device KV at 128K | MiB | Greedy matches vs FP16 | Mean NLL |
|---|---:|---:|---:|
| FP16 | 2560 | 128 | 1.26355 |
| INT8 | 1360 | 127 | 1.25397 |
| K8/V4 | 1040 | 123 | 1.23968 |

Teacher forcing used Rust and the serving contract, 32 steps per input
at two offsets. The Rust fixture is the source at compile time. Compare
within this binary only. The NLL differences cannot rank quality on a
population. Keep K8/V4 experimental. No value rotation was used.

## Figure J · Mapped appends and the draft window

With CTX=262144 the DMA arm matched direct mapped writes bit for bit in
both FP16 and K8/V4 across those four probes. Mapped K8/V4 matched 124
of 128 device FP16 decisions, NLL 1.25693. Staging rounds through half.
With anchor reuse, whole HTTP timings from timing.sh on 6634eee0 were
7.52/7.39, 9.31/9.57 and 7.83/8.05 seconds (direct/DMA) at 4,182,
4,944 and 4,291 tokens. No consistent improvement. Bulk copies here use
a temporary chunk and preserve the original mapped attention path.

In window.sh a 32K FP32 target with elastic backing and 1,024-cell draft
attention matched all 35 serial decisions at 4K. Keep lengths 1 to 4
reproduced the next eight full serial logit vectors in every case.
In long.sh the same window at 16,384 tokens matched 63 serial decisions,
accepting 33 of 86 proposed tokens. These tests exercise a packed draft
and forced depth three. Adaptive dispatch still requires its own evidence.

The e240d943 skip.sh follow-up omitted entire draft prefix chunks that
cannot reach the first draft attention window. It reproduced 63 serial
tokens and the same 33/86 acceptance. The window bounds reads and score
scratch. It does not reclaim the draft KV allocation.

## Figure K · Strata comparison

[Strata v0.2.48](https://github.com/Niko1221/Strata/releases/tag/v0.2.48),
Linux x86_64 CUDA 13 q4-lite package, engine 0.1.100. Archive SHA256
ae8024377b385de0308891b8dd99cb6ee920e7b3ed073f52de86cdcf63a2dcea.
Used [conversion tools](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/terminal/tools)
at 0ad1f3d, qwen4_split_gguf and iq_pack --compat-bf16, and make_profile
--no-base --n-layer 40 --n-expert 256 (interleaved, no training trace).
Source model family Qwen4-35B-A3B. Strata has a different weight format,
expert placement and speculation policy. Do not report an engine-only
speedup. No original weights or local prompts were uploaded.

**Same source Q8.** Original three-shard Q8_0 GGUF on Tritium CPU versus
Strata CUDA+CPU from that GGUF. Packing changed 122 tensors by rounding.
A 3,000-slot trial (str4.sh) produced the same 16 greedy IDs as the
Tritium CPU reference (host.sh). The latter took 165.264 s for the last
15 decisions with concurrent work. Strata reported 4.80 tok/s. At 64
tokens and 4,851 slots, str6.sh reported 4.68 tok/s. No direct comparison
to a Tritium Q8 GPU run is possible with this server.

**Same hardware pilot.** Five-token prompt [760, 6511, 314, 9338, 369],
64 greedy outputs, 2,048 capacity, no EOS stop. Use paired_generation
with QKV_NEW=64, and compare pair, pair2, q4run, q4repeat and repeat logs
using pilot.py. Each launch reloads. Tritium's CUDA P2 + Q8 + T2/B3 path
uses prepacked experts and serial greedy decoding. Strata uses the local
Q4_K_M requantization of Q8_0, --spec 2, suffix proposals, FP16 KV,
--kv-grow and auto cache with 2,304 MiB reserve (8,747 of 10,240 slots).
No separate MTP weights were supplied to Strata. The latter uses CPU
workers for missed experts. Different continuations imply different
expert routing and acceptance rates.

| Configuration | Five rates, tokens/s | Median | Distinct continuations |
|---|---|---:|---:|
| Tritium | 59.76, 76.27, 67.00, 77.37, 77.29 | 76.27 | 1 |
| Strata Q4_K_M | 65.24, 63.77, 146.55, 117.99, 157.64 | 117.99 | 3 |

Tritium measures 63 decisions after the first. Strata reports 64 divided
by its own decode timer. Recalculated rates use its rounded milliseconds.
Strata was faster at the median. Its CPU pool time varied substantially.
The short fixture, different quantization and non-identical timers make
this a pilot. Next compare matched teacher-forced traces with longer
prompts, matched speculation and a controlled expert profile.

**Counterevidence.** Prep and pack first missed Python dependencies.
strun used a redundant generate argument. str2 lacked --spec, str3 lacked
the expert profile. str5 stopped at 958 MiB free. Retried using the larger
reserve above. Initial Rust compile hit a shadowed variable. Retain those
logs. The nine availability probes (probe.json through probe9.json)
denied the separate quiet performance runs. Display clients, active
services and free VRAM below 22,000 MiB were present. Neither 150 tok/s
Qwen4 nor 800 tok/s BitNet is qualified by the pilot.
