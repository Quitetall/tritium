# Paper IV · Integer screening, joint DeltaNet and expert staging

Follow [the bandwidth study](qwen4-bandwidth.md) and
[ADR 0214](../adr/0214-qwen4-integer.md). Local development evidence
on one RTX 4090 and the 40-layer Qwen4 35B A3B P2 + Q8 + T2/B3 model.
All controls use the same checkpoint and overlapped prepack. No changes
to model files, production defaults, release or performance admission.

## Question and method

Can integer arithmetic accelerate the vocabulary pass after accounting
for uncertainty in the input itself? Does combining QKV and Z reduce
the cost of decoding? Does staging the expert input help enough to
compensate for shared-memory traffic and synchronization?

Set A to Tritium/keep/q4-integer under the artifact root. Use the
release qwen4-long ignored feedback_parity test with QKV_PHASES=1.
See env.sh, arms.sh, sweep.sh and the job scripts and logs. See
[0213](../adr/0213-qwen4-bandwidth.md) for the previous parallel
cutoff. The launchers use the existing qwen-ring-0101 watch and guard
scripts and a GPU lease. They log each arm separately. Check arm_exit
and test results even if the outer job succeeds.

Each model load starts with a full-logit greedy reference on the
five-token prompt [760, 6511, 314, 9338, 369]. Repeat on the first 256
tokens of engine-contract.md. For each prompt, compare two further
generations with all 128 reference IDs and the hash of the next full
FP32 logit row. Compare again to the original exhaustive process across
configurations. The reference warms the embedding cache. Divide 127
decisions by wall time after the first prediction. Exclude model load,
prefill and the continuation hash. Times are sensitive to host activity,
fixed ordering and warm caches. These are diagnostic runs.

The last two columns in timing tables give median DeltaNet projection
and expert times in milliseconds from four separate short-prompt steps
with CUDA events. The instrumented path always uses an exhaustive
head. It is inappropriate to subtract these event times from graph
replay times or interpret them as physical DRAM counters.

## Figure U · The price of input quantization

Run python -B scripts/qwen4-screen-check.py. The 96 deterministic CPU
trials cover 12288 rows, zero input, ties, near ties and varied dynamic
range. Signed INT8 weights use a row scale. A single activation scale
sx covers all 2048 columns. Two integer accumulators can reuse a weight
load by encoding the remaining activation error at sx/252.

| Screen | BF16 rows recomputed |
|---|---:|
| L1 weight residual | 3050 |
| L1 and L2 weight residual | 2455 |
| One input byte | 3218 |
| Two input bytes | 2458 |

No interval violations or changed winners on these fixtures. The CPU
check uses higher precision for some bound calculations. It is a stress
test of the rule, not a proof about all device inputs. Exact BF16
refinement preserves the reference lane order for the surviving rows.

In the first model trial, one short-prompt decision retained 37150
rows. Keep the distribution as well as the mean. The additional
uncertainty comes from the distance between original and reconstructed
activations. Use the actual measured residual norm after quantization.
The signed dot maximum of 33032192 fits i32. The second byte changes
the Ada integer bounds kernel from 24 to 30 registers with no reported
spills in either build (regs2.log and regs3.log, ptxas -v -arch=sm_89).

## Table U · One-byte control

Run trial.sh. The executable built with working changes over a4e2477e
corresponds to 8c8c95ee. The base arm is exhaustive. Parallel is the
previous tight screen with parallel cutoff. Int uses DP4A, delta fuses
QKV and Z, expert stages the input and streams the packed words. Both
combines delta and expert with the parallel head. All adds DP4A.
The desktop load rose late in this block. Compare both and all to
their repeated runs before attributing a regression.

| Arm | Short tok/s | Text tok/s | DeltaNet ms | Expert ms |
|---|---|---|---:|---:|
| trial base | 159.87, 160.07 | 146.94, 145.58 | 1.485 | 1.636 |
| trial parallel | 173.69, 173.20 | 158.92, 156.48 | 1.480 | 1.626 |
| trial int | 171.17, 171.08 | 155.79, 157.71 | 1.522 | 1.690 |
| trial delta | 174.64, 173.43 | 158.81, 159.58 | 1.392 | 1.639 |
| trial expert | 173.92, 174.36 | 159.69, 159.72 | 1.490 | 1.596 |
| trial both | 153.65, 153.21 | 135.94, 137.48 | 1.436 | 1.796 |
| trial all | 152.49, 152.84 | 141.36, 140.92 | 1.683 | 1.599 |

For the short prompt the individual delta arm reduced instrumented
projection launches from 90 to 60 across 30 DeltaNet layers. This is
one grid per QKV/Z pair with a shared input address. Each warp still
evaluates a separate output row. The output projection depends on the
recurrence. The expert kernel stages activations and uses a streaming
cache hint on packed weights, preserving layout and arithmetic. Its
event times do not establish an increase in DRAM bandwidth.

## Table V · Differential checks on the final kernels

Use the final sm_89 image root as the argument to
`python -B scripts/qwen4-integer-check.py IMAGE_ROOT` under the
same monitored lease as small.sh. The script verifies both PTX
digests and device capability before launching. Source aeece3ec,
ptx5.log and regs5.log. All 21 entry points passed the ABI check
and assembled for sm_75, sm_80 and sm_89. Physical runs used Ada only.

| Comparison | Result |
|---|---|
| DP4A bounds against BF16, 4096 rows × 32 inputs | 131072 enclosed scores |
| Greedy choice after exact refinement | 32/32 matched |
| Joint QKV/Z against ordinary Q8 GEMV | 12288 equal outputs at each of 2, 4, 8 and 16 warps |
| Staged P2 against the original two-plane kernel | All eight width and warp configurations matched |
| CPU packed addressing against unpacked integer oracle | 192 rows matched |

The tiny nonzero and zero input cases refine every row. The P2 test
uses four nonsequential expert IDs, both stride modes and random
trits. Run python -B scripts/qwen4-expert-check.py for the independent
CPU layout check, including the scale transition and poisoned padding.
These are correctness tests. They cannot establish a model speedup.

The initial single-byte model used 8c8c95ee. The second-byte version
was committed in 9ae702be. Expert group sizes followed in c55ab4c8,
then aeece3ec shared row-packing code. second.sh, grid.sh and final.sh
timed out on admission before generating tokens. During retry.sh the
pressure monitor observed wmd-play starting and stopped our process
with status 75. Exclude those incomplete attempts. No existing client
or user service was stopped.

## Disposition

Seven first-pass model arms passed. Recompute Table U with
`python -B "$A/table.py" trial`. For each arm it checks both the ID
arrays and continuation hashes against the first exhaustive process.
The best single short-prompt observation was 174.64 tok/s with the
parallel head and fused DeltaNet. The best text result was 159.72
with staged experts. The one-byte DP4A head did not beat the existing
parallel screen. Do not average the two-byte CPU and GPU primitive
results into the earlier model trials.

The corrected two-byte screen passed the synthetic GPU differential
tests. End-to-end parity and speed on that build remain open. quiet.sh
and resume.sh also timed out waiting for low utilization. Ten probes
using python -B scripts/ada_performance.py probe denied qualification
for both models. Probe 10 saw 21823 MiB free and 42% utilization.
Other active clients included desktop graphics. Keep 180 generated tok/s
on Qwen4 and 800 on BitNet open. No BitNet rate was measured here.

Use `bash "$A/continue.sh"` for the guarded model follow-up while
the executable in Tritium/expire/q4-integer remains available.
It checks the recorded SHA-256, takes one lease per configuration,
and writes a fresh log. Run under a bounded detached job on this host.
The launcher uses the existing watch and pressure guard from
Tritium/keep/qwen-ring-0101. After expiry rebuild the ignored test as
in testbuild.sh on aeece3ec with the ptx5 images and other digest-pinned
modules. The release build passed CUDA Clippy and 120 tests with two
ignored. Current numbers are development evidence only.
