# CUDA Rust replacement checks on the RTX 4090

This report covers the [14 retired files](https://github.com/Quitetall/tritium/tree/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels)
under [ADR 0205](../../../adr/0205-ada-migration-criteria.md).
The [declaration inventory](../ada-replacements-20261224/README.md)
maps 334 declarations to 333 names and 2,793 argument slots.
[Replacement records](replacements.csv) link those names by module
to the corrected PTX pins, representative cases, numerical comparisons,
model checks and runtime image reports for each target.

The hardware was one GeForce RTX 4090, capability 8.9, UUID
`GPU-1790118a-a6d7-4eaf-fcac-dcacac5f4351`, driver 620.85.02.
All three PTX targets ran on this card. **Physical Turing and Ampere
qualification remain unknown.** These results cover correctness.
[Work order 0062](../../../plans/0062-cuda-rust-milestones.md) requires
separate throughput, quality, release and physical-device decisions.

## Which code ran

The [corrected producer](../barrier-duplication-20261225/README.md)
at `8a9021e8d8a27be99555f3c9339968495cf2cf77` disabled
JumpThreading for the CUDA Oxide device crates. The device build used
Rust 1.99.1, CUDA Rust `6450374d9b346a46c0de11f283ebd4d8db036622`
and CUDA 13.5 tools. The host checkout pinned Rust 1.98.0.
[Two independent builds](../barrier-duplication-20261225/bundles.csv)
matched PTX, assembled code and archive bytes for SM 75, 80 and 89.
The unpacked producer crate also reproduced all three archives.
The [nine repeats](rerun.csv) at
`f06498b9944d1d72d4ca580c970d3d69729366ca` cover the lint
fix to the absent-device assertion in the training adapter.
They add 72 test executions outside the main totals.

The [host cache fix](https://github.com/Quitetall/tritium/pull/277)
makes the Cargo build depend on the checkout root and the existing
release source identity. The offline switch test caught stale image
tables across worktrees and fixed mounts. The device source, PTX,
launch ABI and kernel selection are unchanged by that fix. The
[cache regression](../../../../tools/check_cuda_pin_cache.py) exercises
the host build dependency on a CPU.

The integrated check also includes the [EAT-O research](https://github.com/Quitetall/tritium/pull/278).
The 20 changed paths are examples, evaluation scripts, tests and records.
The exact research patch matches before and after source retirement.
The incomplete earlier build and control attempts remain in the record.
The [compiler check](https://github.com/Quitetall/tritium/pull/279)
adds detection of wrapped compiler invocations and explicit NVRTC
dependencies. It changes the source scanner and tests only.

The driver traces each resolved all 422 production entries in 16 modules.
The seventeenth module contains one isolated qualification entry.
Checks covered its declaration, assembly, digest and exclusion. No
deliberate fault was armed or executed. Resolving an entry establishes
that the driver found it. Use the numerical and behavioral tests for
execution evidence. The mapping does not assert branch coverage.

## Results and exclusions

The [coverage table](coverage.csv) groups repeated checks by PTX target
and suite. A group may contain several tests. The columns count
executions, including repeated fixtures across targets and tools.

| Check | Groups | Plain | Memcheck | Synccheck |
| --- | ---: | ---: | ---: | ---: |
| Components, including host-only cases | 588 | 1,038 | 981 | 981 |
| [Numerical comparisons](comparison.csv) | 153 | 2,509 | 2,509 | 2,509 |
| [Model checks](models.csv) | 88 | 88 | 0 | 0 |
| Driver traces | 3 | 36 | 0 | 0 |

The first three rows account for the 829 groups. Each accepted
sanitizer process reported zero errors. In the component row,
2,002 executions in 279 groups shared the device
with a monitored background client. The limits applied throughout
those small correctness checks. The long attention runs, comparisons,
model controls and traces required a free device. The [attempt log](attempts.csv)
also retains 64 held, 125 interrupted, 4 failed and
1 unverified attempts. None contributes a pass. Earlier
[divergent barriers](../barrier-duplication-20261225/README.md) and
the [rejected fused RoPE arithmetic](../rust-controls-20261223/README.md)
remain recorded.

The [boundary checks](boundary.csv) include the full 1,024, 4,096 and
16,384-token sparse-attention contexts. The 30 plain host comparisons
matched 150,528 of 150,528 greedy decisions. Across all nine
target and mode combinations per attention variant, the recorded
measurements agreed with the corresponding plain run. The largest
relative L2 errors were 1.255e-06 on dense positions and 0.001053
on sparse positions. The largest sparse mean was 1.065e-06.
The indexer, crafted selections, dense executor and batched prefill
were checked separately. The latter compared chunks of 256, 7 and 1
across 4,096 input tokens and eight continuation steps.

All nine 300-step training probes went from 0.26146 to 0.02682.
The separate EAT-O checks compare trits and signed optimizer evidence, resume
from checkpoints and train from a device tape. The integer matrix
checks exercise the production candidate, cache and fallback.
A smoke loss or a selected tile in an instrumented run cannot establish
training superiority or inference speed.

## Model controls

The [11 control runs](controls.csv) used the SM 89 bundle. Qwen4
35B A3B P2 + Q8 + T2/B3 matched the frozen 34 responses twice in
each mode, including generated token hashes, text, usage and stop
reasons. MTP accepted 3,268 of 3,736 proposed tokens.
The serial and speculative processes peaked at 17,388 and
18,906 MiB of sampled device memory. The prepack index changed
after a remount. The verifier checked all 43 checkpoint files, the
new file identity, 80 original records and a byte-identical
14,092,861,440-byte expert payload. The profile was rebound to that
index solely for correctness. Fresh calibration and the historical
five-block comparison remain separate performance requirements.

Qwen3.6 DFlash W4 matched all 256 greedy tokens on the control prompt.
BitNet b1.58 2B4T I2_S matched the 109-token Transformers prefix
and measured perplexity 1.403205 against 1.402832 on the acceptance
fixture. Both the default and forced fallback paths were checked.
The real-model controls also checked 1,785 exhaustive head decisions,
5,626 long-context decisions and the teacher-logit digest. Those
controls exercise the cold, refreshed, cached and damaged-cache paths.
They do not establish a sustained rate or a comparison with other engines.

## Check the evidence

From a clean checkout, use the standard library to verify the table
digests, the historical declaration map, the pinned image inventory,
the required targets, suite counts, control coverage and exclusions.

```sh
DIR=docs/experiments/cuda/retirement-20261227
python3 -I -B "$DIR/verify.py"
python3 -B -m unittest scripts.tests.test_cuda_replacements scripts.tests.test_cuda_launch_abi
just cuda-source-free
```

The [input index](inputs.csv) identifies the build and test scripts,
images, executable inventories, fixtures and verification programs.
Raw commands and logs are kept under `Tritium/keep/oxide-a-1226` in
the project artifact store. The campaign directory is `campaign10`.
The queue paused between tests while waiting for shared build slots.
`previous-pool/inputs.sha256`, `previous-wd/inputs.sha256`,
`previous-oneoff/inputs.sha256`, `previous-two/inputs.sha256`,
`previous-pause22/inputs.sha256` and `previous-scheduler/inputs.sha256`
preserve the previous logs and exits. The scheduler checksum changed
between tests after 827 groups. The queue refused that invocation.
After inspection, `gpu24.sh`, `resume24.sh` and `queue24.sh` resumed
with the updated checksum. The queue checked for a free slot before asking the existing
scheduler for one. The original runners rechecked host and device
conditions after getting that slot.
Admission thresholds, test cases, the device lock and pressure stops
stayed in place. Interrupted checks received no credit. The combined
[scheduling record](queue.sha256) binds these additional scripts and
the final stop and completion evidence.
The independent report SHA-256 is
`a936d58cd8124e63e0c402c1dd938d83bdf9f5fec0a0a8428cabc73e0e6e30cc`. With the retained files, supply the parent
`Tritium/keep` directory to verify raw receipt hashes, outputs,
telemetry, exclusions, test names and links to the actual images.

```sh
python3 -I -B "$DIR/verify.py" --raw "$TRITIUM_KEEP"
```

For a new build, follow the [kernel guide](../../../../crates/tritium-cuda-kernels/README.md).
Run `just nvcc-free` on each target, then `just cuda-runtime`
and `just cuda-sanitizers` on a free device. The two runtime commands
exercise selected regressions. Keep the full suites, including the
independent model and boundary checks, for any changed image.
