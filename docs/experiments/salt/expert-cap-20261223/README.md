# Fixed expert payloads on Qwen4 35B A3B

Giving **every** expert 12.5% more trit and scale bytes recovered
**51.24% and 53.47%** of the P2 to P3 error gap on the two check
panels. Recomputing the down-row choices after changing the gate/up
channels improved all 32 sequences at that budget. The relative loss
reductions compared with the simpler output ranking were 0.56% and
0.65%. The larger gains came from using activation and output information
in the first place. The reductions compared with ranking by weight
error were 9.80% and 12.03%.

The [frozen protocol](protocol.md) and experiment were committed as
`426b7e2fe0878221fe466808cb7841a2ed9df5a1`. The run used all 256
experts in layer zero, fixed routing, the Q8 shared path, BF16 source,
the existing P2 codes and scales, and a fitted third plane. The two
panels had 16 sequences each and 256 tokens per sequence. They came
from a calibration file and could have influenced the original P2
checkpoint. The [per-expert and mixture results](trials.jsonl)
cover 256 experts, three panels including calibration, and 11 assignments.
Preserve the distinction between this error proxy and model perplexity,
task scores, or inference speed.

## Output error

Recovery equals the fraction of the reduction in relative squared
mixture error from P2 to P3 achieved by an assignment. Compare within
a panel. Offsets 4 and 5 are different from the earlier reserve panels.
The earlier assignment's overrun rates are not paired quality controls.

| Panel | Extra payload | Weight | Output | Refit | Refit error | Refit wins over output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6.25% | 24.14% | 31.11% | 31.59% | 0.002866554 | 15/16 |
| 4 | 12.5% | 37.41% | 50.52% | 51.24% | 0.002483438 | 16/16 |
| 4 | 25% | 59.27% | 73.93% | 74.69% | 0.002026068 | 16/16 |
| 5 | 6.25% | 23.87% | 32.60% | 33.27% | 0.003101071 | 16/16 |
| 5 | 12.5% | 36.73% | 52.67% | 53.47% | 0.002661953 | 16/16 |
| 5 | 25% | 57.77% | 75.66% | 76.42% | 0.002163040 | 16/16 |

P2 and P3 relative squared errors were 0.003482632 and 0.001532598 on
panel 4, and 0.003824270 and 0.001650343 on panel 5. The 12.5% refit
recovered 85.89% on calibration. Its much lower recovery on both new
panels argues for more representative calibration before adoption.
Four experts received no calibration tokens and used the weight fallback.
At the smallest budget the refit lost one comparison on panel 4.

## Logical demand and physical bytes

At 12.5% every expert has 12,288 tiles with 27,648 planes in total.
Each full B3 plane costs 52 packed bytes and four scale bytes. Every
eight-expert routing choice therefore needs 12,386,304 trit and scale
bytes when read once per call. Ideal reuse within eight tokens lowers
the average to 9,104,886 bytes per token on panel 4 and 9,114,714 on
panel 5. The same 12.5% ratio holds relative to P2 with that reuse.
These are logical demands. The bound says nothing about actual cache
misses, read amplification or GPU latency.

The [Rust round trip](../../../../crates/tritium-format/examples/salt_v2_expert_roundtrip.rs)
encoded both codecs for the 12.5% refit in memory and reopened each with
the strict reader. Every one of the 7,077,888 planes reproduced the
original trits and both FP16 scale bit patterns. All 512 tensor
identities matched between codecs. The separate Python check decoded
the D2 payload, rebuilt B3 and checked each hash and allocation mask.
The [physical record](physical.json) includes both package IDs and the
aggregate semantic digest.

| Item | D2 bytes | B3 bytes |
| --- | ---: | ---: |
| Packed trits | 452,984,832 | 368,050,176 |
| Scales | 28,311,552 | 28,311,552 |
| Allocation map | 786,432 | 786,432 |
| Package headers, metadata and padding | 69,696 | 69,696 |
| Serialized package | 482,152,512 | 397,217,856 |
| Indexed resident requirement, including 47,104 rank bytes | 482,129,920 | 397,195,264 |

These packages contain two named matrices per routed expert. The
3,342,336-byte shared Q8 matrices and all other model tensors are
outside them. B3 saved 17.62% of the serialized D2 bytes with the
same weights. The aligned package used 3.9460 bits per routed weight
in B3 and 4.7898 in D2. The resident requirement is the strict reader's
indexed layout calculation. No device allocation is inferred. Only
the middle refit point was serialized. The verifier gives calculated
sizes for other depths using the same 512 tensor names and geometry.

## Reproduce

The [experiment commands](protocol.md#reproduction) used four CPU
threads with PyTorch 2.11.0+cu130 and reference convolution and gated
delta implementations. The CPU pass took 439.50 s and peaked at
4,191,748 KiB RSS. The staging buffer was 484,442,112 private bytes.
In the same build slot after regenerating the fitted rows, use

```sh
cargo test --release --locked -p tritium-format --example salt_v2_expert_roundtrip
cargo run --release --locked -p tritium-format --example salt_v2_expert_roundtrip -- "$STAGING"
```

To check the saved outcomes without models, CUDA or PyTorch, run

```sh
python3 -B docs/experiments/salt/expert-cap-20261223/verify.py
```

Local run identities in the experiment ledger are saltCapInputs23,
saltCapTests23, saltCapFreeze23, saltCapRun23, saltBytesBuild23b,
saltStageRead23 and capPhysicalAudit23. No weights, activation data
or request text are included.
