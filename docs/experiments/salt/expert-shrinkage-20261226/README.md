# Fixed-size SALT experts on Qwen4 35B A3B

**Doubling the calibration set helped more than adding background
activations.** At 12.5% additional trit and scale bytes per expert,
doubling the sequences used to choose the third-plane rows reduced
layer output error on all 48 check sequences. The reduction was
2.84% on the evaluation panel. This is an exploratory result. The
primary test of the activation prior did not pass.

The [frozen protocol](protocol.md) and [CPU experiment](../../../../scripts/salt_shrinkage.py)
were committed in `4bfba5ffe5f416356067b920d9f392a380b97dd4`.
All 256 layer-zero experts used the original fitted P2 and P3 values,
G128 scales, fixed top-eight routes and Q8 shared branch. Only the
selection of full rows changed. The run reproduced every original
refit mask, expert calibration loss, and corresponding mixture in the
[earlier study](../expert-cap-20261223/README.md).

## Check panels

The table shows percent reduction in the sum of squared mixture errors
relative to the named control. Positive values favor the change.
Each row contains 16 paired sequences. Intervals resample whole sequences
10,000 times within each panel. They describe variation within this
fixed sample. Training and check panels are separate.

| Change at 12.5% | Panel | Reduction | Paired 95% interval | Wins |
| --- | --- | ---: | ---: | ---: |
| Add prior to 32 sequences | Even evaluation rows | 0.32% | −0.06 to 0.76% | 9/16 |
| Add prior to 32 sequences | Calibration offset 7 | −0.05% | −0.28 to 0.23% | 3/16 |
| Add prior to 32 sequences | Calibration offset 8 | 0.18% | −0.19 to 0.60% | 10/16 |
| Increase 16 to 32, direct | Even evaluation rows | 2.84% | 1.98 to 3.82% | 16/16 |
| Increase 16 to 32, direct | Calibration offset 7 | 2.65% | 1.86 to 3.51% | 16/16 |
| Increase 16 to 32, direct | Calibration offset 8 | 2.52% | 1.94 to 3.11% | 16/16 |

The prior missed both parts of the decision rule. Its evaluation interval
crossed zero and error increased on offset 7. It changed all 256 masks
at this budget. The larger direct fit changed 253 masks and reduced
the number of experts with no calibration hits from four to two.
Experts 6 and 10 still used the weight fallback. Direct32 increased
error on the original fit panel by 5.90% and reduced it by 22.33%
on the newly included offset 6. Both are in-sample measurements.

The next table shows how much of the P2 to P3 error gap each method
recovered on the even evaluation rows. P2 relative squared error was
0.00360726 and P3 was 0.00158398. With 32 sequences and no prior,
the middle budget reached 0.00244252.

| Extra trits and scales | Direct16 | Prior16 | Direct32 | Prior32 |
| --- | ---: | ---: | ---: | ---: |
| 6.25% | 34.09% | 34.79% | 36.61% | 36.84% |
| 12.5% | 54.03% | 54.86% | 57.57% | 57.95% |
| 25% | 77.65% | 78.59% | 81.52% | 81.88% |

The [full records](trials.jsonl) include the 12 assignments and two
uniform controls on five panels. Offsets 7 and 8 come from the original
calibration file and may have influenced P2. The 16 even evaluation rows
are distinct from those used for this fit. These results describe one
layer under fixed routing. Perplexity, task scores, production memory
traffic and inference rates require separate measurements.

## Physical storage

For the preregistered Prior32 assignment at 12.5%, the Rust writer
and strict reader agreed on all 512 tensors in both [packages](physical.json).
The decoded digest changed from the prior study and agreed across codecs.
The byte counts match the original layout exactly.

| Codec | Serialized bytes | Indexed resident bytes | Serialized bits per routed weight |
| --- | ---: | ---: | ---: |
| D2 | 482,152,512 | 482,129,920 | 4.7898 |
| B3 | 397,217,856 | 397,195,264 | 3.9460 |

The indexed figure is a layout calculation. The 3,342,336-byte shared
Q8 path and all other layers lie outside both packages. The B3 trits
and scales account for 12,386,304 bytes per single top-eight call.
If eight consecutive tokens could reuse each expert perfectly, that
figure would average 9,072,756 bytes per evaluation token. The counts
on offsets 7 and 8 were 8,934,786 and 8,950,284 bytes.

## Reproduce

Use the [commands and controls](protocol.md#run) on the pinned inputs.
The recorded run used Python 3.14, PyTorch 2.11.0+cu130, Transformers
5.27.0.dev0, four CPU threads on an i9-14900K and the reference
convolution and gated-delta implementations, with CUDA hidden.
Elapsed time was 1,922.37 s with 4,543,708 KiB peak RSS under host
contention. This timing includes panel capture and staging. It excludes
the subsequent physical verification. The archived Rust serializer
matches SHA-256 `3b13ec4a1cc9cdbf6db6732a5997049a7ac9cac5979e04387dbe370338296b25`.
The private 484,442,112-byte staging file was removed after verification.

To recheck the [summary](summary.json) without a model or GPU, run

```sh
python3 -I -B docs/experiments/salt/expert-shrinkage-20261226/verify.py
```

The local experiment ledger records `sx11-pins`, `sx11-focus`,
`sx11-freeze`, `sx11-run`, `sx11-independent`, `sx11-verify` and
`sx11-private-tidy`. Keep Direct32 as the next comparison point.
No format, runtime schedule or model change was made.
