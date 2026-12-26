# Two-plane evidence at 16, 24 and 32 bits per edge

The strongest smaller bank in this validation experiment retained **16 bits
for the fine plane** and compressed the coarse plane to a tapered byte.
Its 304,896-byte model and optimizer state used 25% fewer bytes than the
406,528-byte reference. Accuracy was lower by 0.120 percentage points on
MNIST and 0.020 on Fashion-MNIST. Five seeds leave uncertainty wide enough
to include meaningful regressions. The choice was exploratory. The two
prespecified alternatives both lost accuracy on digits.

## Results

Training used the [frozen protocol](protocol.md) at
`8bbc90ee6886f58d9d4c466f07ab5786da224da0` with two workers. See
[all 400 observations](curve.csv) and [identities](environment.json).
Scores cover 4,000 held-out training images per dataset. Each row is
mean ± sample SD over five paired seeds. Loss is the mean per-example
squared error in the original integer units. The two rates are median
training examples/s on a shared CPU with diagnostics enabled. Compare
rates only within this study.

| Arm | Bytes/edge | MNIST % | Loss | Fashion-MNIST % | Loss | Examples/s, digits / clothing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 4 | 96.310 ± 0.207 | 10,478 | 83.095 ± 0.514 | 20,199 | 3,012 / 2,979 |
| Coarse exact | 3 | 96.105 ± 0.264 | 11,125 | 82.450 ± 0.469 | 20,946 | 2,125 / 2,517 |
| Fine exact | 3 | 96.190 ± 0.105 | 10,975 | 83.075 ± 0.244 | 20,367 | 2,631 / 2,172 |
| Linear 12 | 3 | 95.880 ± 0.119 | 11,543 | 82.970 ± 0.160 | 20,608 | 2,905 / 2,345 |
| Wide 12 | 3 | 95.910 ± 0.171 | 11,679 | 82.450 ± 0.639 | 21,752 | 2,561 / 2,580 |
| Linear 8 | 2 | 95.750 ± 0.218 | 11,767 | 81.925 ± 0.569 | 22,026 | 2,995 / 2,808 |
| Wide 8 | 2 | 71.435 ± 5.442 | 50,491 | 53.150 ± 24.446 | 117,301 | 4,157 / 3,330 |
| Tapered 8 | 2 | 95.910 ± 0.194 | 11,710 | 81.750 ± 1.115 | 22,215 | 2,038 / 2,177 |

The two prespecified differences against exact and the most promising
exploratory arm follow. Intervals are paired 95% t intervals over training
seeds on the same images. They exclude sampling error on new images.

| Difference, percentage points | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Tapered 8 − exact | −0.400 [−0.496, −0.304] | −1.345 [−2.292, −0.398] |
| Linear 12 − exact | −0.430 [−0.698, −0.162] | −0.125 [−0.909, +0.659] |
| Fine exact − exact | −0.120 [−0.416, +0.176] | −0.020 [−0.751, +0.711] |

## What failed

Wide 8 retained only a small fraction of small changes. Of updates
that would change a counter in the original 16-bit arithmetic, storage
rounded away 95.0% on digits and 92.5% on clothing. Fashion-MNIST seed 5
fell from 2,461 correct at 15,000 steps to **406 out of 4,000** at 20,000.
A second run reproduced all five model and bank digests, counters, losses
and scores. This intervention is unstable. A lower flip count alone
would have favored the failed arm on digits.

Keeping the fine counter exact reduced average reversals on both tasks
from 100,956 to 78,364 on digits and from 162,867 to 126,000 on clothing.
It also lost 44.9% and 43.0% of eligible counter changes. The coarse
and fine steps differ by construction. This may explain why preserving
resolution in the fine bank helps. The comparison cannot isolate that
mechanism, and CPU training was slower than the exact bank.

The 16-bit total layout needs 203,264 bytes. No independent trit array or
master weight participates in these updates. The two direction arrays
add 203,264 bytes for diagnostics only. Counts exclude the evaluation
and restart copies, input data, activations, timing and allocator
overhead. Storage clamps count overflow at the compressed representation
after the existing update clamp and half retention.

## Verification

Run the two commands below in a build slot from the project root. Use a new
output directory to repeat the training commands in [protocol.md](protocol.md)
with `--workers 2`. The paired runs checked all ten final exact model and
evidence digests against the [compact controls](../compact-20261222/replay.csv)
and all 25 exact digit measurements against the previous scale experiment.

```sh
cargo test --release --locked -p tritium-train --example ternary_discrete --example ternary_carry
python3 -B docs/experiments/eat-o/p2-state-20261223/verify.py
```

The local archive `keep/oxide-complete-1222` contains the commands and
raw results under `p2StateTest23`, `p2StateFreeze23`, `p2StateRun23`,
`p2bank23/`, `p2Digits23`, `p2StateAudit23` and `p2Repeat23`. The
54 example tests passed. No test-set selection, GPU training or change
to public EAT-O dispatch is part of this study.
