# Capacity-matched controls for SALT training

Repeat the [multi-plane experiment](../planes-20261222/protocol.md)
using the same sampled examples and selection rule. Fix one-plane
integer and original STE carry at shift 4. Select shifts 2 through 6
separately by tuning loss for these measured arms.

- Raw-edge i16 independent evidence with half retention, full P2 and a
  half fine step. Replay the output-only P2 variant with a full fine step.
- STE on identical P2 trits with separate FP32 latent SGD weights per
  plane, rounding to −1, 0, 1 at application. Use the same fine step
  factor as its corresponding integer arm for full and output-only P2.
- STE on exactly the same i16 banks and half-retention rule as the full
  P2 finite arm. Approximate the hidden truncation by a linear extension
  at nonzero hidden values. All P2 arms train against the pre-division
  objective and use the original rounded evaluation.
- Same full P2 integer rule with targets mixed from 75% hard labels and
  25% teacher logits. Train a separate FP32 SGD teacher from the same
  initialization on 20,000 sampled training examples at 1/1024. Clamp
  hints to [−256,512], round to 1/24 and mix in integers. Count teacher
  parameters and setup time separately. Include hint inference in student
  timing. This arm uses extra training work and a floating-point teacher.

Also measure continuous FP32 ReLU SGD on the same network and sample order
at learning rates 2^−9 through 2^−13. Truncate the final output at evaluation
to use the same discrete decision and loss units. Record its unrounded
loss too. There is no additional optimizer state. Its weight-change counters
are inapplicable. The continuous weights are counted under execution bytes.

Test an int8 shift-update adaptation of [NITI, Algorithm 1 and section 3.3](https://arxiv.org/pdf/2009.13108v2)
using one to five update magnitude bits per layer. Set 32 integer units
per weight, with symmetric saturation, pixel inputs, hidden activation
clipped to [0,127], integer output and squared error. Compute shifts from
the peak integer gradient magnitude per layer and round updates with a
separate stochastic stream. Accumulate in i64 for headroom. This transfers
the shift rule to the lab network. The loss and backward precision differ
from the paper. Count int8 changes and direction reversals separately
from trit transitions. This baseline has no continuous master.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4 --study matched
```

Report selected seeds and all discarded candidates, paired intervals
against matched STE and the limitations of reusing the same validation
set. No official test-set or general framework claim.
