# Can averaging loss across a bin improve direct ternary learning?

Follow the [finite probes](../p2-probes-20261226/results.md). The
network, evaluation, two deployed trits, integer arithmetic and output
credit stay fixed. Freeze the implementation, this protocol and the job
schedule in Git before reading new training results. This CPU study is
separate from the public optimizer, device migration and performance gates.

## Two interventions

Use the [direct two-counter bank](../p2-levels-20261223/protocol.md).
Each edge stores the current integer numerator q from −4 through 4 in
four bits, with one six-bit evidence counter per legal direction. No
master weight, STE or history of gradients participates in the direct
rules. A transition changes q by one, including balanced carries.

**Bin average.** Let the current hidden sum be r and the input pixel
be x from 0 through 255. For nonnegative r, consider all 768 integer
sums in its activation bin h = floor(r / 768). They all have the
same activation, logits and loss. Hold the rest of the network
fixed. For each legal move of q by one level, average the reduction
in raw squared loss across these 768 sums. An upward step crosses
the bin in exactly x cases. A downward step does so in x cases
when h is positive and in zero cases at h = 0. In symbols,

```text
linear = 2 sum(error * output_weight)
square = sum(output_weight^2)
up     = x * (−linear − square) / 768
down   = x * ( linear − square) / 768    if h > 0
```

Truncate signed credit toward zero. A negative sum cannot enter a
positive activation in one move, so give it zero credit. Measure actual
loss at the original sum for evaluation. This is a deterministic average
of finite loss changes under a uniform hypothetical remainder. The
actual remainder can have a different distribution. There is no claim
of exact improvement for a single deployed update. Simultaneous
transitions can interact.

**Excess evidence.** When a counter reaches 64, clear both counters
and move one level as before. In the retention arms, seed the same
direction with half of the excess above 64, rounded down, capped at
32. Discard the seed if a further move in that direction is illegal.
This reuses some prior evidence at a new level. It cannot cause a
second move by itself. Apply this rule to both layers. Keep all
diagnostics outside the persistent bank.

## Frozen design

| Rule | Hidden credit | Reset |
| --- | --- | --- |
| probe8 | Nearest reachable activation change, radius eight | Clear |
| probe8_keep | Same | Half excess |
| bin | Bin average | Clear |
| bin_keep | Same | Half excess |
| ste | Previous joint STE with integer latent | Original |
| carry | Previous finite-credit integer latent | Original |

Read only the four training IDX files from the
[input inventory](../transfer-20261222/input.sha256). Leave the official
test split untouched. Use the previous seeds, 128 hidden units, output
divisor six and training pool 0 through 54,999. Restart from the
203,264-byte bank halfway through each job. No optimizer state may
live outside it.

1. On MNIST seed 101, compare all 12 hidden shifts (0 through 11) at
   fixed output shift 7 for each of the four direct arms. After 10,000
   examples, choose minimum loss on indices 55,000 through 55,999,
   breaking ties by smaller shift. Flag boundary choices. Verify the
   probe8 grid against the previous study. Record all choices before
   validation.
2. For both datasets and seeds 1 through 5, test each direct arm at
   its selection and at (7, 7), sharing identical jobs. Include the
   tied carry and STE controls at (1, 1). Rotate the order by seed and
   reverse even seeds. Train for 20,000 examples. Evaluate indices
   56,000 through 59,999 at initialization and every 5,000 examples.
   Match prior probe8, STE and carry trajectories wherever they overlap.
   Repeat the selected direct jobs for clothing seed 5 in fresh processes.
   Verify model and bank digests, scores and counters.
3. The primary accuracy contrast is bin minus probe8 at (7, 7) for
   each dataset. Report retention within both rules and the interaction
   at fixed shifts. Report selected variants against the previous STE.
   Include means, sample deviations and descriptive paired 95% Student
   intervals over seeds, integer loss per example, timing, transition
   counts, numerator and trit reversals and physical bytes. These
   reused validation images are exploratory. Speed on a shared host
   includes instrumentation and excludes evaluation and restart.
   Keep all failures. Incomplete runs cannot select a winner.

## Commands

Run from a clean checkout in a build slot. Set `IDX` to the directory
containing the two dataset folders and supply a fresh `OUT` directory.
Use the release example produced by the same checkout.

```sh
timeout 2900 cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
timeout 2650 cargo build --release --locked -p tritium-train --example ternary_discrete
timeout 11500 python3 -B scripts/run-eat-probes.py "$CARGO_TARGET_DIR/release/examples/ternary_discrete" "$IDX" "$OUT" --workers 2 --study bins
```
