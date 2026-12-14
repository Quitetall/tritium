# EAT-O: where the STE comparison loses information

Source inspection, 2026-10-02, baseline commit `577bdb2e`. This is a
mechanistic analysis and proposed protocol, not a new training result.
Related methods and primary citations: [optimizer research](eat-o-related-optimizers.md).

## Loss, credit, and transitions are separate

Both trainers use the same discrete forward architecture, fixed scales,
one-hot target of 256, and squared-error objective:
`L = sum_k (output_k - target_k)^2`. STE does not supply a different loss.
It supplies a backward approximation through rounding. Adam then acts on
continuous master weights; their quantized values drive the forward pass.
See [baseline](../scripts/ternary-lab-baseline.py).

EAT-O has no continuous master weights. Its backprop route nevertheless uses
the derivative of an unrounded extension: it approximates the effect of
activation rounding. Thus master-free is not the same as approximation-free.
The exact probe route instead measures `L(q) - L(q + d e_i)` for a legal
adjacent trit transition. See [sensitivity and exact scoring](../crates/tritium-train/examples/ternary_lab/model.rs)
and [controller](../crates/tritium-train/examples/ternary_lab/engine.rs).

For squared error, writing `e = output - target` and measuring the actual
rounded output change `delta`, exact benefit is
`-2 * dot(e, delta) - dot(delta, delta)`. This differs from first-order credit
both because the forward rounding can suppress a change and because a finite
step has a quadratic penalty. Averaging these exact benefits across changing
models/examples is still a heuristic controller, not exact optimization of
the dataset objective.

Illustration only: let `output = trunc((q1 + q2)/2)`, target 1, and both trits
start at 0. Either single +1 move has zero benefit; moving both gives zero
loss. An identity derivative through truncation gives useful negative credit
for both coordinates. This demonstrates why exact one-coordinate credit need
not dominate a biased surrogate. It does not establish the cause in MNIST.

## Confirmed source differences; causal importance unmeasured

| Mechanism | STE + Adam | Current EAT-O reference | Consequence to test |
|---|---|---|---|
| Observation coverage | All 101,632 weights each example | Rotating 4,096 weights | About 24.81 times fewer observations per coordinate |
| Credit resolution | Floating fractional derivatives | Integer division before evidence storage | Nonzero sub-unit credit can disappear before accumulation |
| Update snapshot | One backward snapshot, then Adam update | Later coordinates see earlier accepted transitions | Different interactions and dependence on coordinate order |
| Memory | Adam moments plus continuous master weights | Directional fast/slow EMAs, cleared on transition | Different retention of persistent small signals |
| Scale control | Per-coordinate second raw moment | Shared 128-coordinate absolute residual estimate | A block's largest signals may affect thresholds for weaker coordinates |
| Time units | Moments updated each example | Evidence and age updated on coordinate visits; block noise on each legal direction | Decay constants are not directly comparable |

The first-layer sensitivity divides an integer numerator by 2048; the output
layer divides by 8. Truncation occurs in `Model::sensitivity`, before packed
bank precision is selected. The number of affected coordinates and impact on
quality have not been measured. Both backward paths gate the ReLU at the
quantized hidden activation; source inspection does not identify a ReLU
derivative mismatch.

The STE weight clamp is inside the detached quantized branch. Master weights
are not explicitly clamped after the optimizer step. Their distance from a
rounding boundary can therefore store inertia, including outside the forward
range. EAT-O replaces that mechanism with thresholds, cooldown, and reset.

At current coverage, EMA denominators 8 and 64 correspond roughly to 199 and
1,588 examples between an equivalent number of coordinate observations,
before accounting for illegal directions and resets. The block residual
estimate is updated far more frequently. It is not a measured variance and
should not be described as one.

## Existing evidence narrows the search

- [Precision ablation](experiments/eat-o/precision-20261001/results.md): adaptive,
  fixed-24, and integer32 produced identical models per seed. This weakens the
  case that their accumulator storage precision is the present bottleneck;
  it says nothing about credit truncated before storage. Fixed-8's apparent
  improvement was inconclusive, and precision policies also differ in scaling.
- [Exact-credit ablation](experiments/eat-o/credit-20261002/results.md):
  approximate credit achieved 73.30% and exact credit 66.48% over five paired
  seeds. Exact minus approximate mean loss was +5,440.044, with an exploratory
  paired 95% interval [2,180.129, 8,699.959]. Reused validation and this specific
  controller limit the conclusion; changing credit units can also change
  controller behavior.
- [Earlier STE comparison](eat-o-classifier-results.md): STE + Adam achieved
  91.19%. This is a reference from the earlier campaign, not a newly rerun
  matched-work comparison. There is no demonstrated SOTA or LM advantage.

## Proposed experiments, in order

1. **Observe credit loss before changing the controller.** On frozen initial,
   intermediate, and final checkpoints and a predetermined training-only sample,
   compare EAT sensitivity to the same-model floating surrogate. By layer and
   legal direction record nonzero-to-zero truncation, magnitude error, sign
   agreement, and exact-benefit agreement. Separate genuine zero credit from
   rounding loss. Verify the floating reference against autograd. Do not infer
   importance from a zero percentage alone; report discarded absolute mass.
2. **Factor coverage and credit resolution.** A 2-by-2 comparison of 4,096/full
   coverage and current/fraction-preserving fixed-point credit, keeping the
   sequential controller otherwise unchanged. Use one documented global credit
   scale and transform every threshold/noise quantity consistently. Include
   bounds/overflow checks. Separately isolate snapshot versus sequential updates;
   do not silently bundle this change with full coverage.
3. **Test a simpler Bop-inspired transition controller.** One signed evidence
   accumulator, legal adjacent moves toward descent, and explicit zero-state
   entry/exit rules. First compare it with the current controller using the same
   signal, coverage, and tuning budget. Then separately test retaining versus
   clearing evidence and a threshold/decay schedule. This is a ternary adaptation,
   not a reproduction of binary Bop.
4. **Normalize evidence.** Compare per-layer/block normalization to per-coordinate
   normalization under a stated state budget. A second raw moment is one option;
   an absolute-magnitude EMA is a cheaper but mathematically different option.
   Log signal scale and transitions by layer, especially transitions through zero.
5. **Revisit finite differences after controller calibration.** First measure
   plateau frequency and exact-benefit variability across examples. Test a
   separately calibrated exact-credit controller or bounded multi-coordinate
   proposals only if those diagnostics justify it. Positive single-example
   benefit is not a generalization guarantee.

Freeze protocol, data hashes, source/binary binding, seeds, tuning budget, and
all commands before each campaign. Retain failed launches as well as successful
runs in the existing experiment journal. Report accuracy/loss, per-layer
coverage and transitions, reversals, time, counted work, and persistent/temporary
memory separately. Equal-data and equal-work answer different questions; use
both before claiming efficiency. Reserve fresh confirmation data/seeds after
exploratory selection and keep the official test set untouched until selection
is frozen. The coverage/credit factorial in item 2 subsequently completed; see the
[20-run results](experiments/eat-o/factorial-20261002/results.md) and
[experiment journal](eat-o-experiment-log.md). Neither lever demonstrated a
quality improvement under the unchanged controller. The other proposed
experiments remain unrun.
