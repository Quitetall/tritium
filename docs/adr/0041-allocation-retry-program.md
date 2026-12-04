# ADR 0041 — Plane allocation: what was refuted, and what would have to change

> **CORRECTED 2026-09-16 — see [`CORRECTION-2026-09-allocation.md`](../paper/CORRECTION-2026-09-allocation.md).**
> The 12.4% / 12% pair below is wrong on three counts: it was measured on the
> **256-token basis this project disqualified on 2026-08-08**, it is the **flat-H**
> arm rather than the curvature arm it is attributed to, and re-measured on
> WikiText-2 the honest penalty is **~3.5%**, not 12%. The verdict -- allocation
> loses to uniform -- survives all three. Read the correction before quoting any
> number on this page.

Status: **PROPOSED** (2026-09-03). Supersedes nothing; scopes the negative result
recorded in ADR 0001 §4 and revision memo R1/A4 into a testable retry program.

## Context

ADR 0001 §4 makes per-group plane allocation a contribution: spend the bpw
budget where the model is most sensitive. On 2026-08-03 it was measured against
the uniform baseline it was built to beat and **lost**: per-group
rate–distortion allocation reaches **lower weighted reconstruction error and worse
perplexity at identical bits**. (The figures first recorded here — 12.4% / 12% — are
corrected above; re-measured on WikiText-2 the objective falls 47–82% and the honest
perplexity penalty is ~3.5%, not 12%.)

The paper demotes it to a negative result and retitles accordingly. This ADR
answers the question that demotion leaves open — *is allocation methodologically
inferior to uniform, or was this instantiation wrong?* — and states what would
have to be measured to close it either way.

## It is not an implementation bug

Four independent reasons:

1. **The allocator achieved its own objective.** *(Claim upheld; the evidence
   originally offered for it was not testable.)* The harness table reported **raw**
   SSE, which coincides with the weighted objective only where `H_g = 1` — i.e. on
   the flat-H arm, not the curvature arm this was asserted about. A weighted-SSE
   column settles it, and more strongly than claimed: the curvature arm cuts its own
   weighted objective by **47–82%**, monotone across all 21 non-degenerate arms, and
   loses the real objective every time. A broken optimiser fails at its own
   objective; this one succeeds and still loses.
2. **The water-filling was independently repaired and the verdict did not
   move.** The original was `O(additions × groups)` — 2.6×10¹² operations at 1.1M
   groups. The repaired version returns the same allocation and the same result.
3. **An independent lever shows the same anti-correlation with the opposite
   sign.** The AWQ-style salience fold makes reconstruction error **51% worse**
   (0.0252 → 0.0380) and perplexity **better**. No bug in `allocate.rs` can
   produce that.
4. **A control rules out generic variance.** f16 scale rounding perturbs weights
   by 0.000271 and moves perplexity by ≈0.

## What the allocator actually optimises

Worth stating precisely, because the loose summary "it optimised weight-space
error" is **wrong** and was repeated in this project's own notes before being
checked against `crates/tritium-quantize/src/allocate.rs:1-17`:

$$\min_{T} \; \sum_g H_g \cdot \mathrm{err}_g(T_g) \quad\text{s.t.}\quad \sum_g |g|\log_2 3 \cdot T_g \le B$$

$H_g$ is a **loss sensitivity** — a Hessian-diagonal / Fisher term reused from
GPTQ — so activation statistics are already in the objective. This is the
standard, principled RD formulation, not a naive SSE minimisation. Greedy
water-filling hands each next plane to the largest loss-drop-per-bit, with
low-sensitivity groups settling at `T_min`.

That the *principled* formulation loses is what makes the result interesting.

## Why it can still lose — six candidate mechanisms

Ranked by a mix of prior plausibility and cost to test. **Only the fact of the
loss is measured; the attribution below is hypothesis and is labelled as such.**

1. **Rotation may destroy the very signal allocation consumes.** The Hadamard
   rotation is load-bearing for the ladder — unrotated, the ladder loses 14.7× at
   $P{=}2$ — and rotation whitens within-group structure. If it also flattens the
   *spread* of $H_g$ across groups, then post-rotation the groups are genuinely
   near-equally sensitive, uniform is near-optimal by construction, and allocation
   is fitting noise. This ties the project's two strongest findings together and is
   the cheapest thing on this list to check.
2. **A scalar $H_g$ cannot see error *direction*.** A Hessian diagonal collapses
   a group's sensitivity to one number, but ternarization error is a highly
   structured lattice perturbation, not isotropic noise. The damage depends on how
   that error aligns with the activation covariance, which a scalar discards.
3. **Separability is assumed, not verified.** The objective sums independent
   per-group contributions. Transformer error propagates through residual streams
   and a nonlinear softmax; additivity is a first-order assumption being applied
   at a very large perturbation.
4. **Redistribution is asymmetric.** Allocation starves some groups to enrich
   others. Each added plane is worth at most 9.54 dB with sharp diminishing
   returns, so the enriched group gains little; a starved group falling to
   `T_min = 1` drops to flat AbsMean — a cliff. A weighted sum averages a few
   catastrophic groups against many mildly-improved ones; perplexity compounds
   through depth and tracks the worst.
5. **The sensitivity is layer-local and input-side.** GPTQ's $H$ is built from
   input activation second moments. It is a proxy for the layer's output error,
   which is itself a proxy for the loss. Downstream normalization and the loss's
   own curvature w.r.t. the layer *output* are not represented.
6. **The curvature model is outside its validity radius.** $H$ is a local
   second-order expansion around the fp weights; ternarization at ~1.6 bpw is an
   enormous displacement.

Cutting across all six: **optimising harder against a misaligned proxy moves you
further from the objective.** Uniform allocation is too coarse to exploit the
proxy's error, and that coarseness is what protects it.

## Retry program

Ordered by information per unit cost. E1 and E5 can each settle the question
alone; E2–E4 explain *which* part was wrong if E5 wins.

**E1 — Does the sensitivity signal survive rotation? (hours, no training.)**
Measure the distribution of $H_g$ across groups before and after the Hadamard
rotation: variance, dynamic range, and the fraction of total $\sum_g H_g$ held by
the top decile. *If rotation collapses the spread*, uniform is near-optimal by
construction for the rotated pipeline, mechanism (1) is confirmed, and this line
closes with a clean explanation. Pure measurement over an existing artifact — do
this first.

**E2 — Allocate where there is headroom. (one training run.)**
The ladder curve is $P{=}1$ 4.625× → $P{=}2$ 1.373× → $P{=}3$ 1.034× → $P{=}4$
1.007×. Evaluated near $P{=}3$–4 there is almost nothing to win and a cliff to
lose, so the original comparison may have been run where allocation *cannot*
pay. Re-run at an average budget of $P{=}2$, where per-plane marginal value is
largest. Prediction: if allocation ever wins, it wins here.

**E3 — Bound the redistribution. (one-line change.)**
Constrain $T_g \in \{P-1, P, P+1\}$ with a floor strictly above `T_min = 1`. If a
bounded allocator recovers to parity or better, mechanism (4) is confirmed and
the fix is a constraint rather than a new objective.

**E4 — Coarsen the granularity. (cheap.)**
1.1M groups is an enormous decision space fed by one noisy scalar per decision —
the classic setup for over-fitting a proxy. Re-run allocation per **tensor**
(~225) and per **layer** (~30). Layer-wise bit allocation is the form that works
in the wider literature; group-wise may simply be noise-fitting.

**E5 — Replace the proxy with measurement. (~225 evals; decisive.)**
For each tensor, drop it alone to $P-1$ with everything else uniform, and measure
held-out $\Delta$ppl. That is the *true* marginal cost of taking a plane from
that tensor. Allocate by measured $\Delta$ppl and compare to uniform at matched
bits. **If measured-sensitivity allocation also loses, the line is closed and the
negative result becomes much stronger** — it would say the loss is not
separable, not that the proxy was bad. If it wins, the proxy was the whole
problem and E1–E4 identify which part.

**E6 — Output-side sensitivity.** Replace GPTQ's input Gram with a Fisher taken
w.r.t. the layer *output*, so "sensitivity" means sensitivity of the loss rather
than energy of the input. Addresses mechanism (5).

**E7 — Test separability directly.** Degrade $k$ tensors jointly and check
whether $\sum$ of their individual $\Delta$ppl predicts the joint $\Delta$ppl. If
additivity fails badly, the RD *constraint structure* is wrong independently of
the sensitivity term, and no choice of $H_g$ rescues it.

## Decision

Allocation stays demoted: it is a negative result in the paper, and uniform
remains the shipping default. **The narrow claim — "allocation by scalar
GPTQ-diagonal sensitivity over per-group separable reconstruction error, at high
$P$, after rotation, with `T_min = 1`, loses to uniform" — is what was measured
and is what should be published.** The broad claim "allocation cannot beat
uniform" is *not* established, and this ADR exists so nobody reads the demotion
as if it were.

Exit: run E1. If the spread survives rotation, run E5. Either outcome closes the
question honestly; today it is open and mislabelled.
