# EAT-O: related discrete and integer optimizers

Research snapshot: 2026-10-02. This note compares published algorithms and inspected
author code; it is not a reproduction, performance receipt, or qualification.
Local EAT behavior is documented in the accompanying
[credit-gap diagnosis](eat-o-credit-gap-analysis.md).

## Distinctions that determine the experiment

Removing master weights, removing a weight-quantizer STE, removing backpropagation,
and removing floating-point arithmetic are four separate requirements. A discrete
weight can be treated as a point in a continuous extension of the network to
calculate a local sensitivity, without maintaining a continuous master weight.
That sensitivity is not an exact prediction of the loss after a finite trit change.

For a linear layer, collecting activation/error products into optimizer state still
computes the weight-gradient statistic. Fusing the collection can avoid a persistent
gradient tensor; it does not eliminate credit assignment or its arithmetic. These
are mathematical distinctions, not empirical quality claims.

## Bop: optimizer inertia without master weights

For binary weights `w`, batch loss gradient `g`, adaptivity `gamma`, and threshold
`tau`, Algorithm 2 gives:

```text
m <- (1 - gamma) m + gamma g
if abs(m_i) > tau and sign(m_i) == sign(w_i):
    w_i <- -w_i
```

There is no reset of `m` in this rule. The signal is a minibatch loss gradient,
not activation frequency alone. Bop establishes the key precedent: discrete model
state with real-valued temporal evidence in the optimizer. Its published rule is
binary; adding zero requires an additional transition policy. [Paper, Algorithm 2](https://papers.neurips.cc/paper/8971-latent-weights-do-not-exist-rethinking-binarized-neural-network-optimization.pdf)

The author implementation keeps `m` in the variable's dtype and routes nonbinary
parameters to another optimizer. Its BinaryNet Bop configuration sets the weight
quantizer and constraint to `None`, while activation quantization remains
`ste_sign`. Therefore this configuration removes the weight STE, not every STE.
The source expression for flips uses nested sign operations; threshold equality
should be tested explicitly before translating it into an implementation contract.
[Optimizer](https://github.com/plumerai/rethinking-bnn-optimization/blob/9856919285be9d8892b34f4ca3a9ff150c2ae3ea/bnn_optimization/optimizers.py)
[BinaryNet configuration](https://github.com/plumerai/rethinking-bnn-optimization/blob/9856919285be9d8892b34f4ca3a9ff150c2ae3ea/bnn_optimization/models/binarynet.py)

Transfer: use sustained loss evidence to suppress transitions caused by isolated
minibatches. Measure both transition rate and time to respond to a persistent
reversal; low churn alone can mean stalled learning.

## Bop2ndOrder: normalize evidence with a second raw moment

The paper's equations 5, 7–9 give:

```text
m_t = (1-gamma) m_(t-1) + gamma g_t
v_t = (1-sigma) v_(t-1) + sigma g_t^2
s_t = m_t / (sqrt(v_t) + epsilon)
flip w_i when abs(s_i) >= tau and sign(s_i) == sign(w_i)
```

Both `m` and `v` are real-valued per-weight state. The paper also studies a
bias-corrected variant; these equations specify the uncorrected version. Input
remains a backpropagated loss gradient. The flip rule does not itself define an
activation derivative or remove the network's surrogate derivatives. Published
experiments concern binary networks, not a ternary transition rule.

Despite the title, `v` estimates the **second raw moment of gradients**, not the
Hessian. It is not a Newton step or evidence of measured curvature. Transfer:
test normalization as an ablation when layer magnitudes differ, while charging
the extra state, square root, and division to the memory/arithmetic budget.
[Primary paper, section 4](https://arxiv.org/html/2104.05124v1#S4)

## NITI: integer backpropagation, not ternary weights

NITI represents layer tensors using integers and shared power-of-two scales.
Algorithm 1 and section 3.3 specify:

```text
G32 = integer activation/error matrix product
b = effective_bitwidth(G32)
g = shift_and_round(G32, max(0, b - mu))
w <- w - g
```

The displayed recipe stores int8 weights, not trits. Matrix products accumulate in int32 before
rounding. The output error approximates the cross-entropy derivative `p-y` using
integer operations; gradients/errors then propagate backward. Weight scale stays
fixed. The algorithm supplies explicit integer backward rules rather than
differentiating a floating master-weight quantizer. This is still an approximate
gradient procedure, not differentiation of integer rounding as an ordinary
smooth function. Pseudo-stochastic rounding reuses discarded bits.
Transfer: block scaling, rounding, and loss-error construction are relevant to
an integer evidence path; its multilevel weight update cannot simply be relabeled
ternary. [Paper, Algorithm 1 and sections 3.2–3.5](https://phwl.org/assets/papers/niti_tpds22.pdf)

The revised arXiv v2 abstract separately reports that ImageNet needs 16-bit
weight accumulation with an 8-bit datapath. Therefore int8-only weight storage
is not a universal claim across NITI's reported experiments.
[Revised abstract](https://arxiv.org/abs/2009.13108v2)

The inspected implementation clips an int16 weight-minus-update intermediate back
to int8. `TiLinear.backward` forms the integer activation/error product explicitly.
However, `TiMaxpool2d.backward` casts tensors to fp16 because of its pooling
backend. Thus the paper's integer algorithm and this executable implementation
must not be conflated. [Pinned implementation](https://github.com/wangmaolin/niti/blob/d09733516edb524531d6fa50b96612bf13c731e2/ti_torch.py)

`TiLoss` returns an output error, not a scalar differentiable loss. It contains
`/` expressions; actual dtype behavior must be checked against the installed
PyTorch version before claiming a port runs entirely without floating point.
[Pinned loss code](https://github.com/wangmaolin/niti/blob/d09733516edb524531d6fa50b96612bf13c731e2/ti_loss.py)

## BitBop: direct ternary precedent with floating evidence

The inspected `ScheduledBop` implementation uses packed trits and bf16 `m`:

```text
g = degrade_grad(gradient_wrt_trit) / clamp_min(gamma_scale, 1e-4)
m <- beta m + (1-beta) cast_bf16(-g)
r = max(row_RMS(float(m)), 1e-8)
+1 -> 0 when m < -tau_in*r
-1 -> 0 when m > +tau_in*r
 0 -> +1 when m > +tau_out*r
 0 -> -1 when m < -tau_out*r
m[changed] <- 0
```

Defaults are `(tau_in,tau_out)=(2,2.75)` and
`beta=1-0.01*10**(-step/max(total_steps,1))`. Transitions use the old trits,
so a step does not jump directly between opposite signs.

Backward computes `dW=delta.T @ quantized_activation`. Activation quantization
uses STE; weights need no master-weight STE. Floating trits and their gradients
are materialized. A learned floating scale uses Adam. The momentum buffer is
nonpersistent in `state_dict`, so exact resume requires separately saving it.
These are implementation observations, not reproduced quality or memory results.
[Pinned kernel and optimizer](https://github.com/ValerioDolci/bitbop/blob/7f39d5e352b9884c1200ae8f48f17645d4fb4e19/bitbop/kernel.py)

Transfer: separate enter-zero/leave-zero thresholds, adjacent transitions, reset
policy, and scheduling are concrete ablations. The author's results are explicitly
bounded to small models and limited training budgets; the README disclaims a
dedicated-kernel speed advantage. Baseline recipes were not independently tuned.
[Author report index and caveats](https://github.com/ValerioDolci/bitbop/tree/7f39d5e352b9884c1200ae8f48f17645d4fb4e19)

## Source provenance and licenses

License files were read; no third-party source was copied into this repository.
Repository licenses do not automatically cover every dependency or paper.

| Source | Verified source license | Inspected revision |
|---|---|---|
| Bop author repository | [Apache-2.0](https://github.com/plumerai/rethinking-bnn-optimization/blob/9856919285be9d8892b34f4ca3a9ff150c2ae3ea/LICENSE) | `9856919285be9d8892b34f4ca3a9ff150c2ae3ea` |
| NITI author repository | [BSD-2-Clause](https://github.com/wangmaolin/niti/blob/d09733516edb524531d6fa50b96612bf13c731e2/LICENSE) | `d09733516edb524531d6fa50b96612bf13c731e2` |
| BitBop author repository | [MIT](https://github.com/ValerioDolci/bitbop/blob/7f39d5e352b9884c1200ae8f48f17645d4fb4e19/LICENSE) | `7f39d5e352b9884c1200ae8f48f17645d4fb4e19` |
| Bop2ndOrder | Paper page identifies [CC BY 4.0](https://arxiv.org/html/2104.05124v1); implementation license not verified | arXiv v1 |

## Proposed experiment boundaries

The following are recommendations, not findings from a reproduced run:

- Compare the present update, an adjacent-transition EMA rule, and normalized
  evidence under matched initialization, minibatches, seeds, and tuning budgets.
- Keep the same loss/error source first. Otherwise an optimizer comparison also
  changes credit assignment and cannot isolate the source of improvement.
- Record zero occupancy, transitions by direction, immediate reversals, state
  saturation, validation loss, and measured peak resident memory.
- Validate integer evidence against a floating reference before reducing its
  precision. Inspect scaling, sign, batch reduction, and update timing separately.
- Distinguish persistent state size from peak temporaries; packed weights alone
  do not prove a low-memory training implementation.
- Treat reset versus residual carry as an explicit experimental choice. Neither
  low churn nor a falling training loss alone establishes generalization.
