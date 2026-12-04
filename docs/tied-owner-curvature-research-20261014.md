# Tied-owner row-block curvature for additive PTQ

Date: 2026-10-14. Status: **proposed design; not implemented, measured, SOTA, or release-qualified by this note**. This is a primary-source literature check plus an original derivation, not an independent verifier receipt. No model downloads, training, or quantization campaign were run.

## Published facts and their limits

- **Weight sharing changes the curvature structure.** Eschenhagen et al., *Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures* (2024), §2.2 footnote 1 includes repeated forward uses; §3 distinguishes expand/reduce according to where the shared dimension is aggregated. Eq. (4) defines GGN, Eq. (5) replaces a sum of Kronecker products with a product of sums, and Eq. (26) contains the double sum over shared uses; Eq. (27) drops unequal-use terms. Their exactness results have restricted deep-linear-network assumptions; they do not establish exactness for nonlinear tied embedding/output transformers or additive PTQ. [Paper, §2–3 and Appendix B](https://arxiv.org/html/2311.00636v2).
- **Tied embedding/output gradients add.** Press and Wolf (2017), §3, p.159, explicitly sum the input-embedding and output-embedding updates for the same tied row. This supports treating both roles as one parameter owner, not two independently quantized tensors. Their language-model training results are not evidence about Tritium PTQ quality. [ACL paper](https://aclanthology.org/E17-2025.pdf).
- **Observed-label outer products are not model Fisher estimates in general.** Kunstner, Balles, and Hennig (2019), §2–3 and Appendix B, distinguish the empirical Fisher from model-sampled-label Fisher. Their Eq. (38) gives an unbiased one-model-label-sample Fisher estimator; Eq. (34) gives the categorical logit curvature `diag(p) − ppᵀ`. Empirical gradients need not approximate Hessian/Fisher curvature. [Paper](https://arxiv.org/html/1905.12558v3).
- **GGN/Fisher equivalence needs the appropriate output/loss split.** Martens (2020), §8 and §9.2, shows the natural-parameter exponential-family condition; with categorical logits, the softmax belongs to the loss. GGN is not generally the full parameter Hessian. [JMLR paper](https://jmlr.org/papers/volume21/17-678/17-678.pdf).
- **Output-curvature square roots can be backpropagated.** BackPACK documents exact and MC GGN square roots, with `G = VVᵀ` / `G ≈ VVᵀ`, and MC approximation of the loss Hessian in output space. This is a concrete published software precedent for the factor propagation, not certification that its module implementations handle this proposed tied-owner collector. [Official extension documentation](https://docs.backpack.pt/en/master/extensions.html#backpack.extensions.SqrtGGNMC); [BackPACK paper](https://arxiv.org/pdf/1912.10985).
- **K-FAC is an approximation, not a synonym for any gradient Gram.** The original method approximates blocks of the Fisher with Kronecker factors; a full `D×D` owner-row gradient Gram is a different block approximation. [Martens and Grosse (2015)](https://proceedings.mlr.press/v37/martens15.html).

## Original derivation: empirical scalar-window owner scores

Let the canonical owner be `W ∈ R^(V×D)`. Every use below must refer to this owner, with views/transposes mapped back to its canonical coordinates. For window `w`, take one precisely specified differentiable scalar loss `L_w`.

- Matmul use `u`: `z_us = W x_us`, so `δ_us = ∂L_w/∂z_us`.
- Embedding use `e`: `h_es = W[token_es,:]`, so `η_es = ∂L_w/∂h_es`.

The chain rule gives the exact row gradient, subject to those operation semantics:

```text
g_wr = ∂L_w/∂W[r,:]
     = Σ_(all matmul uses u) Σ_s δ_us[r] x_us
       + Σ_(all embedding uses e) Σ_(s: token_es=r) η_es.
```

This includes repeated token occurrences, repeated calls, and every actual consumer of every alias. One invocation referenced by two module names is still one invocation: do not double-count alias paths. The `δ` and `η` must be full downstream adjoints, not detached local objectives. If `x` depends on another use of `W`, its indirect contribution is already represented by that upstream use's adjoint. Weight decay, explicit regularizers, parametrizations, custom embedding backward, `scale_grad_by_freq`, `padding_idx`, and in-forward `max_norm` mutation require an explicit extension or rejection: the formula above assumes an ordinary differentiable lookup and matmul, with no omitted direct loss dependence on `W`.

For nonnegative declared window weights `a_w`, define

```text
C_r = (Σ_w a_w g_wr g_wrᵀ) / Σ_w a_w.
```

Call this an **uncentered empirical window-score row-block matrix**. It is PSD and retains all same-row cross-use/cross-occurrence terms within each window. It is not a centered covariance, Hessian, model Fisher, or generally the usual per-token empirical Fisher. The full window-score matrix has blocks `C_rr' = average(g_wr g_wr'ᵀ)`; using only `C_r` explicitly discards every inter-row block. Grouping columns discards additional cross-group blocks.

In particular, if `g_r = Σ_u g_ur`, then

```text
g_r g_rᵀ = Σ_u g_ur g_urᵀ + Σ_(u≠v) g_ur g_vrᵀ.
```

Adding independently collected consumer matrices omits the second sum. That omission has no general PSD ordering: same-direction contributions reinforce, opposite-direction contributions cancel. For `D=1`, contributions `+1,+1` give owner score `4` versus separate sum `2`; `+1,−1` gives `0` versus `2`. Merely summing input/output K-FAC factors is also not an exact owner-score construction.

Window partition is part of the estimator contract: `outer(Σ_s g_s)` differs from `Σ_s outer(g_s)`. If `L` is multiplied by `c`, its empirical score matrix scales by `c²`; the GGN of `cL` scales by `c` for `c≥0`. Record loss reduction and denominator, not just token count.

## Original derivation: the same owner machinery can estimate GGN row blocks

For a fixed calibration window, let `f(W)` be the complete model output vector, `J_r = ∂f/∂W[r,:]`, and `H_out = ∂²ℓ/∂f²`, including the specified output selection and reduction. If `H_out` is PSD, choose `B Bᵀ = H_out` and a random probe `ε` satisfying `E[ε]=0`, `E[εεᵀ]=I`. Backpropagate the detached output-space vector `b=Bε` through **the full shared graph**, then reconstruct/sum every owner-use contribution as above:

```text
q_r = J_rᵀ b
E[q_r q_rᵀ] = J_rᵀ E[bbᵀ] J_r = J_rᵀ H_out J_r = GGN_rr.
```

Thus the row collector can be reused; its adjoints now arise from a stochastic output-curvature probe, not an observed scalar-loss gradient. Restricting to a row is linear and commutes with the expectation. The justification is the GGN definition plus the published square-root propagation precedent above; the **specific tied-owner/lazy-row extension is our derivation**, not a theorem or result claimed by BackPACK.

For categorical logits, `p=softmax(f)` and

```text
S = diag(sqrt(p)) − p sqrt(p)ᵀ,
S Sᵀ = diag(p) − p pᵀ.
```

A Rademacher vector gives `b=Sε`. For multiple additive output-loss blocks, use independent zero-mean probes across blocks (or otherwise exactly reproduce their joint output-curvature covariance); then cross-block terms vanish in expectation. Within one output block, shared-use cross terms generally remain. All consumers of a given output probe must receive that same realization; independent consumer-local probes erase the very cross-use terms sought. Nonnegative loss weights belong inside `B` via square roots. A mean loss with denominator `n` uses `B/√n`, not `B/n`.

For categorical logits this GGN equals conditional model Fisher at fixed calibration inputs. Sampling labels from each model conditional and backpropagating their negative-log-likelihood scores is an alternative. Fixed teacher-forced prefixes define the conditional-input measure; this is not automatically Fisher under a model-generated sequence/prefix distribution. General Fisher requires a declared predictive likelihood; arbitrary losses do not acquire one by being named “Fisher.”

“Lazy” means materializing/replaying only selected `q_r` or `g_r` and their `D×D` matrices; it does not alter the estimator. Output-head rows can all be nonzero, so sparse embedding indices do not make the whole tied owner sparse. Retained activations, adjoints, model state, graph lifetime, replay work, and probe tensors still require explicit admission limits. Row replay must preserve weights, inputs, masks, probe identity, and forward state.

## Current-source observations, not implementation acceptance

Inspected checkout: `/home/brianklam/.codex/worktrees/calibration-cache-20261010/Tritium`, reported HEAD `b84b8702d9e8b301db2fdbfabd338060385e04f5`; working-tree snippets are the authority, not an assertion that they are committed.

- `crates/tritium-py/python/tritium/torch/ptq.py:616–672`: `_forward_kl_factors` implements the algebraic `Sε` form using detached softmax probabilities, one deterministic hash-sign pattern, and output masking. It does not by itself establish the random ensemble/independence needed for an unbiased-MC claim. A fixed deterministic probe remains a specific rank-one sketch until a distribution or exact quadrature argument is supplied.
- `ptq.py:675–905`: embedding capture uses output adjoints and sparse token indices, then appends per-call indexed samples. Those samples alone are not the proposed total-owner window row score, which additionally needs output-head contributions and summation of repeated occurrences before squaring. “guided-fisher” takes a model-provided scalar loss; the observed-loss route must not be relabeled model Fisher merely because of that API string.
- `crates/tritium-quantize/src/engine/calibrated_fit.rs:42–150`: the existing fitter builds one row metric at a time from input/K-FAC group factors; this supports a row-local solver seam but does not establish a reader/schema for owner-score matrices. Public schema/objective changes need their owning ADR/contract process.

Output selection must be distinguished from local consumer selection. A token without its own selected causal loss may influence a later selected output. Mask output loss/probes, then retain every upstream contribution that receives an adjoint; dropping embedding occurrences based only on their local label mask can change the owner gradient.

## Conformance checks to run before implementation claims

These are proposed small CPU/f64 tests; **not run in this research task**.

1. **Owner gradient oracle:** tiny `V=3,D=2` tied lookup→nonlinear transform→output head, repeated ids, repeated calls and alias paths. Compare reconstructed total rows to autograd on the actual shared parameter and finite-difference directional derivatives (`1e-6` step, tolerances declared before execution). Include an untied control.
2. **Cross terms:** reproduce `(+1,+1)` and `(+1,−1)` examples exactly; demonstrate separately accumulated consumer matrices disagree. Compare full owner Gram with projected row blocks, exposing a deliberately nonzero discarded inter-row block.
3. **Window/reduction semantics:** compare whole-window, per-token and split-window constructions; verify score scaling `c²` versus GGN scaling `c`. Test variable valid-label counts, attention masks, ignored labels, causal shift, empty windows and all-masked objectives.
4. **Exact GGN oracle:** explicitly form the tiny full-output Jacobian and `Jᵀ H_out J`. Compare exact square-root-column backprop row blocks to its principal row blocks to roundoff. Enumerate all Rademacher signs for a tiny output dimension to prove probe-average equality, then test a seeded stochastic ensemble with predeclared uncertainty bounds.
5. **Probe coupling:** compare shared probes versus deliberately independent consumer probes; check cross-output-block covariance, repeatability, and sample-id/chunk invariance. A fixed hash replay test is not a statistical-unbiasedness test.
6. **Causal upstream coverage:** use an input position with ignored local label whose embedding affects a later selected loss; dropping it must fail the autograd/GGN oracle. Also test branch reuse and aliases executed zero, one and multiple times.
7. **Lazy/dense equivalence:** compare selected-row replay with a fully materialized owner score under fixed state, then bound retained bytes and fail before mutation on exceeded admission. No dense `V×D` gradient or `VD×VD` matrix should be silently allocated by the lazy path.
8. **Estimator/provenance rejection:** unknown consumers, unrecognized owner-coordinate views, embedding custom semantics, nonfinite adjoints, stale weights, changed masks/reduction/probe seed, incompatible objective IDs and rank-deficient/zero matrices must have explicit behavior. Damping/normalization is a separate transformation and must be recorded.

The literature establishes the relevant mathematical objects, not whether owner-row score fitting improves held-out model quality. That remains UNKNOWN pending an independently checked implementation, bounded experiments, source/data/run identities, and the frozen Tritium release/quality gates.
