# ADR 0184 — ONNX cross-runtime numerical equivalence

> **Renumbered 2026-12-09.** Formerly `0048-onnx-cross-runtime-numerical-equivalence.md`.
> ADR 0048 stays with the record committed first under that number,
> [`0048-serving-artifact-package-identities.md`](./0048-serving-artifact-package-identities.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-10-05)

- **Deciders:** Brian Lam
- **Relates:** [ADR 0033](./0033-v11-full-public-release.md),
  [plan 0051](../plans/0051-onnx-packaging-colab.md), and the generic PyTorch
  ONNX facade in `tritium.torch.module_onnx`.
- **Evidence:** [the 2026-10-05 parity probe](../research/onnx-torch-runtime-parity-2026-10-05.md).

## Context

The current generic exporter uses `rtol=1e-4`, `atol=1e-5` as its default
PyTorch-to-ONNX Runtime replay check. A local pinned SmolLM2-135M-Instruct
reproduction completed ONNX graph translation but rejected the replay: 157 of
344,064 logits exceeded that elementwise bound. The untouched dense checkpoint
also exceeded it, so the observed difference is not unique to Tritium's packed
weights.

On the sampled FP32 CPU cases, absolute differences were below `7.25e-5`,
greedy and top-10 choices agreed at every tested position, and float64-accumulated
per-token KL divergence was at most `4.58e-11`. These results are diagnostic
only: they cover one model revision, one local runtime configuration, and a
small prompt set. They do not establish a general tolerance, model quality, or
cross-device parity. The hosted CI attempt also ended with a runner shutdown
before its ORT assertion; that infrastructure outcome is separate from the
locally reproduced numerical assertion.

The current single `assert_close` result does not distinguish a behaviorally
meaningful output change from low-magnitude FP32 differences. At the same time,
relaxing that check without a preregistered, independently verified contract
could hide real errors. ADR 0033 requires empirical claims to remain bounded by
their evidence; this proposal does not waive that rule.

## Proposal

Replace the single elementwise check as the sole pass/fail signal with a
versioned numerical-equivalence receipt. Keep the existing strict elementwise
comparison as a recorded diagnostic. For FP32 CPU inference, use the following
initial candidate acceptance envelope for owner review:

- maximum absolute logit difference no greater than `1e-4`;
- maximum per-token KL divergence no greater than `1e-8`, accumulated in
  float64;
- exact greedy top-1 and top-10 agreement at every scored token position.

These candidate numbers are not accepted release thresholds. They must pass the
qualification gates below before the owner may accept this ADR. FP16, BF16,
CUDA, other ONNX Runtime providers, and other model families need separately
measured envelopes; FP32 CPU results must not be extrapolated to them.

Every numerical-equivalence receipt must bind the source revision, artifact and
model identities, dtype, exporter/runtime versions, provider and hardware,
input-set identity, sequence/batch geometry, and the comparison implementation
and threshold version. It must retain maximum and percentile absolute/relative
errors, per-token KL, top-1/top-10 agreement, and the strict-comparison result.
The verifier must reject missing, non-finite, mismatched, or unbound metrics.

This proposal does not change supported model coverage, prove model quality,
qualify dynamic batch, or permit SOTA/compression claims. Those remain separate
gates under ADR 0033 and plan 0051.

## Alternatives

1. **Keep strict `assert_close` as the only release signal.** This preserves
   today's behavior but leaves the pinned full-model ONNX tutorial failing on
   both packed and untouched dense weights despite matching sampled greedy and
   top-10 outputs.
2. **Increase `atol` without a receipt or downstream checks.** Rejected: it
   would weaken a frozen gate without showing whether model decisions changed.
3. **Use token equality alone.** Rejected: token equality on a small sample
   cannot bound probability drift, sampling behavior, or errors on other inputs.

## Acceptance gates

- A preregistered corpus spans multiple prompts, short and long contexts, and
  supported model families, including the pinned tutorial model and its
  untouched dense reference.
- The proposed FP32 CPU thresholds pass on the installed candidate wheel with
  the exact supported ONNX Runtime versions. Runs record both passing and
  failing cases; corpus and thresholds are frozen before execution.
- A separate independent verifier reopens and checks the full receipt and
  recomputes its metrics from retained logits or authenticated outputs.
- Independent review confirms the chosen envelope does not hide meaningful
  model-output changes. Existing task-quality, model-retention, and runtime
  gates remain mandatory.
- Batch-dynamic graphs are not advertised as supported until a separate
  batch-size replay gate passes; this ADR does not accept the current
  batch-specialized Hugging Face graph as batch-dynamic.

## Compatibility, migration, and rollback

Until owner acceptance and all gates pass, the existing strict check remains
binding and this ADR has no effect on public behavior. If accepted, receipts
that omit the new schema are diagnostic only; existing ONNX artifact formats
and weights do not change. The tutorial and CI must migrate together so they
cannot report different thresholds.

Rollback restores strict elementwise parity as the release gate, marks the
affected ONNX tutorial and model artifacts unqualified, and preserves all
previous receipts. It must not silently reclassify a failed numerical receipt
as a model-quality pass.

Owner acceptance is required before implementation changes the public parity
contract.
