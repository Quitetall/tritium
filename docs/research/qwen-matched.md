# Papers I and II · Matched Qwen4 and adaptive SALT pilot

## Findings for the outline

Start with the unchanged multiple-choice answers. Adding a third plane
to 64 experts changed the output distribution without changing any of
the 12 selected letters. Show per-question KL differences before the mean.
This is a sensitivity study, not a quality ranking.

| Qwen4-35B-A3B condition | Correct / 12 | Letters changed vs BF16 | Vocabulary argmax changed | Mean KL from BF16, nats |
|---|---:|---:|---:|---:|
| BF16 | 7 | 0 | 0 | 0 |
| Simulated INT8 | 8 | 1 | 1 | 0.06117 |
| Simulated INT4 | 7 | 2 | 2 | 0.70323 |
| Uniform P2 | 8 | 2 | 4 | 0.86171 |
| Adaptive SALT | 8 | 2 | 3 | 0.81101 |

**Paper I.** INT4 changed two wrong answers to other wrong answers.
INT8 gained college biology. P2 and adaptive both gained high-school
mathematics and switched to a different incorrect choice in jurisprudence.
Compare with the archived GPU streams from the earlier PLE study on these
same IDs. CPU BF16 chose D where GPU BF16 chose C on high-school
mathematics. CPU P2 chose C where GPU P2 chose B on jurisprudence.
The GPU BF16 answer already matched the correct P2 answer on the only
net gain. Hardware, batch shape and implementation vary. Do not attribute
these disagreements to one cause or combine results across runs.

**Paper II.** Adaptive minus P2 KL averaged −0.05070 nats (5.88% lower
mean) with median −0.00375. Six questions improved and six worsened.
The elementary mathematics change was −0.89333 nats and abstract algebra
was +0.90561. Omitting the biggest improvement changes the mean difference
to +0.02590. Keep all questions in the primary result. The exclusion is a
sensitivity check. There is no convincing generalization from the previous
weight reconstruction gain to task quality here. Next use a larger,
prespecified panel, routing overlap and matched-cost random selections.

## Method

Implementation `b158691f35825b52efe1162311b713afdb668df5`, table replay
`9189759d1c6548c3f329e7935d8fd73ecdf3dda4`. Linux i9-14900K CPU,
Torch 2.11.0, Transformers 5.27.0.dev0. Use the first archived zero-shot
item of every fifth alphabetically sorted subject in the pinned 2,850-row
panel, starting at index zero. This deterministic convenience sample is
neither random nor independent of earlier research. Pad to a common width
and score the four letters at the final real position. Report full-vocabulary
KL(reference || candidate) in nats. Run all 40 layers sequentially, keeping
a separate hidden stream for each condition after it first diverges.

Use the source BF16 layers, embedding, gathered PLE rows, router and
output head for all conditions except the weight overrides. Upcast the
last hidden state and head to FP32 for final logits. INT4 and INT8 use
independent symmetric groups of 64 rounded directly from BF16 on exactly
the P2 projection names. These are numerical simulations with BF16 execution.
They do not measure packed GGUF performance or calibrated integer baselines.
Use the [existing adaptive checkpoint](paper-findings.md) at layers 11 and
23 and the identical P2 files elsewhere. Check both edited files against
the build receipt and verify the slot maps. The research path does not
change the production serving allowlist. The run binds the input panel,
gathered rows, model config, shard index, P2 layer digests and adaptive
manifest. It does not independently certify every BF16 shard.

## Reproduction

Use the original model, P2 directory, adaptive-v2 directory, mmlu-50
directory, original mmlu.inputs.json and the successful salt2.jsonl build
receipt from the preceding study. Use a new output file. Ensure the CPU
PTQ environment has the Qwen4 implementation and enough memory to load
a complete routed layer and its overrides.

```sh
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python scripts/qwen_matched.py \
  "$BF16" "$P2" "$ADAPTIVE" "$DATA" "$INPUTS" "$RECEIPT" > "$RUN/quality.jsonl"
python scripts/matched_results.py quality "$RUN/quality.jsonl"
```

See [WikiText carry](wikitext-carry.md) for Papers III and V. All results
are local experiments. The performance criteria remain separate.
