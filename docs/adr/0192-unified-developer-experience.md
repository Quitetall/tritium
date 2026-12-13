# ADR 0192 — Unified inference and Qwen4 flagship

Status: **ACCEPTED** for product direction and scope, 2026-12-13. Owner decision.
Execution follows [plan 0059](../plans/0059-tritium-foundation.md).

## Why

An application developer should be able to open the same model in a terminal,
a Rust program and a Python notebook, then serve it without translating loader
flags or guessing which tokenizer to use. Today the GGUF CLI, bundle server,
typed profiles and Qwen4 benchmark take different paths.

## Decision

Foundation is Stage 1 of [v1.1](../plans/0044-v11-full-public-release.md).
Its seven areas and exclusions are locked in plan 0059. Additions require a
dated owner-approved amendment unless needed for an existing acceptance test,
correctness, security, compatibility or resource management.

Follow [ADR 0044](0044-one-schema-one-core.md). Rust owns artifact resolution,
device admission, source rendering, tokenization, generation, cancellation and
errors. Adapters translate inputs and results. Keep numerical recipes in their
existing engines. Expose metadata through Artifact, execution through Model,
mutable conversation state through Session and shared resources through Runtime.
Recipe and Trainer follow in stages 2 and 3. Preserve existing commands, binaries,
readers and APIs through migration. Document replacements and demonstrate parity
before retiring any duplicate under the [stability policy](../STABILITY.md).

Default to direct execution unless a compatible, locally authenticated managed
instance is already available. An explicit service can stay warm across clients.
This avoids a mandatory daemon and gives users control over GPU lifetime. Do
not let a client attach by model name alone. Keep the server optional for Rust
embedding and keep Torch optional for Python inference.

## Flagship amendment

**Qwen/Qwen4-35B-A3B replaces all earlier Qwen flagship targets**, including the
formal language and MTP proof in ADRs 0020, 0028 and 0033 and plans 0043 and 0044.
BitNet remains the lightweight native reference. Earlier checkpoints, receipts,
readers and research remain historical or compatibility material. Do not resume
the old campaign for release credit or relabel its measurements.

Carry forward the quantitative gates and separate PTQ and refined tracks.
Before scoring, freeze the immutable Qwen4 revision, tokenizer, n-gram table,
expert and MTP coverage, route policy, calibration and evaluation partitions,
matched baselines and full physical accounting. Include host assets, GPU residency
and cold and warm timings. Explicitly account for preserved Q8/BF16 components.
An inference demo cannot qualify MTP or a fully ternary model.

Keep legacy verifiers pinned for historical replay. The current release evaluator
must reject receipts for other models. Qwen4 admission remains open until its own
source-bound schemas, producers and independent checks land. No paid runs,
publication or changes to ADR 0178 hardware scope follow from this decision.

## Rollback

Disable new adapters and continue using the previous explicit interfaces.
Keep registered model files and evidence intact. Reverting a flagship decision
requires a dated amendment and revalidation of the affected release evidence.
