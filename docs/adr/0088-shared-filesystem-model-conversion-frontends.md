# Shared filesystem model conversion for CLI and Python

Status: **PROPOSED** implementation candidate (2026-10-14). Implements accepted
ADR 0044 D1/D4/D11 and candidates 0058/0062/0063. No profile freeze, owner
acceptance, empirical clearance or public activation is inferred.

Move the CLI's file-backed safetensors/assets/raw-Gram adapter into the existing
quantization engine module and use it from both CLI and abi3 Python. The expert
Python `convert_model_plan` receives the existing Rust QuantPlan or explicitly
selected CalibratedQuantPlan JSON, original shard paths, named asset/Gram/cache
paths, a new output directory and run identity. Rust validates the typed plan
and exact binding inventories, reads bounded original bytes, fits through the
same engine and publishes model.trit plus its sealed evidence log through the
existing no-clobber directory sink. No numerical fitter, format reader, hash
domain or receipt format is copied into Python.

The returned native result is readonly and cannot be caller-constructed. It
reports actual source/package/model/log identities and explicit publication
warnings, not qualification or model quality. Revalidation reopens and checks
the exact package/log against these identities. A bounded preserved-tensor read
returns only original dense tensor bytes/shape/precision after that verification;
it does not decode additive weights into persistent dense shadows.

KeepDense retains original F16/BF16/F32 bits and every declared asset. Missing,
extra, duplicate or unsupported source/state interpretations fail rather than
being silently omitted. Full raw-Gram and bound calibration-cache paths remain
distinct from Identity; neither missing metric nor failed cache permits fallback.
The initial adapter retains existing engine/source/header/solver memory costs
and does not claim streaming/full-RSS/GPU/out-of-core admission or immutable
writer custody. Package revalidation currently reads bounded whole files.

Plan JSON defaults to the existing CLI 16 MiB ceiling, with an explicit positive
override; all declared engine limits remain binding. Paths/configuration are
metadata, never Python lists of weights. Computation releases the Python GIL.
Old CLI flags and existing Python PTQ/QAT/SALT lineages remain unchanged; the
high-level torch lifecycle is migrated only after its numerical, coverage,
aliasing and export parity gates. This expert adapter is not automatic arbitrary
nn.Module/HF architecture compilation or an official Qwen authentication receipt.

Exercise actual multi-shard sources, dense biases/norms and asset preservation,
direct levels/SignedRht, raw Grams, cache rejection, exact CLI/core/Python package
and log parity, failed preflight/publication, existing output preservation,
revalidation/corruption refusal and readonly results. Calibrated model execution
must use actual bound caches, not Identity relabeling. Model/backend/quality,
performance/security/RSS and independent release gates remain open. Rejected
alternatives are a Python fitter, a second artifact schema, and a complete-model
flag on the existing matrix-only package. Rollback removes only this additive
adapter and restores the old CLI receiver without rewriting immutable evidence.
