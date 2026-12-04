# Independently check QTEA wire bytes and supplied CPU observations

Status: **PROPOSED implementation candidate**, 2026-10-24. No qualification,
catalog activation, frozen-gate amendment or human authorization.

Add a small Python reference in this research repository while the Rust source
cohorts are frozen by their running verifiers. It implements ADR0155 independently:
no Rust decoder/native fitter/PyTorch imports, no builds, model data or GPU work.
Use standard-library binary/IEEE-f32 operations and the existing BLAKE3 dependency.
This is a second implementation, not an independent human review or release receipt.

## Scope and interface

Verify binary V1 files under explicit byte/column/coefficient caps, with header
admission before body reads. A hex-input option is for bounded synthetic fixtures.
Check exact framing, recipe digest, reserved bytes, source assertions, B3 tails,
f32 parameters, permutation/salient membership, packed positions, FP8, finite
reconstruction, integrity and EOF. Do not allocate/dequantize a complete tensor.
Unsupported formats/dependencies and resource refusal are UNKNOWN/refused, not
positive or negative model-quality evidence.

Optionally compare a separately supplied CPU observation against reference
forward in original batch/row/column order with explicit f32 rounding. Observation
schema `tritium.qtea.cpu-observation.v1` has exactly:

- `schema`, `tensor_sha256`, `batch`, `input_bits`, `output_bits`;
- input/output values are finite IEEE-f32 bit-pattern u32s, preserving signed zero;
- shape counts and reference operation count are bounded before computation;
- the SHA256 must identify the entire actual tensor file, not its wire checksum.

Positive finite forward observations are the V1 comparison scope. A numerical
reference refusal is not silently converted into a match. Refusal/atomicity tests
remain in the Rust consumer suite. Matching supplied observations does not prove
their claimed producer, source checkpoint, machine, model quality or performance.
No source/producer authority field is invented or approved by this tool.

CLI exits0 for the explicitly checked scope,1 for invalid bytes/observations or
mismatch,2 for unavailable/unsupported/resource-refused scope. JSON output records
actual input/tool fingerprints, structural/optional comparison results and a
constant `qualification:false`. It must not be admitted as a registered quality,
physical-byte, hardware, security or release-activation receipt.

## Verification and limits

Use the independent frozen466-byte fixture, hand-calculated forward bits, an
independently built residual case, corrupt/rehashed bytes, truncations, caps before
body reads, wrong observation identity/shape/values and missing dependencies.
Run the program as a separate process against retained synthetic bytes. Later
pass actual Rust writer/CPU output observations to this same reference; do not
equate synthetic agreement with native real-model or matched-byte qualification.

No existing release criteria, tolerances, solver IDs, Qwen inputs, package formats,
source-authentication flags or human authority change. Rollback removes only this
optional reference checker; it never repairs or overwrites the input artifact.

## Native producer conformance continuation

Add a bounded synthetic Rust example which uses the actual source-bound full-Gram
accumulator, native fit, export, cold reader and packed CPU forward. It writes
binary tensors and the existing observation schema into a new directory, refusing
overwrite. Exercise multiple geometries, whole-group residual fractions, position
tails and batch0/1/3. Retain no real model or private data. This example is a
development conformance producer, not a new model format or training interface.

An explicit local runner binds the product commit and external checker SHA256,
then executes that independent checker in a separate Python process for every
produced observation. It must reject a dirty source tree, pre-existing output,
missing/wrong checker, unexpected case count, malformed bytes or any comparison
failure. It must not download/install dependencies, authenticate the producer,
activate the solver catalog, create qualification receipts or weaken security and
physical/model gates. Record executed build/profile, synthetic data identities,
commands and per-case outputs before making a conformance observation. A successful
replay is stronger than hand-built fixture agreement but remains limited to this
finite native synthetic corpus; it is not real-model, accelerator or SOTA proof.
