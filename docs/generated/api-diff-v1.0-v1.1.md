# Generated v1.0 to v1.1 API diff

Report identity: `sha256:6bcb7c5a89d056d698d5b458cf738f5c7de55a78f259c5b29b982a8b0d0c6543`

This is a structural source report for candidate `1.1.0-rc.2`
against `v1.0.0`. It is not a package-install or runtime receipt.

## Frozen Rust tier

The 21 frozen crates require a green cargo-semver-checks run:

```sh
./scripts/check-semver.sh v1.0.0
```

## Python root namespace

Retained v1 names: `Model`, `ternary_matmul`.

Added in v1.1:

- `KroneckerConflictError`
- `KroneckerContractError`
- `KroneckerEvidenceBuilder`
- `KroneckerEvidenceReceipt`
- `KroneckerPublicationError`
- `KroneckerResourceError`
- `KroneckerSharedForwardGroup`
- `KroneckerStateError`
- `NativeModelConversion`
- `NativeModelRefinement`
- `NativePvPagedGradientLimits`
- `NativePvPagedResumeBundle`
- `NativePvPagedTrainingLimits`
- `NativePvPagedVerificationLimits`
- `NativePvResumeBundle`
- `NativeScaleResumeBundle`
- `Qwen36KroneckerCaptureReceipt`
- `Qwen36KroneckerCaptureSession`
- `Qwen36KroneckerCaptureTask`
- `QwenLoadReceipt`
- `QwenModel`
- `QwenReferenceLanguageOutput`
- `Stage7EvidenceContractError`
- `Stage7EvidenceIoError`
- `Stage7EvidenceStateError`
- `Stage7TokenBatch`
- `Stage7TokenEvidencePack`
- `Stage7TokenEvidenceReceipt`
- `autograd`
- `compiled_backends`
- `conv1d_forward`
- `conv1d_vjp`
- `convert_model_plan`
- `devices`
- `doctor`
- `fsq_forward`
- `fsq_vjp`
- `list_models`
- `load`
- `lsq_forward`
- `lsq_vjp`
- `nn`
- `onnx`
- `open`
- `portable`
- `qtea`
- `salt`
- `ste_absmean_scale`
- `ste_quantize_forward`
- `ste_quantize_vjp`
- `torch`

Removed v1 names: none. Generation fails if this changes.

## Boundaries

- C ABI: separate cargo test -p tritium-ffi gate.
- Evolving Rust: not covered by the stable SemVer promise.
- Runtime evidence: not produced by this structural report.
