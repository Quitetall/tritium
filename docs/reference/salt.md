+++
category = "algorithm"
summary = "Quantize weights with Sensitivity-Allocated Layered Ternary encoding"
see_also = ["eat"]
+++

## Synopsis

```sh
tritium quantize --input model.safetensors --output model.tslb
```

## Description

SALT approximates a weight group by a sum of scaled ternary planes.
Use the geometric ladder for a fixed plane count. Choose the ITF
ladder to allocate extra planes under an average bits-per-weight budget.
This page covers the single-file quantization path.

## Parameters

- `--input` names an fp16, bf16 or f32 safetensors file.
- `--output` names the destination bundle. The default format is sidecar.
- `--ladder` selects `geometric` (default) or `itf`.
- `--planes` sets the geometric plane count (default 4, minimum 3).
- `--group` sets the geometric group width (default 256, a multiple of 256).
- `--bpw` sets the ITF target bits per weight (default 2.0).
- `--sensitivity` selects uniform allocation by error reduction (default)
  or the energy proxy for ITF. A supplied Fisher sidecar overrides it.

## Examples

Fit three geometric planes per group.

```sh
tritium quantize --input model.safetensors --output three.tslb \
  --ladder geometric --planes 3
```

Spend a two-bit average budget with the ITF fitter.

```sh
tritium quantize --input model.safetensors --output budget.tslb \
  --ladder itf --bpw 2.0 --sensitivity energy
```

## Theory

The geometric fitter chooses a group scale. Each successive plane
has one third the scale of its predecessor. ITF fits scales independently
and can spend more planes on groups that benefit most.

## Compatibility

The ladder determines how weights are fitted. A codec determines how
the resulting trits are stored. The geometric sidecar example above
uses TQ2_0 blocks of 256 trits and one FP16 scale per block and plane.
Three planes take 198 bytes per block before container metadata.

SALT V2 also supports other layouts. For complete 256-column tiles D2 uses
64 bytes per plane and B3 uses 52. With two FP16 scales per plane,
a two-plane tile occupies 136 bytes in D2 or 112 bytes in B3 before
indexes, alignment and container metadata. These figures apply to
128-column scale groups. Other group sizes change the accounting.

A Qwen4 checkpoint may store D2 codes and prepare B3 for execution.
Keep the checkpoint. The local expert cache can be regenerated and
must match the model's content and geometry. Charge that cache
separately on disk. A lossless repack preserves each digit and scale
after folding the sign of the scale into the trits.

For CUDA, install the matching Rust image bundle before building.
`CudaBackend::salt_v2_forward_exact_into` preserves the reference
addition order. `salt_v2_forward_fast_into` permits a different
reduction order. Check the returned mode before comparing results or
timings. `FastAliasesExact` means the input took the exact path.
Switching execution paths leaves the fitted checkpoint unchanged.

## Errors

The geometric ladder rejects `--bpw`. Select ITF to set a bit budget
or use `--planes` with the geometric ladder.

## Limitations

A bit budget does not predict the exact bundle size. Scales and container
metadata also take space. For whole-model calibration with matching
normalization parameters, see `tritium convert --help`.

## References

See `crates/tritium-cuda-kernels/README.md` for bundle selection,
ADR 0197 for expert prepacking and
`docs/research/salt-transcode-2026-12-22.md` for the host byte checks.
The quality experiments in `docs/research/salt-anchored-2026-12-22.md`
measure individual projections. They do not establish whole-model
accuracy or serving speed.
