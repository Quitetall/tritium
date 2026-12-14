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

## Errors

The geometric ladder rejects `--bpw`. Select ITF to set a bit budget
or use `--planes` with the geometric ladder.

## Limitations

A bit budget does not predict the exact bundle size. Scales and container
metadata also take space. For whole-model calibration with matching
normalization parameters, see `tritium convert --help`.
