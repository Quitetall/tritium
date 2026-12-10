#!/usr/bin/env python3
"""Derive a Qwen4 ternary checkpoint whose mixers and shared expert are Q8_0 (CPU only).

Takes an existing ternary PTQ checkpoint (format v2) and the bf16 source, and writes
a new checkpoint in which the chosen linear families are stored as ggml-style Q8_0
(int8 codes, f16 scale per 32 input columns; :mod:`tritium.torch.qwen4_int8`) made by
round-to-nearest from the **bf16** weights, exactly as the error study emulated them
(``q8_0_emulate`` in ``qwen4-error-floor.py``). Everything else (the routed experts'
planes, the bf16 tensors) is copied byte for byte; ``preserved.safetensors`` is
hard-linked when the output is on the same filesystem. No calibration runs.

Families (``--families``, comma-separated):

* ``mixer``: DeltaNet ``in_proj_qkv`` / ``in_proj_z`` / ``out_proj`` and attention
  ``q/k/v/o_proj``;
* ``shared``: the shared expert ``gate_proj`` / ``up_proj`` / ``down_proj``.

The manifest keeps format ``tritium.qwen4-ternary-ptq-safetensors-v2`` and adds
``"extensions": ["q8_0-linears"]`` and ``"q8_0_linears"`` (the module names). A
loader that does not know the extension fails on the first missing ``.trits_d2``.
See ``docs/research/qwen4-q8-mixers-2026-12-05.md``.

A rotated input checkpoint (``hadamard-rotation``, :mod:`tritium.torch.qwen4_rotation`)
composes: a converted linear's entry is replaced, which drops its rotation record, so it
reads the unrotated input; ``replaced_relative_error`` is measured after folding the
replaced planes (``W R^T``) back to ``W``; and the manifest's rotation plan no longer
lists the converted linears. The manifest is read with ``qwen4_rotation.read_manifest``,
which refuses stray rotation records and extensions that do not compose with rotation.

Example::

    nice python scripts/qwen4-q8-mixers.py --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \
        --source /mnt/2tb/models/qwen4-35b-a3b --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1] / "crates" / "tritium-py" / "python" / "tritium"
# Import the pure-Python torch modules without the compiled extension.
for _name, _path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        _module.__path__ = [str(_path)]
        sys.modules[_name] = _module

from tritium.torch.gpu_ternary_fit import dequantize_planes  # noqa: E402
from tritium.torch.qwen4_int8 import (  # noqa: E402
    Q8_0_BLOCK,
    Q8_0_SCALES_SUFFIX,
    Q8_0_SUFFIX,
    q8_0_dequantize,
    q8_0_quantize,
)
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LAYER_PREFIX,
    TERNARY_LINEARS,
    SafetensorsCheckpoint,
    unpack_trits_d2,
)
from tritium.torch.qwen4_rotation import ROTATION_EXTENSION, read_manifest, read_rotations  # noqa: E402

EXTENSION = "q8_0-linears"
FAMILIES = {
    "mixer": tuple(name for name in TERNARY_LINEARS if not name.startswith("mlp.")),
    "shared": tuple(name for name in TERNARY_LINEARS if name.startswith("mlp.shared_expert.")),
}
Q8_SCHEME = (
    "ggml Q8_0 along the input (last) dimension: blocks of 32, d = amax / 127 in f32 stored as f16, "
    "q = clamp(round(x * (1 / d_f32)), -127, 127); weight = q * f32(d_f16). Tensors <name>.q8_0 "
    "(I8 [rows, cols]) and <name>.q8_0_scales (F16 [rows, cols / 32])"
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def relative(error: torch.Tensor, reference: torch.Tensor) -> float:
    return float(error.double().norm() / reference.double().norm().clamp_min(1e-30))


def convert_layer(
    index: int, ternary: Path, out: Path, source: SafetensorsCheckpoint, modules, rotations=None
) -> dict:
    """Convert layer ``index``; ``rotations`` maps rotated layer-relative names to their
    :class:`~tritium.torch.qwen4_rotation.HadamardRotation` (``read_rotations``)."""

    from safetensors import safe_open
    from safetensors.torch import save_file

    path = ternary / f"layer-{index:02d}.safetensors"
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
        tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    prefix = LAYER_PREFIX.format(index)
    records = {}
    for module in modules:
        name = f"{prefix}{module}.weight"
        if name + ".trits_d2" not in tensors:
            continue  # the other mixer kind
        trits = unpack_trits_d2(tensors.pop(name + ".trits_d2"))
        scales = tensors.pop(name + ".scales")
        # A low-rank correction (lowrank-correction) was fitted to the ternary
        # residual: it does not apply to the Q8_0 replacement.
        dropped = tensors.pop(name + ".lowrank_u", None)
        tensors.pop(name + ".lowrank_v", None)
        bf16 = source.load([name])[name]
        if bf16.shape != trits.shape[1:]:
            raise SystemExit(f"{name}: bf16 {tuple(bf16.shape)} vs ternary {tuple(trits.shape[1:])}")
        q, d = q8_0_quantize(bf16)
        tensors[name + Q8_0_SUFFIX] = q
        tensors[name + Q8_0_SCALES_SUFFIX] = d
        reference = bf16.float()
        replaced = dequantize_planes(trits, scales)
        rotation = (rotations or {}).get(f"{module}.weight")
        if rotation is not None:
            # The planes hold W R^T (hadamard-rotation): compare them with W in the input basis.
            replaced = rotation.unrotate_weight(replaced)
        records[name] = dict(
            shape=list(bf16.shape),
            format="q8_0",
            block=Q8_0_BLOCK,
            relative_error=relative(q8_0_dequantize(q, d) - reference, reference),
            replaced_planes=int(trits.shape[0]),
            replaced_relative_error=relative(replaced - reference, reference),
            **({} if rotation is None else dict(replaced_rotation=rotation.record())),
            q_bytes=int(q.numel()),
            scale_bytes=int(d.numel() * 2),
        )
        if dropped is not None:
            records[name]["dropped_lowrank_rank"] = int(dropped.shape[-1])
        del trits, scales, bf16, q, d, reference
    metadata = dict(metadata)
    metadata["extensions"] = EXTENSION
    temporary = out / f"layer-{index:02d}.safetensors.tmp"
    save_file(tensors, str(temporary), metadata=metadata)
    temporary.replace(out / f"layer-{index:02d}.safetensors")
    return records


def drop_from_rotation_plan(plan: dict, modules) -> None:
    """Remove Q8_0 linears from a ``hadamard-rotation`` plan: they are rebuilt from the bf16
    ``W`` and read the unrotated input, so the plan's sites and width audit must not list
    them as rotated."""

    sites = plan.get("sites")
    if isinstance(sites, dict):
        kept = {site: [m for m in members if m not in modules] for site, members in sites.items()}
        plan["sites"] = {site: members for site, members in kept.items() if members}
    audit = plan.get("input_widths")
    if isinstance(audit, dict):
        for module in modules:
            if module in audit:
                audit[module].update(
                    rotated=False,
                    block=None,
                    reason="stored as Q8_0 (q8_0-linears): reads the unrotated input",
                )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ternary", required=True, help="existing ternary PTQ checkpoint directory")
    parser.add_argument("--source", required=True, help="bf16 Hugging Face checkpoint directory")
    parser.add_argument("--out", required=True, help="output directory (must not exist or be empty)")
    parser.add_argument("--families", default="mixer,shared")
    parser.add_argument("--layers", default=None, help="only these layers (e.g. 0-3); testing")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    ternary = Path(args.ternary)
    out = Path(args.out)
    families = [family.strip() for family in args.families.split(",") if family.strip()]
    if not families or any(family not in FAMILIES for family in families):
        raise SystemExit(f"--families must name some of {sorted(FAMILIES)}")
    modules = [module for family in families for module in FAMILIES[family]]
    try:
        manifest = read_manifest(ternary)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if manifest.get("in_progress"):
        raise SystemExit(f"{ternary}: its calibration is still writing layers")
    if EXTENSION in manifest.get("extensions", ()):
        raise SystemExit(f"{ternary} already has Q8_0 linears")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    source = SafetensorsCheckpoint(args.source)
    layer_count = int(manifest.get("layers_written", len(manifest["layers"])))
    layers = range(layer_count)
    if args.layers:
        first, _, last = args.layers.partition("-")
        layers = range(int(first), int(last or first) + 1)
    started = time.perf_counter()
    totals = dict(q_bytes=0, scale_bytes=0, replaced_bytes=0)
    for index in layers:
        records = convert_layer(index, ternary, out, source, modules, read_rotations(ternary, index, manifest))
        entries = manifest["layers"][str(index)]
        for name, record in records.items():
            old = entries.get(name, {})
            totals["replaced_bytes"] += int(old.get("trit_bytes", 0)) + int(old.get("scale_bytes", 0))
            totals["q_bytes"] += record["q_bytes"]
            totals["scale_bytes"] += record["scale_bytes"]
            entries[name] = record
        worst = max((record["relative_error"] for record in records.values()), default=0.0)
        elapsed = time.perf_counter() - started
        log(f"layer {index}: {len(records)} linears to Q8_0 (worst relative error {worst:.5f}), {elapsed:.0f} s")
    for name in ("preserved.safetensors",):
        target = out / name
        try:
            os.link(ternary / name, target)
        except OSError:
            shutil.copy2(ternary / name, target)
    for name in ("calibration-summary.json",):
        if (ternary / name).exists():
            shutil.copy2(ternary / name, out / name)
    if ROTATION_EXTENSION in manifest.get("extensions", ()):
        drop_from_rotation_plan(manifest.get("rotation", {}), modules)
    manifest["extensions"] = sorted(set(manifest.get("extensions", [])) | {EXTENSION})
    manifest["q8_0_linears"] = modules
    manifest["q8_0_scheme"] = Q8_SCHEME
    manifest["ternary_linears"] = [name for name in manifest["ternary_linears"] if name not in modules]
    manifest["derived_from"] = dict(
        checkpoint=str(ternary),
        source=str(args.source),
        families=families,
        tool="scripts/qwen4-q8-mixers.py",
        bytes=totals,
        seconds=round(time.perf_counter() - started, 1),
    )
    if args.layers:
        manifest["layers_written"] = len(layers)
    (out / "tritium-ternary.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(json.dumps(manifest["derived_from"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
