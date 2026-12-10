#!/usr/bin/env python3
"""Convert the Qwen4-35B-A3B PLE n-gram table (bf16, ~41 GB) to per-row int8 (~20.8 GB).

Streams the ``model.language_model.layers.<L>.ple.ple_embedding.ngram_embedding.shard_*``
tensors of a bf16 Hugging Face checkpoint one shard at a time (peak memory is about
four shards' worth: ~1.5 GB for the real model) and writes
``<out>/ple-int8.safetensors`` (one ``U8 [rows, 130]`` tensor: per row an f16 scale
then 128 int8 codes; see :mod:`tritium.torch.qwen4_int8`) and ``<out>/ple-int8.json``
(manifest plus reconstruction statistics over *every* row against the bf16 values).

CPU only. Example::

    nice python scripts/qwen4-ple-int8.py --source /mnt/2tb/models/qwen4-35b-a3b \
        --out /mnt/2tb/models/qwen4-35b-a3b-ple-int8 --threads 4

``--verify-rows N`` re-reads N random rows from both tables at the end and reports
their error (a check of the written file, not just of the quantizer).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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

from tritium.torch.qwen4_int8 import (  # noqa: E402
    PLE_INT8_FILE,
    PLE_INT8_FORMAT,
    PLE_INT8_MANIFEST,
    PLE_INT8_TENSOR,
    ple_int8_dequantize_rows,
    ple_int8_quantize_rows,
    read_ple_int8_rows,
    safetensors_header,
)

SHARD = re.compile(r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def find_shards(source: Path, layer):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for name, file in index.items():
        match = SHARD.match(name)
        if match and (layer is None or int(match.group(1)) == layer):
            found.setdefault(int(match.group(1)), {})[int(match.group(2))] = (name, source / file)
    if len(found) != 1:
        raise SystemExit(f"expected one PLE layer, found {sorted(found)}; pass --layer")
    (layer, shards), = found.items()
    if sorted(shards) != list(range(len(shards))):
        raise SystemExit(f"PLE shards are not 0..{len(shards) - 1}")
    return layer, [shards[i] for i in range(len(shards))]


def convert(args) -> None:
    from safetensors import safe_open

    torch.set_num_threads(args.threads)
    source = Path(args.source)
    out = Path(args.out)
    layer, shards = find_shards(source, args.layer)
    shapes = []
    for name, file in shards:
        with safe_open(str(file), "pt") as handle:
            piece = handle.get_slice(name)
            shapes.append((piece.get_dtype(), list(piece.get_shape())))
    if any(shape != shapes[0] for shape in shapes):
        raise SystemExit(f"PLE shards disagree: {sorted(set(map(str, shapes)))}")
    dtype, (rows_per_shard, dim) = shapes[0]
    if dtype != "BF16":
        raise SystemExit(f"PLE shards are {dtype}, expected BF16")
    rows = rows_per_shard * len(shards)
    width = 2 + dim
    if args.limit_shards:
        shards = shards[: args.limit_shards]
        rows = rows_per_shard * len(shards)
    log(f"layer {layer}: {len(shards)} shards x {rows_per_shard} rows x {dim} -> {rows} rows, {rows * width / 1e9:.3f} GB")
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(format=PLE_INT8_FORMAT, source=str(source), layer=str(layer), row_dim=str(dim))
    header = safetensors_header({PLE_INT8_TENSOR: ("U8", [rows, width])}, metadata)
    temporary = out / (PLE_INT8_FILE + ".tmp")
    sq_err = sq_ref = 0.0
    worst_rel = 0.0
    worst_row = -1
    worst_abs = 0.0
    rel_sum = 0.0
    zero_rows = 0
    bins = torch.zeros(9, dtype=torch.int64)  # row relative L2 histogram, edges below
    edges = torch.tensor([0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.02])
    started = time.perf_counter()
    with temporary.open("wb") as handle:
        handle.write(header)
        for number, (name, file) in enumerate(shards):
            with safe_open(str(file), "pt") as source_file:
                bf16 = source_file.get_tensor(name)
            for start in range(0, rows_per_shard, args.chunk_rows):
                x = bf16[start : start + args.chunk_rows].float()
                records = ple_int8_quantize_rows(x)
                handle.write(records.numpy().tobytes())
                error = ple_int8_dequantize_rows(records) - x
                e2 = error.pow(2).sum(-1)
                r2 = x.pow(2).sum(-1)
                rel = (e2 / r2.clamp_min(1e-30)).sqrt()
                zero_rows += int((r2 == 0).sum())
                rel = torch.where(r2 > 0, rel, torch.zeros_like(rel))
                sq_err += float(e2.double().sum())
                sq_ref += float(r2.double().sum())
                rel_sum += float(rel.double().sum())
                bins += torch.bincount(torch.bucketize(rel, edges), minlength=9)
                worst_abs = max(worst_abs, float(error.abs().max()))
                value, where = rel.max(0)
                if float(value) > worst_rel:
                    worst_rel = float(value)
                    worst_row = number * rows_per_shard + start + int(where)
                del x, records, error
            del bf16
            elapsed = time.perf_counter() - started
            log(
                f"shard {number + 1}/{len(shards)}: global rel L2 so far {math.sqrt(sq_err / sq_ref):.5f}, "
                f"worst row {worst_rel:.5f}, {elapsed:.0f} s, ETA {elapsed / (number + 1) * (len(shards) - number - 1):.0f} s"
            )
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(out / PLE_INT8_FILE)
    stats = dict(
        rows=rows,
        global_relative_l2=math.sqrt(sq_err / sq_ref),
        mean_row_relative_l2=rel_sum / rows,
        worst_row_relative_l2=worst_rel,
        worst_row=worst_row,
        max_abs_error=worst_abs,
        zero_rows=zero_rows,
        row_relative_l2_histogram=dict(
            edges=[float(edge) for edge in edges], counts=[int(count) for count in bins]
        ),
    )
    manifest = dict(
        format=PLE_INT8_FORMAT,
        source=str(source),
        tensor_prefix=f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding",
        layer=layer,
        rows=rows,
        rows_per_shard=rows_per_shard,
        shards=len(shards),
        row_dim=dim,
        record_bytes=width,
        file=PLE_INT8_FILE,
        tensor=PLE_INT8_TENSOR,
        layout="per row: f16 little-endian scale d = f16(amax/127), then row_dim int8 codes "
        "q = clamp(round_half_even(x / f32(d)), -127, 127); x = q * f32(d)",
        reconstruction_vs_bf16=stats,
        seconds=round(time.perf_counter() - started, 1),
    )
    (out / PLE_INT8_MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    log(json.dumps(stats))
    if args.verify_rows:
        verify(source, out, shards, rows_per_shard, args.verify_rows)


def verify(source: Path, out: Path, shards, rows_per_shard: int, count: int) -> None:
    from safetensors import safe_open

    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(0, rows_per_shard * len(shards), (count,), generator=generator).sort().values.tolist()
    exact = []
    for row in picks:
        name, file = shards[row // rows_per_shard]
        with safe_open(str(file), "pt") as handle:
            local = row % rows_per_shard
            exact.append(handle.get_slice(name)[local : local + 1].float())
    exact = torch.cat(exact)
    stored = read_ple_int8_rows(out, picks)
    rel = (stored - exact).norm(dim=-1) / exact.norm(dim=-1).clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(stored, exact, dim=-1)
    log(
        f"verify {count} rows from the written file: rel L2 mean {float(rel.mean()):.5f} "
        f"max {float(rel.max()):.5f}, cos min {float(cos.min()):.6f}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="bf16 Hugging Face checkpoint directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--layer", type=int, default=None, help="PLE decoder layer (default: the only one)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-rows", type=int, default=1 << 18)
    parser.add_argument("--limit-shards", type=int, default=0, help="convert only the first N shards (testing)")
    parser.add_argument("--verify-rows", type=int, default=0)
    convert(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
