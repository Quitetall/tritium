#!/usr/bin/env python3
"""Stream Qwen4 BF16 PLE shards to the two-plane G128 row format (ADR 0195).

Use a dedicated output directory. A matching interrupted conversion resumes
from the last flushed shard. Never overwrite a published table.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

import qwen4_bench as qb

qb.use_pure_python_tritium()
from tritium.torch.gpu_ternary_fit import dequantize_planes, fit_planes_diagonal  # noqa: E402
from tritium.torch.qwen4_int8 import safetensors_header  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    SafetensorsCheckpoint, pack_trits_d2, unpack_trits_d2,
)

FORMAT = "tritium.qwen4-ple-t2-v1"
FILENAME = "ple-t2.safetensors"
WIDTH = 68
DIM = 128


def encode(rows):
    fit = fit_planes_diagonal(rows, torch.ones(DIM, device=rows.device),
                              planes=2, max_chunk_groups=len(rows))
    codes = pack_trits_d2(fit.trits).transpose(0, 1).reshape(len(rows), 64)
    scales = fit.scales[:, :, 0].T.reshape(-1).contiguous().view(torch.uint8).reshape(len(rows), 4)
    records = torch.cat((codes, scales), dim=1)
    if not torch.isfinite(fit.scales).all():
        raise ValueError("nonfinite T2 scale")
    return records


def decode(records):
    trits = unpack_trits_d2(records[:, :64].reshape(-1, 2, 32).transpose(0, 1))
    scales = records[:, 64:].contiguous().view(torch.float16).T.unsqueeze(-1)
    return dequantize_planes(trits, scales)


def atomic_json(path, data):
    temp = path.with_suffix(".json.tmp")
    with temp.open("w") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


@torch.no_grad()
def convert(source, out, device, batch):
    if sys.byteorder != "little" or batch < 1:
        raise ValueError("expected a little-endian host and a positive batch size")
    checkpoint = SafetensorsCheckpoint(source)
    names = checkpoint.ngram_shards(1)
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    if not names or names != [f"{prefix}shard_{i}.weight" for i in range(len(names))]:
        raise ValueError("missing or nonconsecutive PLE shards")
    files = [source / checkpoint.weight_map[name] for name in names]
    with safe_open(str(files[0]), "pt") as handle:
        per_shard, dim = handle.get_slice(names[0]).get_shape()
    if dim != DIM or not per_shard:
        raise ValueError("expected nonempty G128 rows")
    rows = per_shard * len(names)
    header = safetensors_header({"ple_t2_rows": ("U8", [rows, WIDTH])},
                                {"format": FORMAT, "layer": "1"})
    identity = dict(format=FORMAT, layer=1, row_dim=DIM, record_bytes=WIDTH, rows=rows,
                    source=str(source.resolve()), rows_per_shard=per_shard,
                    index_sha256=qb.sha256_file(source / "model.safetensors.index.json"),
                    inputs={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in set(files)},
                    converter_sha256=qb.sha256_file(__file__), batch=batch,
                    torch=torch.__version__, device=device)
    out.mkdir(parents=True, exist_ok=True)
    published = out / FILENAME
    temp = out / (FILENAME + ".partial")
    state = out / "progress.json"
    if published.exists():
        raise FileExistsError(published)
    parts = []
    if state.exists():
        progress = json.loads(state.read_text())
        if progress["identity"] != identity:
            raise ValueError("conversion inputs changed; use a fresh destination")
        parts = progress["parts"]
    started, base = time.monotonic(), len(parts)
    digest = hashlib.sha256(header)
    print(f"{len(names)} shards, {rows} rows; resuming at {base}", flush=True)
    with temp.open("r+b" if state.exists() else "x+b") as f:
        if not state.exists():
            f.write(header)
            f.flush()
            os.fsync(f.fileno())
            atomic_json(state, dict(identity=identity, parts=[]))
            f.seek(0)
        if f.read(len(header)) != header:
            raise ValueError("partial header mismatch")
        for part in parts:
            blob = f.read(per_shard * WIDTH)
            if len(blob) != per_shard * WIDTH or hashlib.sha256(blob).hexdigest() != part["sha256"]:
                raise ValueError("partial shard mismatch")
            digest.update(blob)
        f.truncate()
        for i in range(base, len(names)):
            with safe_open(str(files[i]), "pt") as handle:
                shard = handle.get_tensor(names[i])
                if shard.dtype != torch.bfloat16 or shard.shape != (per_shard, DIM):
                    raise ValueError(f"bad BF16 shard {i}")
                total, err = 0.0, 0.0
                sha = hashlib.sha256()
                for j in range(0, len(shard), batch):
                    x = shard[j:j + batch].to(device).float()
                    records = encode(x)
                    y = decode(records)
                    total += float(x.square().sum(dtype=torch.float64))
                    err += float((x - y).square().sum(dtype=torch.float64))
                    blob = records.cpu().numpy().tobytes()
                    f.write(blob)
                    sha.update(blob)
                    digest.update(blob)
                del shard
            f.flush()
            os.fsync(f.fileno())
            if [files[i].stat().st_size, files[i].stat().st_mtime_ns] != identity["inputs"][files[i].name]:
                raise ValueError("source shard changed during conversion")
            parts.append(dict(sha256=sha.hexdigest(), energy=total, error=err))
            atomic_json(state, dict(identity=identity, parts=parts))
            elapsed = time.monotonic() - started
            eta = elapsed * (len(names) - i - 1) / (i + 1 - base)
            print(f"shard {i+1}/{len(names)} {elapsed:.1f}s elapsed, ETA {eta:.0f}s", flush=True)
        if f.tell() != len(header) + rows * WIDTH:
            raise ValueError("short output")
    if qb.sha256_file(temp) != digest.hexdigest():
        raise ValueError("output readback failed")
    energy = sum(p["energy"] for p in parts)
    rel = math.sqrt(sum(p["error"] for p in parts) / max(energy, 1e-30))
    atomic_json(out / "ple-t2.json", dict(**identity, sha256=digest.hexdigest(), relative_l2=rel))
    os.link(temp, published)
    temp.unlink()
    print(f"complete {published} SHA256 {digest.hexdigest()} relative L2 {rel:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=16384)
    args = parser.parse_args()
    convert(args.source, args.out, args.device, args.batch)
