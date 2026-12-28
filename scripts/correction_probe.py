"""Measure a research-only sparse ternary correction, bound to a frozen checkpoint."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import selective_plasticity as sp
import torch


def encode(x):
    if x.dtype != torch.int8 or x.shape != (sp.N,) or not ((x >= -1) & (x <= 1)).all():
        raise ValueError("expected ternary correction")
    blocks = x.numpy().reshape(-1, sp.BLOCK)
    ids = np.flatnonzero(blocks.any(axis=1)).astype("<u2")
    values = (blocks[ids].astype(np.uint8) + 1).reshape(-1, 4)
    d2 = np.bitwise_or.reduce(values << np.array([0, 2, 4, 6], dtype=np.uint8), axis=1)
    return ids, d2


def decode(ids, d2):
    if (
        ids.dtype != np.dtype("<u2")
        or d2.dtype != np.uint8
        or ids.ndim != 1
        or d2.shape != (len(ids) * sp.BLOCK // 4,)
    ):
        raise ValueError("geometry")
    if (ids >= sp.N // sp.BLOCK).any() or (ids[1:] <= ids[:-1]).any():
        raise ValueError("bad slots")
    codes = (d2[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    if (codes == 3).any():
        raise ValueError("invalid code")
    y = torch.zeros(sp.N, dtype=torch.int8)
    y.view(-1, sp.BLOCK)[ids.astype(np.int64)] = torch.from_numpy(
        codes.astype(np.int8).reshape(-1, sp.BLOCK) - 1
    )
    return y


def write(base, source, dest):
    data = torch.load(source, weights_only=True, map_location="cpu")
    original = torch.load(base, weights_only=True, map_location="cpu")
    if not torch.equal(data["trits"], original["trits"]) or any(
        not torch.equal(v, data["model"][k]) for k, v in original["model"].items()
    ):
        raise ValueError("base changed")
    ids, d2 = encode(data["correction"])
    base_digest = hashlib.sha256(base.read_bytes()).digest()
    with dest.open("xb") as f:
        np.savez(
            f,
            slots=ids,
            packed=d2,
            base=np.frombuffer(base_digest, dtype=np.uint8),
            scale=np.float32(0.5),
        )
    raw = dest.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        if f["base"].tobytes() != base_digest or f["scale"].item() != 0.5:
            raise ValueError("binding")
        restored = decode(f["slots"], f["packed"])
    if not torch.equal(restored, data["correction"]):
        raise ValueError("roundtrip")
    return {
        "name": source.stem,
        "blocks": len(ids),
        "bytes": len(raw),
        "d2": d2.nbytes,
        "ids": ids.nbytes,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bpb": data["bpb"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir()
    for seed in (47, 48, 49):
        for arm in ("carry8", "fixed-random", "dynamic", "ste"):
            path = a.directory / f"{seed}-frozen-{arm}.pt"
            print(
                json.dumps(write(a.base, path, a.output / (path.stem + ".npz"))),
                flush=True,
            )


if __name__ == "__main__":
    main()
