"""Freeze a serial evaluation reference for a 33M checkpoint without rewriting it."""

import argparse
import hashlib
import json
from pathlib import Path

import selective_plasticity as sp
import torch


def reference(root, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = torch.load(path, map_location="cpu", weights_only=True)
    _, _, test, meta = sp.inputs(root)
    if data["meta"] != meta or data["trits"].shape != (7 * 8 * 768**2,):
        raise ValueError("wrong model or corpus")
    model = sp.Transformer(768, 7, 12)
    model.load_state_dict(data["model"])
    weight = data["trits"].float() * (1 / 768**0.5)
    bpb = sp.evaluate(model, weight, test)
    if not abs(bpb - data["bpb"]) < 1e-5:
        raise ValueError("large discrepancy")
    return {
        "base": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original": data["bpb"],
        "serial": bpb,
        "threads": 1,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    print(json.dumps(reference(a.root, a.base), allow_nan=False))
