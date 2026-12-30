"""Independent pretraining and pinned serial evaluation for memory scale controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch

SHAPES = {113: (768, 7, 12, 2000), 114: (1024, 8, 16, 500)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("seed", type=int, choices=tuple(SHAPES))
    p.add_argument("--reference", action="store_true")
    a = p.parse_args()
    width, depth, heads, steps = SHAPES[a.seed]
    torch.manual_seed(a.seed)
    torch.set_num_threads(1 if a.reference else 4)
    torch.use_deterministic_algorithms(True)
    pre, _, y, meta = sp.inputs(a.root)
    model = sp.Transformer(width, depth, heads)
    if not a.reference:
        a.arm = "pretrain"
        w = torch.randint(-1, 2, (depth * 8 * width**2,), dtype=torch.int8)
        sp.train_base(model, w, pre, y, meta, a, steps=steps, projection_rate=800)
        return
    src = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if src["meta"] != meta or src["seed"] != a.seed:
        raise ValueError("source")
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    bpb = sp.evaluate(model, src["trits"].float() * (1 / math.sqrt(width)), y)
    if not abs(bpb - src["bpb"]) < 1e-5:
        raise ValueError("reference drift")
    print(
        json.dumps(
            {
                "base": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                "seed": a.seed,
                "width": width,
                "depth": depth,
                "heads": heads,
                "original": src["bpb"],
                "serial": bpb,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
