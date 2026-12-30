"""Independent process replay of archived banks, without retraining or stored examples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from memory_image import decode
from ternary_memory import BASES, CAPS, streams


def verify(root, base, folder, width):
    digest, _, depth, heads = BASES[width]
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("wrong frozen source")
    src = torch.load(base, map_location="cpu", weights_only=True)
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float()
    _, tests, contexts, meta, _ = streams(
        root, folder / "data", 512 if width == 208 else 64, False
    )
    if meta != src["meta"]:
        raise ValueError("wrong data")
    group = "small" if width == 208 else "large"
    paths = sorted((folder / "banks").glob(f"{group}-*.tmb"))
    if len(paths) != (18 if width == 208 else 12):
        raise ValueError("missing bank")
    for path in paths:
        _, seed, arm = path.stem.split("-")
        row = json.loads((folder / group / f"{seed}-{arm}-1024.json").read_bytes())
        raw = path.read_bytes()
        bank = decode(raw, digest, CAPS[width])
        if len(raw) != row["stages"][-1]["used"] or bank.arm != arm:
            raise ValueError("size or policy drift")
        routes = [bank.route(i, x)[0] for i, x in enumerate(contexts)]
        scores = [
            sp.evaluate(model, bank.effective(k, w, 1 / math.sqrt(width)), test)
            for k, test in zip(routes, tests, strict=True)
        ]
        if (
            routes != row["stages"][-1]["routes"]
            or scores != row["stages"][-1]["scores"]
        ):
            raise ValueError(("cold recall mismatch", path, scores))
        print(
            json.dumps(
                {
                    "bank": path.name,
                    "scores": scores,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "folder"):
        p.add_argument(arg, type=Path)
    p.add_argument("width", type=int, choices=tuple(BASES))
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify(a.root, a.base, a.folder, a.width)
