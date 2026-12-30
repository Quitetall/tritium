"""Re-evaluate TRA1 banks in a separate CPU process from disjoint context windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from rank_image import decode, encode
from rank_study import data
from ternary_memory import BASES, CAPS


@torch.no_grad()
def verify(root, base, folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    digest, bpb, depth, heads = BASES[208]
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("base")
    src = torch.load(base, weights_only=True, map_location="cpu")
    model = sp.Transformer(208, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    _, tests, meta, valid = data(root, folder / "data", 3, False)
    w = src["trits"].float() * (1 / math.sqrt(208))
    if meta != src["meta"] or sp.evaluate(model, w, valid) != bpb:
        raise ValueError("corpus or replay")
    for seed in (117, 118, 119):
        for k, r in [("rank", 24), ("mixed", 12), ("sparse", 4)]:
            sample = json.loads(
                (folder / "small" / f"{seed}-{k}-{r}-lru.json").read_bytes()
            )
            raw = (folder / "images" / f"{seed}-{k}.tra").read_bytes()
            bank, router, step, rate = decode(raw, CAPS[208])
            if (bank.seed, bank.kind, bank.rank, step, rate) != (
                seed,
                k,
                r,
                400,
                sample["rate"],
            ) or encode(bank, router, step, rate) != raw:
                raise ValueError("image drift")
            for t, domain in enumerate(tests):
                freq = (
                    torch.bincount(domain[:8, :64].flatten(), minlength=256).float()
                    / 512
                )
                slot = router.nearest(freq)[1]
                b = sp.evaluate(model, w + bank.correction(slot), domain[8:264])
                if slot != sample["routes"][t] or b != sample["scores"][t]:
                    raise ValueError("cold score drift")
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "kind": k,
                        "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "folder"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    verify(a.root, a.base, a.folder)
