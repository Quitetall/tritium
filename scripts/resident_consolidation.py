"""Guarded single-device CUDA Oxide training smoke. No hot-loop host tensor copies."""

import argparse
import itertools
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from adaptive_cuda import DeviceUpdate
from consolidation import schedule


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(81)
    _, text, _, meta = sp.inputs(a.root)
    src = torch.load(a.base, weights_only=True, map_location="cpu")
    w = src["trits"]
    if (
        src["meta"] != meta
        or w.shape != (sp.N,)
        or w.dtype != torch.int8
        or w.min() < -1
        or w.max() > 1
    ):
        raise ValueError("checkpoint")
    model = sp.Transformer(sp.WIDTH, sp.DEPTH, 4)
    model.load_state_dict(src["model"])
    model.requires_grad_(False).cuda()
    kernel = DeviceUpdate(a.ptx, w.numel())
    source = w.cuda().float()
    text = text.cuda()
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(881)
    draws_rng = torch.Generator(device="cuda").manual_seed(981)
    n = sp.N // 256
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1081))
    plan = schedule("linear", n, 3)
    # Sorted subsets of a known permutation guarantee in-bounds unique writes.
    masks = [order[:k].sort().values for k in plan]
    indices = [m.int().cuda() for m in masks]
    gathers = [
        torch.searchsorted(old, new).cuda() for old, new in itertools.pairwise(masks)
    ]
    state = torch.zeros((n, 256), dtype=torch.int8, device="cuda")
    offsets = torch.arange(65, device="cuda")
    errors = torch.zeros((), device="cuda", dtype=torch.bool)
    history = []
    ref = torch.zeros_like(state) if a.check else None
    scale = 1 / math.sqrt(208)
    try:
        for j, ids in enumerate(indices):
            if j:
                state = state[gathers[j - 1]]
            for _ in range(10):
                raw = kernel.packed
                correction = ((raw[:, None] >> shifts) & 3).flatten().float() - 1
                effective = ((source + 0.5 * correction) * scale).requires_grad_()
                starts = torch.randint(
                    len(text) - 64, (8, 1), device="cuda", generator=rng
                )
                loss = sp.loss(model, effective, text[starts + offsets])
                loss.backward()
                g = effective.grad.view(n, 256) * scale * 0.5
                errors.logical_or_(~torch.isfinite(g).all())
                draws = torch.rand(
                    state.shape, device="cuda", generator=draws_rng, dtype=torch.float64
                )
                if a.check:
                    old = ref[ids.long()]
                    latent = (
                        old.long() * 128
                        + state.long()
                        - (g[ids.long()].double() * 131072 + draws).floor().long()
                    ).clamp(-255, 255)
                    updated = latent.sign() * (latent.abs() >= 64)
                    ref[ids.long()] = updated.to(torch.int8)
                kernel.resident(ids, g, state, draws, 1024)
                if a.check:
                    got = (((raw[:, None] >> shifts) & 3).to(torch.int8) - 1).view_as(
                        ref
                    )
                    errors.logical_or_(
                        (got != ref).any() | ((latent - updated * 128) != state).any()
                    )
                history.append(loss.detach())
        if errors.item():
            raise ValueError("nonfinite or mismatched CUDA updates")
        return {
            "loss": torch.stack(history).tolist(),
            "counts": plan,
            "checked": a.check,
            "packed": sp.hash_tensor(kernel.packed.cpu()),
            "state": sp.hash_tensor(state.cpu()),
            "peak": torch.cuda.max_memory_allocated(),
        }
    finally:
        kernel.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "ptx"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    print(json.dumps(run(p.parse_args()), allow_nan=False))
