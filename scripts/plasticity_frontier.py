"""Frozen-base correction and LoRA experiments. One process per measured run."""

import argparse
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import selective_plasticity as sp
import torch
from torch import nn

BLOCK = 256
PERIOD = 25


class LoRA(nn.Module):
    """Independent factors on QKV, attention output, expansion and contraction."""

    def __init__(self, width, depth, rank):
        super().__init__()
        self.left = nn.ParameterList()
        self.right = nn.ParameterList()
        for _ in range(depth):
            for rows, cols in ((3, 1), (1, 1), (2, 1), (1, 2)):
                self.left.append(nn.Parameter(torch.zeros(rows * width, rank)))
                x = torch.empty(rank, cols * width)
                nn.init.kaiming_uniform_(x, a=math.sqrt(5))
                self.right.append(nn.Parameter(x))

    def forward(self):
        return torch.cat(
            [(b @ a).flatten() for b, a in zip(self.left, self.right, strict=True)]
        )


def rotate(state, old, new, retain, reset):
    if retain:
        return state
    if reset:
        return torch.zeros_like(state)
    return sp.transfer(state, old, new)


def allocation(n, pct):
    if n % BLOCK or not 0 < pct <= 100:
        raise ValueError("invalid block allocation")
    return max(1, round((n // BLOCK) * pct / 100))


def windows(text, count):
    groups = len(text) // 65
    if groups < count:
        raise ValueError("panel too small")
    return text[: groups * 65].view(groups, 65)[
        torch.linspace(0, groups - 1, count).long()
    ]


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, text, wiki, meta = sp.inputs(a.root)
    src = torch.load(a.base, weights_only=True, map_location="cpu")
    w = src["trits"]
    width = src["model"]["pos"].shape[1]
    depth = (
        len([k for k in src["model"] if k.startswith("norms.") and k.endswith(".bias")])
        // 2
    )
    if (
        (width, depth) not in ((208, 3), (512, 5))
        or w.shape != (8 * depth * width**2,)
        or w.dtype != torch.int8
        or not ((w >= -1) & (w <= 1)).all()
        or src["meta"] != meta
    ):
        raise ValueError("base identity")
    # Match the pretraining reduction order for the exact replay check.
    torch.set_num_threads(2 if width == 512 else 1)
    model = sp.Transformer(width, depth, 8 if width == 512 else 4)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    n = w.numel()
    scale = 1 / math.sqrt(width)
    start_hash = sp.hash_tensor(w)
    base = w.float() * scale
    if a.domain:
        text = torch.frombuffer(
            bytearray((a.domain / "train").read_bytes()), dtype=torch.uint8
        ).long()
        test = windows(
            torch.frombuffer(
                bytearray((a.domain / "eval").read_bytes()), dtype=torch.uint8
            ).long(),
            1024,
        )
    elif a.pilot:
        cut = len(text) * 9 // 10
        text, test = text[:cut], windows(text[cut:], 256)
    else:
        test = wiki
    if a.domain and a.pilot:
        raise ValueError("ambiguous split")
    if not a.pilot and sp.evaluate(model, base, wiki) != src["bpb"]:
        raise ValueError("base replay mismatch")
    initial = sp.evaluate(model, base, test) if a.domain or a.pilot else src["bpb"]
    batch_rng = torch.Generator().manual_seed(a.seed + 800)
    rounding = torch.Generator().manual_seed(a.seed + 900)
    masks = torch.Generator().manual_seed(a.seed + 1000)
    lowrank = a.method == "lora"
    compact = a.method == "compact"
    active = a.size if compact else allocation(n, a.size) if not lowrank else 0
    if active > n // BLOCK:
        raise ValueError("mask exceeds model")
    retain = a.method == "retain"
    rotating = a.method in ("rotate", "retain")
    correction = torch.zeros(
        active * BLOCK if compact else n,
        dtype=torch.float32 if a.method == "continuous" else torch.int8,
    )
    if lowrank:
        adapter = LoRA(width, depth, a.size)
        opt = torch.optim.AdamW(adapter.parameters(), lr=a.rate, weight_decay=0.0)
        positions = sum(p.numel() for p in adapter.parameters())
        model_bytes = positions * 4
    else:
        ids = torch.randperm(n // BLOCK, generator=masks)[:active].sort().values
        state = torch.zeros((n // BLOCK if retain else active, BLOCK), dtype=torch.int8)
        positions = active * BLOCK
        model_bytes = correction.nbytes

    def effective():
        if compact:
            x = w.float().view(-1, BLOCK)
            x[ids] += correction.view(-1, BLOCK) * 0.5
            return x.flatten() * scale
        return base + adapter() if lowrank else (w.float() + 0.5 * correction) * scale

    if not torch.equal(effective(), base):
        raise ValueError("initialization drift")
    output = {
        "seed": a.seed,
        "base": hashlib.sha256(a.base.read_bytes()).hexdigest(),
        "method": a.method,
        "size": a.size,
        "steps": a.steps,
        "rate": a.rate,
        "n": n,
        "trainable": positions,
        "adapter_bytes": model_bytes,
        "initial": initial,
        "wiki_initial": src["bpb"],
        "pilot": a.pilot,
        "domain": "rust" if a.domain else "wiki",
        "train_hash": sp.hash_tensor(text),
        "eval_hash": sp.hash_tensor(test),
        "torch": torch.__version__,
    }
    elapsed = 0.0
    moves = 0
    curve = []
    for i in range(a.steps):
        started = time.monotonic()
        if lowrank:
            opt.zero_grad(set_to_none=True)
        weight = effective()
        if not lowrank:
            weight.requires_grad_()
        loss = sp.loss(model, weight, sp.batch(text, batch_rng))
        loss.backward()
        if lowrank:
            opt.step()
        else:
            if i and i % PERIOD == 0:
                new = (
                    torch.randperm(n // BLOCK, generator=masks)[:active].sort().values
                    if rotating
                    else ids
                )
                if rotating or a.method == "reset":
                    state = rotate(state, ids, new, retain, a.method == "reset")
                ids = new
            g = (weight.grad.view(-1, BLOCK)[ids] * scale) * 0.5
            matrix = correction.view(-1, BLOCK)
            prev = matrix if compact else matrix[ids]
            if a.method == "continuous":
                updated = (prev - a.rate * g).clamp(-1, 1)
            else:
                updated, s = sp.carry(
                    prev, g, state[ids] if retain else state, 8, a.rate, rounding
                )
                if retain:
                    state[ids] = s
                else:
                    state = s
                moves += int((prev != updated).sum())
            if compact:
                matrix.copy_(updated)
            else:
                matrix[ids] = updated
        elapsed += time.monotonic() - started
        if (i + 1) % 100 == 0 or i + 1 == a.steps:
            with torch.no_grad():
                score = sp.evaluate(model, effective(), test)
            curve.append([i + 1, score, elapsed])
    if lowrank:
        state_bytes = sum(
            v.nbytes
            for s in opt.state.values()
            for v in s.values()
            if torch.is_tensor(v)
        )
        payload = model_bytes
    else:
        state_bytes = ids.nbytes + (0 if a.method == "continuous" else state.nbytes)
        payload = (
            int(correction.view(-1, BLOCK).any(1).sum()) * (2 + BLOCK // 4)
            if a.method != "continuous"
            else model_bytes
        )
    if sp.hash_tensor(w) != start_hash or any(
        not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()
    ):
        raise ValueError("frozen drift")
    with torch.no_grad():
        retention = sp.evaluate(model, effective(), wiki) if a.domain else None
    output.update(
        curve=curve,
        final=score,
        seconds=elapsed,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        state=state_bytes,
        payload=payload,
        moves=moves,
        wiki_after=retention,
    )
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument(
        "method",
        choices=["fixed", "reset", "rotate", "retain", "lora", "continuous", "compact"],
    )
    p.add_argument("size", type=int)
    p.add_argument("rate", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--domain", type=Path)
    args = p.parse_args()
    if (
        args.size < 1
        or not math.isfinite(args.rate)
        or args.rate <= 0
        or args.steps <= 0
    ):
        p.error("invalid configuration")
    run(args)
