"""Zero-product initialization, normalization and effective-space bank compression."""

import math

import torch
from consolidation import pack, unpack
from rank_bank import Bank, factors

MODES = ("base", "pair", "norm", "both", "scale", "balanced")


def normalize(grad, width, depth, rank):
    """Equalize RMS within each projection, keeping joint RMS before clipping."""
    out = grad.clone()
    for b, a in factors(out.flatten(), width, depth, rank):
        rms = torch.stack([b.square().mean(), a.square().mean()]).sqrt()
        target = rms.square().mean().sqrt()
        gains = (target / rms.clamp_min(1e-15)).clamp(0.25, 4.0)
        b.mul_(gains[0])
        a.mul_(gains[1])
    return out


class ValueBank(Bank):
    def __init__(self, *args, variant="base", **kwargs):
        self.variant = variant
        self.first = None
        self.merge_errors = []
        super().__init__(*args, **kwargs)
        if variant != "base" and (self.kind != "rank" or self.rank % 2):
            raise ValueError("requires an even ternary rank")

    def reset(self, k):
        super().reset(k)
        if self.variant not in ("pair", "both", "scale"):
            return
        if self.kind != "rank" or self.rank % 2:
            raise ValueError("paired rank")
        x = unpack(self.payload[k]).flatten()
        rng = torch.Generator().manual_seed(self.seed + 1700)
        for b, a in factors(x, self.width, self.depth, self.rank):
            b[:, ::2].random_(-1, 2, generator=rng)
            b[:, 1::2] = -b[:, ::2]
            a[1::2] = a[::2]
        self.payload[k] = pack(x)

    def correction(self, k, train=False):
        if self.variant not in ("scale", "balanced"):
            return super().correction(k, train)
        trits = unpack(self.payload[k]).flatten().float().requires_grad_(train)
        if train:
            self.live = trits
        blocks = []
        for b, a in factors(trits, self.width, self.depth, self.rank):
            with torch.no_grad():
                rms = (b.square().mean(0) * a.square().mean(1)).sqrt()
                multiplier = ((2 / 3) / rms.clamp_min(1 / 3)).clamp(0.5, 2.0)
            blocks.append(((b * multiplier) @ a).flatten())
        return torch.cat(blocks) * (0.5 / math.sqrt(self.width * self.rank))

    def step(self, rate, rng):
        if self.kind == "rank":
            grad = self.live.grad
            if self.first is None:
                values = list(factors(grad, self.width, self.depth, self.rank))
                self.first = [
                    float(
                        (torch.cat([pair[i].flatten() for pair in values]) != 0)
                        .float()
                        .mean()
                    )
                    for i in (0, 1)
                ]
            if self.variant in ("norm", "both", "scale", "balanced"):
                grad.copy_(normalize(grad, self.width, self.depth, self.rank))
        return super().step(rate, rng)


def compress(target, left, right, steps=3):
    """Discrete alternating coordinate descent on the effective product."""
    b, a = left.float().clone(), right.float().clone()
    error = target - b @ a
    for _ in range(steps):
        for j in range(a.shape[0]):
            col, row = b[:, j], a[j]
            error.addr_(col, row)
            if row.any():
                col.copy_(((error @ row) / row.square().sum()).round().clamp(-1, 1))
            if col.any():
                row.copy_(((col @ error) / col.square().sum()).round().clamp(-1, 1))
            error.addr_(col, row, alpha=-1)
    return b, a


@torch.no_grad()
def effective_merge(bank, i, j, weight):
    """Project the weighted effective correction into one slot without storing examples."""
    if bank.kind != "rank" or bank.variant in ("balanced", "scale"):
        raise ValueError("requires fixed-gain trit factors")
    first, second = [unpack(bank.payload[k]).flatten().float() for k in (i, j)]
    options = [first, second, torch.lerp(first, second, weight).round()]
    views = [list(factors(x, bank.width, bank.depth, bank.rank)) for x in options]
    before = after = 0.0
    for parts in zip(*views, strict=True):
        target = torch.lerp(
            parts[0][0] @ parts[0][1], parts[1][0] @ parts[1][1], weight
        )
        errors = [float((target - b @ a).square().sum()) for b, a in parts]
        before += errors[-1]
        b, a = compress(target, *parts[errors.index(min(errors))])
        after += float((target - b @ a).square().sum())
        parts[0][0].copy_(b)
        parts[0][1].copy_(a)
    bank.merge_errors.append([before, after])
    bank.payload[i] = pack(first.to(torch.int8))
