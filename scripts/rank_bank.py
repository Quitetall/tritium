"""Fixed-budget packed trit and BF16 adapter banks for byte transformers."""

import math

import torch
from consolidation import pack, unpack
from plasticity_frontier import LoRA
from selective_plasticity import carry

DIMS = ((3, 1), (1, 1), (2, 1), (1, 2))
KINDS = ("rank", "mixed", "sparse", "bf16")


def factor_size(width, depth, rank):
    return 12 * width * depth * rank


def factors(x, width, depth, rank):
    """View a flat factor buffer without proxy or master parameters."""
    pos = 0
    for _ in range(depth):
        for rows, cols in DIMS:
            left = x[pos : pos + rows * width * rank].view(rows * width, rank)
            pos += left.numel()
            right = x[pos : pos + cols * width * rank].view(rank, cols * width)
            pos += right.numel()
            yield left, right
    if pos != x.numel():
        raise ValueError("factor geometry")


def product(x, width, depth, rank):
    return torch.cat(
        [(left @ right).flatten() for left, right in factors(x, width, depth, rank)]
    )


def overhead(slots):
    # Ring of uint16 target counts, float32 centres and policy metadata.
    return 28 * 256 * 2 + slots * 1024 + 512


def layout(width, depth, slots, cap, kind, rank):
    n = 8 * depth * width**2 // 256
    f = 0 if kind == "sparse" else factor_size(width, depth, rank)
    if (
        kind not in KINDS
        or rank < 1
        or not 1 <= slots <= 8
        or (kind != "bf16" and f % 256)
    ):
        raise ValueError("configuration")
    used = overhead(slots)
    if kind == "bf16":
        used += 2 * f * (slots + 2) + depth * 32
    else:
        used += f + slots * f // 4
    cost = 260 + 64 * slots
    blocks = min(n, (cap - used) // cost) if kind in ("sparse", "mixed") else 0
    if used > cap or (blocks < 1 and kind in ("sparse", "mixed")):
        raise ValueError("budget")
    return f, blocks, used + blocks * cost


class Bank:
    def __init__(self, width, depth, slots, cap, kind, rank, seed):
        self.gain = 1.0
        self.sparse_rate = None
        self.width = width
        self.depth = depth
        self.slots = slots
        self.cap = cap
        self.kind = kind
        self.rank = rank
        self.seed = seed
        self.active = None
        self.f, self.blocks, self.used = layout(width, depth, slots, cap, kind, rank)
        self.n = 8 * depth * width**2
        self.allocated = self.used
        self.opt = None
        if kind == "bf16":
            self.adapters = [LoRA(width, depth, rank).bfloat16() for _ in range(slots)]
        else:
            self.payload = torch.empty(
                (slots, (self.f // 256 + self.blocks), 64), dtype=torch.uint8
            )
            self.state = torch.zeros(
                (self.f // 256 + self.blocks, 256), dtype=torch.int8
            )
            self.ids = (
                torch.randperm(
                    self.n // 256, generator=torch.Generator().manual_seed(seed + 1000)
                )[: self.blocks]
                .sort()
                .values.int()
            )
            for k in range(slots):
                self.reset(k)
            if (
                overhead(slots)
                + sum(t.nbytes for t in (self.payload, self.state, self.ids))
                != self.used
            ):
                raise ValueError("layout drift")

    def reset(self, k):
        if self.kind == "bf16":
            self.adapters[k] = LoRA(self.width, self.depth, self.rank).bfloat16()
        else:
            self.payload[k].fill_(85)
            if self.f:
                x = torch.zeros(self.f, dtype=torch.int8)
                rng = torch.Generator().manual_seed(self.seed + 700)
                for _, a in factors(x, self.width, self.depth, self.rank):
                    a.random_(-1, 2, generator=rng)
                self.payload[k, : self.f // 256] = pack(x)

    @torch.no_grad()
    def merge(self, a, b, weight):
        # Blend corresponding parameters in a common initial basis. Approximate,
        # since a product of averaged factors differs from an averaged product.
        if self.kind == "bf16":
            for dst, src in zip(
                self.adapters[a].parameters(),
                self.adapters[b].parameters(),
                strict=True,
            ):
                dst.copy_(torch.lerp(dst.float(), src.float(), weight))
        else:
            left, right = [unpack(self.payload[k]).float() for k in (a, b)]
            self.payload[a] = pack(
                torch.lerp(left, right, weight).round().to(torch.int8)
            )

    def activate(self, k, rate):
        self.active = k
        if self.kind == "bf16":
            self.opt = None
            self.opt = torch.optim.AdamW(
                self.adapters[k].parameters(), lr=rate, weight_decay=0.0
            )
        else:
            self.state.zero_()

    def correction(self, k, train=False):
        if self.kind == "bf16":
            return self.adapters[k]().float()
        trits = unpack(self.payload[k]).flatten().float().requires_grad_(train)
        if train:
            self.live = trits
        if self.f:
            x = product(trits[: self.f], self.width, self.depth, self.rank) * (
                self.gain * 0.5 / math.sqrt(self.width * self.rank)
            )
        else:
            x = torch.zeros(self.n)
        if self.blocks:
            x = (
                x.view(-1, 256)
                .index_add(
                    0,
                    self.ids.long(),
                    trits[self.f :].view(-1, 256) * (0.5 / math.sqrt(self.width)),
                )
                .flatten()
            )
        return x

    def step(self, rate, rng):
        if self.kind == "bf16":
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            actual = (
                overhead(self.slots)
                + sum(p.nbytes for m in self.adapters for p in m.parameters())
                + sum(
                    v.nbytes
                    for s in self.opt.state.values()
                    for v in s.values()
                    if torch.is_tensor(v)
                )
            )
            if actual != self.allocated:
                raise ValueError("BF16 layout")
            return 0
        old = self.live.detach().to(torch.int8).view(-1, 256)
        grad = self.live.grad.view_as(old)
        if self.sparse_rate is not None:
            m = self.f // 256
            low, self.state[:m] = carry(old[:m], grad[:m], self.state[:m], 8, rate, rng)
            high, self.state[m:] = carry(
                old[m:], grad[m:], self.state[m:], 8, self.sparse_rate, rng
            )
            updated = torch.cat((low, high))
        else:
            updated, self.state = carry(old, grad, self.state, 8, rate, rng)
        self.payload[self.active] = pack(updated)
        del self.live
        return int((old != updated).sum())
