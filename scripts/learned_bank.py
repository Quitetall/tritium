"""Inactive carry controls and a persistent-moment AdamW comparator."""

import torch
from rank_bank import Bank, overhead
from scale_repeat import AdamProbe
from timescale_bank import EvidenceBank

CODEBOOKS = {2: [0, 15], 3: [0, 3, 15, 63]}


def compress(x, bits):
    levels = torch.tensor(CODEBOOKS[bits])
    boundaries = (levels[:-1] + levels[1:]) // 2
    mag = torch.bucketize(x.flatten().int().abs(), boundaries)
    code = mag | ((x.flatten() < 0).long() << (bits - 1))
    shifts = torch.arange(bits)
    return (
        (((code[:, None] >> shifts) & 1).view(-1, 8) << torch.arange(8)).sum(1).byte()
    )


def expand(buf, bits):
    binary = ((buf[:, None] >> torch.arange(8)) & 1).view(-1, bits)
    code = (binary << torch.arange(bits)).sum(1)
    mag = torch.tensor(CODEBOOKS[bits], dtype=torch.int8)[code % (1 << (bits - 1))]
    return torch.where(code < (1 << (bits - 1)), mag, -mag)


class Memory(EvidenceBank):
    def __init__(self, *args, variant):
        self.variant = variant
        base = {"rms": "layer", "truncate": "threshold", "stochastic": "threshold"}.get(
            variant, "packed"
        )
        super().__init__(*args, arm=base)
        self.equalize = variant in ("rms", "both", "shuffle", "two", "three")
        self.bits = {"two": 2, "three": 3}.get(variant, 4)
        if self.bits != 4:
            self.used -= self.saved.nbytes
            self.saved = torch.zeros(self.f * self.bits // 8, dtype=torch.uint8)
            self.used += self.saved.nbytes
        if variant == "stochastic":
            self.random = torch.Generator().manual_seed(self.seed + 1200)
            self.used += len(self.random.get_state())
        self.moved = []

    def archive(self):
        if self.bits == 4:
            super().archive()
        else:
            self.saved.copy_(compress(self.state, self.bits))

    def recover(self):
        x = super().recover() if self.bits == 4 else expand(self.saved, self.bits)
        if self.variant == "shuffle":
            gen = torch.Generator().manual_seed(self.seed + 1500)
            x = x.view(self.depth, -1)
            x = torch.stack(
                [row[torch.randperm(row.numel(), generator=gen)] for row in x]
            ).flatten()
        self.moved.append(int(x.long().abs().sum()))
        return x

    def rescale(self, grad, h, prior):
        if self.variant != "stochastic":
            return super().rescale(grad, h, prior)
        numer = self.state.view_as(grad).int() * h
        lower = numer // prior
        return lower + (
            torch.rand(grad.shape, generator=self.random) < (numer % prior) / prior
        )


class PersistentAdam(AdamProbe):
    def __init__(self, *args):
        super().__init__(*args, preserve=True)
        self.opts = [None, None]
        self.used += 4 * self.f + self.depth * 32
        if self.used > self.cap:
            raise ValueError("Adam state budget")

    def reset(self, k):
        super().reset(k)
        self.opts[k] = None
        if k == self.active:
            self.opt = None

    def activate(self, k, rate):
        keep = self.opts[k] is not None
        self.activations.append(
            {
                "step": len(self.trace),
                "slot": k,
                "previous": self.active,
                "keep": keep,
                "restored": keep and k != self.active,
            }
        )
        if not keep:
            Bank.activate(self, k, rate)
            self.opts[k] = self.opt
        self.opt = self.opts[k]
        self.active = k

    def step(self, rate, rng):
        super().step(rate, rng)
        actual = overhead(2) + sum(
            p.nbytes for m in self.adapters for p in m.parameters()
        )
        actual += sum(
            v.nbytes
            for opt in self.opts
            if opt
            for s in opt.state.values()
            for v in s.values()
            if torch.is_tensor(v)
        )
        if actual > self.used:
            raise ValueError("Adam state drift")
        return 0
