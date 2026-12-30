"""Bounded EAT-O controls. The trits and signed residuals remain the only dense state."""

import math

import torch
from consolidation import pack, unpack
from rank_bank import factors
from selective_plasticity import carry
from value_bank import ValueBank, normalize

VARIANTS = ("base", "pair", "norm", "feedback", "gain", "grow", "combined", "bf16")


class ControlBank(ValueBank):
    def __init__(self, width, depth, slots, cap, variant, seed):
        paired = variant == "pair"
        bf = variant == "bf16"
        super().__init__(
            width,
            depth,
            slots,
            cap,
            "bf16" if bf else "rank",
            4 if bf else 20 if slots == 2 and width == 208 else 24,
            seed,
            variant="pair" if paired else "base",
        )
        self.control = variant
        self.learn = variant in ("gain", "combined")
        self.progressive = variant in ("grow", "combined")
        self.gains = torch.ones(slots, 4 * depth) if self.learn else None
        self.age = [0] * slots
        self.stats = []
        self.initial_gradient = None
        self.reserve = 0
        if variant == "rounding":
            self.error = torch.zeros(self.f // 256, 1)
            self.used += self.error.nbytes
        if self.learn:
            self.used += self.gains.nbytes
        if self.used > cap:
            raise ValueError("gain budget")

    def reset(self, k):
        super().reset(k)
        if hasattr(self, "age"):
            self.age[k] = 0
            if self.learn:
                self.gains[k].fill_(1.0)

    def activate(self, k, rate):
        super().activate(k, rate)
        if self.control == "rounding":
            self.error.zero_()

    def active_rank(self, k):
        return min(self.rank, 4 + self.age[k] // 3) if self.progressive else self.rank

    def correction(self, k, train=False):
        if self.kind == "bf16":
            return super().correction(k, train)
        x = unpack(self.payload[k]).flatten().float().requires_grad_(train)
        gain = (
            self.gains[k].detach().clone().requires_grad_(train) if self.learn else None
        )
        if train:
            self.live = x
            self.gain_tensor = gain
        r = self.active_rank(k)
        parts = []
        for i, (b, a) in enumerate(factors(x, self.width, self.depth, self.rank)):
            d = b[:, :r] @ a[:r]
            if self.learn:
                d = d * gain[i]
            parts.append(d.flatten())
        return torch.cat(parts) * (0.5 / math.sqrt(self.width * self.rank))

    def step(self, rate, rng):
        if self.kind == "bf16":
            return super().step(rate, rng)
        k = self.active
        grad = self.live.grad
        if self.initial_gradient is None:
            split = list(factors(grad, self.width, self.depth, self.rank))
            self.initial_gradient = [
                float(torch.cat([t[j].flatten() for t in split]).ne(0).float().mean())
                for j in range(2)
            ]
        if self.control == "norm":
            grad = normalize(grad, self.width, self.depth, self.rank)
        prev = self.live.detach().to(torch.int8).view(-1, 256)
        g = grad.view_as(prev)
        if self.control in ("feedback", "combined"):
            # Use the previous signed carry as an estimate of persistent descent.
            # No second residual accumulator. Cap the extra force at half the raw step.
            error = self.state.float() / 128
            g = g - 0.5 * error.clamp(-rate * g.abs(), rate * g.abs()) / rate
        if self.learn:
            self.gains[k].sub_(self.gain_tensor.grad * 2).clamp_(0.125, 2.0)
        if self.control == "rounding":
            g = g + self.error
            before = prev.float() * 128 + self.state
        new, self.state = carry(prev, g, self.state, 8, rate, rng)
        if self.control == "rounding":
            effective = before - (new.float() * 128 + self.state)
            self.error = (g * rate * 128 - effective).clamp(-1, 1).mean(
                1, keepdim=True
            ) / (128 * rate)
        moves = int((new != prev).sum())
        if self.age[k] in (0, 1, 9, 29, 59, 99):
            self.stats.append(self.diagnostic(k, prev, new, grad))
        self.payload[k] = pack(new)
        self.age[k] += 1
        del self.live, self.gain_tensor
        return moves

    @torch.no_grad()
    def diagnostic(self, k, old, new, grad):
        # For each factor product, measure cancellation between the two
        # first-order contributions to the effective correction.
        linear = total = pair_abs = pair_sum = 0.0
        views = [
            factors(x.flatten().float(), self.width, self.depth, self.rank)
            for x in (old, new, grad)
        ]
        for (b, a), (u, v), (gb, ga) in zip(*views, strict=True):
            p = (u - b) @ a
            q = b @ (v - a)
            linear += float(p.square().sum() + q.square().sum())
            total += float((p + q).square().sum())
            # Opposite signed gradients in neighboring A rows indicate
            # symmetry, not necessarily cancellation in output space.
            pair_sum += float((ga[::2] + ga[1::2]).abs().sum())
            pair_abs += float(ga.abs().sum())
        return {
            "slot": k,
            "age": self.age[k],
            "rank": self.active_rank(k),
            "linear_energy": linear,
            "combined_energy": total,
            "row_sum": pair_sum,
            "row_abs": pair_abs,
            "residual": float(self.state.float().abs().mean()),
        }
