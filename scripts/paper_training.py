"""Small CPU transformer ablations. Research implementation of the carry update."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

D = 32
CONTEXT = 32
ARMS = (
    "sgd",
    "ste",
    "ema",
    "eat4",
    "eat8",
    "eat16",
    "eat32",
    "bounded32",
    "ema-sign",
    "p2",
    "grow",
    "random-grow",
)


def pack(x, bits):
    if bits == 4:
        u = x.to(torch.uint8).flatten() & 15
        return u[::2] | (u[1::2] << 4)
    return x.to({8: torch.int8, 16: torch.int16, 32: torch.int32}[bits])


def unpack(x, bits):
    if bits != 4:
        return x.to(torch.int64)
    u = torch.stack([x & 15, x >> 4], dim=1).flatten().long()
    return (u ^ 8) - 8


def carry(w, g, state, bits, lr, rng, bounded=False):
    # Public 32-bit control uses Q16. Small states use unbiased stochastic
    # rounding, with one trit of carry in either direction at saturation.
    scale = 65536 if bits == 32 and not bounded else 1 << (bits - 1)
    bound = (1 << 31) - 1 if bits == 32 and not bounded else 2 * scale - 1
    step = g.double() * float(torch.tensor(lr)) * scale
    if bits != 32 or bounded:
        step += torch.rand(step.shape, generator=rng, dtype=torch.float64)
    latent = (w.long() * scale + unpack(state, bits) - step.floor().long()).clamp(
        -bound, bound
    )
    t = latent.sign() * (latent.abs() >= scale // 2)
    return t.to(torch.int8), pack(latent - t * scale, bits)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, D)
        self.pos = nn.Parameter(torch.randn(CONTEXT, D) * 0.1)
        self.out = nn.Linear(D, 256)
        self.norm = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)
        self.end = nn.LayerNorm(D)

    def forward(self, x, w):
        a, b, c, d = w.split([3 * D * D, D * D, 2 * D * D, 2 * D * D])
        x = self.embed(x) + self.pos[: x.shape[1]]
        q, k, v = F.linear(self.norm(x), a.view(3 * D, D)).chunk(3, dim=-1)
        x = x + F.linear(
            F.scaled_dot_product_attention(
                q[:, None], k[:, None], v[:, None], is_causal=True
            )[:, 0],
            b.view(D, D),
        )
        z = F.gelu(F.linear(self.norm2(x), c.view(2 * D, D)))
        return self.out(self.end(x + F.linear(z, d.view(D, 2 * D))))


def loss(model, w, batches):
    return F.cross_entropy(
        model(batches[:, :-1], w).flatten(0, 1), batches[:, 1:].flatten()
    )


def run(
    arm,
    seed,
    train,
    test,
    steps,
    *,
    factory=Block,
    width=D,
    depth=1,
    context=CONTEXT,
    batch=16,
    projection_lr=16.0,
):
    torch.manual_seed(seed)
    model = factory()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)
    schedule = torch.Generator().manual_seed(12345 + seed)
    rng = torch.Generator().manual_seed(98765 + seed)
    n = 8 * width * width * depth
    bits = int(arm[3:]) if arm.startswith("eat") else 32
    w = torch.randint(-1, 2, (n,), dtype=torch.int8)
    frozen = arm in ("frozen32", "frozen8", "frozen-ste", "frozen-sgd")
    second_bits = 8 if arm == "frozen8" else 32
    state = torch.empty(0) if frozen else pack(torch.zeros_like(w), bits)
    if arm == "ste":
        state = w.float()
    if arm in ("ema", "ema-sign"):
        state = torch.zeros(n)
    if arm in ("sgd", "sgd-wide", "sgd-fast"):
        w = w.float()
        state = torch.empty(0)
    extra = torch.empty(0, dtype=torch.int8)
    second = torch.empty(0, dtype=torch.int32)
    moves = rev = aux_moves = 0
    last = torch.zeros(n, dtype=torch.int8)
    mult = 1 / math.sqrt(width)
    lr = projection_lr

    def weights():
        return (w.float() + (extra.float() * 0.5 if extra.numel() else 0.0)) * mult

    @torch.no_grad()
    def eval_bpb():
        chunks = test[: len(test) // (context + 1) * (context + 1)].view(
            -1, context + 1
        )
        return (
            sum(float(loss(model, weights(), b)) * len(b) for b in chunks.split(32))
            / len(chunks)
            / math.log(2)
        )

    initial = eval_bpb()
    curve = []
    first_base_move = None
    start = time.monotonic()
    for i in range(steps):
        if ((arm in ("p2", "p2-16x") or frozen) and i == 0) or (
            arm in ("grow", "random-grow", "grow4x", "grow16x") and i == steps // 2
        ):
            extra = torch.zeros(n, dtype=torch.int8)
            if arm == "random-grow":
                extra.random_(-1, 2, generator=rng)
            if arm == "frozen-ste":
                second = torch.zeros(n)
            elif arm == "frozen-sgd":
                extra = extra.float()
            else:
                second = pack(torch.zeros_like(extra), second_bits)
        starts = torch.randint(len(train) - context, (batch,), generator=schedule)
        data = train[starts[:, None] + torch.arange(context + 1)]
        opt.zero_grad(set_to_none=True)
        active = weights().requires_grad_()
        value = loss(model, active, data)
        value.backward()
        opt.step()
        g = active.grad * mult
        old = w
        if arm in ("sgd", "sgd-wide", "sgd-fast"):
            bound = 1.0 if arm == "sgd" else 1.5
            w = (w - lr * (5 if arm == "sgd-fast" else 1) * g).clamp(-bound, bound)
        elif arm == "ste":
            state -= lr * g
            w = state.round().clamp(-1, 1).to(torch.int8)
        elif arm in ("ema", "ema-sign"):
            # Ternary directional threshold control, not the binary Bop algorithm.
            state.lerp_(g, 0.1)
            hit = state.abs() > 0.0005
            if arm == "ema-sign":
                hit &= (w == 0) | (w.sign() == state.sign())
            w = (w - hit * state.sign()).clamp(-1, 1).to(torch.int8)
            if arm == "ema":
                state.masked_fill_(hit, 0)
        else:
            if not frozen:
                w, state = carry(w, g, state, bits, lr, rng, bounded=arm == "bounded32")
            if extra.numel():
                prev = extra
                multiplier = {"grow4x": 4, "grow16x": 16, "p2-16x": 16}.get(arm, 1)
                if arm == "frozen-ste":
                    second -= lr * 16 * g * 0.5
                    extra = second.round().clamp(-1, 1).to(torch.int8)
                elif arm == "frozen-sgd":
                    extra = (extra - lr * 16 * g * 0.5).clamp(-1, 1)
                else:
                    extra, second = carry(
                        extra,
                        g * 0.5,
                        second,
                        second_bits,
                        lr * (16 if frozen else multiplier),
                        rng,
                    )
                aux_moves += int((prev != extra).sum())
        if not arm.startswith("sgd"):
            delta = (w - old).sign()
            moved = int((delta != 0).sum())
            moves += moved
            if moved and first_base_move is None:
                first_base_move = i + 1
            rev += int((delta * last < 0).sum())
            last = torch.where(delta != 0, delta, last)
        if i + 1 in (steps // 2, steps):
            curve.append(eval_bpb())
    return {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "context": context,
        "lr": lr,
        "initial": initial,
        "bpb": curve,
        "moves": moves,
        "first_base_move": first_base_move,
        "reversals": rev,
        "extra_moves": aux_moves,
        "projection_params": n,
        "other_params": sum(p.numel() for p in model.parameters()),
        "projection_state_bytes": state.nbytes + second.nbytes,
        "projection_model_bytes": w.nbytes + extra.nbytes,
        "shared_adam_bytes": sum(
            t.nbytes
            for s in opt.state.values()
            for t in s.values()
            if torch.is_tensor(t)
        ),
        "seconds": time.monotonic() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--replicate",
        action="store_true",
        help="new seeds from 6 and matched two-plane control",
    )
    group.add_argument(
        "--growth",
        action="store_true",
        help="repeat matched growth with larger second-plane steps",
    )
    group.add_argument(
        "--range-check",
        action="store_true",
        help="match two-plane output range and continuous step on seeds 6-10",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = [p.read_bytes() for p in (args.train, args.test)]
    if (
        min(map(len, data)) <= CONTEXT
        or data[0] == data[1]
        or args.steps < 2
        or args.seeds < 1
    ):
        parser.error("invalid training inputs")
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "sha256": [hashlib.sha256(d).hexdigest() for d in data],
                "lengths": list(map(len, data)),
            }
        ),
        flush=True,
    )
    train, test = [torch.tensor(list(d), dtype=torch.long) for d in data]
    arms = ("grow", "grow4x", "grow16x") if args.growth else ARMS
    first = 1
    if args.replicate:
        first = 6
        arms = ("sgd", "ste", "eat8", "eat32", "p2-16x", "grow", "grow16x")
    if args.range_check:
        first = 6
        arms = ("sgd-wide", "sgd-fast", "p2-16x")
    for seed in range(first, first + args.seeds):
        for arm in arms:
            print(
                json.dumps(run(arm, seed, train, test, args.steps), allow_nan=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
