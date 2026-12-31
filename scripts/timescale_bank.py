"""Two-slot EAT-O variants. Only the inactive buffer is compressed."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from consolidation import pack, unpack
from rank_study import data
from scale_probe import ProbeBank
from ternary_memory import BASES, CAPS

LEVELS = (0, 1, 3, 7, 15, 31, 63, 127)


def encode(x):
    # Sign plus nearest logarithmic magnitude. Resolve ties toward zero.
    flat = x.flatten().short()
    indices = torch.bucketize(
        flat.abs(), torch.tensor([0, 2, 5, 11, 23, 47, 95], dtype=torch.int16)
    ).byte()
    codes = indices | ((flat < 0).byte() << 3)
    return codes[::2] | (codes[1::2] << 4)


def decode(buf):
    code = torch.stack([buf & 15, buf >> 4], dim=1).flatten()
    mag = torch.tensor(LEVELS, dtype=torch.int8)[(code & 7).long()]
    return torch.where(code < 8, mag, -mag)


def project(trits, state, h):
    # 0 has strict boundaries at ±H; ±1 includes its inner boundary.
    lo = torch.where(trits == 1, -h, torch.where(trits == 0, 1 - h, 1 - 2 * h))
    hi = torch.where(trits == -1, h, torch.where(trits == 0, h - 1, 2 * h - 1))
    return state.clamp(lo, hi).to(torch.int8)


def adaptive_step(old, g, residual, h, rate, rng):
    step = g.double() * float(torch.tensor(rate)) * 128
    step += torch.rand(step.shape, dtype=torch.float64, generator=rng)
    z = (old.long() * (2 * h) + residual - step.floor().long()).clamp(
        1 - 4 * h, 4 * h - 1
    )
    trits = z.sign() * (z.abs() >= h)
    return trits.to(torch.int8), (z - trits * (2 * h)).to(torch.int8)


class EvidenceBank(ProbeBank):
    def __init__(self, *args, arm):
        if arm not in (
            "layer",
            "threshold",
            "packed",
            "decay",
            "joint",
            "packed_decay",
        ):
            raise ValueError("variant")
        super().__init__(*args, preserve=True)
        if self.kind != "rank" or self.slots != 2:
            raise ValueError("expected two rank slots")
        self.equalize = arm in ("layer", "joint")
        self.adaptive = arm in ("threshold", "joint")
        self.decay = arm in ("decay", "packed_decay", "joint")
        self.saved = None
        self.inactive = None
        if arm in ("packed", "packed_decay", "joint"):
            self.saved = torch.zeros(self.f // 2, dtype=torch.uint8)
            self.used += self.saved.nbytes + 2
        if self.adaptive:
            self.thresholds = torch.full((2, self.depth, 1), 64, dtype=torch.uint8)
            self.used += self.thresholds.nbytes
        if self.used > self.cap:
            raise ValueError("state budget")

    def bounds(self, k):
        if self.adaptive:
            return self.thresholds[k].int()
        return torch.full((self.depth, 1), 64, dtype=torch.int32)

    def archive(self):
        self.saved.copy_(encode(self.state))

    def recover(self):
        return decode(self.saved)

    def rescale(self, grad, h, prior):
        return torch.div(
            self.state.view_as(grad).int() * h, prior, rounding_mode="trunc"
        )

    def activate(self, k, rate):
        prev = self.active
        new = k in self.replaced
        restored = None
        if new and self.adaptive:
            self.thresholds[k].fill_(64)
        if prev is not None and prev != k and self.saved is not None:
            if not new and self.inactive == k:
                recovered = self.recover().view(self.depth, -1)
                trits = unpack(self.payload[k]).view_as(recovered)
                restored = project(trits, recovered, self.bounds(k))
            self.archive()
            self.inactive = prev
        super().activate(k, rate)
        a = self.activations[-1]
        a["restored"] = restored is not None
        if restored is not None:
            self.state.copy_(restored.view_as(self.state))
        elif not a["keep"] and self.adaptive:
            self.thresholds[k].fill_(64)
        a["before_decay"] = int(self.state.long().abs().sum())
        if self.decay and (a["keep"] or a["restored"]):
            x = self.state.view(self.depth, -1)
            x.copy_(
                torch.where(
                    2 * x.int().abs() < self.bounds(k),
                    torch.div(x, 2, rounding_mode="trunc"),
                    x,
                )
            )
        a["after_decay"] = int(self.state.long().abs().sum())

    def step(self, rate, rng):
        grad = self.live.grad.view(self.depth, -1)
        rms = grad.square().mean(dim=1, keepdim=True).sqrt()
        scale = torch.ones_like(rms)
        if self.equalize:
            scale = (
                (rms.square().mean().sqrt() / rms.clamp_min(1e-12))
                .sqrt()
                .clamp(0.5, 2.0)
            )
            grad.mul_(scale)
        if self.adaptive:
            h = (64 * (rms / 3e-5).sqrt()).round().clamp(40, 64).int()
            prior = self.bounds(self.active)
            old = self.live.detach().to(torch.int8).view_as(grad)
            residual = self.rescale(grad, h, prior)
            residual = project(old, residual, h)
            new, state = adaptive_step(old, grad, residual, h, rate, rng)
            self.thresholds[self.active].copy_(h)
            self.state.copy_(state.view_as(self.state))
            self.payload[self.active].copy_(pack(new))
            moves = int((new != old).sum())
            del self.live
            mag = state.float().abs()
            ticks = grad.abs() * (128 * rate)
            self.trace.append(
                {
                    "moves": moves,
                    "rate": rate,
                    "rms": float(grad.square().mean().sqrt()),
                    "ticks": float(ticks.mean()),
                    "below": float((ticks < 1).float().mean()),
                    "zero": float((grad == 0).float().mean()),
                    "abs_state": float(mag.mean()),
                    "near": float((mag >= 0.75 * h).float().mean()),
                }
            )
        else:
            moves = super().step(rate, rng)
        self.trace[-1].update(
            raw_rms=rms.flatten().tolist(),
            scale=scale.flatten().tolist(),
            threshold=self.bounds(self.active).flatten().tolist(),
        )
        return moves


def stress(root, base, folder, seed, arm):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    digest, bpb, depth, heads = BASES[768]
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("base")
    src = torch.load(base, map_location="cpu", weights_only=True)
    train, test, meta, val = data(root, folder, 3, False)
    model = sp.Transformer(768, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(768))
    if meta != src["meta"] or sp.evaluate(model, w, val) != bpb:
        raise ValueError("base replay")
    args = (768, depth, 2, CAPS[768], "rank", 24, seed)
    bank = (
        ProbeBank(*args, preserve=True)
        if arm == "reset"
        else EvidenceBank(*args, arm=arm)
    )
    rng, rounding = [torch.Generator().manual_seed(seed + i) for i in (800, 900)]
    stream = hashlib.sha256()
    scores = []
    for k in (0, 1, 0, 1):
        bank.activate(k, 128)
        for _ in range(32):
            batch = sp.batch(train[k + 1], rng)
            stream.update(batch.numpy().tobytes())
            loss = sp.loss(model, w + bank.correction(k, True), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            loss.backward()
            bank.step(128, rounding)
        with torch.no_grad():
            scores.append(
                sp.evaluate(model, w + bank.correction(k), test[k + 1][912:976])
            )
    return {
        "seed": seed,
        "variant": arm,
        "base": digest,
        "stream": stream.hexdigest(),
        "used": bank.used,
        "factors": bank.f,
        "trace": bank.trace,
        "activations": bank.activations,
        "scores": scores,
        "final": sum(scores[-2:]) / 2,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("seed", type=int, choices=[184, 185])
    p.add_argument("arm", choices=["reset", "packed", "packed_decay"])
    a = p.parse_args()
    path = a.folder / "runs" / f"{a.seed}-{a.arm}.json"
    if path.exists():
        raise FileExistsError(path)
    print("start", path.name, flush=True)
    d = stress(a.root, a.base, a.folder / "data", a.seed, a.arm)
    with path.open("x") as f:
        json.dump(d, f, allow_nan=False)
    print("done", path.name, d["final"], flush=True)
