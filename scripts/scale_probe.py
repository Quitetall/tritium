"""Measure trit transitions and evidence discarded at controller activations."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import selective_plasticity as sp
import torch
from fair_reuse import run
from rank_bank import Bank
from rank_study import data
from ternary_memory import BASES, CAPS


class ProbeBank(Bank):
    def __init__(self, *args, preserve=False):
        self.preserve = preserve
        self.trace = []
        self.activations = []
        self.replaced = set()
        super().__init__(*args)

    def reset(self, k):
        super().reset(k)
        self.replaced.add(k)

    def activate(self, k, rate):
        keep = self.preserve and self.active == k and k not in self.replaced
        self.activations.append(
            {
                "step": len(self.trace),
                "slot": k,
                "previous": self.active,
                "new": k in self.replaced,
                "keep": keep,
                "discarded": 0 if keep else int(self.state.long().abs().sum()),
            }
        )
        self.replaced.discard(k)
        if not keep:
            super().activate(k, rate)

    def step(self, rate, rng):
        grad = self.live.grad
        ticks = grad.abs() * (128 * rate)
        row = {
            "rate": rate,
            "rms": float(grad.square().mean().sqrt()),
            "ticks": float(ticks.mean()),
            "below": float((ticks < 1).float().mean()),
            "zero": float((grad == 0).float().mean()),
        }
        moves = super().step(rate, rng)
        residual = self.state.float().abs()
        row.update(
            moves=moves,
            abs_state=float(residual.mean()),
            near=float((residual >= 48).float().mean()),
        )
        self.trace.append(row)
        return moves


@dataclass(frozen=True)
class Study:
    start = 256
    width: int
    rank: int = 24
    rate: int = 128
    mode: str = "transfer"
    policy: str = "continuous"
    preserve: bool = False

    def bank(self, *args):
        return ProbeBank(*args, preserve=self.preserve)


ARMS = {
    "base": Study(768),
    "keep": Study(768, preserve=True),
    "fixed": Study(768, policy="fixed"),
    "boost": Study(768, rate=512),
    "small": Study(208),
    "rank20": Study(208, 20),
    "long": Study(208, 20, mode="memory"),
}


def assay(root, base, folder, seed, width, rate, period):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    digest, bpb, depth, heads = BASES[width]
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("base")
    src = torch.load(base, map_location="cpu", weights_only=True)
    train, test, meta, val = data(root, folder, 2, False)
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(width))
    if meta != src["meta"] or sp.evaluate(model, w, val) != bpb:
        raise ValueError("base replay")
    bank = ProbeBank(width, depth, 2, CAPS[width], "rank", 24, seed)
    rng, rounding = [torch.Generator().manual_seed(seed + i) for i in (800, 900)]
    stream = hashlib.sha256()
    targets = test[1][512:576]
    scores = [sp.evaluate(model, w, targets)]
    norms = []
    for i in range(128):
        if i == 0 or (period and i % period == 0):
            bank.activate(0, rate)
        batch = sp.batch(train[1], rng)
        stream.update(batch.numpy().tobytes())
        loss = sp.loss(model, w + bank.correction(0, True), batch)
        if not torch.isfinite(loss):
            raise ValueError("loss")
        loss.backward()
        bank.step(rate, rounding)
        if (i + 1) % 32 == 0:
            with torch.no_grad():
                delta = bank.correction(0)
                norms.append(float(delta.norm() / w.norm()))
                scores.append(sp.evaluate(model, w + delta, targets))
    return {
        "seed": seed,
        "width": width,
        "rate": rate,
        "period": period,
        "base": digest,
        "used": bank.used,
        "factors": bank.f,
        "stream": stream.hexdigest(),
        "trace": bank.trace,
        "activations": bank.activations,
        "scores": scores,
        "norms": norms,
        "final": scores[-1],
    }


def grid(width):
    return [(128, 32), (128, 0), (512, 32)] + (
        [(32, 32)] if width == 208 else [(256, 32), (1024, 32), (512, 0)]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("seed", type=int, choices=range(173, 177))
    p.add_argument("arms", nargs="+", choices=[*ARMS, "208", "768"])
    a = p.parse_args()
    for label in a.arms:
        for rate, period in grid(int(label)) if label.isdigit() else [(0, 0)]:
            if (a.seed >= 175) != label.isdigit():
                p.error("seed and panel mismatch")
            name = f"{a.seed}-{label}" + (f"-{rate}-{period}" if rate else "")
            dest = a.folder / "runs" / (name + ".json")
            if dest.exists():
                raise FileExistsError(dest)
            print("start", name, flush=True)
            if rate:
                d = assay(
                    a.root, a.base, a.folder / "data", a.seed, int(label), rate, period
                )
            else:
                st = ARMS[label]
                d = run(
                    a.root,
                    a.base,
                    a.folder / "data",
                    a.seed,
                    "eat" + str(st.rank),
                    st.rate,
                    st.policy,
                    study=st,
                )
            with dest.open("x") as f:
                json.dump(d, f, allow_nan=False)
            print("done", name, d["final"], flush=True)
