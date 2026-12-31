"""Does the association between a residual and its parameter matter?"""

import argparse
import hashlib
import json
from pathlib import Path

import selective_plasticity as sp
import torch
from control_study import ALT
from fair_reuse import run
from learned_bank import Memory, PersistentAdam
from learned_data import select
from scale_probe import ProbeBank
from scale_repeat import AdamProbe
from ternary_memory import BASES

VARIANTS = (
    "both",
    "bf6",
    "eat",
    "bf4",
    "moments",
    "packed",
    "rms",
    "shuffle",
    "two",
    "three",
    "truncate",
    "stochastic",
)
NAMES = {"bf6": "bf6", "bf4": "bf4", "moments": "bf4"}


def hist(x):
    return torch.bincount(x[:, :64].flatten(), minlength=256).float() / 512


class Study:
    width = 768
    start = 0
    mode = "transfer"

    def __init__(self, base, variant):
        self.base = base
        self.variant = variant
        self.predictor = torch.zeros(2, 256)
        self.samples = [0, 0]
        self.audit = []
        self.experiment = self

    def checkpoint(self):
        return BASES[768][:2] if self.base == 74 else (ALT, 2.896652371044136)

    def data(self, folder):
        train, test = select(folder)
        self.hashes = [hashlib.sha256(z.numpy().tobytes()).hexdigest() for z in test]
        return train, test

    def bank(self, *args):
        if self.variant == "moments":
            return PersistentAdam(*args)
        if self.variant in ("bf4", "bf6", "eat"):
            return (AdamProbe if self.variant != "eat" else ProbeBank)(
                *args, preserve=True
            )
        return Memory(*args, variant=self.variant)

    def attach(self, bank):
        bank.used += self.predictor.nbytes
        if bank.used > bank.cap:
            raise ValueError("predictor budget")

    def observe(self, x, scores, visits):
        h = hist(x)
        for i, n in enumerate(visits):
            if n:
                y = scores[-1] - scores[i]
                err = y - float(self.predictor[i] @ h)
                self.predictor[i].add_(h, alpha=0.25 * err / float(h @ h))
                self.samples[i] += 1

    def event(self, e):
        if e["action"] in ("evict", "allocate"):
            self.predictor[e["slot"]].zero_()
            self.samples[e["slot"]] = 0

    @torch.no_grad()
    def report(self, model, w, bank, router, ctx, targets):
        reads = []
        choices = [-1] + [k for k, n in enumerate(router.visits) if n]
        for x, z in zip(ctx, targets, strict=True):
            h = hist(x)
            predicted = [
                0.0 if k < 0 else float(self.predictor[k] @ h) for k in choices
            ]
            learned = choices[max(range(len(choices)), key=predicted.__getitem__)]
            nearest = router.nearest(h)[1]
            losses = [
                float(sp.loss(model, w if k < 0 else w + bank.correction(k), x))
                for k in choices
            ]
            direct = choices[min(range(len(choices)), key=losses.__getitem__)]
            bpb = sp.evaluate(
                model, w if learned < 0 else w + bank.correction(learned), z
            )
            reads.append(
                {
                    "choices": choices,
                    "predicted": predicted,
                    "losses": losses,
                    "learned": learned,
                    "direct": direct,
                    "nearest": nearest,
                    "bpb": bpb,
                }
            )
        return {
            "variant": self.variant,
            "checkpoint": self.base,
            "windows": self.hashes,
            "samples": self.samples,
            "reads": reads,
            "recovered": getattr(bank, "moved", []),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("checkpoint", choices=[74, 113], type=int)
    p.add_argument("seed", type=int, choices=[186, 187])
    p.add_argument("variants", nargs="+", choices=VARIANTS)
    a = p.parse_args()
    for variant in a.variants:
        dest = a.folder / "runs" / f"{a.checkpoint}-{a.seed}-{variant}.json"
        if dest.exists():
            raise FileExistsError(dest)
        name = NAMES.get(variant, "eat24")
        print("start", dest.name, flush=True)
        d = run(
            a.root,
            a.base,
            a.folder / "data",
            a.seed,
            name,
            0.003 if name.startswith("bf") else 128,
            "continuous",
            study=Study(a.checkpoint, variant),
        )
        with dest.open("x") as f:
            json.dump(d, f, allow_nan=False)
        print("done", dest.name, d["final"], flush=True)
