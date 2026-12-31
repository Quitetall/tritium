"""Diagnostic with known slot identity and matched pre-return history."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import selective_plasticity as sp
import torch
from learned_memory import Study
from ternary_memory import CAPS

ARMS = ("rms", "both", "shuffle", "two", "three")


def run(root, base, folder, checkpoint, variant):
    seed = 188
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    study = Study(checkpoint, variant)
    digest, bpb = study.checkpoint()
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("checkpoint")
    src = torch.load(base, map_location="cpu", weights_only=True)
    _, _, val, meta = sp.inputs(root)
    train, test = study.data(folder / "data")
    model = sp.Transformer(768, 7, 12)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(768))
    if meta != src["meta"] or sp.evaluate(model, w, val) != bpb:
        raise ValueError("base replay")
    bank = study.bank(768, 7, 2, CAPS[768], "rank", 24, seed)
    rng, rounding = [torch.Generator().manual_seed(seed + i) for i in (800, 900)]
    stream = hashlib.sha256()
    scores = []
    for k in (0, 1, 0, 1):
        bank.activate(k, 128)
        for _ in range(32):
            batch = sp.batch(train[k * 2], rng)
            stream.update(batch.numpy().tobytes())
            loss = sp.loss(model, w + bank.correction(k, True), batch)
            if not torch.isfinite(loss):
                raise ValueError("loss")
            loss.backward()
            bank.step(128, rounding)
        with torch.no_grad():
            scores.append(sp.evaluate(model, w + bank.correction(k), test[k * 2][8:]))
    return {
        "checkpoint": checkpoint,
        "seed": seed,
        "variant": variant,
        "base": digest,
        "stream": stream.hexdigest(),
        "used": bank.used,
        "factors": bank.f,
        "trace": bank.trace,
        "activations": bank.activations,
        "scores": scores,
        "final": mean(scores[-2:]),
        "recovered": bank.moved,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("checkpoint", type=int, choices=[74, 113])
    p.add_argument("variants", nargs="+", choices=ARMS)
    a = p.parse_args()
    for arm in a.variants:
        path = a.folder / "switch" / f"{a.checkpoint}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        print("start", path.name, flush=True)
        d = run(a.root, a.base, a.folder, a.checkpoint, arm)
        with path.open("x") as f:
            json.dump(d, f, allow_nan=False)
        print("done", path.name, d["final"], flush=True)
