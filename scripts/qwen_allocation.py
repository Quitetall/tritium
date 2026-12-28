"""Matched Qwen4 expert plans. Select with separate prompts and score with causal padding."""

import random

import torch
from torch.nn import functional as F

TRIALS = ("random", "route", "activation", "weighted")


def panel(data):
    subjects = data["subjects"]
    keys = sorted(set(subjects))
    if len(keys) != 57 or len(set(data["ids"])) != 2850 or data["shots"] != 0:
        raise ValueError("panel drift")
    by = [[i for i, v in enumerate(subjects) if v == s] for s in keys]
    if any(len(g) != 50 for g in by):
        raise ValueError("unbalanced panel")
    return [g[1] for g in by], [g[0] for g in by[::5]]


def select(scores, count, layer):
    if not 0 < count <= len(scores) or not torch.isfinite(scores).all():
        raise ValueError("bad scores")
    out = {
        "random": sorted(
            random.Random(20261228 + layer).sample(range(len(scores)), count)
        )
    }
    for i, key in enumerate(TRIALS[1:]):
        out[key] = sorted(
            torch.argsort(scores[:, i], descending=True, stable=True)[:count].tolist()
        )
    return out


def score(inputs, source, base, third, act):
    x, ids, weights = inputs

    def apply(pair, e, z):
        gate, up = F.linear(z, pair[0][e]).chunk(2, -1)
        return F.linear(act(gate) * up, pair[1][e]).float()

    scores = []
    for e in range(len(base[0])):
        rows, slots = (ids == e).nonzero(as_tuple=True)
        if not len(rows):
            scores.append([0.0] * 3)
            continue
        z = x[rows]
        target = apply(source, e, z)
        gain = (target - apply(base, e, z)).square().sum(-1) - (
            target - apply(third, e, z)
        ).square().sum(-1)
        mass = weights[rows, slots].float().square()
        scores.append([float(mass.sum()), float(gain.sum()), float(gain @ mass)])
    return torch.tensor(scores)


def update(layer, orig, params, path, layer_id, choices, run_cal, run_trial):
    from qwen_matched import decode
    from safetensors import safe_open

    stems = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    base = [params[k].data for k in stems]
    third = []
    with safe_open(path, "pt", device="cpu") as f:
        for k, b in zip(stems, base, strict=True):
            key = f"model.language_model.layers.{layer_id}." + k
            d = f.get_tensor(key + ".trits_d2")
            s = f.get_tensor(key + ".scales")
            if d.shape[0] != 3:
                raise ValueError("not P3")
            t = torch.empty_like(b)
            for j in range(0, 256, 4):
                t[j : j + 4] = decode(d[:, j : j + 4], s[:, j : j + 4])
            third.append(t)
    values = score(
        run_cal(), [orig[k] for k in stems], base, third, layer.mlp.experts.act_fn
    )
    plans = select(values, len(choices), layer_id)
    plans["adaptive"] = choices
    backup = [b.clone() for b in base]
    for arm, ids in plans.items():
        for b, t in zip(base, third, strict=True):
            b[ids] = t[ids]
        run_trial(arm)
        # Caller reloads P2 between plans via the saved slices below.
        for b, old in zip(base, backup, strict=True):
            b[ids] = old[ids]
    return {"plans": plans, "scores": values.tolist()}
