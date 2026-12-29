"""Matched Qwen4 expert plans. Select with separate prompts and score with causal padding."""

import random

import torch
from torch.nn import functional as F

TRIALS = ("random", "route", "activation", "weighted")


FRONTIER = ("weighted", "joint", *(f"random{n}" for n in range(5)))


def panel(data, frontier=False):
    subjects = data["subjects"]
    keys = sorted(set(subjects))
    if len(keys) != 57 or len(set(data["ids"])) != 2850 or data["shots"] != 0:
        raise ValueError("panel drift")
    by = [[i for i, v in enumerate(subjects) if v == s] for s in keys]
    if any(len(g) != 50 for g in by):
        raise ValueError("unbalanced panel")
    return [g[2 if frontier else 1] for g in by], [g[0] for g in by[::5]]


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


def greedy_joint(residual, deltas, count):
    # At fixed routes replace one expert at a time, including cross terms.
    remaining = set(range(len(deltas)))
    picks = []
    residual = residual.clone()
    curve = [float(residual.square().sum())]
    for _ in range(count):

        def improvement(i):
            rows, d = deltas[i]
            return float((2 * residual[rows] * d - d.square()).sum())

        best = max(sorted(remaining), key=improvement)
        rows, d = deltas[best]
        residual.index_add_(0, rows, -d)
        remaining.remove(best)
        picks.append(best)
        curve.append(float(residual.square().sum()))
    return sorted(picks), curve


def score(inputs, source, base, third, act, joint=None):
    x, ids, weights = inputs

    def apply(pair, e, z):
        gate, up = F.linear(z, pair[0][e]).chunk(2, -1)
        return F.linear(act(gate) * up, pair[1][e]).float()

    scores = []
    residual = torch.zeros_like(x, dtype=torch.float32)
    for e in range(len(base[0])):
        rows, slots = (ids == e).nonzero(as_tuple=True)
        if not len(rows):
            if joint is not None:
                joint.append((rows, residual[:0]))
            scores.append([0.0] * 3)
            continue
        z = x[rows]
        target = apply(source, e, z)
        low = apply(base, e, z)
        high = apply(third, e, z)
        if joint is not None:
            coeff = weights[rows, slots].float()[:, None]
            residual.index_add_(0, rows, (target - low) * coeff)
            joint.append((rows, (high - low) * coeff))
        gain = (target - low).square().sum(-1) - (target - high).square().sum(-1)
        mass = weights[rows, slots].float().square()
        scores.append([float(mass.sum()), float(gain.sum()), float(gain @ mass)])
    return torch.tensor(scores) if joint is None else (torch.tensor(scores), residual)


def projected_gain(residual, deltas, directions):
    """Marginal mixture SSE reduction in a fixed output-head subspace."""
    basis = directions.float()
    basis = F.normalize(basis - basis.mean(0), dim=1)
    r = residual @ basis.T
    gains = []
    for rows, d in deltas:
        delta = d @ basis.T
        gains.append(float((2 * r[rows] * delta - delta.square()).sum()))
    if not all(torch.isfinite(torch.tensor(gains))):
        raise ValueError("invalid projected gain")
    return torch.tensor(gains)


def update(
    layer,
    orig,
    params,
    path,
    layer_id,
    choices,
    run_cal,
    run_trial,
    frontier=False,
    directions=None,
):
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
    deltas = [] if frontier or directions is not None else None
    values = score(
        run_cal(),
        [orig[k] for k in stems],
        base,
        third,
        layer.mlp.experts.act_fn,
        deltas,
    )
    details = {}
    if directions is not None:
        values, residual = values
        count = len(choices)
        options = select(values, count, layer_id)
        plans = {k: options[k] for k in ("random", "weighted")}
        projected = projected_gain(residual, deltas, directions)
        plans["projected"] = sorted(
            projected.argsort(descending=True, stable=True)[:count].tolist()
        )
        details["projected_gain"] = projected.tolist()
    elif frontier:
        values, residual = values
        count = len(choices)
        plans = {"weighted": select(values, count, layer_id)["weighted"]}
        plans["joint"], details["joint_curve"] = greedy_joint(residual, deltas, count)
        for j in range(5):
            plans[f"random{j}"] = sorted(
                random.Random(20261229 + 100 * j + layer_id).sample(range(256), count)
            )
    else:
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
    return {"plans": plans, "scores": values.tolist(), **details}
