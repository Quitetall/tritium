"""Matched learning-rate and plasticity schedules on frozen ternary checkpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from plasticity_frontier import LoRA, windows

BLOCK = 256
PERIOD = 25
SHAPES = ("linear", "cosine", "exp", "step")
ARMS = (
    "flat",
    "mask",
    "lr",
    "both",
    "low",
    "high",
    "attention",
    "ffn",
    "first",
    "last",
    "closed",
    "reopen",
    "random",
    "restart",
    "bf16",
    "packed",
    "trigger",
    "timed",
    "opposite",
    "mix",
    "mixffn",
)


def schedule(shape, n, periods):
    if shape not in SHAPES or periods < 2:
        raise ValueError("invalid schedule")

    def fraction(t):
        if shape == "linear":
            return 1 - 0.94 * t
        if shape == "cosine":
            return 0.53 + 0.47 * math.cos(t * math.pi)
        if shape == "exp":
            return 0.06**t
        return 1 if t < 0.5 else 0.06

    return [max(1, round(n * fraction(j / (periods - 1)))) for j in range(periods)]


def family_order(order, width, depth, arm):
    # Assign blocks crossing a matrix boundary by their centre.
    center = order * BLOCK + BLOCK // 2
    layer = center // (8 * width**2)
    attention = (center % (8 * width**2)) < 4 * width**2
    priority = {
        "first": layer,
        "last": depth - 1 - layer,
        "attention": (~attention).long(),
        "ffn": attention.long(),
    }[arm]
    return order[priority.argsort(stable=True)]


def shrink(ids, state, count, arm):
    # Low absolute evidence is already close to its discrete centre.
    value = state.float().abs().mean(1)
    rank = value.argsort(descending=arm == "low", stable=True)
    return ids[rank[:count]].sort().values


def choose_open(ids, grad, count, random, rng):
    """Keep incumbents. Newly opened coordinates start with cleared residuals."""
    avail = torch.ones(len(grad), dtype=torch.bool)
    avail[ids] = False
    candidates = avail.nonzero().flatten()
    priority = (
        torch.randperm(len(candidates), generator=rng)
        if random
        else grad.square().mean(1)[candidates].argsort(descending=True, stable=True)
    )
    return torch.cat((ids, candidates[priority[: count - len(ids)]])).sort().values


def pack(trits):
    x = (trits + 1).to(torch.uint8).reshape(-1, 4)
    return (x[:, 0] | (x[:, 1] << 2) | (x[:, 2] << 4) | (x[:, 3] << 6)).view(-1, 64)


def unpack(raw):
    return (
        ((raw.flatten()[:, None] >> torch.arange(0, 8, 2, dtype=torch.uint8)) & 3).to(
            torch.int8
        )
        - 1
    ).view(-1, BLOCK)


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, text, wiki, meta = sp.inputs(a.root)
    src = torch.load(a.base, map_location="cpu", weights_only=True)
    w = src["trits"]
    width = src["model"]["pos"].shape[1]
    depth, heads = {208: (3, 4), 768: (7, 12)}[width]
    if (
        src["meta"] != meta
        or w.shape != (depth * 8 * width**2,)
        or w.dtype != torch.int8
        or w.min() < -1
        or w.max() > 1
    ):
        raise ValueError("base identity")
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    scale = 1 / math.sqrt(width)
    base = w.float() * scale
    digest = hashlib.sha256(a.base.read_bytes()).hexdigest()
    expected = src["bpb"]
    if a.serial:
        ref = json.loads(a.serial.read_bytes())
        if ref["base"] != digest or ref["original"] != expected or ref["threads"] != 1:
            raise ValueError("wrong reference")
        expected = ref["serial"]
    start = sp.evaluate(model, base, wiki)
    if start != expected:
        raise ValueError(("replay", start, expected))
    if a.pilot:
        cut = len(text) * 9 // 10
        wiki = windows(text[cut:], 256)
        text = text[:cut]
    stages = [text]
    tests = [wiki]
    if a.domain:

        def load(name):
            return torch.frombuffer(
                bytearray((a.domain / name).read_bytes()), dtype=torch.uint8
            ).long()

        stages.extend([load("train"), text])
        tests.append(windows(load("eval"), 1024))
    n = w.numel() // BLOCK
    rng, rounding, mask = [
        torch.Generator().manual_seed(a.seed + i) for i in (800, 900, 1000)
    ]
    order = torch.randperm(n, generator=mask)
    if a.arm == "mixffn":
        order = family_order(order, width, depth, "ffn")
    if a.arm in ("first", "last", "attention", "ffn"):
        order = family_order(order, width, depth, a.arm)
    plan = schedule(a.shape, n, a.steps // PERIOD)
    ids = torch.empty(0, dtype=torch.long)
    state = torch.empty((0, BLOCK), dtype=torch.int8)
    lora = a.arm == "bf16"
    packed = a.arm == "packed"
    if lora:
        adapter = LoRA(width, depth, 8).bfloat16()
        opt = torch.optim.AdamW(adapter.parameters(), lr=a.rate, weight_decay=0.0)
    else:
        correction = (
            torch.full((n, 64), 85, dtype=torch.uint8)
            if packed
            else torch.zeros_like(w).view(-1, BLOCK)
        )

    def effective():
        if lora:
            return base + adapter().float()
        trits = unpack(correction) if packed else correction
        return (w.float() + 0.5 * trits.flatten()) * scale

    @torch.no_grad()
    def evaluate():
        return [sp.evaluate(model, effective(), x) for x in tests]

    counts = []
    rates = []
    storage = []
    opened = []
    flips = 0
    curve = [evaluate()]
    ema = None
    events = []
    since = 6
    trigger_order = order
    ratios = []
    for stage, stream in enumerate(stages):
        for i in range(a.steps):
            j = i // PERIOD
            count = plan[j]
            rate = a.rate * count / n if a.arm in ("lr", "both") or a.decay else a.rate
            if a.arm in ("mix", "mixffn"):
                original = count
                count = round(math.sqrt(n * count))
                rate = a.rate * original / count
            if lora:
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = rate
            active = effective().requires_grad_()
            loss = sp.loss(model, active, sp.batch(stream, rng))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            if a.arm in ("trigger", "timed", "opposite"):
                value = float(loss.detach())
                ratio = value / ema if ema is not None else 1.0
                ema = value if ema is None else 0.95 * ema + 0.05 * value
            loss.backward()
            if lora:
                opt.step()
                if i % PERIOD == 0:
                    rates.append(rate)
                continue
            grad = active.grad.view(-1, BLOCK)
            if i % PERIOD == 0:
                if a.arm in ("lr", "flat"):
                    count = n
                if stage and a.arm == "closed":
                    count = plan[-1]
                if a.arm in ("trigger", "timed", "opposite"):
                    period = len(counts)
                    ratios.append(ratio)
                    if (
                        period >= 1
                        and (
                            ratio > 1.25
                            if a.arm == "trigger"
                            else period in (6, 12)
                            if a.arm == "timed"
                            else period == 6
                        )
                        and since >= 6
                        and len(ids) <= round(0.25 * n)
                    ):
                        events.append(period * PERIOD)
                        since = 0
                        core = order[: plan[-1]]
                        rest = order[plan[-1] :]
                        if a.arm == "opposite":
                            rest = rest.flip(0)
                        trigger_order = torch.cat(
                            (core, rest[torch.randperm(len(rest), generator=mask)])
                        )
                    if since < 6:
                        count = round(
                            plan[-1] + (round(0.25 * n) - plan[-1]) * (1 - since / 5)
                        )
                        since += 1
                    elif period >= len(plan):
                        count = plan[-1]
                    new = trigger_order[:count].sort().values
                elif stage and a.arm in ("reopen", "random"):
                    count = round(
                        plan[-1]
                        + (round(n * 0.25) - plan[-1]) * (1 - j / (len(plan) - 1))
                    )
                    if not j:
                        expanded = choose_open(
                            ids, grad, count, a.arm == "random", mask
                        )
                        # Reopen by rank, then retire additions before incumbents.
                        additions = expanded[
                            ~torch.isin(expanded, ids, assume_unique=True)
                        ]
                        if a.arm == "random":
                            additions = additions[
                                torch.randperm(len(additions), generator=mask)
                            ]
                        else:
                            additions = additions[
                                grad[additions]
                                .square()
                                .mean(1)
                                .argsort(descending=True, stable=True)
                            ]
                        stage_order = torch.cat((ids, additions))
                    new = stage_order[:count].sort().values
                elif a.arm in ("low", "high") and len(ids):
                    new = shrink(ids, state, count, a.arm)
                else:
                    new = order[:count].sort().values
                if len(ids):
                    state = sp.transfer(state, ids, new)
                else:
                    state = torch.zeros((len(new), BLOCK), dtype=torch.int8)
                opened.append(
                    len(new) - int(torch.isin(new, ids, assume_unique=True).sum())
                )
                ids = new
                counts.append(len(ids))
                rates.append(rate)
                storage.append(correction.nbytes + ids.nbytes + state.nbytes)
            prev = unpack(correction[ids]) if packed else correction[ids]
            updated, state = sp.carry(
                prev, grad[ids] * scale * 0.5, state, 8, rate, rounding
            )
            correction[ids] = pack(updated) if packed else updated
            flips += int((prev != updated).sum())
        curve.append(evaluate())
    result = effective().detach()
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("base drift")
    return {
        "arm": a.arm,
        "shape": a.shape,
        "rate": a.rate,
        "seed": a.seed,
        "base": digest,
        "steps": a.steps,
        "pilot": a.pilot,
        "decay": a.decay,
        "curve": curve,
        "counts": counts,
        "rates": rates,
        "storage": storage,
        "opened": opened,
        "flips": flips,
        "blocks": n,
        "final": curve[-1][0],
        "weight_hash": sp.hash_tensor(result),
        "events": events,
        "ratios": ratios,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--shape", choices=SHAPES, default="linear")
    p.add_argument("--rate", type=float, default=1024.0)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--decay", action="store_true")
    p.add_argument("--domain", type=Path)
    p.add_argument("--serial", type=Path)
    a = p.parse_args()
    if (
        a.steps < 50
        or a.steps % PERIOD
        or a.rate <= 0
        or (
            a.domain
            and (
                a.pilot
                or a.arm
                not in (
                    "closed",
                    "restart",
                    "reopen",
                    "random",
                    "bf16",
                    "trigger",
                    "timed",
                    "opposite",
                )
            )
        )
    ):
        p.error("invalid run")
    print(json.dumps(run(a), allow_nan=False))
