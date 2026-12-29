"""One paired continual-learning panel for changes in rate, mask, and membership."""

import argparse
import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path

import selective_plasticity as sp
import torch
from consolidation import pack, unpack
from plasticity_frontier import windows

BASE = "116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130"
INITIAL = (
    "joint",
    "random",
    "rate",
    "mask",
    "loss",
    "off",
    "oracle",
    "flat",
    "up",
    "residual",
)
ARMS = INITIAL + ("online", "small")
REPLAY = ("random", "rate", "mask", "residual")
N = sp.N // 256
FLOOR = round(0.06 * N)
CAP = round(0.25 * N)
PERIOD = 10


def lengths(seed):
    sizes = [65, 80, 95, 110, 125] if seed < 94 else [52, 73, 99, 118, 133]
    random.Random(seed).shuffle(sizes)
    return sizes


class Window:
    """Compare adjacent disjoint byte samples without access to boundaries."""

    def __init__(self):
        self.history = deque(maxlen=28)

    def observe(self, batch):
        self.history.append(
            torch.bincount(batch[:, 1:].flatten(), minlength=256).float()
        )
        if len(self.history) < 28:
            return False, 0.0
        x = torch.stack(list(self.history))
        recent = x[-4:].mean(0)
        old = x[:-4].mean(0)
        tv = float((recent - old).abs().sum() / (2 * recent.sum()))
        if tv > 0.18:
            self.history.clear()
            return True, tv
        return False, tv


class Detector:
    def __init__(self):
        self.average = None
        self.last = -100

    def observe(self, i, loss, batch, arm):
        freq = torch.bincount(batch[:, 1:].flatten(), minlength=256).float()
        freq /= freq.sum()
        if self.average is None:
            self.average = loss
            self.freq = freq.clone()
        ratio = loss / self.average
        tv = float((self.freq - freq).abs().sum()) * 0.5
        signal = ratio > 1.25
        if arm != "up":
            signal |= ratio < 0.8
        if arm not in ("up", "loss"):
            signal |= tv > 0.30
        event = arm != "off" and signal and i >= 25 and i - self.last >= 30
        if event:
            self.last = i
            self.average = loss
            self.freq = freq.clone()
        else:
            self.average += 0.05 * (loss - self.average)
            self.freq.lerp_(freq, 0.05)
        return event, ratio, tv


def control(age, reversals):
    # A switch restores capacity. Under reversal pressure reduce rate first.
    f = max(0.06, 0.25 - 0.19 * age / 60)
    pressure = min(1.0, max(0.0, (reversals - 0.10) / 0.40))
    count = round(N * min(0.25, f * (1 + 0.25 * pressure)))
    return count, (256 + 768 * max(0.0, 1 - age / 60)) * (1 - 0.5 * pressure)


def replay(arm, count, rate):
    if arm == "rate":
        return CAP, rate * count / CAP
    if arm == "mask":
        return max(1, round(count * rate / 1024)), 1024.0
    return count, rate


class Evidence:
    def __init__(self, correction, ids):
        self.start = unpack(correction[ids])
        self.last = torch.zeros_like(self.start)
        self.moves = torch.zeros(len(ids), dtype=torch.int32)
        self.reverse = torch.zeros_like(self.moves)

    def update(self, old, new):
        direction = (new - old).sign()
        self.reverse += (direction * self.last < 0).sum(1, dtype=torch.int32)
        self.moves += (direction != 0).sum(1, dtype=torch.int32)
        self.last = torch.where(direction != 0, direction, self.last)

    def rank(self, state, current, residual_only):
        residual = state.float().abs().mean(1) / 128
        if residual_only:
            return residual
        moves = self.moves.clamp_min(1)
        consistent = (current - self.start).abs().sum(1) / moves
        return residual + consistent - self.reverse / moves

    def pressure(self):
        return int(self.reverse.sum()) / max(1, int(self.moves.sum()))


def select(ids, count, order, score):
    if count >= len(ids):
        extra = order[~torch.isin(order, ids, assume_unique=True)][: count - len(ids)]
        return torch.cat([ids, extra]).sort().values
    if score is None:
        return order[:count].sort().values
    return ids[score.argsort(descending=True, stable=True)[:count]].sort().values


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    if hashlib.sha256(a.base.read_bytes()).hexdigest() != BASE:
        raise ValueError("wrong checkpoint")
    _, wiki, val, meta = sp.inputs(a.root)

    def rust(name):
        return torch.frombuffer(
            bytearray((a.domain / name).read_bytes()), dtype=torch.uint8
        ).long()

    train = [wiki, rust("train")]
    tests = [val, windows(rust("eval"), 1024)]
    src = torch.load(a.base, map_location="cpu", weights_only=True)
    model = sp.Transformer(208, 3, 4)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    scale = 1 / math.sqrt(208)
    w = src["trits"].float()
    if src["meta"] != meta or sp.evaluate(model, w * scale, val) != src["bpb"]:
        raise ValueError("replay mismatch")
    sizes = lengths(a.seed)
    reference = None
    if a.arm in REPLAY:
        reference = json.loads(a.reference.read_bytes())
        if (
            reference["seed"],
            reference["arm"],
            reference["lengths"],
            reference["base"],
        ) != (a.seed, "joint", sizes, BASE):
            raise ValueError("unpaired")
    rng, rounding, mask = [
        torch.Generator().manual_seed(a.seed + i) for i in (800, 900, 1000)
    ]
    order = torch.randperm(N, generator=mask)
    ids = torch.empty(0, dtype=torch.long)
    correction = torch.full((N, 64), 85, dtype=torch.uint8)
    state = torch.empty((0, 256), dtype=torch.int8)
    detector = Detector()
    window = Window()
    recent = deque(maxlen=28)
    detected = []
    evidence = None
    i = 0
    last = 0
    records = []
    events = []
    curve = []
    seen = torch.zeros(N, dtype=torch.bool)

    def effective():
        return (w + 0.5 * unpack(correction).flatten()) * scale

    def assess(stride):
        return [sp.evaluate(model, effective(), y[::stride]) for y in tests]

    stream = hashlib.sha256()
    for stage, size in enumerate(sizes):
        for j in range(size):
            batch = sp.batch(
                train[stage % 2 if a.stream == "switch" else int(a.stream == "rust")],
                rng,
            )
            stream.update(batch.numpy().tobytes())
            weight = effective().requires_grad_()
            loss = sp.loss(model, weight, batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            loss.backward()
            event, ratio, tv = detector.observe(i, float(loss.detach()), batch, a.arm)
            if a.window:
                event, tv = window.observe(batch)
                recent.append(float(loss.detach()))
                if event:
                    ratio = (sum(list(recent)[-4:]) / 4) / (sum(list(recent)[:-4]) / 24)
                    detected.append([i, ratio])
                    if a.harder:
                        event = ratio > 1.05
            if a.arm == "oracle":
                event = i > 0 and j == 0
            if a.arm == "flat":
                event = False
            if reference:
                event = i in reference["events"]
            if event:
                last = i
                events.append(i)
            if i % PERIOD == 0 or event:
                pressure = evidence.pressure() if evidence else 0.0
                count, rate = control(i - last, pressure)
                if reference:
                    ref = reference["records"][len(records)]
                    if ref["step"] != i:
                        raise ValueError("period mismatch")
                    count, rate = replay(a.arm, ref["count"], ref["rate"])
                if a.arm in ("online", "small"):
                    fixed = CAP if a.arm == "online" else round(0.12 * N)
                    rate = min(1024.0, rate * count / fixed)
                    count = fixed
                if a.arm == "flat":
                    count, rate = FLOOR, 1024.0
                score = None
                if (
                    evidence
                    and count < len(ids)
                    and a.arm not in ("random", "rate", "mask")
                ):
                    score = evidence.rank(
                        state, unpack(correction[ids]), a.arm == "residual"
                    )
                new = select(ids, count, order, score)
                state = (
                    sp.transfer(state, ids, new)
                    if len(ids)
                    else torch.zeros(count, 256, dtype=torch.int8)
                )
                seen[new] = True
                ids = new
                evidence = Evidence(correction, ids)
                records.append(
                    {
                        "step": i,
                        "count": count,
                        "rate": rate,
                        "pressure": pressure,
                        "ratio": ratio,
                        "tv": tv,
                        "hash": sp.hash_tensor(ids),
                    }
                )
            prev = unpack(correction[ids])
            updated, state = sp.carry(
                prev,
                weight.grad.view(-1, 256)[ids] * scale * 0.5,
                state,
                8,
                rate,
                rounding,
            )
            evidence.update(prev, updated)
            correction[ids] = pack(updated)
            i += 1
        curve.append(assess(8))
    scores = assess(1)
    if reference and reference["stream"] != stream.hexdigest():
        raise ValueError("batch mismatch")
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("frozen drift")
    return {
        "seed": a.seed,
        "arm": a.arm,
        "base": BASE,
        "stream": stream.hexdigest(),
        "lengths": sizes,
        "events": events,
        "scenario": a.stream,
        "detected": detected,
        "harder": a.harder,
        "window": a.window,
        "records": records,
        "union": int(seen.sum()),
        "curve": curve,
        "scores": scores,
        "final": sum(scores) / 2,
        "torch": torch.__version__,
        "hash": sp.hash_tensor(correction),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "domain"):
        p.add_argument(k, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--reference", type=Path)
    p.add_argument("--harder", action="store_true")
    p.add_argument("--window", action="store_true")
    p.add_argument("--stream", choices=("switch", "wiki", "rust"), default="switch")
    a = p.parse_args()
    if (a.arm in REPLAY) != bool(a.reference):
        p.error("incorrect replay arguments")
    print(json.dumps(run(a), allow_nan=False))
