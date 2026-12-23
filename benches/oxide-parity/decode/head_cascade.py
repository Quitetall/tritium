"""Estimate conditional BitNet head reads for two conservative filters.

Both filters retain all rows whose upper endpoint can reach the original
FP16 cutoff. The second stage reads residual codes only on surviving rows.
All rows are evaluated here for validation, including the rejected rows.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from head_residual import SLACK, compress, cutoff, residual_bound
from head_traffic import hashes, read_inputs


def plans():
    for first, group in [(3, 32), (3, 64), (3, 128), (3, 2560), (4, 2560)]:
        yield first, group, [(bits, g) for bits in (1, 2) for g in (128, 2560)]


def bytes_per_row(width, bits, group):
    if bits not in (1, 2, 3, 4) or group <= 0 or width % group or group % 8:
        raise ValueError("bad code geometry")
    return width*bits//8 + 2*(width//group) + 4


def fit_residual(error, bits, group):
    if bits == 1:
        # The mean absolute error minimizes squared error for a sign code.
        r = error.reshape(len(error), -1, group)
        step = np.abs(r).mean(axis=2, keepdims=True).astype(np.float16).astype(np.float32)
        return np.where(r < 0, -step, step).reshape(error.shape)
    if bits == 2:
        return compress(error, bits, group, "offset")
    raise ValueError("bad refinement bits")


def residual_radius(w, first, extra):
    norm = lambda a: np.sqrt(np.sum(a*a, axis=1))
    w, first, extra = (v.astype(np.float64) for v in (w, first, extra))
    radius = norm(w-first-extra) + SLACK*(norm(w)+norm(first)+norm(extra))
    return np.nextafter(radius.astype(np.float32), np.float32(np.inf))


def decision(scores):
    # Match the device greedy contract on equal logits.
    return len(scores)-1-np.argmax(scores[::-1], axis=0)


def validate(upper, gold):
    if not np.isfinite(upper).all() or (upper < gold).any():
        raise ValueError("unsafe upper endpoint")


def simulate(weights, hidden, layouts):
    rows, width = weights.shape
    steps = len(hidden)
    if rows < 512 or not steps or hidden.shape != (steps, width) or not np.isfinite(hidden).all():
        raise ValueError("wrong inputs")
    xnorm = np.linalg.norm(hidden, axis=1)
    gold = np.empty((rows, steps), dtype=np.float32)
    block = 1024
    for start in range(0, rows, block):
        idx = slice(start, start+block)
        w = weights[idx].astype(np.float32)
        if not np.isfinite(w).all():
            raise ValueError("nonfinite source table")
        gold[idx] = w @ hidden.T
    if not np.isfinite(gold).all():
        raise ValueError("nonfinite exact score")
    expected = decision(gold)
    winners = gold[expected, np.arange(steps)]
    for bits, group, refinements in layouts:
        if bits not in (3, 4) or not refinements or len(set(refinements)) != len(refinements):
            raise ValueError("invalid filter list")
        primary_size = bytes_per_row(width, bits, group)
        upper = np.empty_like(gold)
        center = np.empty_like(gold)
        refined = {key: np.empty_like(gold) for key in refinements}
        for start in range(0, rows, block):
            idx = slice(start, start+block)
            w = weights[idx].astype(np.float32)
            first = compress(w, bits, group, "offset")
            center[idx] = first @ hidden.T
            upper[idx] = center[idx] + residual_bound(w, first, width)*xnorm + 1e-25
            for key in refinements:
                extra = fit_residual(w-first, *key)
                correction = extra @ hidden.T
                radius = residual_radius(w, first, extra)
                refined[key][idx] = (center[idx]+correction)+radius[:, None]*xnorm+1e-25
        validate(upper, gold)
        threshold = cutoff(center, gold)
        visit = upper >= threshold
        initial = visit.sum(axis=0)
        unconditional = rows*primary_size+(initial+16)*(width*2)
        for key, hi in refined.items():
            validate(hi, gold)
            keep = visit & (hi >= threshold)
            chosen = decision(np.where(keep, gold, -np.inf))
            if not np.array_equal(chosen, expected):
                raise ValueError("changed greedy winner")
            final = keep.sum(axis=0)
            extra_size = bytes_per_row(width, *key)
            total = rows*primary_size+initial*extra_size+(final+16)*(width*2)
            yield dict(rows=rows, steps=steps, bits=bits, group=group,
                       correction=key[0], correction_group=key[1],
                       primary_bytes=primary_size, correction_bytes=extra_size,
                       first_kept=initial.tolist(), final_kept=final.tolist(),
                       agreement=int((chosen == expected).sum()), bound_misses=0,
                       min_slack=float(np.min(hi-gold)), cutoff_hits=int((threshold == winners).sum()),
                       single_bytes=float(unconditional.mean()), logical_bytes=float(total.mean()),
                       p95_bytes=int(np.quantile(total, 0.95, method="higher")),
                       slower_steps=int((total > unconditional).sum()),
                       scratch_bytes=rows*4, static_bytes=rows*(primary_size+extra_size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "hidden", "metadata"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    w, h = read_inputs(args.model, args.hidden, args.metadata)
    print(json.dumps(dict(model=hashes(args.model), hidden=hashes(args.hidden),
                          metadata=hashes(args.metadata), numpy=np.__version__, slack=SLACK)),
          flush=True)
    for row in simulate(w, h, plans()):
        print(json.dumps(row, allow_nan=False), flush=True)
