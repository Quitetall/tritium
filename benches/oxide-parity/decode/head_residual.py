"""CPU screen study for BitNet. Bound the actual residual per contiguous span.

No checkpoint values change. Every threshold and surviving logit is
evaluated using the original FP16 table. Logical bytes exclude cache,
scratch, and the shared hidden row. This probe does not authorize a GPU path.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from head_traffic import hashes, read_inputs

SLACK = 5e-5


def storage(bits, group, span, width, fit):
    if bits not in (3, 4) or width % group or width % span or group % 8 or span % group:
        raise ValueError("invalid code, group or residual geometry")
    return width * bits // 8 + (4 if fit == "affine" else 2) * (width // group) + 4 * (width // span)


def compress(x, bits, group, fit):
    """Make the exact decoded screen weights, with serialized f16 scales."""
    rows, width = x.shape
    w = x.reshape(rows, -1, group)
    if fit == "affine":
        qmax = 2**bits - 1
        lo = w.min(axis=-1, keepdims=True)
        scale = (w.max(axis=-1, keepdims=True) - lo) / qmax
        codes = np.floor((w - lo) / np.where(scale > 0, scale, 1.) + 0.5).clip(0, qmax)
        return (lo + scale * codes).reshape(rows, width)
    if fit not in ("peak", "least", "offset"):
        raise ValueError("unknown fitting rule")
    peak = np.abs(w).max(axis=-1, keepdims=True)
    largest = 2**(bits - 1) - 1
    bias = 0.5 if fit == "offset" else 0.
    scale = peak / (largest + bias)
    if fit != "peak":
        # Start below the peak to allow outliers to saturate, then alternate
        # nearest code and the closed-form scale with the codes held fixed.
        rms = np.sqrt(np.mean(w*w, axis=-1, keepdims=True))
        scale = np.minimum(scale, (2.5 / (largest + bias)) * rms)
    for _ in range(1 if fit == "peak" else 5):
        scale = scale.astype(np.float16).astype(np.float32)
        code = np.rint(w / np.where(scale > 0., scale, 1.) - bias).clip(-largest - 1, largest) + bias
        norm = np.sum(code * code, axis=-1, keepdims=True)
        decoded = code * scale
        if fit != "peak":
            scale = np.sum(code * w, axis=-1, keepdims=True) / np.maximum(norm, 1.)
    return decoded.reshape(rows, width)


def residual_bound(weights, approximation, span):
    """Use f64 for the static norms, add FP32 slack and round upwards."""
    shape = (len(weights), -1, span)
    w = weights.astype(np.float64).reshape(shape)
    a = approximation.astype(np.float64).reshape(shape)
    norm = lambda v: np.sqrt(np.sum(v*v, axis=2))
    r = norm(w-a) + SLACK*(norm(w) + norm(a))
    return np.nextafter(r.astype(np.float32), np.float32(np.inf))


def cutoff(center, gold):
    # Partition the vocabulary into the 16 groups actually scored by
    # head_threshold. Ties here change work only. Never select a padding ID.
    rows, steps = center.shape
    padded = np.pad(center, ((0, -rows % 512), (0, 0)), constant_values=-np.inf)
    buckets = padded.reshape(-1, 16, 32, steps).transpose(1, 0, 2, 3).reshape(16, -1, steps)
    idx = buckets.argmax(axis=1)
    picks = idx // 32 * 512 + np.arange(16)[:, None] * 32 + idx % 32
    if (picks >= rows).any():
        raise ValueError("padded row selected")
    return gold[picks, np.arange(steps)].max(axis=0)


def simulate(weights, hidden, plans):
    rows, width = weights.shape
    m = len(hidden)
    if rows < 512 or hidden.shape != (m, width) or not np.isfinite(hidden).all():
        raise ValueError("bad input shape or data")
    gold = np.empty((rows, m), np.float32)
    block_size = 1024
    for start in range(0, rows, block_size):
        stop = min(rows, start + block_size)
        w = weights[start:stop].astype(np.float32)
        if not np.isfinite(w).all():
            raise ValueError("nonfinite table")
        gold[start:stop] = w @ hidden.T
    expected = np.argmax(gold, axis=0)
    winners = gold[expected, np.arange(m)]
    for bits, group, fit, spans in plans:
        center = np.empty_like(gold)
        upper = {span: np.empty_like(gold) for span in spans}
        norms = {span: np.linalg.norm(hidden.reshape(m, -1, span), axis=2) for span in spans}
        for start in range(0, rows, block_size):
            stop = min(rows, start + block_size)
            w = weights[start:stop].astype(np.float32)
            decoded = compress(w, bits, group, fit)
            center[start:stop] = decoded @ hidden.T
            for span in spans:
                penalty = residual_bound(w, decoded, span) @ norms[span].T
                upper[span][start:stop] = center[start:stop] + penalty + 1e-25
        threshold = cutoff(center, gold)
        for span in spans:
            per_row = storage(bits, group, span, width, fit)
            hi = upper[span]
            if not np.isfinite(hi).all() or np.any(hi < gold):
                raise ValueError(f"unsafe bound {bits=} {group=} {fit=} {span=}")
            keep = hi >= threshold
            chosen = np.where(keep, gold, -np.inf).argmax(axis=0)
            if not np.array_equal(chosen, expected):
                raise ValueError("decision changed")
            kept = keep.sum(axis=0)
            logical = per_row * rows + (kept + 16) * width * 2
            yield {
                "bits": bits, "group": group, "fit": fit, "span": span,
                "bytes_per_row": per_row, "positions": m, "rows": rows,
                "cutoff_hits": int(np.sum(threshold == winners)), "bound_misses": 0,
                "agreement": int(np.sum(chosen == expected)),
                "min_kept": int(kept.min()), "median_kept": float(np.median(kept)),
                "mean_kept": float(kept.mean()), "max_kept": int(kept.max()),
                "p95_kept": int(np.quantile(kept, 0.95, method="higher")),
                "logical_bytes": float(logical.mean()), "retained": kept.tolist(),
            }


def plans():
    for group in (64, 128, 256, 640, 2560):
        spans = sorted({group, 2560, max(group, 256)}) if group < 640 else sorted({group, 2560})
        for fit in ("affine", "peak", "least", "offset"):
            yield (4, group, fit, spans)
    for group in (32, 64, 128):
        for fit in ("least", "offset"):
            yield (3, group, fit, [group, 256, 2560])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "hidden", "metadata"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    w, h = read_inputs(args.model, args.hidden, args.metadata)
    print(json.dumps({"model": hashes(args.model), "hidden": hashes(args.hidden),
                      "numpy": np.__version__, "slack": SLACK}), flush=True)
    for row in simulate(w, h, plans()):
        print(json.dumps(row), flush=True)
