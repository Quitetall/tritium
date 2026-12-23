"""Estimate logical screening traffic with CPU hidden states from BitNet.
All head candidates are rescored using the same original FP16 table.
This ranks proposals and does not qualify a device bound or greedy path.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

N = 128256
K = 2560


def hashes(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_inputs(model, hidden, info):
    meta = json.loads(info.read_text())
    if (meta["width"], meta["rows"], meta["tokens"], meta["prompt"]) != (K, N, 261, 6):
        raise ValueError("expected six prompt tokens and 255 teacher-forced CPU inputs")
    if (
        hashes(model)
        != "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"
    ):
        raise ValueError("wrong BitNet GGUF")
    h = np.fromfile(hidden, dtype="<f4").reshape(261, K)
    if not np.isfinite(h).all():
        raise ValueError("nonfinite activations")
    table = np.memmap(model, mode="r", dtype="<f2", offset=meta["offset"], shape=(N, K))
    return table, np.ascontiguousarray(h[6:])


def simulate(weights, h, plans):
    width = h.shape[1]
    rows = weights.shape[0]
    if rows < 512:
        raise ValueError("require a full cutoff block")
    m = len(h)
    gold = np.empty((rows, m), np.float32)
    for start in range(0, rows, 2048):
        stop = min(start + 2048, rows)
        w = weights[start:stop].astype(np.float32)
        if not np.isfinite(w).all():
            raise ValueError("nonfinite table")
        gold[start:stop] = w @ h.T
    correct = np.argmax(gold, axis=0)
    expected = gold[correct, np.arange(m)]
    for bits, group, rule in plans:
        if width % group:
            raise ValueError("invalid group")
        count = width // group
        levels = 2**bits - 1
        center = np.empty_like(gold)
        upper = np.empty_like(gold)
        norms = np.abs(h.reshape(m, count, group))
        l1 = norms.sum(axis=-1)
        l2 = np.linalg.norm(norms, axis=-1)
        for start in range(0, rows, 2048):
            stop = min(start + 2048, rows)
            w = weights[start:stop].astype(np.float32).reshape(-1, count, group)
            lo = w.min(axis=-1)
            hi = w.max(axis=-1)
            scale = (hi - lo) / levels
            step = np.where(scale == 0, 1.0, scale)[:, :, None]
            codes = np.floor((w - lo[:, :, None]) / step + 0.5).clip(0, levels)
            approx = lo[:, :, None] + scale[:, :, None] * codes
            slack = 0.00005 * np.maximum(abs(lo), abs(hi))
            radius = (0.501 * scale + slack) @ l1.T
            if rule == "l2":
                residual = np.linalg.norm(approx - w, axis=-1)
                # An outward-rounded binary16 upper bound with an
                # extra ulp. The CPU experiment retains endpoint slack.
                ceiling = np.nextafter(
                    residual.astype(np.float16), np.float16(np.inf)
                ).astype(np.float32)
                radius = np.minimum(radius, ceiling @ l2.T + slack @ l1.T)
            center[start:stop] = approx.reshape(-1, width) @ h.T
            upper[start:stop] = center[start:stop] + radius + 1e-25
        # Match the threshold's 16 independent 32-lane partitions.
        padded = np.pad(center, ((0, -rows % 512), (0, 0)), constant_values=-np.inf)
        buckets = padded.reshape(-1, 16, 32, m).transpose(1, 0, 2, 3).reshape(16, -1, m)
        idx = buckets.argmax(axis=1)
        pick = idx // 32 * 512 + np.arange(16)[:, None] * 32 + idx % 32
        if (pick >= rows).any():
            raise ValueError("padded index selected")
        cutoff = gold[pick, np.arange(m)].max(axis=0)
        kept = (upper >= cutoff).sum(axis=0)
        if (upper[correct, np.arange(m)] < cutoff).any():
            raise ValueError("missed argmax")
        misses = int((upper < gold).sum())
        if misses:
            raise ValueError(f"invalid upper bound, {misses} misses")
        per_row = width * bits // 8 + count * (6 if rule == "l2" else 4)
        logical = per_row * rows + (kept + 16) * width * 2
        yield {
            "bits": bits,
            "group": group,
            "rule": rule,
            "positions": m,
            "rows": rows,
            "retained": kept.tolist(),
            "cutoff_hits": int(np.count_nonzero(cutoff == expected)),
            "bytes_per_row": per_row,
            "min_kept": int(kept.min()),
            "median_kept": float(np.median(kept)),
            "max_kept": int(kept.max()),
            "mean_kept": float(kept.mean()),
            "logical_bytes": float(logical.mean()),
            "bound_misses": misses,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "hidden", "metadata"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    w, h = read_inputs(args.model, args.hidden, args.metadata)
    print(
        json.dumps(
            {
                "model": hashes(args.model),
                "hidden": hashes(args.hidden),
                "numpy": np.__version__,
            }
        ),
        flush=True,
    )
    for r in simulate(
        w,
        h,
        [
            (4, 64, "l1"),
            (4, 128, "l1"),
            (3, 64, "l1"),
            (3, 32, "l1"),
            (4, 64, "l2"),
            (3, 64, "l2"),
            (3, 128, "l2"),
            (2, 64, "l2"),
            (2, 32, "l2"),
        ],
    ):
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
