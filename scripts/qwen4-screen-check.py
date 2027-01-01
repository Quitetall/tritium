"""Deterministic CPU stress test for the experimental 2048-column screen.

Run with NumPy. Simulate binary32 lane accumulation via binary64
multiply-add followed by a cast, including the reference reduction order.
Keep CUDA comparison as a separate gate.
"""

import numpy as np


def dot(w, x, width):
    lanes = np.zeros((len(w), 32), dtype=np.float32)
    for base in range(0, 2048, 32 * width):
        for j in range(width):
            idx = slice(base + j, base + 32 * width, width)
            lanes[:] = lanes + w[:, idx].astype(np.float64) * x[idx]
    for offset in (16, 8, 4, 2, 1):
        lanes += lanes[:, np.arange(32) ^ offset]
    return lanes[:, 0]


def check():
    rng = np.random.default_rng(304)
    totals = np.zeros(4, dtype=int)
    for trial in range(96):
        weights = rng.standard_normal((128, 2048), dtype=np.float32)
        weights *= np.float32(10.0 ** ((trial % 12) - 8))
        weights[:, ::97] *= 1 + trial % 7
        weights.view(np.uint32)[:] &= np.uint32(0xFFFF0000)
        x = rng.standard_normal(2048, dtype=np.float32)
        x *= np.float32(10.0 ** (trial % 15 - 8))
        if trial % 8 == 0:
            x.fill(0)
        if trial % 3:
            weights[0] = np.sign(x) * np.max(np.abs(weights))
            weights[1] = weights[0]
            if trial % 3 == 2:
                weights[0, 17] *= 0.9921875
        scale = np.abs(weights).max(axis=1) / 127
        scale[scale == 0] = 1
        codes = np.rint(weights / scale[:, None])
        error = np.abs(weights.astype(np.float64) - codes * scale[:, None].astype(np.float64))
        peak = np.abs(weights).max(axis=1)
        wide = np.abs(x).sum() * (error.max(axis=1) + peak * 0.0001)
        tight = np.linalg.norm(x) * (np.linalg.norm(error, axis=1) + peak * 0.0046)
        center = dot(codes, x, 4) * scale
        exact = dot(weights, x, 8)
        # Bound W*x - (scale*codes)*(sx*activation) by splitting
        # (W-scale*codes)*x and (scale*codes)*(x-sx*activation).
        sx = np.max(np.abs(x)) / np.float32(127) or np.float32(1)
        activation = np.rint(x / sx).clip(-127, 127)
        integer = codes.astype(np.int32) @ activation.astype(np.int32)
        if np.max(np.abs(integer)) > 2048 * 127**2:
            raise AssertionError("integer overflow")
        approx = (integer.astype(np.float32) * sx) * scale
        residual = x.astype(np.float64) - activation.astype(np.float64) * sx
        correction = np.linalg.norm(codes, axis=1) * scale * np.linalg.norm(residual)
        step = sx / np.float32(252)
        extra = np.rint(residual.astype(np.float32) / step).clip(-127, 127)
        second = codes.astype(np.int32) @ extra.astype(np.int32)
        refined = (
            (integer.astype(np.float32) * sx).astype(np.float64) + step * second.astype(np.float64)
        ).astype(np.float32) * scale
        tail = np.linalg.norm(residual - extra.astype(np.float64) * step)
        remaining = np.linalg.norm(codes, axis=1) * scale * tail
        combined = np.minimum(wide, tight)
        for i, (estimate, bound) in enumerate((
            (center, wide),
            (center, combined),
            (approx, combined + correction * 1.001),
            (refined, combined + remaining * 1.001),
        )):
            radius = (bound * 1.001 + 1e-25).astype(np.float32)
            low, high = estimate - radius, estimate + radius
            keep = high >= low.max()
            if not (np.all(low <= exact) and np.all(exact <= high)):
                raise AssertionError(("interval violation", trial, i))
            if np.where(keep, exact, -np.inf).argmax() != exact.argmax():
                raise AssertionError(("lost winner", trial, i))
            totals[i] += keep.sum()
    print("96 trials, 12288 rows. Refined rows (wide, tight, one byte, two bytes)", totals.tolist())


if __name__ == "__main__":
    check()
