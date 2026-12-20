"""Greedy-only screen audit on actual Qwen4 weights with synthetic activations."""

import argparse
import json
from ctypes import c_float, c_uint64, c_void_p
from pathlib import Path

import numpy as np
from device_checks import Driver


def read_head(checkpoint):
    path = checkpoint / "preserved.safetensors"
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length < 16 << 20:
            raise ValueError("invalid header")
        meta = json.loads(f.read(length))["lm_head.weight"]
    start, end = meta["data_offsets"]
    if (meta["dtype"], meta["shape"], end - start) != (
        "BF16",
        [248320, 2048],
        248320 * 2048 * 2,
    ):
        raise ValueError("wrong target head")
    return np.memmap(
        path, dtype="<u2", mode="r", offset=8 + length + start, shape=(248320, 2048)
    )


def check(module, reference, checkpoint):
    d = Driver()
    w = read_head(checkpoint)
    n, k = w.shape
    weights = d.upload(w)
    codes = d.upload(np.empty((n, k), np.int8))
    meta = d.upload(np.empty(2 * n, np.float32))
    grid = ((n + 7) // 8, 1, 1)
    d.launch(module, "q4s_pack", grid, 256, [weights, codes, meta, n])
    rng = np.random.default_rng(20261219)
    for sample in range(10):
        h = rng.normal(size=k).astype(np.float32)
        if sample == 0:
            h.fill(0.0)
        elif sample == 1:
            h[1:] = 0.0
        elif sample == 2:
            h *= 1e21
        x = d.upload(h)
        y = d.output(n)
        upper, lower, cutoff = d.output(n), d.output(n), d.output(1)
        d.launch(
            reference,
            "q4r_gemv_bf16_warp",
            grid,
            256,
            [weights, x, y, n, k, 0, 0, c_float(1.0), n, 0],
        )
        exact = d.read(y, n).view(np.float32)
        d.launch(module, "q4s_bounds", grid, 256, [codes, meta, x, upper, lower, n])
        d.launch(module, "q4s_cutoff", (1, 1, 1), 256, [lower, n, cutoff])
        d.launch(module, "q4s_refine", grid, 256, [weights, x, cutoff, upper, n])
        scores = np.empty(n + 8, np.float32)
        d.call(
            "cuMemcpyDtoH_v2",
            c_void_p(scores.ctypes.data),
            upper,
            c_uint64(scores.nbytes),
        )
        if not np.isnan(scores[n:]).all():
            raise ValueError("overrun")
        scores = scores[:n]
        live = scores != -np.inf
        if not np.array_equal(
            exact[live].view(np.uint32), scores[live].view(np.uint32)
        ):
            raise ValueError("retained logit mismatch")
        if sample in (0, 2) and not live.all():
            raise ValueError("tie or overflow fallback lost rows")
        if np.argmax(exact[::-1]) != np.argmax(scores[::-1]):
            raise ValueError("greedy decision changed")
        print(
            "sample", sample, "survivors", int(live.sum()), "of", n, "exact", flush=True
        )
    d.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("module", "reference", "checkpoint"):
        parser.add_argument(key, type=Path)
    check(**vars(parser.parse_args()))
