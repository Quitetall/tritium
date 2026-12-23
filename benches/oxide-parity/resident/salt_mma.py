"""Isolate one projection with the resident descriptors. Public kernels only."""

import argparse
import hashlib
import json
import math
import statistics as st
import sys
from ctypes import byref, c_float, c_uint64, c_void_p
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen4"))
from device_checks import Driver


def digest(b):
    return hashlib.sha256(b).hexdigest()


def setup(d, m, rows, k, style, seed=23):
    rng = np.random.default_rng(seed)
    tiles = k // 256
    n = rows * tiles
    count = (
        np.full(n, int(style), np.uint8)
        if style.isdigit()
        else rng.integers(1, 4, n, dtype=np.uint8)
        if style == "ragged"
        else np.where(np.arange(n) % 32 < 9, 2, 1).astype(np.uint8)
    )
    rank = np.cumsum(count, dtype=np.uint32)
    codes = ((count.reshape(-1, 4) - 1) << np.arange(0, 8, 2, dtype=np.uint8)).sum(
        axis=1, dtype=np.uint8
    )
    prefix = rank[255:-1:256].copy()
    assert len(prefix) == (n - 1) // 256
    meta = np.concatenate([codes, prefix.view(np.uint8)])
    nz = int(rank[-1])
    data = rng.integers(0, 243, (nz, 52), np.uint8)
    data[:, 51] %= 3
    factors = rng.uniform(0.01, 0.9, (nz, 2)).astype(np.float16)
    a = rng.uniform(-1.0, 1.0, (m, k)).astype(np.float32)
    output = d.output(m * rows)
    desc = np.array(
        [
            d.upload(data).value,
            d.upload(factors).value,
            d.upload(meta).value,
            output.value,
            rows | (n << 32),
            nz | (len(codes) << 32),
            len(prefix),
            0,
        ],
        np.uint64,
    )
    dense = None
    if rows * k <= 1 << 22:
        indices = np.arange(256)
        digits = (
            data[:, indices // 5]
            // np.array([1, 3, 9, 27, 81], np.uint8)[indices % 5]
            % 3
        ).astype(np.float64) - 1.0
        weighted = digits.reshape(nz, 2, 128) * factors[:, :, None]
        dense = np.add.reduceat(
            weighted, np.r_[0, rank[:-1]].astype(np.int64), axis=0
        ).reshape(rows, k)
        dense = a.astype(np.float64) @ dense.T
    actual = rows // 128 + (rows % 128 != 0)
    splits = (
        1
        if actual >= 1024
        else min(
            range(1, min(tiles, 8) + 1),
            key=lambda part: math.ceil(actual * part / 256) * math.ceil(tiles / part),
        )
    )
    partial = d.output(splits * rows * m)
    h1 = d.output(32 * k)
    h2 = d.output(32 * k)
    sc = d.output(64)
    f = d.output(tiles * 4224)
    meta2 = d.output(tiles * 64)
    inp = d.upload(a)
    ds = d.upload(desc)
    grid = (actual, splits, 1)
    common = [ds, 1, rows, k, m, partial]
    body = {
        "int8": [("salt_v2_imma_rows16_f32", grid, [inp, *common])],
        "imma2": [
            (
                "salt_v2_imma2_split_act",
                (tiles, (m + 7) // 8, 1),
                [inp, f, meta2, m, k],
            ),
            (
                "salt_v2_imma2_rows" + str(8 if m <= 8 else 16) + "_f32",
                grid,
                [f, meta2, *common],
            ),
        ],
        "f16": [
            (
                "salt_v2_mma_split_act",
                ((m + 7) // 8 * 8, min(tiles, 8), 1),
                [inp, h1, h2, sc, m, k],
            ),
            (
                "salt_v2_mma_rows" + str(16 if m <= 16 else 64) + "_f32",
                grid,
                [h1, h2, sc, *common],
            ),
        ],
    }
    if m > 16:
        body = {k: v for k, v in body.items() if k == "f16"}
    if splits > 1:
        for ops in body.values():
            ops.append(
                (
                    "salt_v2_mma_reduce",
                    ((rows * m + 255) // 256, 1, 1),
                    [partial, ds, 1, rows, m, splits],
                )
            )
    return output, body, dense, splits, nz * 56 + meta.nbytes


def test(d, stream, events, mods, case, reps, nodes):
    m, rows, k, style = case
    out, body, dense, splits, payload = setup(d, *case)
    graphs = {}
    expected = {}
    measurements = {}
    for version, mod in mods.items():
        for key, ops in body.items():
            for name, grid, args in ops:
                d.launch(mod, name, grid, 256, args)
            graph, ex = c_void_p(), c_void_p()
            d.call("cuStreamBeginCapture_v2", stream, 0)
            for _ in range(nodes):
                for name, grid, args in ops:
                    d.launch(mod, name, grid, 256, args, capture=stream)
            d.call("cuStreamEndCapture", stream, byref(graph))
            d.call("cuGraphInstantiateWithFlags", byref(ex), graph, c_uint64(0))
            d.call("cuGraphDestroy", graph)
            d.call("cuMemsetD32_v2", out, 0x7FC00000, c_uint64(m * rows))
            d.call("cuCtxSynchronize")
            d.call("cuGraphLaunch", ex, stream)
            d.call("cuStreamSynchronize", stream)
            words = d.read(out, m * rows)
            ref = expected.setdefault("integer" if key != "f16" else key, words)
            mismatches = int((words != ref).sum())
            peak = None
            if dense is not None:
                err = np.abs(dense - words.view(np.float32).reshape(m, rows))
                peak = float(
                    (err.max(axis=1) / np.maximum(1.0, np.abs(dense).max(axis=1))).max()
                )
                assert np.isfinite(peak) and peak < 1e-5, (case, key, version, peak)
            if mismatches:
                index = np.flatnonzero(words != ref)[0]
                raise ValueError(
                    (case, key, version, mismatches, index, ref[index], words[index])
                )
            tag = version + "-" + key
            graphs[tag] = ex
            measurements[tag] = {
                "sha256": digest(words),
                "errors": mismatches,
                "peak_relative": peak,
                "us": [],
            }
    for repeat in range(reps):
        order = list(graphs)
        if repeat % 2:
            order = order[::-1]
        for tag in order:
            start, end = events
            d.call("cuEventRecord", start, stream)
            d.call("cuGraphLaunch", graphs[tag], stream)
            d.call("cuEventRecord", end, stream)
            d.call("cuEventSynchronize", end)
            elapsed = c_float()
            d.call("cuEventElapsedTime", byref(elapsed), start, end)
            assert elapsed.value > 0
            measurements[tag]["us"].append(elapsed.value * 1000 / nodes)
    for tag, ex in graphs.items():
        d.call("cuGraphExecDestroy", ex)
        if reps:
            measurements[tag]["median_us"] = st.median(measurements[tag]["us"])
    result = {
        "m": m,
        "n": rows,
        "k": k,
        "planes": style,
        "bytes": payload,
        "splits": splits,
        "nodes": nodes,
        "measurements": measurements,
    }
    print(json.dumps(result, allow_nan=False), flush=True)
    d.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ptx", nargs="+", type=Path)
    p.add_argument(
        "--mode", choices=["quick", "verify", "shapes", "fine"], default="quick"
    )
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--nodes", type=int, default=2)
    args = p.parse_args()
    if not (0 <= args.reps <= 50 and 1 <= args.nodes <= 50):
        p.error("expected 0..50 repetitions and 1..50 graph nodes")
    if not __debug__:
        raise SystemExit("this verification script requires assertions")
    mods = {f"image{i}": x.resolve(strict=True) for i, x in enumerate(args.ptx)}
    if len({digest(x.read_bytes()) for x in mods.values()}) != len(mods):
        raise ValueError("duplicate image bytes")
    print(json.dumps({k: digest(v.read_bytes()) for k, v in mods.items()}), flush=True)
    cases = {
        "quick": [
            (8, 160, 5120, "ragged"),
            (16, 512, 5120, "mixed"),
            (17, 160, 1024, "3"),
        ],
        "verify": [
            (1, 16, 256, "1"),
            (2, 64, 768, "2"),
            (3, 144, 1024, "3"),
            (4, 256, 5120, "mixed"),
            (5, 32, 17408, "3"),
            (7, 112, 1792, "ragged"),
            (8, 144, 5120, "ragged"),
            (9, 256, 1280, "2"),
            (15, 192, 2048, "1"),
            (16, 128, 5120, "3"),
            (16, 256, 1024, "ragged"),
            (17, 80, 256, "1"),
            (26, 144, 5120, "mixed"),
            (64, 160, 768, "ragged"),
        ],
        "shapes": [
            (m, n, k, style)
            for m in [8, 16]
            for n, k in [(5120, 6144), (14336, 5120), (34816, 5120), (5120, 17408)]
            for style in ["mixed", "3"]
        ],
        "fine": [(m, 5120, 5120, "mixed") for m in [1, 2, 4, 8, 12, 16, 26, 64]],
    }[args.mode]
    d = Driver()
    stream = c_void_p()
    events = [c_void_p(), c_void_p()]
    d.call("cuStreamCreate", byref(stream), 1)
    for e in events:
        d.call("cuEventCreate", byref(e), 0)
    for case in cases:
        test(d, stream, events, mods, case, args.reps, args.nodes)
    for e in events:
        d.call("cuEventDestroy_v2", e)
    d.call("cuStreamDestroy_v2", stream)


if __name__ == "__main__":
    main()
