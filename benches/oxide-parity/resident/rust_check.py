#!/usr/bin/env python3
"""Run resident Rust host compositions alone or against a pinned Oxide image."""

import argparse
import ctypes as ct
import hashlib
import importlib.util
from pathlib import Path
import subprocess

import numpy as np
import compare as fixture


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "launch_abi", ROOT / "crates/tritium-cuda-kernels/launch_abi.py")
abi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(abi)
WIRE = {"f32": "<f4", "u32": "<u4", "i32": "<i4",
        "f16": "<f2", "bf16": "<u2", "i8": "i1", "u8": "u1"}


def reference(binary, name, fields, grid, threads, args, outputs):
    header = [f"{grid[0]} {grid[1]} {threads}"]
    payload = bytearray()
    if len(fields) != len(args) or not outputs or outputs != sorted(set(outputs)):
        raise ValueError(f"{name} bad arguments")
    for index, ((field, kind), v) in enumerate(zip(fields, args)):
        ptr = kind.startswith("*")
        writable = kind.startswith("*mut ")
        if not ptr:
            code = kind
        else:
            code = kind.split()[-1]
            if code == "u16":
                code = "bf16" if field.endswith("_codebook") else "f16"
        if index in outputs and not writable:
            raise ValueError(f"{name} output {field} is read-only")
        if v is None and ptr and index not in outputs:
            a = np.array([], dtype=WIRE[code])
        elif ptr:
            if not isinstance(v, np.ndarray) or v.dtype != np.dtype(WIRE[code]) or not v.flags.c_contiguous:
                raise ValueError(f"{name} invalid {field} array")
            if writable and index not in outputs and not name.startswith("dflash_w4_block"):
                raise ValueError(f"{name} unchecked output {field}")
            a = v
        else:
            if (code == "f32" and not isinstance(v, float)) or (code != "f32" and type(v) is not int):
                raise ValueError(f"{name} invalid scalar {field}")
            a = np.array([v], dtype=WIRE[code])
        header.append(f"{code} {a.size} {'out' if index in outputs else 'in'}")
        payload.extend(a.tobytes())
    raw = ("\n".join(header)+"\n\n").encode()+payload
    data = subprocess.run([binary, name], input=raw, stdout=subprocess.PIPE, timeout=20,
                          check=True).stdout
    if len(data) != sum(args[i].nbytes for i in outputs):
        raise ValueError(f"{name} Rust response length")
    result = []
    for i in outputs:
        value = np.frombuffer(data, dtype=args[i].dtype, count=args[i].size)
        result.append(value)
        data = data[args[i].nbytes:]
    return result


def check(name, actual, expected, exact=False):
    maximum = 0.
    for a, b in zip(actual, expected, strict=True):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError("wrong output type or length")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"nonfinite {name}")
        if not exact and a.dtype == np.float32:
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=name)
            maximum = max(maximum, float(np.max(np.abs(a-b))))
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    return maximum


def dense_projections(compare):
    # Dyadic products and small integers are exactly representable in the MMA
    # accumulator. Exercise both sides of the 16-token boundary, the last
    # partial grid tile and the final 64-column scale block of a split.
    rng = np.random.default_rng(593)
    for m, n, k, splits in [(1, 16, 64, 1), (8, 32, 192, 1), (16, 144, 256, 1),
                             (17, 48, 320, 1), (23, 144, 576, 2),
                             (33, 32, 960, 3), (64, 128, 1024, 4)]:
        padded = ((m+7)//8)*8
        x = rng.integers(-4, 5, (m, k)).astype(np.float32)
        x[0] = 0
        x[0, -1] = 1
        staged = np.zeros((padded, k), np.float16)
        staged[:m] = x.reshape(m, -1, 4, 4, 4).swapaxes(2, 3).reshape(m, k)
        compare("dflash_split_act", (padded, 1),
                [x.ravel(), np.full(staged.size, np.nan, np.float16), m, k], [1],
                dense=[staged.ravel()])
        suffix = "16" if m <= 16 else "64"
        stride = n+3
        expected = np.full((m, stride), -999., np.float32)
        result = np.full(expected.size, -999., np.float32)
        weight = rng.integers(-127, 128, (n, k), dtype=np.int8)
        scales = np.full(n, 0.125, np.float32)
        expected[:, :n] = (x.astype(np.float64) @ weight.T)*scales
        compare("dflash_w8_rows"+suffix, (n//16, 1),
                [weight.ravel(), scales, staged.ravel(), result, n, k, m, stride],
                [3], 128, dense=[expected.ravel()])
        # Encode from signed logical values using the checkpoint loader's
        # even/odd nibble grouping, independent of the Rust decoder.
        trits = rng.integers(-7, 8, (n, k), dtype=np.int8)
        trits[:, -1] = 7
        lanes = (trits+8).astype(np.uint8).reshape(-1, 4, 2).transpose(0, 2, 1)
        packed = (lanes[:, :, ::2] | (lanes[:, :, 1::2] << 4)).ravel()
        scale = rng.integers(1, 5, (n, k//64)).astype(np.float16)/np.float16(8)
        w = trits.astype(np.float64)*scale.repeat(64, axis=1)
        expected[:, :n] = x.astype(np.float64) @ w.T
        partials = np.empty((splits, m, n), np.float32)
        for i in range(splits):
            first = k//256*i//splits*256
            last = k if i+1 == splits else k//256*(i+1)//splits*256
            partials[i] = x[:, first:last].astype(np.float64) @ w[:, first:last].T
        np.testing.assert_array_equal(partials.sum(0), expected[:, :n])
        compare("dflash_w4_block"+suffix, ((n+127)//128, splits),
                [packed, scale.ravel(), staged.ravel(), result, fixture.output(partials.size),
                 n, k, m, stride], [4 if splits > 1 else 3],
                dense=[partials.ravel() if splits > 1 else expected.ravel()])
        if splits > 1:
            compare("dflash_reduce", ((m*n+255)//256, 1),
                    [partials.ravel(), result, n, m, splits, stride], [1],
                    dense=[expected.ravel()])


def boundary(compare, name):
    if name == "dflash":
        dense_projections(compare)
        values = np.tile(np.array([0, 3, 3, 1, 0, 3, 1, 2], np.float32), 3)
        ids = np.arange(24, 0, -1, dtype=np.uint32)
        compare("dflash_topk", (1, 3), [values, ids, 8, 8, 8, 3, fixture.output(9),
                fixture.output(9, np.uint32)], [6, 7], dense=[np.full(9, 3., np.float32),
                np.array([19, 22, 23, 11, 14, 15, 3, 6, 7], np.uint32)])
        for causal in (0, 1):
            for window in (0, 7, 512):
                end = 518
                compare("dflash_attention", (4, 5), [
                    fixture.floats(5*512), fixture.floats(end*256), fixture.floats(end*256),
                    fixture.output(5*512), end-5, 5, causal, window, 4, 2, 0.1], [3], 128, 4*end)
    else:
        compare("q35_argmax_final", (2, 1), [np.array([2, 2, 2, 2, np.nan, 1], np.float32),
                np.array([4, 8, 5, -1, 29, 3], np.int32), 3, fixture.output(2, np.uint32)],
                [3], dense=[np.array([8, 3], np.uint32)])
        for inverse in (0, 1):
            data = fixture.floats(3*128)
            sign = fixture.floats(128)
            h = np.ones((1, 1))
            for _ in range(7):
                h = np.block([[h, h], [h, -h]])
            mat = (h*np.where(sign < 0, -1, 1))/8
            expected = data.reshape(3, -1) @ (mat if inverse else mat.T)
            compare("q35_signed_fwht_rows", (1, 3),
                    [data, fixture.output(data.size), sign, 128, 128, 0.125, inverse], [1], 128, 512,
                    dense=[expected.ravel().astype(np.float32)], exact=False)


def exercise(module, binary, loaded=None):
    fields = abi.signatures(module)
    seen = set()
    count = 0

    def compare(name, grid, args, outputs, threads=256, shared=0, *, dense=None, exact=True):
        nonlocal count
        expected = reference(binary, name, fields[name], grid, threads, args, outputs)
        check(name, expected, expected)
        if dense is not None:
            check(name, expected, dense, exact=exact)
        error = None
        if loaded is not None:
            got = fixture.launch(loaded, name, grid, threads, shared, args, outputs)
            error = check(name, got, expected, exact=dense is not None and exact)
        seen.add(name)
        count += 1
        print(name, grid, "CPU" if error is None else f"CUDA max_abs {error:.8g}", flush=True)

    fixture.rng = np.random.default_rng(700)
    {"qwen35_decode": fixture.qwen35, "dflash": fixture.dflash}[module](compare)
    boundary(compare, module)
    if seen != set(fields):
        raise ValueError(f"missing kernels {set(fields)-seen}")
    print(module, len(seen), "kernels", count, "cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("module", choices=("qwen35_decode", "dflash"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--target", choices=("sm_75", "sm_80", "sm_89"), default="sm_89")
    args = parser.parse_args()
    abi.verify_source()
    print("host", hashlib.sha256(args.binary.read_bytes()).hexdigest())
    if not args.image:
        exercise(args.module, args.binary.resolve())
        return
    image = args.image.read_bytes()
    abi.verify_module(args.module, image.decode(), args.target)
    print("PTX", hashlib.sha256(image).hexdigest())
    ctx = fixture.ptr()
    module = fixture.ptr()
    fixture.call("cuInit", 0)
    fixture.call("cuDevicePrimaryCtxRetain", ct.byref(ctx), 0)
    try:
        fixture.call("cuCtxSetCurrent", ctx)
        fixture.call("cuModuleLoadData", ct.byref(module), ct.c_char_p(image))
        try:
            exercise(args.module, args.binary.resolve(), module)
        finally:
            fixture.call("cuModuleUnload", module)
    finally:
        fixture.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    main()
