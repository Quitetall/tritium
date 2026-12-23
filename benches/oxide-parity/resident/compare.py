"""Resident CUDA fixtures and driver calls, shared with the CPU Rust checks."""

import ctypes as ct
from pathlib import Path
import sys

import numpy as np

lib = None
ptr = ct.c_void_p
rng = np.random.default_rng(700)


def call(name, *args):
    global lib
    if lib is None:
        lib = ct.CDLL("libcuda.so.1")
    status = getattr(lib, name)(*args)
    if status:
        raise RuntimeError(f"{name} failed with CUDA status {status}")


def launch(module, name, grid, threads, shared, args, outputs):
    func = ptr()
    call("cuModuleGetFunction", ct.byref(func), module, name.encode())
    buffers = []
    params = []
    try:
        for arg in args:
            if isinstance(arg, np.ndarray):
                assert arg.flags.c_contiguous
                p = ptr()
                call("cuMemAlloc_v2", ct.byref(p), ct.c_size_t(arg.nbytes))
                buffers.append(p)
                call(
                    "cuMemcpyHtoD_v2", p, ptr(arg.ctypes.data), ct.c_size_t(arg.nbytes)
                )
            elif arg is None:
                p = ptr()
            elif isinstance(arg, float):
                p = ct.c_float(arg)
            else:
                p = ct.c_int(arg)
            params.append(p)
        raw = (ptr * len(params))(*(ct.addressof(a) for a in params))
        call("cuLaunchKernel", func, *grid, 1, threads, 1, 1, shared, None, raw, None)
        result = []
        for i in outputs:
            data = np.empty_like(args[i])
            call(
                "cuMemcpyDtoH_v2",
                ptr(data.ctypes.data),
                params[i],
                ct.c_size_t(data.nbytes),
            )
            result.append(data)
        return result
    finally:
        for p in buffers:
            call("cuMemFree_v2", p)


def floats(n):
    return rng.uniform(-0.5, 0.5, n).astype(np.float32)


def output(n, dtype=np.float32):
    return np.full(n, np.nan if dtype == np.float32 else 0, dtype=dtype)


def compare(name, grid, args, outputs, threads=256, shared=0):
    results = [launch(m, name, grid, threads, shared, args, outputs) for m in modules]
    for a, b in zip(*results, strict=True):
        if a.dtype == np.float32:
            assert np.isfinite(a).all() and np.isfinite(b).all(), name
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    print(name, grid, "PASS", flush=True)


def qwen35(c=compare):
    for m in [1, 5]:
        suffix = "" if m == 1 else "_rows"
        h, kv, d = 4, 2, 128
        q = m * h * d
        k = m * kv * d
        ctrl = np.zeros(m * 4, np.int32)
        ctrl[::4] = np.arange(m)
        c(
            "q35_add_rmsnorm",
            (m, 1),
            [floats(q), floats(q), floats(h * d), output(q), h * d, 1e-5, 1, 1],
            [0, 3],
        )
        c(
            "q35_attn_prep" + suffix,
            (h + kv, m),
            [
                floats(2 * q),
                floats(k),
                floats(k),
                floats(d),
                floats(d),
                floats(32),
                output(q),
                output(q),
                output(k),
                output(k),
                ctrl,
                h,
                kv,
                d,
                64,
                1e-5,
            ],
            [6, 7, 8, 9],
            128,
            4 * d,
        )
        c(
            "q35_attention" + suffix,
            (h, m),
            [floats(q), floats(k), floats(k), output(q), ctrl, h, kv, d, 0.1],
            [3],
            128,
            4 * m,
        )
        width = 2 * kv * d + h * d
        for commit in [1] if m == 1 else [0, 1]:
            c(
                "q35_deltanet_conv" + suffix,
                (width // 256, 1),
                [
                    floats(width * m),
                    floats(width * 4),
                    floats(width * 4),
                    output(width * m),
                    width,
                    4,
                ]
                + ([m, commit] if suffix else []),
                [1, 3],
            )
        c(
            "q35_deltanet_prep" + suffix,
            (kv + 1, m),
            [
                floats(width * m),
                floats(h * m),
                floats(h * m),
                floats(h),
                floats(h),
                output(k),
                output(k),
                output(h * m),
                output(h * m),
                kv,
                h,
                d,
                0.125,
                1e-6,
            ]
            + ([width] if suffix else []),
            [5, 6, 7, 8],
            128,
        )
        c(
            "q35_gated_rmsnorm" + suffix,
            (h, m),
            [floats(q), floats(q), floats(d), output(q), d, 1e-5],
            [3],
            128,
        )
    c("q35_sigmoid_mul", (3, 1), [floats(521), floats(521), 521], [0])
    c("q35_swiglu", (3, 1), [floats(521), floats(521), output(521), 521], [2])
    c(
        "q35_dense_gemv_rows",
        (23, 3),
        [floats(23 * 257), floats(3 * 257), output(69), 23, 257],
        [2],
    )
    c(
        "q35_signed_fwht_rows",
        (2, 3),
        [floats(1536), output(1536), floats(512), 512, 256, 0.0625, 0],
        [1],
        256,
        1024,
    )
    c(
        "q35_argmax_partial",
        (2, 3),
        [floats(519 * 3), 519, output(6), output(6, np.int32)],
        [2, 3],
    )
    c(
        "q35_argmax_final",
        (3, 1),
        [floats(6), np.arange(6, dtype=np.int32), 2, output(3, np.uint32)],
        [3],
    )


def dflash(c=compare):
    for m in [9, 33]:
        n, k = 32, 512
        padded = (m + 7) // 8 * 8
        suffix = "16" if m <= 16 else "64"
        c(
            "dflash_split_act",
            (padded, 1),
            [floats(m * k), output(padded * k, np.float16), m, k],
            [1],
        )
        act = floats(padded * k).astype(np.float16)
        c(
            "dflash_w8_rows" + suffix,
            (n // 16, 1),
            [
                rng.integers(-127, 128, n * k, dtype=np.int8),
                floats(n),
                act,
                output(m * n),
                n,
                k,
                m,
                n,
            ],
            [3],
            128,
        )
        for splits in [1, 2]:
            c(
                "dflash_w4_block" + suffix,
                (1, splits),
                [
                    rng.integers(0, 256, n * k // 2, dtype=np.uint8),
                    floats(n * k // 64).astype(np.float16),
                    act,
                    output(m * n),
                    output(splits * m * n),
                    n,
                    k,
                    m,
                    n,
                ],
                [3 if splits == 1 else 4],
            )
        c(
            "dflash_reduce",
            ((n * m + 255) // 256, 1),
            [floats(2 * m * n), output(m * n), n, m, 2, n],
            [1],
        )
    c(
        "dflash_concat_features",
        (3, 1),
        [floats(3 * 5 * 64), output(3 * 4 * 64), 3, 4, 64, 5],
        [1],
    )
    c(
        "dflash_norm_rope",
        (2, 4),
        [
            floats(4 * 512),
            512,
            0,
            floats(128),
            floats(64),
            output(1024),
            256,
            3,
            1e-5,
            output(1024),
            256,
        ],
        [5, 9],
        128,
    )
    for causal in [0, 1]:
        c(
            "dflash_attention",
            (4, 5),
            [
                floats(5 * 512),
                floats(8 * 256),
                floats(8 * 256),
                output(5 * 512),
                3,
                5,
                causal,
                4,
                4,
                2,
                0.1,
            ],
            [3],
            128,
            32,
        )
    c("dflash_swiglu_fused", (2, 1), [floats(1024), output(512), 128, 4], [1])
    c(
        "dflash_grouped_conv",
        (2, 1),
        [floats(512), floats(96), 24, 0, floats(384), output(512), 4, 128, 16, 3],
        [5],
    )
    c(
        "dflash_topk",
        (2, 3),
        [floats(3 * 512), None, 512, 512, 256, 8, output(48), output(48, np.uint32)],
        [6, 7],
    )
    c(
        "dflash_select_path",
        (1, 1),
        [
            floats(32),
            np.arange(32, dtype=np.uint32),
            floats(256),
            64,
            (floats(32 * 64).view(np.uint32) >> 16).astype(np.uint16),
            (floats(32 * 64).view(np.uint32) >> 16).astype(np.uint16),
            0,
            output(4, np.uint32),
            4,
            8,
            64,
        ],
        [7],
    )


if __name__ == "__main__":
    call("cuInit", 0)
    context = ptr()
    call("cuDevicePrimaryCtxRetain", ct.byref(context), 0)
    call("cuCtxSetCurrent", context)
    modules = []
    try:
        if len(sys.argv) != 4 or Path(sys.argv[2]).read_bytes() == Path(sys.argv[3]).read_bytes():
            raise ValueError("two different comparison images required")
        for image in sys.argv[2:]:
            mod = ptr()
            call("cuModuleLoad", ct.byref(mod), str(Path(image).resolve()).encode())
            modules.append(mod)
        if len(modules) != 2:
            raise ValueError("incomplete pair")
        {"qwen35_decode": qwen35, "dflash": dflash}[sys.argv[1]]()
    finally:
        for module in modules:
            call("cuModuleUnload", module)
        call("cuDevicePrimaryCtxRelease_v2", 0)
