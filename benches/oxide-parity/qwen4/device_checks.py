"""Small real-device ABI checks. Python only launches pre-built device code."""

import argparse
import subprocess
from ctypes import CDLL, byref, c_float, c_uint32, c_uint64, c_void_p, cast
from pathlib import Path

import numpy as np


class Driver:
    def __init__(self):
        self.lib = CDLL("libcuda.so.1")
        self.context = c_void_p()
        self.call("cuInit", 0)
        self.call("cuDevicePrimaryCtxRetain", byref(self.context), 0)
        self.call("cuCtxSetCurrent", self.context)
        self.buffers = []
        self.modules = {}

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: CUDA status {rc}")

    def upload(self, a):
        if not a.flags.c_contiguous or not a.nbytes:
            raise ValueError("expected contiguous storage")
        p = c_uint64()
        self.call("cuMemAlloc_v2", byref(p), c_uint64(a.nbytes))
        self.buffers.append(p)
        self.call("cuMemcpyHtoD_v2", p, c_void_p(a.ctypes.data), c_uint64(a.nbytes))
        return p

    def clear(self):
        for p in self.buffers:
            self.call("cuMemFree_v2", p)
        self.buffers.clear()

    def function(self, module, name):
        if module not in self.modules:
            m = c_void_p()
            self.call("cuModuleLoad", byref(m), bytes(module))
            self.modules[module] = m
        f = c_void_p()
        self.call("cuModuleGetFunction", byref(f), self.modules[module], name.encode())
        return f

    def launch(self, module, name, grid, block, args, shared=0, *, capture=None):
        values = [c_uint32(x) if isinstance(x, int) else x for x in args]
        ptrs = (c_void_p * len(values))(*(cast(byref(x), c_void_p) for x in values))
        self.call(
            "cuLaunchKernel",
            self.function(module, name),
            *grid,
            block,
            1,
            1,
            shared,
            capture,
            ptrs,
            None,
        )
        if capture is None:
            self.call("cuCtxSynchronize")

    def output(self, count):
        return self.upload(np.full(count + 8, 0x7FC00000, np.uint32))

    def read(self, ptr, count):
        a = np.empty(count + 8, np.uint32)
        self.call("cuMemcpyDtoH_v2", c_void_p(a.ctypes.data), ptr, c_uint64(a.nbytes))
        if (a[count:] != 0x7FC00000).any() or not np.isfinite(
            a[:count].view(np.float32)
        ).all():
            raise ValueError("invalid output or guard")
        return a[:count]


def compare(name, outputs):
    for trial in outputs[1:]:
        if not np.array_equal(outputs[0], trial):
            diff = np.flatnonzero(outputs[0] != trial)
            raise ValueError(f"{name}: {len(diff)} different words, first {diff[0]}")
    print(name, len(outputs[0]), "words exact", flush=True)


def host(executable, kind, rows, k, x, weights, scales=None, *,
         routes=None, experts=1, group=1, planes=1):
    if routes is None:
        routes = [0] * len(x)
    m = len(routes)
    a = np.ascontiguousarray(x, dtype="<f4")
    if a.size != ((m + group - 1) // group) * k:
        raise ValueError("wrong logical input shape")
    data = a.tobytes() + np.array(routes, dtype="<u4").tobytes() + weights.tobytes()
    if scales is not None:
        data += scales.astype("<f2", copy=False).tobytes()
    result = subprocess.run([executable, kind, str(rows), str(k), str(m), str(experts),
                             str(group), str(planes)], input=data, check=True,
                            timeout=45, stdout=subprocess.PIPE)
    if len(result.stdout) != rows * m * 4:
        raise ValueError("incomplete Rust reference")
    return np.frombuffer(result.stdout, dtype="<u4")


def bf16_dense(d, rng, out, rust, oracle):
    # Partial last warp group and tile, split outputs and unaligned stride.
    rows, k, cut = 35, 2048, 19
    for m, stride in [(1, k), (3, k + 4), (9, k), (11, k + 1)]:
        weights = rng.normal(size=(rows, k)).astype(np.float32)
        bits = (weights.view(np.uint32) >> 16).astype(np.uint16)
        w = d.upload(bits)
        inputs = rng.normal(size=(m, stride)).astype(np.float32)
        x = d.upload(inputs)
        reference = host(oracle, "dense", rows, k, inputs[:, :k], bits).reshape(m, rows)
        results = [np.concatenate((reference[:, :cut].ravel(), reference[:, cut:].ravel()))]
        for module in (out / "qwen4_resident.ptx", rust):
            y = d.output(m * rows)
            common = [y, rows, k, 0, 0, c_float(1.0)]
            if m == 1:
                d.launch(
                    module,
                    "q4r_gemv_bf16_warp",
                    ((rows + 7) // 8, 1, 1),
                    256,
                    [w, x, *common, cut, cut],
                )
            else:
                # The reference requires aligned float4 reads. Compare
                # identical logical inputs using its legal compact layout.
                step = k if module != rust else stride
                activations = d.upload(inputs[:, :k].copy()) if step != stride else x
                d.launch(
                    module,
                    "q4r_gemv_bf16_warp_rows",
                    ((m + 7) // 8, (rows + 31) // 32, 1),
                    256,
                    [w, activations, step, *common, m, cut, m * cut],
                )
            results.append(d.read(y, m * rows))
        compare(f"bf16 m={m} stride={stride}", results)
        d.clear()


def hc_tiles(d, rng, ref, rust):
    # 4-stream, rank-256 Qwen4 mixer. Cover both tile tails and a full tile.
    h, c, k, rows = 2048, 4, 256, 260
    for m in (1, 2, 3, 4, 9):

        def bf16(n):
            bits = rng.normal(size=n).astype(np.float32).view(np.uint32)
            return d.upload((bits >> 16).astype(np.uint16))

        def floats(n):
            return d.upload(rng.normal(size=n).astype(np.float32))

        w, u = bf16(rows * h * c), bf16(c * h * k)
        xn, inv = floats(m * c * h), floats(m * c)
        low = floats(m * rows)
        results = []
        for module in (ref, rust):
            partial, mixed = d.output(m * rows * c), d.output(m * h)
            d.launch(
                module,
                "q4r_hc_dots_rows",
                ((m + 7) // 8, (rows + 31) // 32, c),
                256,
                [w, xn, inv, partial, rows, h, c, m],
            )
            d.launch(
                module,
                "q4r_hc_up_combine_rows",
                ((h + 7) // 8, (m + 7) // 8, 1),
                256,
                [u, low, rows, xn, mixed, h, c, k, m],
            )
            results.append(
                np.concatenate((d.read(partial, m * rows * c), d.read(mixed, m * h)))
            )
        compare(f"hc tiles m={m}", results)
        d.clear()


def salt_experts(d, rng, out, rust, oracle, planes):
    # Uniform B3, group size 128: cross rank boundaries and exercise tail warps.
    for k, rows, stride, group, routes in (
        (2048, 1024, 0, 1, [2, 0, 3, 2, 0, 3, 2, 0]),
        (512, 2048, 512, 1, [2, 0, 3, 2, 0, 3, 2, 0]),
        (2048, 37, 2048, 4, [2, 0, 3, 2, 0, 3, 2, 0]),
        (2048, 37, 2048, 1, [3] * 8),
        (512, 37, 512, 1, [0] * 7 + [1]),
        (512, 37, 512, 1, [0, 1] * 4),
        (512, 37, 516, 1, [1] * 6 + [0] * 2),
        (1024, 37, 1024, 1, [3] * 5 + [2] * 3),
    ):
        slots, experts = 8, 4
        tiles = experts * rows * (k // 256)
        data = rng.integers(0, 243, (tiles * planes, 52), dtype=np.uint8)
        data[:, 51] = 120 + data[:, 51] % 3
        weights = d.upload(data)
        factors = rng.uniform(0.0, 1.0, size=tiles * planes * 2).astype(np.float16)
        scales = d.upload(factors)
        ranks = np.arange(256, tiles, 256, dtype=np.uint32) * planes
        meta = d.upload(
            np.concatenate((np.full(tiles // 4, 0x55 * (planes - 1), np.uint8), ranks.view(np.uint8)))
        )
        desc = d.upload(
            np.array(
                [
                    weights.value,
                    scales.value,
                    meta.value,
                    0,
                    experts * rows | tiles << 32,
                    planes * tiles | (tiles // 4) << 32,
                    ranks.size,
                    0,
                ],
                np.uint64,
            )
        )
        ids = d.upload(np.array(routes, np.uint32))
        unique, starts, counts = np.unique(
            sorted(routes), return_index=True, return_counts=True
        )
        items = d.upload(np.column_stack((unique, starts, counts)).astype(np.uint32))
        count = d.upload(np.array([len(unique)], np.uint32))
        order = d.upload(np.argsort(routes, kind="stable").astype(np.uint32))
        values = rng.normal(size=max(k, stride) * slots).astype(np.float32)
        x = d.upload(values)
        grouped = group if stride else slots
        inputs = values.reshape(slots, -1)[:slots // grouped, :k]
        table = ((k // 256 * 3 + 3) // 4) * 4
        tail = [rows, experts, group, stride, k, table]
        results = [host(oracle, "b3", rows, k, inputs, data, factors, routes=routes,
                        experts=experts, group=grouped, planes=planes)]
        for module in (out / "salt_v2.ptx", rust):
            y = d.output(slots * rows)
            d.launch(
                module,
                "salt_v2_stream_f32_experts",
                ((rows * slots + 7) // 8, 1, 1),
                256,
                [x, desc, ids, y, slots, *tail],
                512 + 8 * table,
            )
            results.append(d.read(y, slots * rows))
            y = d.output(slots * rows)
            d.launch(
                module,
                "salt_v2_stream_rows_experts",
                ((rows + 7) // 8, 4, 1),
                256,
                [x, desc, items, count, order, y, *tail],
                512 + 8 * table,
            )
            results.append(d.read(y, slots * rows))
        compare(f"P{planes} B3 routed + batched k={k} group={group}", results)
        d.clear()


def verify(out, tile, oracle):
    d = Driver()
    ref, rust = out / "qwen4_resident.ptx", out / "qwen4_oxide.ptx"
    rng = np.random.default_rng(42)
    for n in (1, 9, 257, 2048):
        k = 2048
        codes = rng.integers(-128, 128, (n, k), dtype=np.int8)
        factors = rng.uniform(0.0001, 1.0, (n, k // 32)).astype(np.float16)
        w = d.upload(codes)
        s = d.upload(factors)
        values = rng.normal(size=k).astype(np.float32)
        x = d.upload(values)
        results = [host(oracle, "q8", n, k, values[None, :], codes, factors)]
        for module in (ref, rust):
            y = d.output(n)
            d.launch(
                module,
                "q4r_gemv_q8_warp",
                ((n + 7) // 8, 1, 1),
                256,
                [w, s, x, y, n, k],
            )
            results.append(d.read(y, n))
        compare(f"q8 n={n}", results)
        if tile:
            y = d.output(n)
            d.launch(tile, "q8_2048_entry", (n, 1, 1), 128, [w, s, x, y])
            compare(f"cuTile n={n}", [results[0], d.read(y, n)])
        d.clear()

    # Include tail warps, full and partial tiles, and a non-512 multiple.
    # Include aligned strides as well as the unaligned scalar fallback.
    for k, stride, m in [
        (2048, 2052, 11),
        (512, 516, 11),
        (4096, 4096, 4),
        (2048, 2048, 2),
        (2048, 2048, 3),
        (4096, 4100, 8),
        (512, 512, 1),
        (1536, 1540, 9),
        (768, 772, 4),
    ]:
        n = 35
        codes = rng.integers(-128, 128, (n, k), dtype=np.int8)
        factors = rng.uniform(0.0001, 1.0, (n, k // 32)).astype(np.float16)
        w = d.upload(codes)
        s = d.upload(factors)
        values = rng.normal(size=(m, stride)).astype(np.float32)
        x = d.upload(values)
        results = [host(oracle, "q8", n, k, values[:, :k], codes, factors)]
        for module in (ref, rust):
            y = d.output(m * n)
            d.launch(
                module,
                "q4r_gemv_q8_warp_rows",
                ((m + 7) // 8, (n + 31) // 32, 1),
                256,
                [w, s, x, stride, y, n, n, k, m],
            )
            results.append(d.read(y, m * n))
        compare(f"q8 rows k={k} m={m}", results)
        # Replay decode against the same first row; compare every batch row
        # again with deliberately unaligned activation strides (Rust fallback).
        y = d.output(n)
        d.launch(
            rust, "q4r_gemv_q8_warp", ((n + 7) // 8, 1, 1), 256, [w, s, x, y, n, k]
        )
        compare(f"q8 decode k={k}", [results[0][:n], d.read(y, n)])
        padded = np.pad(values, ((0, 0), (0, 1)))
        unaligned = d.upload(padded)
        y = d.output(m * n)
        d.launch(
            rust,
            "q4r_gemv_q8_warp_rows",
            ((m + 7) // 8, (n + 31) // 32, 1),
            256,
            [w, s, unaligned, stride + 1, y, n, n, k, m],
        )
        compare("q8 unaligned", [results[0], d.read(y, m * n)])
        d.clear()

    for k, rows, stride in [(2048, 1024, 0), (512, 2048, 512)]:
        slots = 8
        routes = [2, 0, 1, 2, 0, 1, 2, 0]
        ids = d.upload(np.array(routes, np.uint32))
        values = rng.normal(size=k * slots).astype(np.float32)
        x = d.upload(values)
        weights = (rng.normal(size=3 * rows * k).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        bf = d.upload(weights)
        trits = rng.integers(0, 3, (4, 3 * 2 * rows * k // 4), dtype=np.uint8)
        data = trits[0] | trits[1] << 2 | trits[2] << 4 | trits[3] << 6
        codes = d.upload(data)
        factors = rng.uniform(0.0, 1.0, size=3 * 2 * rows * k // 128).astype(np.float16)
        scales = d.upload(factors)
        for packed in (0, 1):
            inputs = values[:k] if not stride else values
            results = [host(oracle, "d2" if packed else "dense", rows, k, inputs,
                            data if packed else weights, factors if packed else None,
                            routes=routes, experts=3, group=1 if stride else slots, planes=2)]
            for module in (ref, rust):
                y = d.output(slots * rows)
                d.launch(
                    module,
                    "q4m_experts",
                    (rows // 8, slots, 1),
                    256,
                    [bf, codes, scales, ids, x, y, rows, k, stride, packed],
                )
                results.append(d.read(y, slots * rows))
            compare(f"mtp experts k={k} packed={packed}", results)
        d.clear()

    for m in (1, 2, 3, 4, 127):
        ctrl = d.upload(np.arange(m * 4, dtype=np.int32))
        hc = d.upload(rng.normal(size=m * 8192).astype(np.float32))
        table = d.upload(
            (
                rng.normal(size=m * 4 * 2048).astype(np.float32).view(np.uint32) >> 16
            ).astype(np.uint16)
        )
        hn = d.upload(rng.normal(size=8192).astype(np.float32))
        en = d.upload(rng.normal(size=2048).astype(np.float32))
        results = []
        for module in (ref, rust):
            hx, ex = d.output(m * 8192), d.output(m * 2048)
            d.launch(
                module, "q4m_norm", (m, 2, 1), 256, [hc, table, ctrl, hn, en, hx, ex]
            )
            before = d.read(hx, m * 8192)
            d.launch(module, "q4m_add", (m * 32, 1, 1), 256, [hx, ex])
            results.append(
                np.concatenate((before, d.read(ex, m * 2048), d.read(hx, m * 8192)))
            )
        compare(f"mtp norm/add m={m}", results)
        d.clear()
    hc_tiles(d, rng, ref, rust)
    salt_experts(d, rng, out, rust, oracle, 2)
    bf16_dense(d, rng, out, rust, oracle)
    for planes in (1, 3):
        salt_experts(d, rng, out, rust, oracle, planes)
    for module in d.modules.values():
        d.call("cuModuleUnload", module)
    d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    import check_abi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tile", type=Path)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--target", choices=check_abi.TARGETS, default="sm_89")
    args = parser.parse_args()
    if args.tile and args.target != "sm_89":
        parser.error("the cuTile comparison requires sm_89")
    check_abi.verify(args.out, args.target)
    verify(args.out, args.tile, args.oracle)
