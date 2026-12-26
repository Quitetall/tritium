"""Paired graph replays of exact floating layouts on real weights and synthetic inputs."""

import argparse
import json
import os
from ctypes import byref, c_float, c_uint64, c_void_p
from pathlib import Path
from statistics import median

import numpy as np
from compare import Driver, digest, image_entries, names, pack, rows, score, unpack
from paired import admit, require, sample

NODES = 64


def graphs(d, stream, image, codes, scales, x, expected, compiled):
    n, _t, p, _ = codes.shape
    m, k = x.shape
    wscale = d.upload(scales)
    activations = d.upload(x)
    for layout in names(p):
        if layout == "dot":
            continue
        table = pack(codes, layout)
        require(
            np.array_equal(unpack(table, layout, p), codes), "layout roundtrip failed"
        )
        payload = d.upload(table)
        for warps in [4, 8]:
            key = f"{layout}_p{p}_w{warps}"
            output = d.output(n * m)
            args = (
                image,
                f"{layout}_p{p}",
                ((n + warps - 1) // warps, (m + 1) // 2, 1),
                32 * warps,
                [activations, payload, wscale, output, n, k, m],
            )
            d.launch(*args)
            require(
                np.array_equal(d.read(output, n * m), expected),
                f"wrong arithmetic {key}",
            )
            graph, exe = c_void_p(), c_void_p()
            d.call("cuStreamBeginCapture_v2", stream, 0)
            for _ in range(NODES):
                d.launch(*args, capture=stream)
            d.call("cuStreamEndCapture", stream, byref(graph))
            d.call("cuGraphInstantiateWithFlags", byref(exe), graph, c_uint64(0))
            d.call("cuGraphDestroy", graph)
            compiled[key] = exe
            d.call("cuMemsetD32_v2", output, 0x7FC00000, c_uint64(n * m))
            d.call("cuCtxSynchronize")
            d.call("cuGraphLaunch", exe, stream)
            d.call("cuStreamSynchronize", stream)
            require(
                np.array_equal(d.read(output, n * m), expected), f"wrong replay {key}"
            )


def measure(d, stream, begin, end, compiled):
    pairs = []
    for i in range(32):
        if i % 8 == 0:
            require(not sample(os.getpid())["other"], "competing compute")
        order = list(compiled)
        shift = (i // 2) % len(order)
        order = order[shift:] + order[:shift]
        if i % 2:
            order.reverse()
        record = {}
        for key in order:
            interval = c_float()
            d.call("cuEventRecord", begin, stream)
            d.call("cuGraphLaunch", compiled[key], stream)
            d.call("cuEventRecord", end, stream)
            d.call("cuEventSynchronize", end)
            d.call("cuEventElapsedTime", byref(interval), begin, end)
            require(0 < interval.value < 1000, "invalid event interval")
            record[key] = 1000 * interval.value / NODES
        if i >= 2:
            pairs.append(record)
    require(not sample(os.getpid())["other"], "competing compute")
    return {
        "us": pairs,
        "median_us": {key: median(row[key] for row in pairs) for key in compiled},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("oracle", type=Path)
    cli.add_argument("image", type=Path)
    cli.add_argument("model", type=Path)
    args = cli.parse_args()
    require(
        image_entries(args.image.read_text(), "sm_89")
        == {
            f"{name}_p{p}": ["ptr"] * 4 + ["u32"] * 3
            for p in range(1, 5)
            for name in names(p)
        },
        "wrong signature inventory",
    )
    admit()
    d = Driver()
    stream, begin, end = c_void_p(), c_void_p(), c_void_p()
    d.call("cuStreamCreate", byref(stream), 1)
    for event in (begin, end):
        d.call("cuEventCreate", byref(event), 0)
    rng = np.random.default_rng(319)
    print(
        json.dumps(
            {
                "image": digest(args.image.read_bytes()),
                "oracle": digest(args.oracle.read_bytes()),
                "nodes": NODES,
            }
        ),
        flush=True,
    )
    try:
        for layer in [0, 17, 39]:
            for matrix, n in [("gate_up", 1024), ("down", 2048)]:
                codes, scales, info = rows(args.model, layer, matrix, n)
                for m in [1, 2, 3, 4, 8]:
                    x = rng.normal(size=(m, codes.shape[1] * 256)).astype("<f4")
                    expected = score(args.oracle, codes, scales, x)
                    compiled = {}
                    try:
                        graphs(
                            d, stream, args.image, codes, scales, x, expected, compiled
                        )
                        record = measure(d, stream, begin, end, compiled)
                        print(
                            json.dumps(
                                dict(
                                    info,
                                    m=m,
                                    n=n,
                                    k=x.shape[1],
                                    expected=digest(expected.tobytes()),
                                    **record,
                                )
                            ),
                            flush=True,
                        )
                    finally:
                        for exe in compiled.values():
                            d.call("cuGraphExecDestroy", exe)
                        d.clear()
    finally:
        for event in (begin, end):
            d.call("cuEventDestroy_v2", event)
        d.call("cuStreamDestroy_v2", stream)
        for module in d.modules.values():
            d.call("cuModuleUnload", module)
        d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    main()
