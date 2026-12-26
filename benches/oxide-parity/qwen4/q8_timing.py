"""Paired CUDA events on repeated Qwen4 Q8 graph nodes, not model throughput."""

import argparse
import json
import os
from ctypes import byref, c_float, c_uint64, c_void_p
from pathlib import Path
from statistics import median

import numpy as np
import check_abi
from device_checks import Driver, compare
from paired import admit, require, sample

NODES = 128


def capture(d, stream, module, n, inputs, y, tile, nodes):
    graph, executable = c_void_p(), c_void_p()
    if tile:
        launch = (module, "q8_2048_entry", (n, 1, 1), 128, [*inputs, y])
    else:
        launch = (
            module,
            "q4r_gemv_q8_warp",
            ((n + 7) // 8, 1, 1),
            256,
            [*inputs, y, n, 2048],
        )
    # Resolve, load, and JIT before capture, then verify the replay itself.
    d.launch(*launch)
    d.call("cuStreamBeginCapture_v2", stream, 0)
    for _ in range(nodes):
        d.launch(*launch, capture=stream)
    d.call("cuStreamEndCapture", stream, byref(graph))
    d.call("cuGraphInstantiateWithFlags", byref(executable), graph, c_uint64(0))
    d.call("cuGraphDestroy", graph)
    d.call("cuMemsetD32_v2", y, 0x7FC00000, c_uint64(n))
    d.call("cuCtxSynchronize")
    d.call("cuGraphLaunch", executable, stream)
    d.call("cuStreamSynchronize", stream)
    return executable


def timing(out, check, prior, target="sm_89"):
    tile = check_abi.include_tile(target, check=check)
    check_abi.verify(out, target)
    if prior:
        check_abi.typed_entries(prior, target)
    if not check:
        admit()
    d = Driver()
    stream, start, stop = c_void_p(), c_void_p(), c_void_p()
    d.call("cuStreamCreate", byref(stream), 1)
    for event in (start, stop):
        d.call("cuEventCreate", byref(event), 0)
    n, k = 2048, 2048
    rng = np.random.default_rng(42)
    inputs = [
        d.upload(rng.integers(-128, 128, (n, k), dtype=np.int8)),
        d.upload(rng.uniform(0.0001, 1.0, (n, k // 32)).astype(np.float16)),
        d.upload(rng.normal(size=k).astype(np.float32)),
    ]
    graphs, outputs = {}, []
    modules = [
        ("scalar_rust", "qwen4_resident.ptx"),
        ("oxide", "qwen4_oxide.ptx"),
    ]
    if tile:
        modules.append(("tile", "tile.cubin"))
    if prior:
        modules.append(("prior", prior.resolve()))
    for key, module in modules:
        y = d.output(n)
        graphs[key] = capture(
            d, stream, out / module, n, inputs, y, key == "tile", 2 if check else NODES
        )
        outputs.append(d.read(y, n))
    compare("Q8 graph replay", outputs)
    if not check:
        pairs = []
        for i in range(62):
            if i % 10 == 0:
                require(not sample(os.getpid())["other"], "competing compute")
            order = list(graphs)
            if i % 2:
                order.reverse()
            row = {}
            for key in order:
                elapsed = c_float()
                d.call("cuEventRecord", start, stream)
                d.call("cuGraphLaunch", graphs[key], stream)
                d.call("cuEventRecord", stop, stream)
                d.call("cuEventSynchronize", stop)
                d.call("cuEventElapsedTime", byref(elapsed), start, stop)
                require(0 < elapsed.value < 1000, "invalid event interval")
                row[key] = elapsed.value * 1000 / NODES
            if i >= 2:
                pairs.append(row)
        require(not sample(os.getpid())["other"], "competing compute")
        print(
            json.dumps(
                {
                    "shape": [n, k],
                    "nodes": NODES,
                    "us": pairs,
                    "median_us": {key: median(p[key] for p in pairs) for key in graphs},
                }
            )
        )
    for graph in graphs.values():
        d.call("cuGraphExecDestroy", graph)
    for event in (start, stop):
        d.call("cuEventDestroy_v2", event)
    d.call("cuStreamDestroy_v2", stream)
    d.clear()
    for module in d.modules.values():
        d.call("cuModuleUnload", module)
    d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--target", choices=check_abi.TARGETS, default="sm_89")
    p.add_argument("--prior", type=Path, help="additional reference Q8 PTX")
    p.add_argument("--check", action="store_true", help="correctness only; do not time")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    timing(**vars(p.parse_args()))
