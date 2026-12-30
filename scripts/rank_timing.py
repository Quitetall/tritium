"""CPU-only paired diagnostics on trained banks. No hardware qualification."""

import time
from statistics import median

import torch


@torch.no_grad()
def benchmark(model, w, bank, router, tests):
    batches = [x[8:16, :64] for x in tests]

    def route(x):
        return router.nearest(torch.bincount(x.flatten(), minlength=256).float() / 512)[
            1
        ]

    fused = {k: w + bank.correction(k) for k in set(map(route, batches))}
    times = {"base": [], "cache": [], "live": []}
    for i in range(18):
        for name in list(times)[:: 1 if i % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            for x in batches:
                weight = (
                    w
                    if name == "base"
                    else fused[route(x)]
                    if name == "cache"
                    else w + bank.correction(route(x))
                )
                y = model(x, weight)
            elapsed = time.perf_counter_ns() - start
            if not torch.isfinite(y).all():
                raise ValueError("benchmark drift")
            if i >= 3:
                times[name].append(elapsed / len(batches) / 1e6)
    return {
        "ms": {k: median(v) for k, v in times.items()},
        "samples": times,
        "cache_bytes": sum(v.nbytes for v in fused.values()),
    }
