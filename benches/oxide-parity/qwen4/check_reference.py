"""Cross-check the scalar Rust oracle against small, exactly representable matrices."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from device_checks import host


def main(exe):
    rng = np.random.default_rng(1222)
    n, k, experts, m = 9, 512, 4, 8
    ids = [0, 3, 1, 1, 2, 3, 2, 0]
    for group in (1, 4, 8):
        x = rng.integers(-10, 11, size=(m // group, k)).astype(np.float32)

        def check(kind, dense, weights, factors=None, planes=1):
            got = host(exe, kind, n, k, x, weights, factors, routes=ids,
                       experts=experts, group=group, planes=planes)
            reference = np.concatenate([dense[i] @ x[s // group] for s, i in enumerate(ids)])
            if not np.array_equal(got.view(np.float32), reference):
                raise ValueError(f"{kind=} {group=} {planes=}")
            print(kind, group, planes, len(reference), "exact")

        def digits(shape):
            return rng.integers(0, 3, size=shape, dtype=np.uint8)

        codes = rng.integers(-128, 128, size=(experts, n, k), dtype=np.int8)
        values = codes.astype(np.float32)
        check("dense", values, (values.view(np.uint32) >> 16).astype(np.uint16))
        scales = rng.integers(1, 9, size=(experts, n, k // 32)).astype(np.float32) / 8
        check("q8", values * scales.repeat(32, axis=-1), codes, scales)
        trits = digits((experts, 2, n, k))
        weights = np.sum(trits.reshape(-1, 4) * [1, 4, 16, 64], axis=1).astype(np.uint8)
        scales = rng.integers(1, 9, size=(experts, 2, n, k // 128)).astype(np.float32) / 8
        folded = ((trits.astype(np.float32)-1) * scales.repeat(128, axis=-1)).sum(axis=1)
        check("d2", folded, weights, scales, 2)
        for p in (1, 2, 3):
            trits = digits((experts, n, k // 256, p, 256))
            padded = np.pad(trits.reshape(-1, 256), ((0,0), (0,4)), constant_values=1)
            weights = np.sum(padded.reshape(-1,5) * [1,3,9,27,81],axis=1).astype(np.uint8)
            scales = rng.integers(1,9,size=(*trits.shape[:-1],2)).astype(np.float32)/8
            folded = ((trits.astype(np.float32)-1) * scales.repeat(128, axis=-1)).sum(axis=3)
            check("b3", folded.reshape(experts,n,k), weights, scales, p)

    for payload in (b"", b"\0"*32, b"\0"*4096):
        proc = subprocess.run([exe, "q8", "1", "32", "1", "1", "1", "1"],
                              input=payload, capture_output=True, timeout=5)
        if proc.returncode == 0 or proc.stdout:
            raise ValueError("accepted malformed oracle input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    main(parser.parse_args().executable.resolve())
