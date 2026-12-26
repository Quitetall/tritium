"""Validate paired order, shape, bytes and coverage before recomputing timings."""

import sys
from csv import DictReader
from pathlib import Path
from statistics import median


def verify(path):
    with path.open() as f:
        rows = list(DictReader(f))
    if len(rows) != 168:
        raise ValueError("incomplete run")
    pairs = {}
    for row in rows:
        name = row.pop("file")
        width, n, rep, order, variant, ns, src, dst = map(int, row.values())
        if (
            name not in {f"layer-{i:02d}.safetensors" for i in (0, 17, 39)}
            or width not in (2048, 512)
            or width * n != 1 << 24
            or rep not in range(14)
            or order not in (0, 1)
            or (rep + order) % 2 != variant
            or ns <= 0
            or (src, dst) != (8912896, 7340032)
        ):
            raise ValueError(f"bad row {row}")
        pair = pairs.setdefault((name, width, rep), {})
        if variant in pair:
            raise ValueError("repeated arm")
        pair[variant] = ns
    results = []
    for name, width in sorted({key[:2] for key in pairs}):
        warm = [pairs[name, width, r] for r in range(2, 14)]
        ratios = [p[0] / p[1] for p in warm]
        results += ratios
        print(
            name,
            width,
            "median ms",
            *[round(median(p[k] for p in warm) / 1e6, 3) for k in (0, 1)],
            "speedup",
            round(median(ratios), 4),
        )
    print(
        path.name,
        "pairs",
        len(results),
        "wins",
        sum(x > 1 for x in results),
        "median",
        median(results),
    )
    return results


if __name__ == "__main__":
    root = Path(__file__).parent
    paths = list(map(Path, sys.argv[1:])) or [root / "pack1.csv", root / "pack2.csv"]
    times = [ratio for path in paths for ratio in verify(path)]
    print("all pairs", len(times), "minimum", min(times), "median", median(times))
