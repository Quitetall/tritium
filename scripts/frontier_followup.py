"""Preserve original panel and independently tuned dense controls."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def cells(rates, dense):
    for seed in range(51, 57):
        for method in ("fixed", "continuous"):
            yield seed, method, 100, dense[method]
        for rank in [7, 12] if seed <= 53 else [1, 7, 12]:
            yield seed, "lora", rank, rates["lora"]
        if seed >= 54:
            for percent in [1, 2, 5, 10, 25]:
                yield seed, "fixed", percent, rates["fixed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    dest = a.output / "follow"
    dest.mkdir(exist_ok=True)
    rates, dense = [
        json.loads((a.output / f).read_bytes())
        for f in ("rates.json", "dense-rates.json")
    ]
    for seed, method, size, rate in cells(rates, dense):
        path = dest / f"{seed}-{method}-{size}.json"
        print(path.name, flush=True)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("plasticity_frontier.py")),
            str(a.root),
            str(a.base),
            method,
            str(size),
            str(rate),
            str(seed),
        ]
        raw = (
            path.read_bytes()
            if path.exists()
            else subprocess.check_output(cmd, timeout=1500)
        )
        result = json.loads(raw)
        if (
            result["seed"],
            result["method"],
            result["size"],
            result["rate"],
            result["steps"],
            result["pilot"],
        ) != (seed, method, size, rate, 500, False):
            raise ValueError("incorrect cell")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
