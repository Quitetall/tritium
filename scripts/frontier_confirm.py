"""Fine mask sweep plus equal-coordinate and equal-resident-byte LoRA comparisons."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def grid(domain):
    for seed in (57, 58, 59):
        if domain == "fine":
            for pct in (5, 6, 7, 8, 9, 10, 100):
                yield seed, "fixed", pct
        else:
            for blocks in (117, 173, 234, 1382):
                yield seed, "compact", blocks
            for rank in (1, 4, 8):
                yield seed, "lora", rank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("study", choices=["fine", "matched", "transfer"])
    a = p.parse_args()
    out = a.output / a.study
    out.mkdir(exist_ok=True)
    for seed, method, size in grid(a.study):
        name = "dense-rates" if method == "fixed" and size == 100 else "rates"
        rate = json.loads((a.output / (name + ".json")).read_bytes())[
            "lora" if method == "lora" else "fixed"
        ]
        path = out / f"{seed}-{method}-{size}.json"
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
        if a.study == "transfer":
            cmd.extend(["--domain", str(a.output / "domain")])
        print(path.name, flush=True)
        if not path.exists():
            raw = subprocess.check_output(cmd, timeout=1600)
            with path.open("xb") as f:
                f.write(raw)
