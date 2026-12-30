"""Run the same BLUT stage for each seed and store the selected rates."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from value_bank import MODES


def selection(dest):
    rates = {}
    scores = {}
    for v in MODES:
        group = [
            json.loads((dest / "pilot" / f"132-{v}-{r}-lru.json").read_bytes())
            for r in (16, 64, 128)
        ]
        if any(
            (d["variant"], d["rate"], d["mode"], d["seed"]) != (v, r, "pilot", 132)
            for d, r in zip(group, (16, 64, 128), strict=True)
        ):
            raise ValueError("pilot identity")
        winner = min(group, key=lambda x: x["final"])
        rates[v] = winner["rate"]
        scores[v] = winner["final"]
    return rates, min(MODES[:4], key=scores.get)


def panel(group, rates, best):
    if group in ("small", "large"):
        for v in MODES:
            yield v, rates[v], "lru", 3
        yield "bf16", 0.003, "lru", 3
        if rates["base"] != 128:
            yield "base", 128, "lru", 3
        if group == "small":
            for v in MODES:
                if rates[v] != 64:
                    yield v, 64, "lru", 3
    elif group == "memory":
        for v in (best, "bf16"):
            for policy in (
                ("lru", "admit", "history", "guard", "merge", "effective")
                if v != "bf16"
                else ("lru", "admit", "history", "guard")
            ):
                yield v, rates.get(v, 0.003), policy, 2
    else:
        raise ValueError(group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("group")
    p.add_argument("seed", type=int)
    a = p.parse_args()
    rates, best = selection(a.dest)
    dest = a.dest / a.group
    dest.mkdir(exist_ok=True)
    for v, r, policy, slots in panel(a.group, rates, best):
        path = dest / f"{a.seed}-{v}-{r}-{policy}.json"
        if path.exists():
            raise FileExistsError(path)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("value_study.py")),
            str(a.root),
            str(a.base),
            str(a.dest / "data"),
            str(a.seed),
            "extended" if a.group == "memory" else a.group,
            v,
            str(r),
            "--slots",
            str(slots),
            "--policy",
            policy,
        ]
        print(json.dumps(cmd), flush=True)
        raw = subprocess.check_output(cmd, timeout=4500)
        if json.loads(raw)["seed"] != a.seed:
            raise ValueError("seed")
        with path.open("xb") as f:
            f.write(raw)


if __name__ == "__main__":
    main()
