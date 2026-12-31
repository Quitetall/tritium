"""Paired 33.5M study. Select rates only from the two tuning orders."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from fair_reuse import run
from scale_repeat import Repeat

RATES = {"eat24": (64, 128, 256), "bf4": (0.0015, 0.003, 0.006)}
ARMS = ("eat24", "bf4", "layer", "threshold", "packed", "decay", "joint")


@dataclass(frozen=True)
class Panel(Repeat):
    arm: str
    start: int

    def bank(self, *args):
        if self.arm in RATES:
            return super().bank(*args)
        from timescale_bank import EvidenceBank

        return EvidenceBank(*args, arm=self.arm)


def cells(seed, rates=None):
    if seed in (179, 180):
        for name, grid in RATES.items():
            for rate in grid:
                yield name, name, rate
    elif seed in (181, 182, 183):
        for arm in ARMS:
            name = "bf4" if arm == "bf4" else "eat24"
            if rates[name] not in RATES[name]:
                raise ValueError("unregistered rate")
            yield arm, name, rates[name]
    else:
        raise ValueError("seed")


def filename(seed, arm, rate):
    return f"{seed}-{arm}-{rate}.json"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("seed", type=int, choices=range(179, 184))
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--index", type=int, choices=range(3))
    a = p.parse_args()
    tune = a.seed <= 180
    rates = None if tune else json.loads((a.folder / "rates.json").read_text())
    jobs = [z for z in cells(a.seed, rates) if z[0] == a.arm]
    if not jobs or (not tune and a.index is not None):
        p.error("invalid arm or rate index")
    if a.index is not None:
        jobs = [jobs[a.index]]
    for arm, name, rate in jobs:
        path = a.folder / "runs" / filename(a.seed, arm, rate)
        if path.exists():
            raise FileExistsError(path)
        print("start", path.name, flush=True)
        d = run(
            a.root,
            a.base,
            a.folder / "data",
            a.seed,
            name,
            rate,
            "continuous",
            study=Panel(True, arm, 392 if tune else 800),
        )
        d["variant"] = arm
        with path.open("x") as f:
            json.dump(d, f, allow_nan=False)
        print("done", path.name, d["final"], flush=True)
