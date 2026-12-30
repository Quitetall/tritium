"""Independent orders, paired optimizer reset ablation for both adapter families."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from fair_reuse import LARGE, run
from rank_bank import Bank
from scale_probe import ProbeBank


class AdamProbe(Bank):
    def __init__(self, *args, preserve=False):
        super().__init__(*args)
        self.preserve = preserve
        self.trace = []
        self.activations = []

    def activate(self, k, rate):
        # A replacement creates a new module, even if the slot number is unchanged.
        same = self.active == k and self.opt.param_groups[0]["params"][0] is next(
            self.adapters[k].parameters()
        )
        keep = self.preserve and same
        self.activations.append(
            {"step": len(self.trace), "slot": k, "previous": self.active, "keep": keep}
        )
        if not keep:
            super().activate(k, rate)

    def step(self, rate, rng):
        super().step(rate, rng)
        p = self.opt.param_groups[0]["params"][0]
        self.trace.append(
            {
                "rate": self.opt.param_groups[0]["lr"],
                "age": int(self.opt.state[p]["step"]),
            }
        )
        return 0


@dataclass(frozen=True)
class Repeat:
    preserve: bool
    mode = "transfer"
    width = 768
    start = 640

    def bank(self, *args):
        cls = AdamProbe if args[4] == "bf16" else ProbeBank
        return cls(*args, preserve=self.preserve)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("seed", type=int, choices=[177, 178])
    p.add_argument("name", choices=list(LARGE))
    p.add_argument("policy", choices=["reset", "keep"])
    a = p.parse_args()
    path = a.folder / "runs" / f"{a.seed}-{a.name}-{a.policy}.json"
    if path.exists():
        raise FileExistsError(path)
    print("start", path.name, flush=True)
    row = run(
        a.root,
        a.base,
        a.folder / "data",
        a.seed,
        a.name,
        LARGE[a.name],
        "continuous",
        study=Repeat(a.policy == "keep"),
    )
    with path.open("x") as f:
        json.dump(row, f, allow_nan=False)
    print("done", path.name, row["final"], flush=True)
