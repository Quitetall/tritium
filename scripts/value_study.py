"""Local BLUT campaign entry point for controller and factor comparisons."""

import argparse
import json
from pathlib import Path

from rank_study import run
from value_bank import MODES, ValueBank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("mode", choices=("pilot", "small", "large", "long", "extended"))
    p.add_argument("variant", choices=MODES + ("bf16",))
    p.add_argument("rate", type=float)
    p.add_argument("--policy", default="lru")
    p.add_argument("--slots", type=int, default=3)
    a = p.parse_args()
    a.kind = "bf16" if a.variant == "bf16" else "rank"
    a.rank = 4 if a.kind == "bf16" else 24
    a.gain = 1.0
    a.cap = a.save = a.sparse_rate = None
    a.bench = a.restrict = a.read = False
    kw = {}
    if a.mode == "extended":
        a.read = True
        from value_router import ValueRouter

        kw["router_type"] = ValueRouter
    print(
        json.dumps(
            run(
                a,
                bank_type=ValueBank,
                variant="base" if a.kind == "bf16" else a.variant,
                **kw,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
