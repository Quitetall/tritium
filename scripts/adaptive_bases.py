"""Matched maturity snapshots and a 33M scale pilot."""

import argparse
from pathlib import Path

import selective_plasticity as sp
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--projection-rate", type=int, choices=(80, 800), default=80)
    a = parser.parse_args()
    width, depth, heads = (768, 7, 12) if a.large else (208, 3, 4)
    a.seed = 74 if a.large else 32
    a.arm = "pretrain"
    torch.set_num_threads(4 if a.large else 1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    pre, _, y, meta = sp.inputs(a.root)
    model = sp.Transformer(width, depth, heads)
    w = torch.randint(-1, 2, (depth * 8 * width**2,), dtype=torch.int8)
    sp.train_base(
        model,
        w,
        pre,
        y,
        meta,
        a,
        projection_rate=a.projection_rate,
        steps=(2000 if a.extended else 500) if a.large else 3000,
        snapshots=((500, 1000, 1500) if a.extended else ()) if a.large else (500, 1500),
    )


if __name__ == "__main__":
    main()
