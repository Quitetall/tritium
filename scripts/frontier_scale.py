"""Larger ternary pretraining control. See the plasticity frontier guide."""

import argparse
from pathlib import Path

import selective_plasticity as sp
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    a.seed = 61
    a.arm = "pretrain"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    pre, _, y, meta = sp.inputs(a.root)
    model = sp.Transformer(512, 5, 8)
    w = torch.randint(-1, 2, (5 * 8 * 512**2,), dtype=torch.int8)
    sp.train_base(model, w, pre, y, meta, a)


if __name__ == "__main__":
    main()
