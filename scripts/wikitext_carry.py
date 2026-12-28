"""Scale the byte transformer study on local WikiText-2 raw Arrow splits."""

import argparse
import hashlib
import json
from pathlib import Path

import paper_training as train
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 96
DEPTH = 3
HEADS = 4
CONTEXT = 64
BATCH = 8
ARMS = ("sgd", "sgd-fast", "ste", "eat8", "eat32", "p2-16x", "grow16x")


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, WIDTH)
        self.pos = nn.Parameter(torch.randn(CONTEXT, WIDTH) * 0.1)
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(DEPTH * 2)])
        self.end = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 256)

    def forward(self, x, w):
        b, t = x.shape
        x = self.embed(x) + self.pos[:t]
        for i, block in enumerate(w.reshape(DEPTH, 8, WIDTH, WIDTH)):
            qkv = F.linear(self.norms[2 * i](x), block[:3].reshape(3 * WIDTH, WIDTH))
            q, k, v = (
                qkv.view(b, t, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
            )
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(y.transpose(1, 2).reshape(b, t, WIDTH), block[3])
            y = F.gelu(
                F.linear(self.norms[2 * i + 1](x), block[4:6].reshape(2 * WIDTH, WIDTH))
            )
            x = x + F.linear(y, block[6:].reshape(WIDTH, 2 * WIDTH))
        return self.head(self.end(x))


def corpus(root, split):
    import pyarrow as pa

    path = root / f"wikitext-{split}.arrow"
    with pa.memory_map(str(path), "r") as f:
        rows = pa.ipc.open_stream(f).read_all()["text"].to_pylist()
    data = "\n".join(rows).encode("utf8")
    return data, {
        "split": split,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "arrow_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    a = p.parse_args()
    if a.steps < 2 or len(set(a.seeds)) != len(a.seeds):
        p.error("invalid run")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, source = corpus(a.root, "train")
    val, target = corpus(a.root, "validation")
    if raw == val or min(len(raw), len(val)) < 65536:
        raise ValueError("invalid splits")
    # Systematic coverage of the entire validation split with nonoverlapping windows.
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    y = torch.frombuffer(bytearray(val), dtype=torch.uint8).long()
    n = len(y) // (CONTEXT + 1)
    y = (
        y[: n * (CONTEXT + 1)]
        .view(n, -1)[torch.linspace(0, n - 1, 1024).long()]
        .flatten()
    )
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "train": source,
                "evaluation": target,
                "width": WIDTH,
                "heads": HEADS,
                "depth": DEPTH,
                "eval_targets": 1024 * CONTEXT,
                "arms": ARMS,
                "seeds": a.seeds,
            }
        ),
        flush=True,
    )
    for seed in a.seeds:
        for arm in ARMS:
            record = train.run(
                arm,
                seed,
                x,
                y,
                a.steps,
                factory=Transformer,
                width=WIDTH,
                depth=DEPTH,
                context=CONTEXT,
                batch=BATCH,
            )
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
