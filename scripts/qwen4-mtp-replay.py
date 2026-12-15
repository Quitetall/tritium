"""Offline Qwen4 MTP control. Reads local BF16 tensors, not remote model code.

One target trace row = h[p] after consuming tokens[p]. The shifted input
pairs h[p] with tokens[p+1] to predict tokens[p+2]. Never publish a draft
as a target answer. The trace is an oracle, NOT a measured online speedup.
"""

import argparse
import hashlib
import json
from pathlib import Path

import blake3
import torch
from safetensors import safe_open
from torch import nn
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

SHARED = ("model.language_model.embed_tokens.weight", "lm_head.weight")
STOP = (248044, 248046)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Draft(nn.Module):
    """Single native HC drafter, full-prefix control. No PLE in this block."""

    def __init__(self, cfg):
        super().__init__()
        self.pre_fc_norm_embedding = hf.Qwen4ExpTextRMSNorm(2048, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = hf.Qwen4ExpTextRMSNorm(8192, eps=cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(2048, 2048, bias=False)
        self.fc_hidden = nn.Linear(2048, 2048, bias=False)
        self.layers = nn.ModuleList([hf.Qwen4ExpTextDecoderLayer(cfg, 0)])
        self.hyper_connection_mixer = hf.Qwen4ExpTextGatedResidual(
            cfg, use_combine=False
        )

    def forward(self, h, tokens, embedding, rotary):
        x = self.fc_hidden(self.pre_fc_norm_hidden(h).unflatten(-1, (4, 2048)))
        e = self.fc_embedding(self.pre_fc_norm_embedding(embedding[tokens]))
        fused = (x + e.unsqueeze(-2)).flatten(-2)
        n = tokens.shape[1]
        positions = torch.arange(1, n + 1, device=h.device).unsqueeze(0)
        mask = torch.arange(n + 1, device=h.device).unsqueeze(0)
        state = self.layers[0](
            fused, position_embeddings=rotary(fused, positions), attention_mask=mask
        )
        return state, self.hyper_connection_mixer(state)


def load(source, device, sidecar=None, preserved=None):
    config = json.loads((source / "config.json").read_text())["text_config"]
    require(
        config["mtp"]["layer_types"] == ["full_attention"]
        and config["mtp_num_hidden_layers"] == 1
        and not config["mtp_use_dedicated_embeddings"]
        and config["mtp"]["mtp_use_hidden_state_from_layer"] is None
        and config["hc_count"] == 4
        and config["hidden_size"] == 2048
        and config["vocab_size"] == 248320
        and config["indexer_budget"] == 2048
        and config["mtp"]["rope_theta"] == config["rope_parameters"]["rope_theta"],
        "unsupported Qwen4 draft geometry",
    )
    config.update(layer_types=["full_attention"], num_hidden_layers=1, ple_layer_ids=[])
    cfg = hf.Qwen4ExpTextConfig.from_dict(config)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        draft = Draft(cfg)
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    keys = [k for k in index if k.startswith("mtp.") or k in SHARED]
    require(len(keys) == 33, "expected 31 MTP tensors and two shared tensors")
    tensors, inventory = {}, {}
    for key in keys:
        require(
            Path(index[key]).name == index[key] and index[key].endswith(".safetensors"),
            "invalid shard path",
        )
    files = {
        k: ((preserved if k in SHARED else sidecar) or source / index[k]) for k in keys
    }
    for path in sorted(set(files.values())):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in sorted(k for k in keys if files[k] == path):
                t = f.get_tensor(key)
                require(t.dtype == torch.bfloat16, f"not BF16: {key}")
                inventory[key] = {
                    "shard": path.name,
                    "shape": list(t.shape),
                    "bytes": t.nbytes,
                    "sha256": hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest(),
                }
                tensors[key.removeprefix("mtp.")] = t.to(device)
    shared = tuple(tensors.pop(k) for k in SHARED)
    require(all(t.shape == (248320, 2048) for t in shared), "wrong shared weight shape")
    draft.load_state_dict(tensors, strict=True, assign=True)
    return (
        draft.eval(),
        shared,
        hf.Qwen4ExpTextRotaryEmbedding(cfg).to(device),
        inventory,
    )


def traces(path):
    expected = 0
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            n = r["rows"]
            ids = r["tokens"]
            require(
                r["offset"] == expected
                and 1 <= r["prompt"] <= n < 2048
                and len(ids) == n + 1
                and len(r["hc"]) == len(r["logits"]) == n
                and all(type(i) is int and 0 <= i < 248320 for i in ids)
                and not any(i in STOP for i in ids[r["prompt"] : -1])
                and r["stop"] == (ids[-1] in STOP),
                "invalid trace",
            )
            expected += n
            yield r


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "trace", "states", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--preserved", type=Path)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 4, 8), default=1)
    args = parser.parse_args()
    rows = list(traces(args.trace))
    require(
        rows and args.states.stat().st_size == sum(r["rows"] for r in rows) * 8192 * 4,
        "invalid HC file size",
    )
    require(not args.out.exists(), "output already exists")
    device = args.device
    draft, (embedding, head), rotary, inventory = load(
        args.source, device, args.sidecar, args.preserved
    )
    print("loaded", len(inventory), "tensors", flush=True)
    results = []
    with args.states.open("rb") as f:
        for row in rows:
            n = row["rows"]
            blob = bytearray(f.read(n * 8192 * 4))
            for i, want in enumerate(row["hc"]):
                require(
                    blake3.blake3(blob[i * 32768 : (i + 1) * 32768]).hexdigest()
                    == want,
                    "target residual digest mismatch",
                )
            h = torch.frombuffer(blob, dtype=torch.float32).reshape(1, n, 8192)
            require(torch.isfinite(h).all().item(), "invalid target state")
            h = h.to(device=device, dtype=torch.bfloat16)
            ids = torch.tensor(row["tokens"][1:], device=device).unsqueeze(0)
            # Exclude the terminal sample; only score complete shifted pairs.
            p = row["prompt"]
            if p == n:
                results.append(
                    {"id": row["id"], "eligible": 0, "matches": 0, "chains": []}
                )
                continue
            _, mixed = draft(h[:, :-1], ids[:, :-1], embedding, rotary)
            logits = nn.functional.linear(mixed[0, p - 1 :], head)
            require(torch.isfinite(logits).all().item(), "invalid draft logits")
            batched = logits.argmax(-1).tolist()
            chains = []
            second = []
            max_delta = 0.0
            for end in range(p, n):
                # Never use the batched prediction as a draft. This replay
                # cannot see the next token, even via shape or kernel choice.
                prefix, shifted = h[:, :end], ids[:, :end]
                chain = []
                runners_up = []
                for depth in range(min(args.depth, 2048 - end)):
                    state, current = draft(prefix, shifted, embedding, rotary)
                    last = nn.functional.linear(current[0, -1:], head)[0]
                    require(torch.isfinite(last).all().item(), "invalid prefix logits")
                    if not depth:
                        delta = (
                            (last.float() - logits[end - p].float()).abs().max().item()
                        )
                        max_delta = max(max_delta, delta)
                    candidate = last.argmax()
                    runners_up.append(
                        last.index_fill(0, candidate.view(1), -torch.inf)
                        .argmax()
                        .item()
                    )
                    chain.append(candidate.item())
                    if chain[-1] in STOP:
                        break
                    # No teacher rows past the pending token. Every deeper
                    # position gets the drafter's own pre-mixer residual.
                    prefix = torch.cat((prefix, state[:, -1:]), dim=1)
                    shifted = torch.cat((shifted, candidate.view(1, 1)), dim=1)
                chains.append(chain)
                second.append(runners_up)
            proposals = [c[0] for c in chains]
            actual = row["tokens"][p + 1 :]
            hits = [a == b for a, b in zip(proposals, actual, strict=True)]
            result = {
                "id": row["id"],
                "eligible": len(hits),
                "matches": sum(hits),
                "chains": chains,
                "runners_up": second,
                "prefix_logit_max_delta": max_delta,
                "batch_disagreements": sum(
                    a != b for a, b in zip(batched, proposals, strict=True)
                ),
            }
            print(row["id"], sum(hits), "/", len(hits), flush=True)
            results.append(result)
    with args.out.open("x") as out:
        json.dump(
            {
                "protocol": "qwen4-mtp-prefix-bf16-v3",
                "depth": args.depth,
                "tensors": inventory,
                "results": results,
                "trace_sha256": digest(args.trace),
                "states_sha256": digest(args.states),
                "config_sha256": digest(args.source / "config.json"),
                "device": device,
                "torch": torch.__version__,
                "modeling_sha256": digest(Path(hf.__file__)),
            },
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
