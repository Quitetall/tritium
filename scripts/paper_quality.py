"""Matched CPU precision pilot on a local SmolLM2 checkpoint. Never execute generated code."""

import argparse
import hashlib
import json
from pathlib import Path

import qwen4_bench as qb
import torch


def roundtrip(w, bits):
    if bits not in (4, 8) or w.shape[-1] % 64:
        raise ValueError("expected signed 4/8-bit groups of 64")
    x = w.float().reshape(-1, 64)
    limit = 2 ** (bits - 1) - 1
    scale = x.abs().amax(1, keepdim=True) / limit
    return (
        ((x / scale.clamp_min(1e-30)).round().clamp(-limit, limit) * scale)
        .reshape_as(w)
        .to(w.dtype)
    )


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@torch.no_grad()
def run(root, n, steps):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(3)
    torch.manual_seed(42)
    qb.verify_datasets()
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    rows = qb.read_parquet(qb.DATA_DIR / "mmlu/test.parquet")
    prompts = []
    for subject in sorted({r["subject"] for r in rows}):
        r = next(x for x in rows if x["subject"] == subject)
        prompts.append(("mmlu", subject, qb._mmlu_block(r, False), int(r["answer"])))
    for r in qb.gsm8k_tasks(limit=n):
        prompts.append(("gsm8k", r["id"], r["messages"][0]["content"], None))
    for r in qb.humaneval_tasks(limit=n):
        prompts.append(("code", r["id"], r["meta"]["prompt"], None))
    for r in qb.chat_tasks(
        Path(__file__).parent / "data/qwen4-chat-sanity.jsonl", limit=n
    ):
        prompts.append(
            (
                "instructions",
                r["id"],
                "\n".join(x["role"] + ": " + x["content"] for x in r["messages"])
                + "\nassistant:",
                None,
            )
        )
    letters = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    if any(len(x) != 1 for x in letters):
        raise ValueError(letters)
    print(
        json.dumps(
            {
                "model": str(root),
                "sha256": {
                    name: qb.sha256_file(root / name)
                    for name in ["config.json", "tokenizer.json", "model.safetensors"]
                },
                "torch": torch.__version__,
                "steps": steps,
            }
        ),
        flush=True,
    )
    for bits in (16, 8, 4):
        model = AutoModelForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).eval()
        count = 0
        for name, p in model.named_parameters():
            if name.startswith("model.layers.") and name.endswith("_proj.weight"):
                if bits != 16:
                    p.copy_(roundtrip(p, bits))
                count += 1
        if count != 210:
            raise ValueError(count)
        for task, key, text, gold in prompts:
            ids = tok.encode(text, return_tensors="pt")
            logits = model(ids, logits_to_keep=1, use_cache=False).logits[0, -1]
            row = {
                "bits": bits,
                "task": task,
                "id": key,
                "input": digest(ids.tolist()),
                "first": int(logits.argmax()),
            }
            if gold is not None:
                row.update(
                    choice=int(logits[[x[0] for x in letters]].argmax()), gold=gold
                )
            else:
                tokens = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=steps,
                    pad_token_id=tok.eos_token_id,
                )[0, len(ids[0]) :].tolist()
                if tokens[0] != row["first"]:
                    raise ValueError("prefill mismatch")
                row["tokens"] = tokens
            print(json.dumps(row), flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--items", type=int, default=8)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.items <= 20 or args.steps <= 0:
        parser.error("invalid pilot size")
    run(args.model, args.items, args.steps)
