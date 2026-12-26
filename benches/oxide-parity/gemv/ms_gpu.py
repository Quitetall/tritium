"""Reproduce the fixed BitNet prompt in the external Microsoft GPU engine.

Run from the external GPU directory with the pinned upstream implementation.
The report command only needs the Python standard library and saved traces.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[3] / "tools/reference/bitnet_accept.json"
REFERENCE_SHA = "8c1627d72fe84a0672ce446dc2d2d5457cafbb02627057baab02459befb2ab0a"
VOCAB = 128256


def reference():
    data = REFERENCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("unexpected BitNet reference")
    ref = json.loads(data)
    return ref["token_ids"], ref["greedy_ids"]


def require(cond, message):
    if not cond:
        raise ValueError(message)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def read_trace(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    _, expected = reference()
    require(len(rows) == 7, "need one warmup and six repeats")
    tokens = rows[0]["tokens"]
    require(len(tokens) == len(expected), "incomplete continuation")
    require(all(type(i) is int and 0 <= i < VOCAB for i in tokens), "invalid token")
    prefix = next(
        (i for i, (a, b) in enumerate(zip(tokens, expected)) if a != b), len(tokens)
    )
    for i, row in enumerate(rows):
        require(type(row["rep"]) is int and row["rep"] == i, "reordered repeat")
        require(
            row["tokens"] == tokens and all(type(t) is int for t in row["tokens"]),
            "unstable tokens",
        )
        require(
            type(row["first_diff"]) is int and row["first_diff"] == prefix,
            "incorrect prefix",
        )
        for k in ("seconds", "decode", "end_to_end", "prefill_ms", "peak_mib"):
            require(positive(row[k]), f"invalid {k}")
        require(
            math.isclose(row["seconds"] * row["end_to_end"], len(expected)),
            "incorrect request rate",
        )
        elapsed = row["prefill_ms"] / 1000 + (len(expected) - 1) / row["decode"]
        require(elapsed <= row["seconds"] + 1e-5, "inconsistent phase times")
    return rows


def replay_scores(arms, generated):
    prompt, answer = reference()
    require(
        [a["label"] for a in arms] == ["self", "teacher", "dense"], "missing replay arm"
    )
    metrics = {}
    for arm in arms:
        label = arm["label"]
        tokens = prompt + (generated if label == "self" else answer)
        rows = arm["rows"]
        require(len(rows) == len(tokens) - 1, "incomplete replay")
        for i, row in enumerate(rows, 1):
            for k in ("pos", "target", "winner", "rank"):
                require(type(row[k]) is int, f"invalid {k}")
            require(row["pos"] == i and row["target"] == tokens[i], "incorrect history")
            require(
                0 <= row["winner"] < VOCAB and 1 <= row["rank"] <= VOCAB,
                "invalid rank or winner",
            )
            for k in ("nll", "margin", "gap"):
                require(
                    type(row[k]) in (float, int)
                    and math.isfinite(row[k])
                    and row[k] >= 0,
                    f"invalid {k}",
                )
            require((row["gap"] == 0) == (row["rank"] == 1), "inconsistent rank")
            require(
                row["gap"] <= row["nll"] + 1e-5 <= row["gap"] + math.log(VOCAB) + 2e-5,
                "invalid probability",
            )
            if row["winner"] == tokens[i]:
                require(row["rank"] == 1, "winner is not first")
            else:
                require(row["gap"] >= row["margin"], "incorrect margin")
        continuation = rows[len(prompt) - 1 :]
        diffs = [r for r in continuation if r["target"] != r["winner"]]
        if label == "self":
            require(not diffs, "replay differs from free generation")
            continue
        metrics[label] = {
            "matches": len(answer) - len(diffs),
            "prefix": diffs[0]["pos"] - len(prompt) if diffs else len(answer),
            "top5": sum(r["rank"] <= 5 for r in continuation),
            "ties": sum(r["margin"] == 0 for r in continuation),
            "ppl": math.exp(statistics.fmean(r["nll"] for r in rows)),
            "continuation_ppl": math.exp(
                statistics.fmean(r["nll"] for r in continuation)
            ),
            "first_difference": diffs[0] if diffs else None,
        }
    # Self and teacher use the same captured graphs. Their argmax must agree up
    # to and including the first differing target. Dense uses another decoder.
    for a, b in zip(arms[0]["rows"], arms[1]["rows"]):
        require(
            a["winner"] == b["winner"] and a["margin"] == b["margin"],
            "inconsistent replay",
        )
        if a["target"] != b["target"]:
            break
    return metrics


def report(path, replay=None):
    rows = read_trace(path)
    warm = rows[1:]
    result = {
        k: statistics.median(r[k] for r in warm)
        for k in ("end_to_end", "decode", "prefill_ms", "peak_mib")
    }
    result.update(
        prefix=rows[0]["first_diff"],
        warm_range=[
            min(r["end_to_end"] for r in warm),
            max(r["end_to_end"] for r in warm),
        ],
        trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if replay is not None:
        result["histories"] = replay_scores(
            json.loads(replay.read_bytes()), rows[0]["tokens"]
        )
        result["replay_sha256"] = hashlib.sha256(replay.read_bytes()).hexdigest()
    return result


def benchmark(torch, engine, prompt, expected, path):
    """Leave the stop reduction in the engine but request all 256 tokens."""
    engine.tokenizer.eot_id = -1
    with path.open("x") as dst:
        for rep in range(7):
            start = time.perf_counter()
            phases, answers = engine.generate_all([prompt], True, False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            (answer,) = answers
            pre, dec = phases.phases
            require(
                dec.name == "decode" and dec.tokens == len(expected) - 1,
                "decode length",
            )
            diff = next(
                (i for i, (a, b) in enumerate(zip(answer, expected)) if a != b),
                len(expected),
            )
            row = {
                "rep": rep,
                "decode": dec.tokens / dec.time,
                "prefill_ms": 1000 * pre.time,
                "end_to_end": len(expected) / elapsed,
                "seconds": elapsed,
                "first_diff": diff,
                "peak_mib": torch.cuda.max_memory_reserved() / 1048576,
                "tokens": answer,
            }
            print(json.dumps(row, allow_nan=False), file=dst, flush=True)
    read_trace(path)


def replay_history(torch, engine, prompt, history, dense):
    """Score five prompt transitions and all 256 continuation positions."""
    ids = torch.tensor(prompt + history, dtype=torch.int32, device="cuda")
    length = torch.tensor([len(prompt)], dtype=torch.int32, device="cuda")
    vocab = engine.model_args.vocab_size
    require(vocab == VOCAB, "wrong vocabulary")
    first = engine._prefill_compile_model(ids[: len(prompt)], None).reshape(
        len(prompt), vocab
    )
    logits = [first.float().clone()]
    for pos in range(len(prompt), len(ids) - 1):
        length.add_(1)
        if dense:
            # Diagnostic intervention only. Reuse the upstream attention and
            # KV cache but substitute its prefill model at each decode step.
            bias = engine._generate_inputs[1]
            bias.k_seqinfo.seqlen.copy_(length)
            step = engine.prefill_model.forward_with_attn_bias(
                token_values=ids[pos : pos + 1], attn_bias=bias, cache=engine._cache
            )
        else:
            step = engine._generate_compile_model(ids[pos : pos + 1], length)
        logits.append(step.reshape(1, vocab).float().clone())
    logits = torch.cat(logits)
    require(torch.isfinite(logits).all().item(), "nonfinite logits")
    target = ids[1:].long()
    pred = logits.argmax(-1)
    wanted = logits.gather(1, target[:, None])
    rank = (logits > wanted).sum(-1) + 1
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    gap = logits.max(-1).values - wanted.squeeze(1)
    margin = logits.topk(2).values.diff(dim=-1).neg().view(-1)
    columns = target, pred, rank, loss, gap, margin
    return [
        {
            "pos": i + 1,
            "target": t,
            "winner": y,
            "rank": r,
            "nll": n,
            "gap": g,
            "margin": m,
        }
        for i, (t, y, r, n, g, m) in enumerate(
            zip(*(x.cpu().tolist() for x in columns))
        )
    ]


def measure(args):
    import generate
    import torch

    prompt, answer = reference()
    torch.cuda.set_device(0)
    engine = generate.FastGen.build(
        "checkpoints",
        generate.GenArgs(gen_length=len(answer), gen_bsz=1, prompt_length=len(prompt)),
        "cuda:0",
    )
    if args.mode == "benchmark":
        benchmark(torch, engine, prompt, answer, args.trace)
    else:
        generated = read_trace(args.trace)[0]["tokens"]
        with torch.inference_mode():

            def replay(tokens, dense=False):
                return replay_history(torch, engine, prompt, tokens, dense)

            arms = [
                {"label": label, "rows": replay(tokens, label == "dense")}
                for label, tokens in (
                    ("self", generated),
                    ("teacher", answer),
                    ("dense", answer),
                )
            ]
            require(arms[1]["rows"] == replay(answer), "unstable teacher forcing")
        replay_scores(arms, generated)
        with args.replay.open("x") as dst:
            print(json.dumps(arms, allow_nan=False), file=dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    for mode in ("benchmark", "replay", "report"):
        cmd = cmds.add_parser(mode)
        cmd.add_argument("trace", type=Path)
        if mode != "benchmark":
            cmd.add_argument(
                "replay", type=Path, nargs="?" if mode == "report" else None
            )
    args = parser.parse_args()
    if args.mode != "report":
        measure(args)
    print(
        json.dumps(report(args.trace, getattr(args, "replay", None)), allow_nan=False)
    )


if __name__ == "__main__":
    main()
