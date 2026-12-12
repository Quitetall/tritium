#!/usr/bin/env python3
"""Task benchmark for Qwen4-35B-A3B and its ternary PTQ checkpoints.

Subcommands:

* ``fetch-data``: download MMLU, GSM8K and HumanEval (official parquet files, no
  credentials) and write ``SHA256SUMS``. CPU only.
* ``mmlu-prepare``: build the MMLU items, tokenize them (right-padded) and print
  the ``qwen4-ptq.py ngram-rows`` command that gathers the PLE rows they need. CPU only.
* ``mmlu``: the layer-streamed bf16 reference (deterministic), a nondeterministic bf16
  rerun (the noise floor) and one stream per ternary checkpoint, side by side in one
  pass over the weights; accuracy per stream plus KL / top-1 agreement against the
  deterministic reference at the answer position. GPU.
* ``mmlu-merge``: merge the reports of ``--shard K/N`` runs. CPU only.
* ``run``: GSM8K / HumanEval / chat-sanity generation through the resident Rust
  executor (``--backend rust``, ternary checkpoints) or llama.cpp ``llama-server``
  (``--backend llama``, GGUFs), greedy, resumable, with per-sample outputs and a
  summary JSON. ``--stage prepare|generate|score|all``; prepare and score are CPU only,
  and HumanEval candidates run in a sandbox (``bwrap`` when available).

See ``docs/research/qwen4-task-bench-2026-12-05.md``.
"""

from __future__ import annotations

import os

# Must be set before CUDA initializes: makes cuBLAS bit-reproducible together with
# torch.use_deterministic_algorithms.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG") or ":4096:8"

import argparse
import concurrent.futures
import contextlib
import gc
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen4_bench as qb  # noqa: E402

qb.use_pure_python_tritium()

STARTED = time.time()
NOISE_LABEL = "bf16-nondet"
REF_LABEL = "bf16-ref"
CHAT_FILE = Path(__file__).resolve().parent / "data" / "qwen4-chat-sanity.jsonl"
TASK_NAMES = ("gsm8k", "humaneval", "chat")


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:9.1f}s] {message}", flush=True)


def load_tokenizer(directory: Path = qb.TOKENIZER_DIR):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(directory))


# ---------------------------------------------------------------------------
# MMLU


@contextlib.contextmanager
def deterministic(enabled: bool):
    """``torch.use_deterministic_algorithms`` around a forward (the bf16 MoE sum scatters with
    ``index_add_`` atomics otherwise; see the error-floor study)."""

    import torch

    if not enabled:
        yield
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


def answer_metrics(ref_logits, other_logits, letter_ids: Sequence[int]) -> dict:
    """Per-item comparison of ``other`` with ``ref`` at the answer position.

    Both are ``[items, vocab]`` fp32 logits. Returns tensors of per-item ``kl``
    (``KL(ref || other)`` over the full vocabulary), ``top1`` (argmax agreement),
    ``kl_choices`` (the same over the renormalised letters), and each side's letter
    prediction (index into ``letter_ids``).
    """

    import torch

    lp_ref = torch.log_softmax(ref_logits.float(), dim=-1)
    lp_other = torch.log_softmax(other_logits.float(), dim=-1)
    ids = torch.tensor(list(letter_ids), device=ref_logits.device)
    c_ref = torch.log_softmax(ref_logits.float()[:, ids], dim=-1)
    c_other = torch.log_softmax(other_logits.float()[:, ids], dim=-1)
    return dict(
        kl=(lp_ref.exp() * (lp_ref - lp_other)).sum(-1).double().cpu(),
        top1=(lp_ref.argmax(-1) == lp_other.argmax(-1)).cpu(),
        kl_choices=(c_ref.exp() * (c_ref - c_other)).sum(-1).double().cpu(),
        pred_ref=c_ref.argmax(-1).cpu(),
        pred_other=c_other.argmax(-1).cpu(),
    )


def stream_report(gold, subjects, pred, comparison: Optional[dict], ref_pred=None) -> dict:
    """Accuracy (and, against the reference, mean KL / agreement) for one stream."""

    n = len(gold)
    correct = [int(p == g) for p, g in zip(pred, gold)]
    accuracy = sum(correct) / n
    by_subject: Dict[str, List[int]] = {}
    for subject, ok in zip(subjects, correct):
        by_subject.setdefault(subject, []).append(ok)
    out = dict(
        items=n,
        accuracy=accuracy,
        standard_error=qb.standard_error(accuracy, n),
        by_subject={s: sum(v) / len(v) for s, v in sorted(by_subject.items())},
    )
    if comparison is not None:
        ref_correct = [int(p == g) for p, g in zip(ref_pred, gold)]
        out.update(
            mean_kl_vs_ref=float(comparison["kl"].mean()),
            top1_agreement_vs_ref=float(comparison["top1"].float().mean()),
            mean_kl_choices_vs_ref=float(comparison["kl_choices"].mean()),
            letter_agreement_vs_ref=float((comparison["pred_ref"] == comparison["pred_other"]).float().mean()),
            accuracy_delta_vs_ref=accuracy - sum(ref_correct) / n,
            right_to_wrong=sum(1 for a, b in zip(ref_correct, correct) if a and not b),
            wrong_to_right=sum(1 for a, b in zip(ref_correct, correct) if not a and b),
        )
    return out


def report_from_items(per_item: dict) -> dict:
    """Per-stream reports from the per-item arrays (also used to merge shards)."""

    import torch

    gold, subjects, pred = per_item["gold"], per_item["subject"], per_item["pred"]
    streams = {REF_LABEL: stream_report(gold, subjects, pred[REF_LABEL], None)}
    for label in pred:
        if label == REF_LABEL:
            continue
        comparison = dict(
            kl=torch.tensor(per_item["kl"][label], dtype=torch.float64),
            top1=torch.tensor(per_item["top1"][label], dtype=torch.bool),
            kl_choices=torch.tensor(per_item["kl_choices"][label], dtype=torch.float64),
            pred_ref=torch.tensor(pred[REF_LABEL]), pred_other=torch.tensor(pred[label]),
        )
        streams[label] = stream_report(gold, subjects, pred[label], comparison, pred[REF_LABEL])
    return streams


def mmlu_merge(args) -> None:
    """Combine the reports of MMLU shards (same streams) into one."""

    reports = [json.loads(Path(p).read_text()) for p in args.reports]
    labels = list(reports[0]["per_item"]["pred"])
    if any(list(r["per_item"]["pred"]) != labels for r in reports):
        raise SystemExit("shards were run with different streams")
    merged: dict = dict(id=[], gold=[], subject=[], pred={k: [] for k in labels},
                        kl={k: [] for k in labels[1:]}, kl_choices={k: [] for k in labels[1:]}, top1={k: [] for k in labels[1:]})
    for report in reports:
        item = report["per_item"]
        for key in ("id", "gold", "subject"):
            merged[key] += item[key]
        for key in ("pred", "kl", "kl_choices", "top1"):
            for label in merged[key]:
                merged[key][label] += item[key][label]
    if len(set(merged["id"])) != len(merged["id"]):
        raise SystemExit("an item is in more than one shard")
    out = {k: v for k, v in reports[0].items() if k not in ("per_item", "streams", "items", "seconds")}
    out.update(items=len(merged["id"]), shards=len(reports), streams=report_from_items(merged), per_item=merged)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print_mmlu(out["streams"])


def mmlu_prepare(args) -> None:
    import torch

    tokenizer = load_tokenizer()
    items = qb.mmlu_items(
        Path(args.data), subjects=args.subjects, per_subject=args.per_subject, shots=args.shots, seed=args.seed
    )
    shard, shards = (int(v) for v in args.shard.split("/"))
    if not 0 <= shard < shards:
        raise SystemExit("--shard must be K/N with 0 <= K < N")
    items = items[shard::shards]
    letters = []
    for letter in qb.LETTERS:
        encoded = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(encoded) != 1:
            raise SystemExit(f"' {letter}' is not a single token: {encoded}")
        letters.append(encoded[0])
    encoded = [tokenizer.encode(item["prompt"], add_special_tokens=False) for item in items]
    kept = [i for i, e in enumerate(encoded) if len(e) <= args.max_length]
    if len(kept) < len(items):
        log(f"dropping {len(items) - len(kept)} items longer than {args.max_length} tokens")
    items = [items[i] for i in kept]
    encoded = [encoded[i] for i in kept]
    lengths = [len(e) for e in encoded]
    width = max(lengths)
    ids = torch.full((len(items), width), qb.PAD_ID, dtype=torch.int32)
    for row, tokens in enumerate(encoded):
        ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            input_ids=ids,
            lengths=torch.tensor(lengths),
            gold=[item["gold"] for item in items],
            subjects=[item["subject"] for item in items],
            ids=[item["id"] for item in items],
            letter_ids=letters,
            shots=args.shots,
        ),
        out / "mmlu-tokens.pt",
    )
    chunks = qb.pack_by_length(lengths, args.chunk_tokens, args.chunk_sequences)
    padded = sum(len(c) * max(lengths[i] for i in c) for c in chunks)
    log(f"{len(items)} items, {sum(lengths)} real tokens, {padded} padded in {len(chunks)} chunks, longest {width}")
    per_stream_gib = padded * 4 * 2048 * 2 / 2**30
    log(f"host memory per stream {per_stream_gib:.1f} GiB (streams = bf16 ref + noise + one per ternary checkpoint)")
    log(
        "next (CPU, one sequential pass over the 41 GB PLE table):\n  "
        + shlex.join(
            ["scripts/qwen4-ptq.py", "ngram-rows", "--model", str(qb.MODEL_DIR), "--tokens", str(out / "mmlu-tokens.pt"),
             "--out", str(out / "mmlu-ngram-rows.pt")]
        )
    )


def mmlu(args) -> None:
    import torch

    from tritium.torch.qwen4_ptq import (
        LANGUAGE_PREFIX,
        CompactRowEmbedding,
        Qwen4ChunkRunner,
        Qwen4LayerSource,
        SafetensorsCheckpoint,
        load_text_config,
    )
    from tritium.torch.qwen4_rotation import dequantized_layer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    config = load_text_config(args.model)
    data = torch.load(Path(args.tokens), weights_only=True)
    ids, lengths = data["input_ids"].long(), data["lengths"].tolist()
    gold, subjects, letters = data["gold"], data["subjects"], data["letter_ids"]
    directories = [Path(p) for p in args.ternary]
    labels = args.label or [p.name for p in directories]
    if len(labels) != len(directories) or len(set(labels)) != len(labels) or {REF_LABEL, NOISE_LABEL} & set(labels):
        raise SystemExit(f"--label must be one distinct label per --ternary dir (not {REF_LABEL!r} or {NOISE_LABEL!r})")
    quantized = {}
    for label, directory in zip(labels, directories):
        layers = [i for i in range(config.num_hidden_layers) if (directory / f"layer-{i:02d}.safetensors").exists()]
        if args.ternary_layers is not None:
            layers = [i for i in layers if i < args.ternary_layers]
        quantized[label] = set(layers)
    stream_labels = [REF_LABEL] + ([NOISE_LABEL] if args.noise_floor else []) + labels

    chunks = qb.pack_by_length(lengths, args.chunk_tokens, args.chunk_sequences)
    chunk_ids = [ids[idx, : max(lengths[i] for i in idx)] for idx in chunks]
    padded = sum(c.numel() for c in chunk_ids)
    host_gib = padded * config.hc_count * config.hidden_size * 2 / 2**30 * len(stream_labels)
    log(f"{len(lengths)} items in {len(chunks)} chunks, {padded} padded tokens, {len(stream_labels)} streams, "
        f"{host_gib:.1f} GiB host memory for the streams")
    if host_gib > args.max_host_gib:
        raise SystemExit(
            f"streams need {host_gib:.1f} GiB of host memory (> --max-host-gib {args.max_host_gib}): "
            "use --per-subject in mmlu-prepare, fewer --ternary dirs per run, or --no-noise-floor"
        )

    class Runner(Qwen4ChunkRunner):
        """Chunks of different widths (each right-padded to its longest member)."""

        def __init__(self) -> None:
            super().__init__(config, chunk_ids[0], 1, device)
            self.sequences = chunk_ids

        @property
        def chunks(self) -> int:
            return len(self.sequences)

        def ids(self, chunk: int):
            return self.sequences[chunk]

    runner = Runner()
    saved = torch.load(args.ngram_rows, weights_only=True)
    rows = {i: CompactRowEmbedding(v["row_ids"], v["rows"]) for i, v in saved.items()}
    source = Qwen4LayerSource(config, SafetensorsCheckpoint(args.model), ngram_rows=rows)

    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    first = [runner.embed(embed, c).cpu() for c in range(runner.chunks)]
    del embed
    torch.cuda.empty_cache()
    streams = {label: list(first) for label in stream_labels}

    def advance(layer, label: str, det: bool) -> None:
        for c in range(runner.chunks):
            hidden = streams[label][c].to(device)
            with deterministic(det):
                out = runner.forward_layer(layer, hidden, c)
            streams[label][c] = out.cpu()
            del hidden, out

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(source.layer_state, 0)
    for index in range(config.num_hidden_layers):
        started = time.perf_counter()
        state = future.result()
        if index + 1 < config.num_hidden_layers:
            future = executor.submit(source.layer_state, index + 1)
        layer = source.load_layer(index, device, state)
        del state
        parameters = dict(layer.named_parameters())
        # bf16 weights first: the reference, the noise stream, and configs that leave this layer bf16.
        advance(layer, REF_LABEL, args.deterministic)
        if args.noise_floor:
            advance(layer, NOISE_LABEL, False)
        for label in labels:
            if index not in quantized[label]:
                advance(layer, label, args.deterministic)
        for label, directory in zip(labels, directories):
            if index not in quantized[label]:
                continue
            # Folds hadamard-rotation tensors back to W (and refuses what it cannot read).
            dense = dequantized_layer(directory, index, device=device)
            originals = {name: parameters[name].data for name in dense}
            for name, value in dense.items():
                parameters[name].data = value.to(device)
            advance(layer, label, args.deterministic)
            for name, value in originals.items():
                parameters[name].data = value
            del dense, originals
        log(f"layer {index} {config.layer_types[index]}: {time.perf_counter() - started:.1f}s")
        del layer, parameters
        gc.collect()
        torch.cuda.empty_cache()
    executor.shutdown()

    mixer, lm_head = source.head(device)
    lm_head = lm_head.float()
    gold_list = [int(g) for g in gold]
    count = len(gold_list)
    letter_t = torch.tensor(letters, device=device)
    pred = {label: [0] * count for label in stream_labels}
    pieces: Dict[str, Dict[str, list]] = {
        label: dict(kl=[0.0] * count, top1=[False] * count, kl_choices=[0.0] * count, pred_ref=[0] * count)
        for label in stream_labels[1:]
    }
    for c, idx in enumerate(chunks):
        last = torch.tensor([lengths[i] - 1 for i in idx], device=device)
        rows_ix = torch.arange(len(idx), device=device)
        chunk_logits = {}
        for label in stream_labels:
            hidden = mixer(streams[label][c].to(device))
            chunk_logits[label] = hidden[rows_ix, last].float() @ lm_head.T  # fp32 logits
            streams[label][c] = None
            for item, letter in zip(idx, chunk_logits[label][:, letter_t].argmax(-1).tolist()):
                pred[label][item] = letter
        for label in stream_labels[1:]:
            comparison = answer_metrics(chunk_logits[REF_LABEL], chunk_logits[label], letters)
            for key in ("kl", "top1", "kl_choices"):
                for item, value in zip(idx, comparison[key].tolist()):
                    pieces[label][key][item] = value
        del chunk_logits
    per_item = dict(
        id=data["ids"], gold=gold_list, subject=subjects, pred=pred,
        kl={label: pieces[label]["kl"] for label in stream_labels[1:]},
        kl_choices={label: pieces[label]["kl_choices"] for label in stream_labels[1:]},
        top1={label: [int(v) for v in pieces[label]["top1"]] for label in stream_labels[1:]},
    )
    report_streams = report_from_items(per_item)
    report = dict(
        model=str(args.model), shots=data["shots"], items=len(gold_list), deterministic=args.deterministic,
        noise_floor=NOISE_LABEL if args.noise_floor else None,
        ternary={label: str(d) for label, d in zip(labels, directories)},
        ternary_layers={label: sorted(v) for label, v in quantized.items()},
        logits="fp32 (bf16 hidden after the head mixer, bf16 lm_head upcast, TF32 off), last real token",
        streams=report_streams, per_item=per_item, seconds=round(time.time() - STARTED, 1),
    )
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print_mmlu(report_streams)


def print_mmlu(streams: dict) -> None:
    log(f"{'stream':32} {'acc':>7} {'d_acc':>7} {'KL':>8} {'top1':>7} {'letter':>7} {'r->w':>5} {'w->r':>5}")
    for label, s in streams.items():
        tail = ""
        if "mean_kl_vs_ref" in s:
            tail = (f" {s['accuracy_delta_vs_ref']:+7.4f} {s['mean_kl_vs_ref']:8.4f} {s['top1_agreement_vs_ref']:7.4f} "
                    f"{s['letter_agreement_vs_ref']:7.4f} {s['right_to_wrong']:5d} {s['wrong_to_right']:5d}")
        mark = "  <- noise floor" if label == NOISE_LABEL else ""
        log(f"{label:32} {s['accuracy']:7.4f}{tail}{mark}")


# ---------------------------------------------------------------------------
# Generation tasks


def build_tasks(args) -> Dict[str, List[dict]]:
    data = Path(args.data)
    out: Dict[str, List[dict]] = {}
    for name in args.tasks:
        if name == "gsm8k":
            out[name] = qb.gsm8k_tasks(data, limit=args.gsm8k_limit, max_new_tokens=args.gsm8k_max_new)
        elif name == "humaneval":
            out[name] = qb.humaneval_tasks(data, limit=args.humaneval_limit, max_new_tokens=args.humaneval_max_new)
        elif name == "chat":
            out[name] = qb.chat_tasks(Path(args.chat_file), limit=args.chat_limit)
        else:
            raise SystemExit(f"unknown task {name!r}")
    return out


def stage_prepare(args, root: Path) -> Dict[str, dict]:
    """Write ``tasks/<task>.tasks.jsonl`` and ``.requests.jsonl`` (shared by all backends)."""

    (root / "tasks").mkdir(parents=True, exist_ok=True)
    tokenizer = None
    summary = {}
    for name, tasks in build_tasks(args).items():
        tasks_path, requests_path = root / "tasks" / f"{name}.tasks.jsonl", root / "tasks" / f"{name}.requests.jsonl"
        if tasks_path.exists() and requests_path.exists():
            existing = [t["id"] for t in qb.read_jsonl(tasks_path)]
            if existing == [t["id"] for t in tasks] and not args.refresh:
                requests = qb.read_jsonl(requests_path)
                summary[name] = qb.estimate_seconds(requests, prefill_tps=args.prefill_tps, decode_tps=args.decode_tps)
                continue
        tokenizer = tokenizer or load_tokenizer()
        requests = qb.to_generation_requests(tokenizer, tasks, args.reasoning_effort)
        qb.write_jsonl(tasks_path, tasks)
        qb.write_jsonl(requests_path, requests)
        summary[name] = qb.estimate_seconds(requests, prefill_tps=args.prefill_tps, decode_tps=args.decode_tps)
    for name, est in summary.items():
        log(f"{name}: {est['requests']} requests, {est['prompt_tokens']} prompt tokens, up to {est['max_new_tokens']} new "
            f"tokens, <= {est['seconds_upper_bound'] / 60:.0f} min at {args.prefill_tps:.0f} prefill / {args.decode_tps:.0f} decode tok/s")
    return summary


def stage_generate(args, root: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    owner: Dict[str, str] = {}
    requests: List[dict] = []
    for name in args.tasks:
        for request in qb.read_jsonl(root / "tasks" / f"{name}.requests.jsonl"):
            owner[request["id"]] = name
            requests.append(request)
    if len(owner) != len(requests):
        raise SystemExit("request ids are not unique across tasks")
    if args.backend == "rust":
        combined, raw = run / "all.requests.jsonl", run / "all.raw.jsonl"
        qb.write_jsonl(combined, requests)
        code = qb.run_rust_backend(
            Path(args.rust_bin), Path(args.checkpoint), combined, raw, max_context=args.max_context, ple=args.ple,
            ple_gguf=Path(args.ple_gguf) if args.ple_gguf else None,
            ple_int8=Path(args.ple_int8) if args.ple_int8 else None, log=run / "rust.log",
        )
        if code != 0:
            log(f"rust example exited {code}; partial output kept, rerun to resume (see {run / 'rust.log'})")
        tokenizer = load_tokenizer()
        qb.decode_rust_outputs(raw, run / "all.outputs.jsonl", tokenizer)
        rows = qb.read_jsonl(run / "all.outputs.jsonl")
    else:
        extra = shlex.split(args.llama_args)
        server = qb.LlamaServer(args.llama_url, binary=Path(args.llama_server_bin) if args.llama_server_bin else None,
                                model=Path(args.gguf) if args.gguf else None, args=extra, port=args.llama_port,
                                log=run / "llama-server.log")
        try:
            qb.run_llama_backend(server, requests, run / "all.outputs.jsonl", concurrency=args.concurrency, log=log)
        finally:
            server.close()
        rows = qb.read_jsonl(run / "all.outputs.jsonl")
    for name in args.tasks:
        qb.write_jsonl(run / f"{name}.outputs.jsonl", [r for r in rows if owner.get(r["id"]) == name])


def stage_score(args, root: Path, run: Path) -> dict:
    summary = dict(label=args.label_run, backend=args.backend, tasks={})
    for name in args.tasks:
        tasks = {t["id"]: t for t in qb.read_jsonl(root / "tasks" / f"{name}.tasks.jsonl")}
        outputs = {o["id"]: o for o in qb.read_jsonl(run / f"{name}.outputs.jsonl")}
        scorer = qb.SCORERS[name]
        todo = [(tid, tasks[tid], outputs[tid]) for tid in tasks if tid in outputs]

        def one(entry):
            tid, task, output = entry
            result = scorer(task, output)
            return dict(id=tid, finish=output.get("finish"), generated_tokens=output.get("generated_tokens", 0),
                        output_text=output.get("output_text", ""), **result)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.score_workers) as pool:
            samples = list(pool.map(one, todo))
        qb.write_jsonl(run / f"{name}.samples.jsonl", samples)
        entry = qb.summarize_samples(samples)
        entry["missing"] = len(tasks) - len(samples)
        if name == "chat":
            failures: Dict[str, int] = {}
            for s in samples:
                for reason in s["failed"]:
                    failures[reason.split(":")[0]] = failures.get(reason.split(":")[0], 0) + 1
            entry["failed_checks"] = failures
        if name == "humaneval":
            entry["isolation"] = sorted({s.get("isolation", "?") for s in samples})
            entry["status"] = {k: sum(1 for s in samples if s["status"] == k) for k in sorted({s["status"] for s in samples})}
        summary["tasks"][name] = entry
        log(f"{name}: {entry['correct']}/{entry['n']} = {entry['accuracy']:.4f} +- {entry['standard_error']:.4f}"
            f" (missing {entry['missing']})")
    summary["settings"] = {k: getattr(args, k) for k in (
        "reasoning_effort", "gsm8k_limit", "humaneval_limit", "max_context", "ple", "checkpoint", "gguf", "llama_args")}
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def run_tasks(args) -> None:
    args.tasks = [t for t in args.tasks.split(",") if t]
    root = Path(args.out)
    label = args.label_run or (Path(args.checkpoint).name if args.backend == "rust" and args.checkpoint else
                               Path(args.gguf).stem if args.gguf else args.backend)
    args.label_run = label
    run = root / label
    if args.stage in ("prepare", "all"):
        stage_prepare(args, root)
    if args.stage in ("generate", "all"):
        stage_generate(args, root, run)
    if args.stage in ("score", "all"):
        stage_score(args, root, run)


# ---------------------------------------------------------------------------
# CLI


def fetch_data(args) -> None:
    sums = qb.fetch_datasets(Path(args.data))
    for name, digest in sorted(sums.items()):
        log(f"{digest}  {name}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-data", help="download MMLU/GSM8K/HumanEval parquet files and write SHA256SUMS")
    p.add_argument("--data", default=str(qb.DATA_DIR))
    p.set_defaults(func=fetch_data)

    p = sub.add_parser("mmlu-prepare", help="build and tokenize MMLU items (CPU)")
    p.add_argument("--data", default=str(qb.DATA_DIR))
    p.add_argument("--out", required=True)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--per-subject", type=int, default=None, help="seeded random cap per subject (default: all)")
    p.add_argument("--shots", type=int, default=0, help="dev examples per prompt (0-5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-length", type=int, default=2048, help="drop items with longer prompts")
    p.add_argument("--shard", default="0/1", help="K/N: every N-th item starting at K, so a big run fits in host memory; "
                   "merge the shard reports with mmlu-merge")
    p.add_argument("--chunk-tokens", type=int, default=8192, help="padded tokens per forward chunk")
    p.add_argument("--chunk-sequences", type=int, default=32)
    p.set_defaults(func=mmlu_prepare)

    p = sub.add_parser("mmlu", help="layer-streamed MMLU: bf16 reference + noise floor + ternary checkpoints (GPU)")
    p.add_argument("--model", default=str(qb.MODEL_DIR))
    p.add_argument("--tokens", required=True, help="mmlu-tokens.pt from mmlu-prepare")
    p.add_argument("--ngram-rows", required=True, help="qwen4-ptq.py ngram-rows output for those tokens")
    p.add_argument("--ternary", nargs="*", default=[], help="ternary checkpoint directories")
    p.add_argument("--label", nargs="+", default=None)
    p.add_argument("--report", required=True)
    p.add_argument("--ternary-layers", type=int, default=None)
    p.add_argument("--chunk-tokens", type=int, default=8192)
    p.add_argument("--chunk-sequences", type=int, default=32)
    p.add_argument("--max-host-gib", type=float, default=24.0)
    p.add_argument("--device", default="cuda", help="cuda (the real run) or cpu (tiny test models)")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                   help="deterministic kernels for the reference and the ternary streams")
    p.add_argument("--noise-floor", action=argparse.BooleanOptionalAction, default=True,
                   help="extra nondeterministic bf16 stream")
    p.set_defaults(func=mmlu)

    p = sub.add_parser("mmlu-merge", help="merge MMLU shard reports (CPU)")
    p.add_argument("--reports", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=mmlu_merge)

    p = sub.add_parser("run", help="GSM8K / HumanEval / chat-sanity generation, scoring and summary")
    p.add_argument("--tasks", default=",".join(TASK_NAMES))
    p.add_argument("--stage", choices=("prepare", "generate", "score", "all"), default="all")
    p.add_argument("--out", required=True, help="run root: tasks/ is shared, <label>/ per backend run")
    p.add_argument("--label-run", default=None, help="run directory name (default: checkpoint or GGUF name)")
    p.add_argument("--backend", choices=("rust", "llama"), default="rust")
    p.add_argument("--data", default=str(qb.DATA_DIR))
    p.add_argument("--gsm8k-limit", type=int, default=250)
    p.add_argument("--gsm8k-max-new", type=int, default=512)
    p.add_argument("--humaneval-limit", type=int, default=None)
    p.add_argument("--humaneval-max-new", type=int, default=768)
    p.add_argument("--chat-file", default=str(CHAT_FILE))
    p.add_argument("--chat-limit", type=int, default=None)
    p.add_argument("--reasoning-effort", default="off", choices=("off", "low", "high", "xhigh"))
    p.add_argument("--refresh", action="store_true", help="rebuild the shared task files")
    p.add_argument("--score-workers", type=int, default=4)
    p.add_argument("--prefill-tps", type=float, default=600.0, help="for the printed time bound only")
    p.add_argument("--decode-tps", type=float, default=140.0, help="for the printed time bound only")
    rust = p.add_argument_group("rust backend (resident executor example)")
    rust.add_argument("--rust-bin", default=None, help="built qwen4_generate_jsonl example")
    rust.add_argument("--checkpoint", default=None, help="ternary checkpoint directory")
    rust.add_argument("--max-context", type=int, default=4096)
    rust.add_argument("--ple", choices=("exact", "iq4nl", "int8"), default="exact")
    rust.add_argument("--ple-gguf", default=None, help="Q8_0 GGUF directory or ':'-separated splits (for --ple iq4nl)")
    rust.add_argument("--ple-int8", default=None, help="int8 PLE table directory (scripts/qwen4-ple-int8.py; for --ple int8)")
    llama = p.add_argument_group("llama backend (llama-server)")
    llama.add_argument("--llama-url", default=None, help="use a running server instead of starting one")
    llama.add_argument("--llama-server-bin", default=None)
    llama.add_argument("--gguf", default=None)
    llama.add_argument("--llama-args", default="-ngl 99 --n-cpu-moe 20 -c 8192 -np 1 --load-mode none -t 16")
    llama.add_argument("--llama-port", type=int, default=18080)
    llama.add_argument("--concurrency", type=int, default=1, help="parallel requests (needs -np >= this)")
    p.set_defaults(func=run_tasks)

    args = parser.parse_args(argv)
    if args.command == "run" and args.stage in ("generate", "all"):
        if args.backend == "rust" and not (args.rust_bin and args.checkpoint):
            parser.error("--backend rust needs --rust-bin and --checkpoint")
        if args.backend == "llama" and not (args.llama_url or (args.llama_server_bin and args.gguf)):
            parser.error("--backend llama needs --llama-url, or --llama-server-bin and --gguf")
        if args.ple == "iq4nl" and not args.ple_gguf:
            parser.error("--ple iq4nl needs --ple-gguf")
        if args.ple == "int8" and not args.ple_int8:
            parser.error("--ple int8 needs --ple-int8")
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
