#!/usr/bin/env python3
"""Error attribution for the Qwen4-35B-A3B ternary PTQ (measurement only).

Streams one bf16 reference and several configurations side by side over the
held-out tokens of ``scripts/qwen4-ptq.py evaluate`` and reports, against the
same reference stream:

* KL(ref || config), top-1 agreement and perplexity, over all positions and
  over the llama.cpp ``--kl-divergence`` window (positions n/2 .. n-2 of each
  2048-token sequence), overall and by source;
* per layer: stream relative error and routing statistics of the config's own
  router against the reference router at the same tokens (top-8 set flip rate,
  experts changed per token, total-variation distance of the routing weights).

A configuration (``--configs`` JSON list) chooses, per layer:

* ``ternary``: a v2 ternary checkpoint directory, or null for bf16;
* ``layers``: layer spec ("0-3,11-23"), default: every layer the checkpoint has;
* ``families``: subset of ``["mixer", "shared", "experts"]`` to take from the
  checkpoint (the rest stays bf16), default all;
* ``route``: ``own`` (normal), ``forced`` (expert indices and weights taken
  from the reference forward at that layer and token) or ``forced-index``
  (reference indices, weights from the config's own router renormalized over
  them);
* ``force_shared_gate`` / ``force_hc``: take the shared-expert gate logit /
  the hyper-connection mixing and injection weights from the reference;
* ``deterministic``: ``torch.use_deterministic_algorithms(True)`` around the
  config's forward; ``router_fp32``: router logits in fp32.

Logits are computed in fp32 (bf16 hidden state and bf16 ``lm_head`` upcast,
TF32 off), unlike ``qwen4-ptq.py evaluate`` which rounds logits to bf16.

``--kld-base`` writes the reference log-probabilities in llama.cpp's
``--kl-divergence-base`` format (``_logits_`` magic, n_ctx, n_vocab, n_chunk,
int32 tokens, then per sequence and position n/2 .. n-2: float scale, float
min_log_prob, uint16 codes), so ``llama-perplexity --kl-divergence`` can score
a GGUF against exactly this reference on exactly these tokens and windows.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import concurrent.futures
import contextlib
import gc
import json
import math
import struct
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1] / "crates" / "tritium-py" / "python" / "tritium"
# Import the pure-Python torch modules without the compiled extension.
for _name, _path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        _module.__path__ = [str(_path)]
        sys.modules[_name] = _module

from tritium.torch.gpu_ternary_fit import dequantize_planes  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX,
    LAYER_PREFIX,
    Q8_LINEARS_EXTENSION,
    CompactRowEmbedding,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    TERNARY_LINEARS,
    load_text_config,
    unpack_trits_d2,
)

STARTED = time.time()
_TERNARY_NAMES = {name + ".weight" for name in TERNARY_LINEARS}
FAMILIES = ("mixer", "shared", "experts")


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:9.1f}s] {message}", flush=True)


def family(name: str) -> str:
    if name.startswith("mlp.experts."):
        return "experts"
    if name.startswith("mlp.shared_expert."):
        return "shared"
    return "mixer"


def parse_layers(spec, available):
    if spec is None:
        return set(available)
    out = set()
    for part in str(spec).split(","):
        first, _, last = part.partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return out & set(available)


# ``read_packed`` takes each tensor's stored planes as its whole weight. Under ``q8_0-linears``
# that still holds for the planes it finds (the Q8_0 linears have none and stay bf16 here);
# any other format extension (expert extra planes, ...) changes what the planes mean.
PLANES_ONLY_EXTENSIONS = frozenset({Q8_LINEARS_EXTENSION})


def refuse_unread_extensions(directory: Path, label: str) -> None:
    path = directory / "tritium-ternary.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    unread = sorted(set(manifest.get("extensions") or ()) - PLANES_ONLY_EXTENSIONS)
    if unread:
        raise SystemExit(f"{label}: {directory} declares format extensions {unread}, which this study does not read")


class Config:
    def __init__(self, raw: dict, layers_total: int) -> None:
        self.label = raw["label"]
        self.ternary = Path(raw["ternary"]) if raw.get("ternary") else None
        available = []
        if self.ternary is not None:
            refuse_unread_extensions(self.ternary, self.label)
            available = [i for i in range(layers_total) if (self.ternary / f"layer-{i:02d}.safetensors").exists()]
        self.layers = parse_layers(raw.get("layers"), available)
        self.families = set(raw.get("families", FAMILIES))
        if not self.families <= set(FAMILIES):
            raise SystemExit(f"{self.label}: unknown families {self.families}")
        self.route = raw.get("route", "own")
        if self.route not in ("own", "forced", "forced-index"):
            raise SystemExit(f"{self.label}: route must be own, forced or forced-index")
        self.force_shared_gate = bool(raw.get("force_shared_gate", False))
        self.force_hc = bool(raw.get("force_hc", False))
        self.deterministic = bool(raw.get("deterministic", False))
        self.router_fp32 = bool(raw.get("router_fp32", False))
        self.q8_families = set(raw.get("q8_families", ()))
        if not self.q8_families <= set(FAMILIES) or self.q8_families & (self.families if self.ternary else set()):
            raise SystemExit(f"{self.label}: q8_families must be families not taken from the checkpoint")

    def describe(self) -> dict:
        return dict(
            ternary=str(self.ternary) if self.ternary else None,
            layers=sorted(self.layers),
            families=sorted(self.families),
            route=self.route,
            force_shared_gate=self.force_shared_gate,
            force_hc=self.force_hc,
            deterministic=self.deterministic,
            router_fp32=self.router_fp32,
            q8_families=sorted(self.q8_families),
        )


def load_ngram_rows(path: str):
    saved = torch.load(path, weights_only=True)
    return {index: CompactRowEmbedding(value["row_ids"], value["rows"]) for index, value in saved.items()}


def read_packed(directory: Path, index: int):
    from safetensors.torch import load_file

    prefix = LAYER_PREFIX.format(index)
    tensors = load_file(str(directory / f"layer-{index:02d}.safetensors"))
    out = {}
    for name, value in tensors.items():
        if name.endswith(".trits_d2"):
            base = name[: -len(".trits_d2")]
            out[base[len(prefix) :]] = (value, tensors[base + ".scales"])
    return out


def q8_0_emulate(weight: torch.Tensor, batch: int = 16) -> torch.Tensor:
    """ggml Q8_0 round trip along the input (last) dimension: blocks of 32, d = amax / 127 stored as f16."""

    def one(w):
        x = w.float().reshape(*w.shape[:-1], -1, 32)
        d = x.abs().amax(-1, keepdim=True) / 127.0
        inverse = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        q = torch.round(x * inverse).clamp(-127, 127)
        return (q * d.half().float()).reshape(w.shape).to(w.dtype)

    if weight.ndim == 3:
        return torch.cat([one(weight[i : i + batch]) for i in range(0, weight.shape[0], batch)])
    return one(weight)


def dequantize_on_device(packed, device, dtype=torch.bfloat16, batch=32):
    """``{name: dense bf16}`` with the exact f32 plane accumulation, sliced to bound memory."""

    dense = {}
    for name, (trits_d2, scales) in packed.items():
        if trits_d2.ndim == 4:  # [P, E, rows, cols/4]: fused experts
            parts = []
            for start in range(0, trits_d2.shape[1], batch):
                t = unpack_trits_d2(trits_d2[:, start : start + batch].to(device))
                s = scales[:, start : start + batch].to(device)
                parts.append(dequantize_planes(t, s).to(dtype))
                del t, s
            dense[name] = torch.cat(parts)
            del parts
        else:
            t = unpack_trits_d2(trits_d2.to(device))
            dense[name] = dequantize_planes(t, scales.to(device)).to(dtype)
            del t
    return dense


class Context:
    """What the patched router / gates / hyper-connections do on the current call."""

    def __init__(self, need_hc: bool, need_shared: bool) -> None:
        self.recording = False
        self.config: Config | None = None
        self.record: dict = {}
        self.need_hc = need_hc
        self.need_shared = need_shared
        self.own = None  # (scores, indices) of the config's own router on the last call


def router_stats(own_scores, own_idx, ref_scores, ref_idx, experts: int) -> dict:
    overlap = (own_idx[:, :, None] == ref_idx[:, None, :]).any(-1).sum(-1)
    k = own_idx.shape[-1]
    dense_own = torch.zeros(own_idx.shape[0], experts, device=own_idx.device)
    dense_ref = torch.zeros_like(dense_own)
    dense_own.scatter_(1, own_idx, own_scores.float())
    dense_ref.scatter_(1, ref_idx, ref_scores.float())
    tv = 0.5 * (dense_own - dense_ref).abs().sum(-1)
    return dict(
        tokens=int(own_idx.shape[0]),
        flips=int((overlap < k).sum()),
        changed=int((k - overlap).sum()),
        tv=float(tv.double().sum()),
        top1_expert_changed=int((own_idx[:, 0] != ref_idx[:, 0]).sum()),
    )


def patch_layer(layer, ctx: Context, stats: dict) -> None:
    gate = layer.mlp.gate
    original_gate = gate.forward

    def gate_forward(hidden_states):
        config = ctx.config
        if config is not None and config.router_fp32:
            h = hidden_states.reshape(-1, gate.hidden_dim)
            logits = F.linear(h.float(), gate.weight.float())
            probs = torch.softmax(logits, dim=-1)
            top, idx = torch.topk(probs, gate.top_k, dim=-1)
            top = (top / top.sum(-1, keepdim=True)).to(hidden_states.dtype)
            scores = top
        else:
            logits, scores, idx = original_gate(hidden_states)
        if ctx.recording:
            # Margin between the 8th and 9th router logit (in logit units) of the reference.
            top9 = torch.topk(logits.float(), gate.top_k + 1, dim=-1).values
            margin = top9[:, gate.top_k - 1] - top9[:, gate.top_k]
            ctx.record["router"] = (scores, idx)
            ctx.record["margin"] = margin
            return logits, scores, idx
        ref_scores, ref_idx = ctx.record["router"]
        ctx.own = router_stats(scores, idx, ref_scores, ref_idx, gate.num_experts)
        if config.route == "forced":
            return logits, ref_scores, ref_idx
        if config.route == "forced-index":
            probs = torch.softmax(logits.float(), dim=-1)
            weights = probs.gather(1, ref_idx)
            weights = (weights / weights.sum(-1, keepdim=True)).to(scores.dtype)
            return logits, weights, ref_idx
        return logits, scores, idx

    gate.forward = gate_forward

    shared_gate = layer.mlp.shared_expert_gate
    original_shared = shared_gate.forward

    def shared_forward(x):
        out = original_shared(x)
        if ctx.recording:
            if ctx.need_shared:
                ctx.record["shared_gate"] = out
            return out
        if ctx.config.force_shared_gate:
            return ctx.record["shared_gate"]
        return out

    shared_gate.forward = shared_forward

    for key in ("attn_hyper_connection", "mlp_hyper_connection"):
        module = getattr(layer, key)

        def hc_forward(hyper_input, module=module, key=key):
            # Mirrors Qwen4MoeTextGatedResidual.forward (use_combine=True).
            normed = module.hc_norm(hyper_input)
            weight = F.silu(module.input_mix_weight_down(normed) / module.hc_count)
            weight = torch.sigmoid(module.input_mix_weight_up(weight))
            weight = weight.unflatten(-1, (module.hc_count, module.hidden_size))
            injection = 2 * torch.sigmoid(module.block_inject_weight(normed) / module.hc_count)
            if ctx.recording:
                if ctx.need_hc:
                    ctx.record[key] = (weight, injection)
            elif ctx.config.force_hc:
                weight, injection = ctx.record[key]
            mixed = (weight * normed.unflatten(-1, (module.hc_count, module.hidden_size))).mean(dim=-2)
            return mixed, hyper_input, injection

        module.forward = hc_forward


def _sq(x: torch.Tensor) -> float:
    return float(x.float().pow(2).sum())


@contextlib.contextmanager
def deterministic(enabled: bool):
    if not enabled:
        yield
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


def llama_encode(logits: torch.Tensor) -> torch.Tensor:
    """llama.cpp perplexity.cpp ``log_softmax(n_vocab, logits, uint16_t*, tok)`` -> [n, 4 + V] uint16."""

    mx = logits.max(-1).values
    mn = torch.maximum(logits.min(-1).values, mx - 16)
    sum_exp = torch.exp(logits - mx[:, None]).double().sum(-1)
    lse = torch.log(sum_exp).float()
    min_log_prob = mn - mx - lse
    scale = (mx - mn) / 65535.0
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    codes = torch.round(inv[:, None] * (logits - mn[:, None]))
    codes = torch.where(logits > mn[:, None], codes, torch.zeros_like(codes)).clamp(0, 65535)
    codes = codes.to(torch.int32).to(torch.uint16)
    header = torch.stack([scale, min_log_prob], dim=-1).contiguous().view(torch.uint16)
    return torch.cat([header, codes], dim=-1)


def llama_decode(encoded: torch.Tensor) -> torch.Tensor:
    header = encoded[:, :4].contiguous().view(torch.float32)
    scale, min_log_prob = header[:, 0], header[:, 1]
    return scale[:, None] * encoded[:, 4:].to(torch.int32).float() + min_log_prob[:, None]


@torch.no_grad()
def run(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    config = load_text_config(args.model)
    checkpoint = SafetensorsCheckpoint(args.model)
    data = torch.load(args.tokens, weights_only=True)
    ids = data["input_ids"][: args.sequences].long()
    sources = data["sources"][: args.sequences]
    runner = Qwen4ChunkRunner(config, ids, args.chunk, device)
    source = Qwen4LayerSource(config, checkpoint, ngram_rows=load_ngram_rows(args.ngram_rows))
    total_layers = config.num_hidden_layers
    run_layers = args.layers or total_layers
    configs = [Config(raw, total_layers) for raw in json.loads(Path(args.configs).read_text())]
    labels = [c.label for c in configs]
    if len(set(labels)) != len(labels) or "ref" in labels:
        raise SystemExit("config labels must be distinct and not 'ref'")
    pairs = [tuple(p) for p in (args.pair or [])]
    for base, other in pairs:
        if base not in labels + ["ref"] or other not in labels:
            raise SystemExit(f"bad pair {base} {other}")
    ctx = Context(any(c.force_hc for c in configs), any(c.force_shared_gate for c in configs))
    log(f"eval tokens {ids.numel()} {tuple(ids.shape)}, layers {run_layers}")
    for c in configs:
        log(f"config {c.label}: {json.dumps(c.describe())}")

    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", device)
    reference = [runner.embed(embed, chunk) for chunk in range(runner.chunks)]
    del embed
    stream_device = torch.device(args.stream_device)

    def park(x):
        if stream_device.type == "cpu":
            return x.to("cpu", non_blocking=False).pin_memory()
        return x

    streams = {label: [park(chunk.clone()) for chunk in reference] for label in labels}
    torch.cuda.empty_cache()

    directories = sorted({c.ternary for c in configs if c.ternary is not None}, key=str)

    def prefetch(index):
        state = source.layer_state(index)
        packed = {
            d: read_packed(d, index)
            for d in directories
            if any(c.ternary == d and index in c.layers for c in configs)
        }
        return state, packed

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(prefetch, 0)
    per_layer = []
    for index in range(run_layers):
        started = time.perf_counter()
        state, packed = future.result()
        if index + 1 < run_layers:
            future = executor.submit(prefetch, index + 1)
        layer = source.load_layer(index, device, state)
        del state
        patch_layer(layer, ctx, {})
        parameters = dict(layer.named_parameters())
        bf16 = {name: p.data for name, p in parameters.items()}
        dense = {d: dequantize_on_device(p, device) for d, p in packed.items()}
        del packed
        assignments = {}
        q8_cache = {}
        ternary_names = [name for name in bf16 if name in _TERNARY_NAMES or name.startswith("mlp.experts.")]
        for c in configs:
            chosen = {}
            if c.ternary is not None and index in c.layers:
                for name, value in dense[c.ternary].items():
                    if family(name) in c.families:
                        chosen[name] = value
            if c.q8_families:
                names = dense[c.ternary].keys() if c.ternary is not None and c.ternary in dense else ternary_names
                for name in names:
                    if family(name) in c.q8_families:
                        if name not in q8_cache:
                            q8_cache[name] = q8_0_emulate(bf16[name])
                        chosen[name] = q8_cache[name]
            assignments[c.label] = chosen
        loaded = time.perf_counter()
        sums = {label: dict(num=0.0, den=0.0, tokens=0, flips=0, changed=0, tv=0.0, top1_expert_changed=0) for label in labels}
        margins = []
        for chunk in range(runner.chunks):
            for name, value in bf16.items():
                parameters[name].data = value
            ctx.recording, ctx.config, ctx.record = True, None, {}
            new_reference = runner.forward_layer(layer, reference[chunk], chunk)
            margins.append(ctx.record["margin"].float().cpu())
            ctx.recording = False
            for c in configs:
                for name, value in bf16.items():
                    parameters[name].data = value
                for name, value in assignments[c.label].items():
                    parameters[name].data = value
                ctx.config = c
                ctx.own = None
                with deterministic(c.deterministic):
                    out = runner.forward_layer(layer, streams[c.label][chunk].to(device), chunk)
                s = sums[c.label]
                s["num"] += _sq(out - new_reference)
                s["den"] += _sq(new_reference)
                for key in ("tokens", "flips", "changed", "tv", "top1_expert_changed"):
                    s[key] += ctx.own[key]
                streams[c.label][chunk] = park(out)
                del out
            reference[chunk] = new_reference
            ctx.record = {}
            del new_reference
        for name, value in bf16.items():
            parameters[name].data = value
        margin = torch.cat(margins)
        record = dict(
            layer=index,
            type=config.layer_types[index],
            reference_router_margin=dict(
                mean=float(margin.mean()),
                median=float(margin.median()),
                below_0_01=float((margin < 0.01).float().mean()),
                below_0_05=float((margin < 0.05).float().mean()),
                below_0_1=float((margin < 0.1).float().mean()),
                below_0_25=float((margin < 0.25).float().mean()),
            ),
            configs={},
        )
        for c in configs:
            s = sums[c.label]
            record["configs"][c.label] = dict(
                ternary=bool(assignments[c.label]),
                stream_relative_error=math.sqrt(s["num"] / s["den"]),
                router_flip_rate=s["flips"] / s["tokens"],
                experts_changed_per_token=s["changed"] / s["tokens"],
                routing_tv=s["tv"] / s["tokens"],
                top1_expert_changed=s["top1_expert_changed"] / s["tokens"],
            )
        record["seconds"] = round(time.perf_counter() - started, 1)
        record["load_seconds"] = round(loaded - started, 1)
        per_layer.append(record)
        log(json.dumps(record))
        del layer, parameters, bf16, dense, assignments, q8_cache
        gc.collect()
        torch.cuda.empty_cache()
    executor.shutdown()

    # Head and metrics.
    mixer, lm_head = source.head(device)
    lm_head = lm_head.float()
    length = ids.shape[1]
    first = length // 2
    windows = {"all": (0, length), "llama_half": (first, length - 1)}
    keys = ("tokens", "kl", "kl_llama_approx", "top1", "nll_base", "nll_other", "predicted")
    comparisons = [("ref", label) for label in labels] + [p for p in pairs if p[0] != "ref"]
    totals = {pair: {} for pair in comparisons}
    kld_file = None
    if args.kld_base:
        kld_file = open(args.kld_base, "wb")
        kld_file.write(b"_logits_")
        kld_file.write(struct.pack("<I", length))
        kld_file.write(struct.pack("<i", lm_head.shape[0]))
        kld_file.write(struct.pack("<i", ids.shape[0]))
        kld_file.write(ids.to(torch.int32).numpy().tobytes())
    slice_tokens = args.logit_slice
    for chunk in range(runner.chunks):
        chunk_ids = runner.ids(chunk).to(device)
        hidden = {"ref": mixer(reference[chunk])}
        for label in labels:
            hidden[label] = mixer(streams[label][chunk].to(device))
        for row in range(chunk_ids.shape[0]):
            source_label = sources[chunk * args.chunk + row]
            for start in range(0, length, slice_tokens):
                stop = min(length, start + slice_tokens)
                logits = {key: (value[row, start:stop].float() @ lm_head.T) for key, value in hidden.items()}
                logp = {key: torch.log_softmax(value, dim=-1) for key, value in logits.items()}
                approx_base = None
                lo, hi = max(start, first), min(stop, length - 1)
                if hi > lo:
                    encoded = llama_encode(logits["ref"][lo - start : hi - start])
                    if kld_file is not None:
                        kld_file.write(encoded.cpu().numpy().tobytes())
                    approx_base = llama_decode(encoded)
                    del encoded
                targets_stop = min(stop, length - 1)
                targets = chunk_ids[row, start + 1 : targets_stop + 1]
                span = max(targets_stop - start, 0)
                for base, other in comparisons:
                    lb, lq = logp[base], logp[other]
                    kl = (lb.exp() * (lb - lq)).sum(-1)
                    same = lb.argmax(-1) == lq.argmax(-1)
                    nll_b = -lb[:span].gather(1, targets[:, None])[:, 0] if span else None
                    nll_q = -lq[:span].gather(1, targets[:, None])[:, 0] if span else None
                    approx = None
                    if base == "ref" and approx_base is not None:
                        lq_w = lq[lo - start : hi - start]
                        mask = approx_base > -16
                        approx = torch.where(mask, approx_base.exp() * (approx_base - lq_w), torch.zeros_like(lq_w)).sum(-1)
                    for window, (w0, w1) in windows.items():
                        a, b = max(start, w0), min(stop, w1)
                        if b <= a:
                            continue
                        bucket = totals[(base, other)].setdefault((window, source_label), dict.fromkeys(keys, 0.0))
                        sl = slice(a - start, b - start)
                        bucket["tokens"] += b - a
                        bucket["kl"] += float(kl[sl].double().sum())
                        bucket["top1"] += int(same[sl].sum())
                        if window == "llama_half" and approx is not None:
                            bucket["kl_llama_approx"] += float(approx[a - lo : b - lo].double().sum())
                        pa, pb = a - start, min(b, targets_stop) - start
                        if span and pb > pa:
                            bucket["nll_base"] += float(nll_b[pa:pb].double().sum())
                            bucket["nll_other"] += float(nll_q[pa:pb].double().sum())
                            bucket["predicted"] += pb - pa
                del logits, logp
        del hidden
    if kld_file is not None:
        kld_file.close()
        log(f"wrote {args.kld_base}")

    def finish(bucket):
        return dict(
            tokens=int(bucket["tokens"]),
            kl=bucket["kl"] / bucket["tokens"],
            kl_llama_approx=(bucket["kl_llama_approx"] / bucket["tokens"]) if bucket["kl_llama_approx"] else None,
            top1=bucket["top1"] / bucket["tokens"],
            ppl_base=math.exp(bucket["nll_base"] / bucket["predicted"]),
            ppl_other=math.exp(bucket["nll_other"] / bucket["predicted"]),
        )

    results = {}
    for (base, other), buckets in totals.items():
        entry = {}
        for window in windows:
            overall = dict.fromkeys(keys, 0.0)
            by_source = {}
            for (w, src), bucket in buckets.items():
                if w != window:
                    continue
                by_source[src] = finish(bucket)
                for key in keys:
                    overall[key] += bucket[key]
            entry[window] = dict(overall=finish(overall), by_source=by_source)
        results[f"{base}->{other}"] = entry
    report = dict(
        model=str(args.model),
        tokens=str(args.tokens),
        evaluation_tokens=int(ids.numel()),
        sequence_length=int(length),
        layers_run=run_layers,
        logits="fp32 (bf16 hidden after the head hyper-connection mixer, bf16 lm_head upcast, TF32 off)",
        windows={k: f"positions [{a}, {b}) of each sequence" for k, (a, b) in windows.items()},
        configs={c.label: c.describe() for c in configs},
        results=results,
        per_layer=per_layer,
        seconds=round(time.time() - STARTED, 1),
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
    )
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for name, entry in results.items():
        o = entry["all"]["overall"]
        h = entry["llama_half"]["overall"]
        log(
            f"{name}: all KL {o['kl']:.5f} top1 {o['top1']:.4f} PPL {o['ppl_base']:.4f}->{o['ppl_other']:.4f} | "
            f"half KL {h['kl']:.5f} (llama approx {h['kl_llama_approx']}) top1 {h['top1']:.4f}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--ngram-rows", required=True)
    parser.add_argument("--configs", required=True, help="JSON list of configurations")
    parser.add_argument("--pair", nargs=2, action="append", help="extra comparison BASE OTHER (labels)")
    parser.add_argument("--report", required=True)
    parser.add_argument("--kld-base", default=None, help="write llama.cpp --kl-divergence-base file")
    parser.add_argument("--sequences", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--layers", type=int, default=None, help="run only the first N layers (smoke test)")
    parser.add_argument("--logit-slice", type=int, default=128)
    parser.add_argument("--stream-device", default="cuda", help="where config streams live between layers (cuda or cpu)")
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
