"""Golden generator for the Qwen4-MoE per-layer n-gram embedding (PLE).

Produces `qwen4_ple_golden.json` next to this file. Regenerate with

    python3 -I crates/tritium-nn/tests/fixtures/qwen4_ple_golden.py

(needs only `torch`; tested with torch 2.15.0 / CPython 3.14).

Reference: Hugging Face transformers commit 6259c23d4d4c291977077f232114937ed6652a32,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (identical code in
`qwen4_exp/modeling_qwen4_exp.py`). The local checkout is a sparse copy without
`transformers/utils`, so importing the package is impractical. The helpers below
are therefore transcribed VERBATIM from that file; each block names its source.
Only the embedding lookup is dropped from `Qwen4MoeTextNGramEmbedding.forward`
(the hash ids are the output), and module state (`self.*`) becomes arguments.
"""

import json
import math
import os

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- verbatim: module-level constants
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


# ---------------------------------------------------------------- verbatim: _splitmix64
def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


# ---------------------------------------------------------------- verbatim: _build_layer_multipliers
def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


# ---------------------------------------------------------------- verbatim: _is_prime
def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


# ---------------------------------------------------------------- verbatim: _find_nth_prime_after
def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class NGram:
    """State of `Qwen4MoeTextNGramEmbedding.__init__` (verbatim loop), minus the nn.Embedding."""

    def __init__(self, vocab_size, ngram_size, heads_per_ngram, ngram_vocab_size_base, divisor, seed, eos,
                 ple_layer_index):
        self.ngram_size = ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = vocab_size
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.seed = seed
        self.eos_token_id = eos

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.layer_multipliers = _build_layer_multipliers(
            self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed
        )
        self.ngram_heads_vocab_sizes = torch.tensor(self.head_vocab_sizes, dtype=torch.long)
        self.ngram_heads_offsets = torch.tensor(self.head_offsets, dtype=torch.long)
        ngram_vocab_divisor = divisor
        self.padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor

    # ------------------------------------------------------------ verbatim: _shift_right_ignore_eos
    # (the packed-sequence `seq_idx` branch is omitted: single-stream decode never passes it)
    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    # ------------------------------------------------------------ verbatim: forward, hash part
    # `cached_ctx` stands for `cache.get_conv_state(self.layer_idx, state_idx=2)`; the
    # returned context emulates `cache.update_conv_state(..., conv_kernel_size=context_len)`.
    def forward_ids(self, input_ids: torch.Tensor, cached_ctx):
        input_ids = input_ids.long()
        if cached_ctx is not None:
            previous_context = cached_ctx.clone()
        else:
            previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)

        input_ids_to_cache = input_ids
        if cached_ctx is None and input_ids.shape[1] < self.context_len:
            input_ids_to_cache = torch.nn.functional.pad(
                input_ids_to_cache, (self.context_len - input_ids.shape[1], 0), value=self.eos_token_id
            )
        full = input_ids_to_cache if cached_ctx is None else torch.cat([cached_ctx, input_ids_to_cache], dim=-1)
        new_ctx = full[..., -self.context_len:].clone()

        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1]:]
        return ngram_ids, new_ctx


def ids_chunked(ngram, tokens, chunks):
    """Run `forward_ids` over consecutive chunks, threading the context cache."""
    ctx, out, pos = None, [], 0
    for size in chunks:
        ids, ctx = ngram.forward_ids(torch.tensor([tokens[pos:pos + size]], dtype=torch.long), ctx)
        out.append(ids[0])
        pos += size
    assert pos == len(tokens)
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------- verbatim: Qwen4MoeTextRMSNorm._norm/forward
def rms_norm(x, weight, group_size, eps):
    def _norm(x):
        if group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return out.flatten(-2) if group_size is not None else out

    output = _norm(x.float() if x.dtype != torch.float64 else x)
    output = output * (1.0 + weight)
    return output.type_as(x)


# ---------------------------------------------------------------- verbatim: causal_conv1d_fn
def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, dilation=1):
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * dilation
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation == "silu":
        out = F.silu(out)
    return out.to(hidden_states.dtype)


def ple_layer_forward(w, ngram, hidden_states, input_ids, hidden_size, hc_count, eps, dilation):
    """Verbatim `Qwen4MoeTextPLELayer.forward` + `_short_conv` without cache or conv_mask."""
    ids, _ = ngram.forward_ids(input_ids, None)
    embeddings = w["table"][ids].flatten(-2)  # nn.Embedding(...)(ngram_ids).flatten(-2)
    key_normed = rms_norm(embeddings @ w["key_proj"].T, w["norm_key"], hidden_size, eps).unflatten(
        -1, (hc_count, hidden_size))
    value = embeddings @ w["value_proj"].T
    query_normed = rms_norm(hidden_states, w["norm_query"], hidden_size, eps).unflatten(-1, (hc_count, hidden_size))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_normed = rms_norm(gated_value.flatten(-2), w["norm_conv"], hidden_size, eps)
    gated_value = gated_value.flatten(-2)
    conv = causal_conv1d_fn(gated_value_normed.transpose(1, 2), w["conv1d"], None, activation="silu",
                            dilation=dilation).transpose(1, 2)
    output = gated_value + conv
    # Qwen4MoeTextDecoderLayer.forward: hidden_states = hidden_states + self.ple(...)
    return hidden_states + output


def flat(t):
    return [float(v) for v in t.reshape(-1).tolist()]


def main():
    here = os.path.dirname(os.path.abspath(__file__))

    # ---- checkpoint geometry (qwen4-config.json text_config, seed = config default 1234)
    real = NGram(vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
                 divisor=512, seed=1234, eos=248044, ple_layer_index=0)
    eos = real.eos_token_id
    cases = {
        "plain": [9707, 11, 1879, 0, 248319, 1, 2, 3, 9707, 11, 1879, 151643, 77, 77, 77],
        "with_eos": [eos, 5, 6, 7, eos, 8, eos, eos, 9, 10, 11, 12, eos],
        "single": [42],
    }
    real_cases = []
    for name, tokens in cases.items():
        ids, _ = real.forward_ids(torch.tensor([tokens], dtype=torch.long), None)
        chunk_plans = [[1] * len(tokens)]
        if len(tokens) > 4:
            chunk_plans.append([4] + [1] * (len(tokens) - 4))
            chunk_plans.append([1, len(tokens) - 1])
        for plan in chunk_plans:
            assert torch.equal(ids_chunked(real, tokens, plan), ids[0]), (name, plan)
        real_cases.append({"name": name, "tokens": tokens, "ids": ids[0].tolist()})

    # int64 wrap-around / negative remainder: ids far beyond any vocab, hashed directly.
    wrap_history = [eos, eos, (1 << 40) + 3, 1 << 33, (1 << 62) + 12345, 7, (1 << 50) - 1]
    wrap_ids, _ = real.forward_ids(torch.tensor([wrap_history[2:]], dtype=torch.long), None)

    # ---- tiny PLE layer numerics (ple_layer_index=1 to exercise global head indices / seeds)
    hidden, hc, eps = 8, 4, 1e-6
    tiny = NGram(vocab_size=32, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50, divisor=16,
                 seed=1234, eos=31, ple_layer_index=1)
    embed_dim = 8
    head_dim = embed_dim // tiny.ngram_heads
    gen = torch.Generator().manual_seed(0)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, dtype=torch.float64) * scale

    w = {
        "table": rnd(tiny.padded_vocab_size, head_dim),
        "key_proj": rnd(hc * hidden, embed_dim, scale=0.5),
        "value_proj": rnd(hidden, embed_dim, scale=0.5),
        "norm_key": rnd(hc * hidden, scale=0.2),
        "norm_query": rnd(hc * hidden, scale=0.2),
        "norm_conv": rnd(hc * hidden, scale=0.2),
        "conv1d": rnd(hc * hidden, 4, scale=0.5),
    }
    tiny_tokens = [3, 17, 17, 31, 4, 9, 30, 0, 31, 31, 12, 5, 6]
    x = rnd(1, len(tiny_tokens), hc * hidden)
    tiny_ids, _ = tiny.forward_ids(torch.tensor([tiny_tokens], dtype=torch.long), None)
    out = ple_layer_forward(w, tiny, x, torch.tensor([tiny_tokens], dtype=torch.long), hidden, hc, eps,
                            dilation=tiny.ngram_size)

    fixture = {
        "source": "transformers 6259c23 models/qwen4_moe/modeling_qwen4_moe.py (transcribed)",
        "real": {
            "vocab_size": 248320,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "seed": 1234,
            "eos_token_id": eos,
            "ple_layer_index": 0,
            "multipliers": real.layer_multipliers.tolist(),
            "head_vocab_sizes": real.head_vocab_sizes,
            "head_offsets": real.head_offsets,
            "total_vocab_size": real.total_vocab_size,
            "padded_rows": real.padded_vocab_size,
            "cases": real_cases,
            "wrap_tokens": wrap_history[2:],
            "wrap_ids": wrap_ids[0].tolist(),
        },
        "tiny": {
            "vocab_size": 32,
            "hidden_size": hidden,
            "hc_count": hc,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 50,
            "make_ngram_vocab_size_divisible_by": 16,
            "seed": 1234,
            "eos_token_id": 31,
            "ple_layer_index": 1,
            "embed_dim": embed_dim,
            "conv_kernel_size": 4,
            "rms_norm_eps": eps,
            "multipliers": tiny.layer_multipliers.tolist(),
            "head_vocab_sizes": tiny.head_vocab_sizes,
            "padded_rows": tiny.padded_vocab_size,
            "tokens": tiny_tokens,
            "ids": tiny_ids[0].tolist(),
            "table": flat(w["table"]),
            "key_proj": flat(w["key_proj"]),
            "value_proj": flat(w["value_proj"]),
            "norm_key": flat(w["norm_key"]),
            "norm_query": flat(w["norm_query"]),
            "norm_conv": flat(w["norm_conv"]),
            "conv1d": flat(w["conv1d"]),
            "x": flat(x),
            "expected": flat(out),
        },
    }
    with open(os.path.join(here, "qwen4_ple_golden.json"), "w") as handle:
        json.dump(fixture, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
