"""Golden generator for Qwen4 QSA (indexed) attention: the token indexer, its
top-k block selection and the sparse attention it drives.

Produces `qwen4_qsa_golden.json` next to this file. Regenerate (CPU only) with

    CUDA_VISIBLE_DEVICES= python3 -I crates/tritium-nn/tests/fixtures/qwen4_qsa_golden.py

in an environment whose `transformers` is commit 6259c23 (the Qwen4 reference;
tested with torch 2.11.0 / transformers 5.27.0.dev0 / CPython 3.14).

Unlike `qwen4_ple_golden.py`, this runs the reference modules themselves --
`Qwen4MoeTextAttention` (with its `Qwen4MoeTextQSAIndexer`), the rotary
embedding, `create_compression_mask` and `DynamicCache` -- on a tiny randomly
initialised config, eager attention, float32, batch 1:

* hidden 32, 2 query heads / 1 KV head of width 32, partial rotary 0.25 (8 lanes);
* indexer: 4 heads of width 16, budget 32 tokens, compress ratio 4 (8 blocks).

Dense attention equals QSA while a query's complete blocks fit the block budget
(context <= budget + ratio - 1 = 35); the 128-token sequence is far past it.

Every weight and the input rows come from the 64-bit LCG the Rust tests use
(`state = state * 6364136223846793005 + 1442695040888963407`, value
`(state >> 40) / 2^24 - 0.5`), scaled by powers of two so both sides build the
same float32 values bit for bit; the fixture holds only the reference outputs.

Ties: `select_topk_indices` takes `torch.topk`, whose order among equal scores is
unspecified. Scores are sums of ReLUs, so exact zeros (every head negative) do tie.
The reference's own `deterministic=True` mode (a stable descending sort: the lower
block index wins a tie, a NaN ranks above every number) is what Tritium
implements, so this generator records that mode; it also reports how often plain
`torch.topk` would choose differently.

The model run above has no tie at the top-k boundary, so `tie_cases` drives the
reference's `select_compression_indices` directly with crafted score rows full of
boundary ties: all zeros, a few positive scores among zeros, three-valued scores,
equal positive scores, `-0.0` next to `+0.0`, and NaN. It records the
deterministic selections, checks them against the rule Tritium implements, and
reports how many plain `torch.topk` selections differ.
"""

import base64
import json
import os
import struct

import torch

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

MASK = (1 << 64) - 1
SEED = 0x51A_C0DE
HIDDEN = 32
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 32
INDEX_HEADS = 4
INDEX_HEAD_DIM = 16
BUDGET = 32
RATIO = 4
THETA = 10000.0
EPS = 1e-6
SEQUENCE = 128
# The cached run: a prefill, a chunk, then single decode steps.
SEGMENTS = [37, 6] + [1] * (SEQUENCE - 43)
# (name, shape, scale) in generation order; scales are powers of two.
WEIGHTS = [
    ("q_proj.weight", [2 * HEADS * HEAD_DIM, HIDDEN], 0.5),
    ("k_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN], 0.5),
    ("v_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN], 0.5),
    ("o_proj.weight", [HIDDEN, HEADS * HEAD_DIM], 0.5),
    ("q_norm.weight", [HEAD_DIM], 0.5),
    ("k_norm.weight", [HEAD_DIM], 0.5),
    ("indexer.index_qk_proj.weight", [(INDEX_HEADS + 1) * INDEX_HEAD_DIM, HIDDEN], 0.5),
    ("indexer.q_layernorm.weight", [INDEX_HEAD_DIM], 0.5),
    ("indexer.k_layernorm.weight", [INDEX_HEAD_DIM], 0.5),
]
INPUT_SCALE = 2.0
# The crafted tie cases: their own LCG stream, so the model's weights are unchanged.
TIE_SEED = 0x7135_0BAD


class Rng:
    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & MASK
        return (self.state >> 40) / float(1 << 24) - 0.5

    def tensor(self, shape, scale):
        count = 1
        for dim in shape:
            count *= dim
        values = [self.next() for _ in range(count)]
        return torch.tensor(values, dtype=torch.float32).reshape(shape) * scale


def b64(tensor):
    flat = tensor.detach().to(torch.float32).contiguous().reshape(-1).tolist()
    return base64.b64encode(struct.pack(f"<{len(flat)}f", *flat)).decode()


def config():
    text = Qwen4MoeTextConfig(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        vocab_size=64,
        rms_norm_eps=EPS,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": THETA,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        indexer_n_heads=INDEX_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=INDEX_HEAD_DIM,
        indexer_budget=BUDGET,
        indexer_compress_ratio=RATIO,
        ple_layer_ids=[],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    text._attn_implementation = "eager"
    return text


def run(attention, rotary, text, rows, segments, deterministic):
    """Run `rows` through the layer in `segments`; return (outputs, topk, scores)."""
    original = M.select_topk_indices
    if deterministic:
        M.select_topk_indices = lambda scores, budget, deterministic=False: original(
            scores, budget, deterministic=True
        )
    captured_scores = []
    captured_topk = []
    select = M.select_compression_indices

    def spy(scores, attention_mask, budget, group_size, include_tail=True):
        captured_scores.append(scores[0].detach().clone())
        return select(scores, attention_mask, budget, group_size, include_tail)

    M.select_compression_indices = spy
    hook = attention.indexer.register_forward_hook(
        lambda module, args, output: captured_topk.append(output[0].detach().clone())
    )
    try:
        cache = DynamicCache(config=text) if len(segments) > 1 else None
        outputs = []
        start = 0
        with torch.no_grad():
            for length in segments:
                chunk = rows[None, start : start + length]
                positions = torch.arange(start, start + length)[None, None, :].expand(3, 1, length)
                cos, sin = rotary(chunk, positions)
                mask = create_compression_mask(text, chunk, None, cache=cache)
                out, _ = attention(chunk, (cos, sin), attention_mask=mask, cache=cache)
                outputs.append(out[0])
                start += length
    finally:
        hook.remove()
        M.select_compression_indices = select
        M.select_topk_indices = original
    groups = SEQUENCE // RATIO
    scores = torch.zeros(SEQUENCE, groups)
    row = 0
    for chunk_scores in captured_scores:
        width = min(chunk_scores.shape[-1], groups)
        scores[row : row + chunk_scores.shape[0], :width] = chunk_scores[:, :width]
        row += chunk_scores.shape[0]
    return torch.cat(outputs), torch.cat(captured_topk), scores


def selections(topk):
    return [sorted(int(i) for i in row if i >= 0) for row in topk]


def tie_scores():
    """Crafted `[SEQUENCE, groups]` score rows with ties at the top-k boundary.

    Columns past a query's complete blocks hold 9.0, above every valid score, so
    a selection that ignored the causal limit would take them.
    """
    rng = Rng(TIE_SEED)
    groups = SEQUENCE // RATIO
    scores = torch.full((SEQUENCE, groups), 9.0)
    for query in range(SEQUENCE):
        complete = (query + 1) // RATIO
        row = scores[query]
        pattern = query % 6
        for block in range(complete):
            draw = rng.next() + 0.5  # [0, 1)
            if pattern == 0:  # every score zero
                value = 0.0
            elif pattern == 1:  # three positive scores among zeros
                value = float(block % 7 == 3) * (1.0 + block)
            elif pattern == 2:  # three values, heavy ties everywhere
                value = [0.0, 0.25, 0.5][int(draw * 3)]
            elif pattern == 3:  # equal positive scores, a few larger
                value = 2.0 if block % 5 == 1 else 1.0
            elif pattern == 4:  # -0.0 and +0.0 alternate around a few positives
                value = 0.5 if block % 9 == 4 else (-0.0 if block % 2 else 0.0)
            else:  # NaN outranks every number, then zeros and halves tie
                value = float("nan") if block % 11 == 5 else [0.0, 0.5][int(draw * 2)]
            row[block] = value
    return scores


def tritium_rule(row, complete):
    """Tritium's selection rule: NaN first, then descending, ties to the lower index."""
    order = sorted(
        range(complete),
        key=lambda block: (0, 0.0, block) if row[block] != row[block] else (1, -row[block], block),
    )
    return sorted(order[: BUDGET // RATIO])


def tie_cases(text):
    scores = tie_scores()
    mask = create_compression_mask(text, torch.zeros(1, SEQUENCE, HIDDEN), None, cache=None)
    original = M.select_topk_indices
    picked = {}
    for name, mode in (("deterministic", True), ("plain", False)):
        M.select_topk_indices = lambda scores, budget, deterministic=False, mode=mode: original(
            scores, budget, deterministic=mode
        )
        try:
            indices = M.select_compression_indices(scores[None].clone(), mask, BUDGET, RATIO)
        finally:
            M.select_topk_indices = original
        picked[name] = selections(indices[0])
    dense_limit = BUDGET + RATIO - 1
    boundary_ties = 0
    for query in range(SEQUENCE):
        want = picked["deterministic"][query]
        if query + 1 <= dense_limit:
            assert want == list(range(query + 1)), f"tie case {query} is not dense"
            continue
        complete = (query + 1) // RATIO
        row = scores[query].tolist()
        blocks = tritium_rule(row, complete)
        tokens = [block * RATIO + offset for block in blocks for offset in range(RATIO)]
        tokens += list(range(complete * RATIO, query + 1))
        assert want == tokens, f"tie case {query}: reference {want}, Tritium rule {tokens}"
        ranked = sorted((value for value in row[:complete] if value == value), reverse=True)
        keep = BUDGET // RATIO - sum(1 for value in row[:complete] if value != value)
        if 0 < keep < len(ranked) and ranked[keep - 1] == ranked[keep]:
            boundary_ties += 1
    changes = sum(1 for a, b in zip(picked["deterministic"], picked["plain"]) if a != b)
    print(
        f"tie cases: {boundary_ties} rows tie at the top-k boundary; the Tritium rule "
        f"reproduces every deterministic selection; plain torch.topk changes {changes}"
    )
    return {
        "scores_f32_b64": b64(scores),
        "selections": picked["deterministic"],
        "boundary_ties": boundary_ties,
        "plain_topk_changes": changes,
    }


def main():
    torch.manual_seed(0)
    text = config()
    attention = M.Qwen4MoeTextAttention(text, 0).eval()
    rotary = M.Qwen4MoeTextRotaryEmbedding(text)
    rng = Rng(SEED)
    params = dict(attention.named_parameters())
    for name, shape, scale in WEIGHTS:
        with torch.no_grad():
            params[name].copy_(rng.tensor(shape, scale))
    rows = rng.tensor([SEQUENCE, HIDDEN], INPUT_SCALE)

    prefill_out, prefill_topk, prefill_scores = run(
        attention, rotary, text, rows, [SEQUENCE], deterministic=True
    )
    cached_out, cached_topk, _ = run(attention, rotary, text, rows, SEGMENTS, deterministic=True)
    plain_out, plain_topk, _ = run(attention, rotary, text, rows, [SEQUENCE], deterministic=False)

    prefill_sel = selections(prefill_topk)
    cached_sel = selections(cached_topk)
    plain_sel = selections(plain_topk)
    assert prefill_sel == cached_sel, "prefill and cached selections differ"
    dense_limit = BUDGET + RATIO - 1
    sparse = sum(1 for query in range(SEQUENCE) if query + 1 > dense_limit)
    for query in range(min(dense_limit, SEQUENCE)):
        assert prefill_sel[query] == list(range(query + 1)), f"query {query} is not dense"
    tie_changes = sum(1 for a, b in zip(prefill_sel, plain_sel) if a != b)
    cached_gap = (prefill_out - cached_out).abs().max().item()
    print(
        f"{SEQUENCE} queries, {sparse} past the dense limit {dense_limit}; "
        f"torch.topk tie order changes {tie_changes} selections; "
        f"prefill vs cached max |diff| {cached_gap:.3e}"
    )

    golden = {
        "reference": "transformers 6259c23 qwen4_moe Qwen4MoeTextAttention + Qwen4MoeTextQSAIndexer, "
        "eager, float32, select_topk_indices(deterministic=True)",
        "seed": SEED,
        "hidden": HIDDEN,
        "heads": HEADS,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rotary_dim": int(HEAD_DIM * 0.25),
        "rope_theta": THETA,
        "rms_norm_eps": EPS,
        "indexer_heads": INDEX_HEADS,
        "indexer_head_dim": INDEX_HEAD_DIM,
        "budget": BUDGET,
        "compress_ratio": RATIO,
        "sequence": SEQUENCE,
        "segments": SEGMENTS,
        "weights": [[name, shape, scale] for name, shape, scale in WEIGHTS],
        "input_scale": INPUT_SCALE,
        "selections": prefill_sel,
        "scores_f32_b64": b64(prefill_scores),
        "prefill_output_f32_b64": b64(prefill_out),
        "cached_output_f32_b64": b64(cached_out),
        "tie_cases": tie_cases(text),
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_qsa_golden.json")
    with open(path, "w") as handle:
        json.dump(golden, handle, separators=(",", ":"))
        handle.write("\n")
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
