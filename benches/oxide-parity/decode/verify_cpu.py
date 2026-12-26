"""Independent structural tests for the Rust scalar decode oracle. CPU only."""
import argparse
from pathlib import Path

import numpy as np

from general_check import fixture, signatures, reference, same


def verify(binary):
    signatures_by_name = signatures()
    rng = np.random.default_rng(170)
    cases = {}
    for name, fields in signatures_by_name.items():
        inputs, _ = fixture(name, fields, rng)
        cases[name] = inputs
        results = reference(binary, name, fields, inputs)
        if not any(v.tobytes() != inputs[key].tobytes() for key, v in results.items()):
            raise ValueError(f"{name} has no observable effect")
        for key, value in results.items():
            # Exercise the bitwise comparison, including bytes beyond live regions.
            wrong = dict(results, **{key: value.copy()})
            wrong[key].view(np.uint8)[-1] ^= 1
            try:
                same(name, results, wrong)
            except ValueError:
                pass
            else:
                raise ValueError(f"mutant survived: {name} {key}")

    def compute(name, **updates):
        inputs = cases[name]
        if updates.keys() - inputs.keys():
            raise ValueError(f"extra fixture parameter: {name}")
        return reference(binary, name, signatures_by_name[name], {**inputs, **updates})

    def eq(a, b):
        np.testing.assert_array_equal(a, b, strict=True)

    def near(a, b):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)

    # Contiguous and paged kernels must agree after undoing page permutations.
    # Fused and split paths are compared with a high-precision direct softmax.
    base = cases["gqa_attention_batch_f32"]
    q = base["q"]
    k = base["k"][:768*128].reshape(768, 2, 64)
    v = base["v"][:768*128].reshape(768, 2, 64)
    table = np.array([1, 0, 2], np.int32)
    def paged(x):
        return x.reshape(3, 256, 128)[table].reshape(-1)

    def dense(keys, values, r, n):
        query = q[r*256:(r+1)*256].reshape(2, 2, 64).astype(np.float64)
        scores = np.einsum("bhd,nbd->bhn", query, keys[:n].astype(np.float64)) * 0.125
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return np.einsum("bhn,nbd->bhd", p / p.sum(-1, keepdims=True),
                         values[:n].astype(np.float64)).reshape(-1)

    expected = np.concatenate([dense(k, v, r, 514+r) for r in range(8)])
    for suffix in ("f32", "h"):
        ty = np.float32 if suffix == "f32" else np.float16
        kv = dict(k=k.astype(ty).ravel(), v=v.astype(ty).ravel())
        for version in ("", "_v2", "_v3"):
            result = compute(f"gqa_attention_batch{version}_{suffix}", q=q, **kv)
            near(result["out"][:2048], expected)
        code = "g" if suffix == "f32" else "h"
        for family in ("ctrl", "slots"):
            for page in ("", "_paged"):
                args = {"k": paged(k.astype(ty)), "v": paged(v.astype(ty))} if page else kv
                root = f"{family}{page}_{code}"
                scores = compute("gqa_attention_tree_scores_" + root, q=q, k=args["k"])
                split = compute("gqa_attention_tree_reduce_" + root, scores=scores["scores"], v=args["v"])
                fused = compute("gqa_attention_tree_fused_" + root, q=q, **args)
                for result in (split, fused):
                    near(result["out"][:7*256], expected[:7*256])
                initial = cases["gqa_attention_tree_fused_" + root]["out"]
                eq(fused["out"][7*256:], initial[7*256:])
        parts = compute("gqa_attention_tree_fused_nb_" + code, q=q, **kv)["partials"]
        combined = compute("gqa_attention_combine_f32", n_split=2, partials=parts)["out"]
        near(combined[:7*256], expected[:7*256])
        eq(combined[7*256:8*256], np.zeros(256, dtype=np.float32))
        for page in ("", "_paged"):
            merged = "gqa_attention_split_partial" + page + "_" + suffix
            pos = cases[merged]["positions"]
            args = (dict(k=np.tile(paged(k.astype(ty)), 8), v=np.tile(paged(v.astype(ty)), 8))
                    if page else dict(k=np.tile(k[:544].astype(ty).ravel(), 8),
                                      v=np.tile(v[:544].astype(ty).ravel(), 8)))
            parts = compute(merged, q=q, **args)["partials"]
            combined = compute("gqa_attention_combine_f32", partials=parts)["out"]
            for row, position in enumerate(pos):
                ref = (np.zeros(256) if position < 0 else dense(k, v, row, int(position) + 1))
                near(combined[row*256:(row+1)*256], ref)

    exact = compute("gqa_attention_batch_q8")
    raw = cases["gqa_attention_batch_q8"]
    scaled = {}
    for field in ("k", "v"):
        scaled[field] = raw[field].astype(np.float32)*np.repeat(raw[field+"_scales"], 64)[:raw[field].size]
    full = compute("gqa_attention_batch_f32", q=raw["q"], **scaled)
    eq(exact["out"][:2048], full["out"][:2048])
    # Norm + quantization versus a float norm followed by quantization.
    src = cases["rmsnorm_quant_batch_i8"]
    norm = compute("rmsnorm_batch_f32", x=src["x"], w=src["w"])["out"]
    quant = compute("act_quant_batch_i8", act=norm)
    both = compute("rmsnorm_quant_batch_i8")
    eq(quant["q_out"][:2048], both["q_out"][:2048])
    eq(quant["act_scale"][:8], both["act_scale"][:8])
    # Position zero, live graph position, exclusive end and a masked slot.
    for name in ("kv_append_mdecode_f32", "kv_append_mdecode_paged_f32"):
        src = cases[name]
        orig = src["kv_base"].copy()
        for r, j in enumerate(src["positions"]):
            if j >= 0:
                dest = (table[j//256]*256 + j%256 if "paged" in name else r*544+j)
                orig[dest*128:(dest+1)*128] = src["src"][r*128:(r+1)*128]
        eq(compute(name)["kv_base"], orig)
    for variant in ("t2", "q8"):
        name = "rope_kv_fused_" + variant
        source = cases[name]
        rot = compute("rope_apply_f32_g", x=source["k"], n_head=2,
                      cos_table=source["cos_table"], sin_table=source["sin_table"])["x"]
        expected_kv = compute("kv_append_" + variant, src=rot)
        packed = compute(name)
        eq(packed["kv_k_base"][520*128:521*128], expected_kv["kv_base"][520*128:521*128])
        eq(packed["k_scales"][1040:1042], expected_kv["scales"][1040:1042])
    for bits in ("f16", "i8"):
        name = "lm_head_tiled_" + bits
        src = cases[name]
        row_args = {key: src[key] for key in ("embd", "scales") if key in src}
        expected_rows = [compute("lm_head_warp_" + bits, h=src["h"][i*256:], **row_args)["logits"][:37]
                         for i in range(8)]
        eq(compute(name)["logits"][:8*37], np.concatenate(expected_rows))
    logits = cases["argmax_rows_f32"]["logits"].copy()
    logits[0:37] = 0
    logits[37:74] = -np.inf
    partial = compute("argmax_rows_partial_f32", logits=logits)
    result = compute("argmax_rows_combine_f32", **partial)["out"]
    eq(result[:8], compute("argmax_rows_f32", logits=logits)["out"][:8])
    eq(result[:2], np.array([36, 36], np.int32))
    stopped = compute("draft_chain_advance", eos=7)
    if stopped["halt"][0] != 1 or stopped["chain_out"][1] != 7:
        raise ValueError("EOS failure")
    halted = compute("draft_chain_advance", **stopped, step=2)
    if halted["chain_out"][2] != -1:
        raise ValueError("halted feedback wrote a token")
    print(f"{len(cases)} CPU fixtures and independent compositions passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    verify(parser.parse_args().oracle.resolve(strict=True))
