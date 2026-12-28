"""Invariants for the CPU quality and WikiText pilots."""

import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper_quality
import qwen_matched as q
import wikitext_carry as w


def test_direct_quantization():
    gen = torch.Generator().manual_seed(21)
    x = torch.randn(3, 513, 128, generator=gen, dtype=torch.bfloat16)
    snapshot = x.clone()
    for bits in (4, 8):
        assert torch.equal(q.integer(x, bits), paper_quality.roundtrip(x, bits))
    assert torch.equal(x, snapshot)


def test_plane_order():
    d = torch.tensor([36, 85, 170], dtype=torch.uint8)[:, None, None].expand(3, 1, 32)
    scales = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float16)[:, None, None]
    y = q.decode(d, scales)
    assert y.shape == (1, 128)
    assert y[0, :4].tolist() == [-0.5, 0.5, 1.5, -0.5]
    with pytest.raises(ValueError, match="reserved"):
        q.decode(torch.full_like(d, 255), scales)


def test_adaptive_slot(tmp_path):
    prefix = "model.language_model.layers.11.mlp.experts."
    k = prefix + "down_proj"
    slot = torch.full((256,), -1, dtype=torch.int32)
    slot[3] = 0
    payload = {
        k + ".trits_d2": torch.full((2, 256, 1, 32), 85, dtype=torch.uint8),
        k + ".scales": torch.ones((2, 256, 1, 1), dtype=torch.float16),
        k + ".extra_plane.trits_d2": torch.full((1, 1, 1, 32), 170, dtype=torch.uint8),
        k + ".extra_plane.scales": torch.ones((1, 1, 1, 1), dtype=torch.float16),
        prefix + "extra_plane_slots": slot,
    }
    path = tmp_path / "tensors"
    save_file(payload, path)
    params = {"mlp.experts.down_proj": torch.zeros((256, 1, 128), dtype=torch.bfloat16)}
    [(name, t)] = q.weights(path, 11, [3], params)
    assert name in params and t.sum() == 128 and t[3].min() == 1
    with pytest.raises(ValueError, match="slot drift"):
        list(q.weights(path, 11, [4], params))


def test_large_transformer_causal_and_trainable():
    torch.manual_seed(14)
    model = w.Transformer()
    weights = torch.randn(w.DEPTH * 8 * w.WIDTH**2, requires_grad=True)
    a = model(torch.tensor([[1, 2, 3, 4]]), weights)
    b = model(torch.tensor([[1, 2, 3, 5]]), weights)
    torch.testing.assert_close(a[:, :3], b[:, :3], rtol=0, atol=0)
    a.square().mean().backward()
    assert (
        weights.grad.isfinite().all()
        and (weights.grad.view(w.DEPTH, -1).abs().sum(1) > 0).all()
    )
