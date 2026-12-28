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


def test_freezing_inactive_base_preserves_loss():
    data = torch.arange(180) % 32
    args = (11, data[:100], data[100:], 2)
    a = w.train.run("p2-16x", *args)
    b = w.train.run("frozen32", *args)
    assert a["moves"] == 0 and b["moves"] == 0
    assert a["bpb"] == b["bpb"]
    assert b["projection_state_bytes"] * 2 == a["projection_state_bytes"]


def test_results_require_complete_runs():
    import matched_results as results

    with pytest.raises(ValueError, match="inventory"):
        results.training({"arms": ["ste"], "seeds": [11]}, [])
    with pytest.raises(ValueError, match="panel"):
        results.quality({"cases": ["missing"]}, [])


@pytest.mark.parametrize(
    ("arm", "bytes_per_weight"), [("frozen-ste", 4), ("frozen-sgd", 0), ("frozen8", 1)]
)
def test_frozen_controls(arm, bytes_per_weight):
    data = torch.arange(250) % 32
    r = w.train.run(arm, 13, data[:150], data[150:], 3)
    assert r["moves"] == 0 and r["first_base_move"] is None
    assert r["projection_state_bytes"] == bytes_per_weight * r["projection_params"]
    assert all(0 < loss < 20 for loss in r["bpb"])


def test_held_seed_matrix():
    import matched_results as results

    seeds = list(range(14, 19))
    arms = ["sgd-fast", "p2-16x", "frozen-ste", "frozen32", "frozen8"]
    meta = {
        "arms": arms,
        "seeds": seeds,
        "width": 96,
        "heads": 4,
        "depth": 3,
        "eval_targets": 65536,
        "train": {"split": "train", "sha256": "train"},
        "evaluation": {"split": "validation", "sha256": "val"},
    }
    rows = [
        {
            "seed": s,
            "arm": k,
            "batch": 8,
            "context": 64,
            "steps": 2000,
            "lr": 16,
            "projection_params": 221184,
            "other_params": 56896,
            "bpb": [5.0, 4.0],
            "initial": 8.0,
            "moves": 0,
            "extra_moves": 1,
            "reversals": 0,
            "projection_state_bytes": 0,
            "shared_adam_bytes": 455240,
        }
        for s in seeds
        for k in arms
    ]
    assert results.training(meta, rows, "confirm")["frozen8"]["delta_frozen-ste"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        results.training(meta, rows[:-1] + [rows[0]], "confirm")
