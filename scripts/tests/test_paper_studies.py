import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper_quality as quality
import paper_salt as salt
import paper_tables as tables
import paper_training as train


@pytest.mark.parametrize("bits", [4, 8, 16, 32])
def test_signed_state(bits):
    n = 1 << (bits - 1)
    values = torch.tensor([-n, -1, 0, n - 1])
    packed = train.pack(values, bits)
    assert packed.nbytes == 4 * bits // 8
    assert torch.equal(train.unpack(packed, bits), values)


def test_q16_carry():
    w = torch.zeros(4, dtype=torch.int8)
    g = torch.tensor([0.5, -0.5, 0.125, -0.125])
    w, state = train.carry(w, g, torch.zeros(4, dtype=torch.int32), 32, 1, None)
    assert w.tolist() == [-1, 1, 0, 0]
    assert state.tolist() == [32768, -32768, -8192, 8192]
    w, state = train.carry(w, -g, state, 32, 1, None)
    assert not w.any() and not state.any()


def test_causal():
    torch.manual_seed(0)
    model = train.Block().eval()
    w = torch.randn(8 * train.D**2)
    a = torch.tensor([[1, 2, 3]])
    b = torch.tensor([[1, 2, 4]])
    assert torch.equal(model(a, w)[:, :2], model(b, w)[:, :2])


def test_integer_roundtrip():
    x = torch.arange(128, dtype=torch.float32).view(2, 64)
    x[0] = 0
    for bits in (4, 8):
        y = quality.roundtrip(x, bits)
        assert y.isfinite().all() and not y[0].any()
        assert y.max() == 127 and y.unique().numel() <= 2**bits


def test_splice(tmp_path):
    key = "model.language_model.layers.11.mlp.experts"

    def make(planes):
        return {
            f"{key}.{proj}.{name}": np.full((planes, 256, 1, 1), planes, dtype=np.uint8)
            for proj in ("down_proj", "gate_up_proj")
            for name in ("trits_d2", "scales")
        }

    base, third, out = [tmp_path / k for k in ("a", "b", "c")]
    save_file(make(2), base)
    save_file(make(3), third)
    salt.build_layer(base, third, 11, [2, 255], out)
    result = load_file(out)
    assert result[key + ".extra_plane_slots"][[0, 2, 255]].tolist() == [-1, 0, 1]
    assert np.all(result[key + ".down_proj.trits_d2"][:, 2] == 3)
    assert np.all(result[key + ".gate_up_proj.trits_d2"][:, 1] == 2)
    assert result[key + ".down_proj.extra_plane.scales"].shape == (1, 2, 1, 1)


def test_reject_incomplete_studies():
    with pytest.raises(ValueError):
        tables.training([])
    with pytest.raises(ValueError):
        tables.quality([{"task": "code", "id": "x", "bits": 16}])
    with pytest.raises(ValueError):
        salt.choose({"gains_even_odd": {}})
    assert tables.paired([([1, 2], [1, 3])]) == {
        "changed": 1,
        "items": 1,
        "first_changed": 0,
    }


def test_paired_growth_refuses_drift():
    rows = [
        {
            "arm": arm,
            "seed": seed,
            "initial": 8,
            "bpb": [5, 4],
            "steps": 500,
            "projection_state_bytes": 65536,
            "reversals": 0,
            "moves": 0,
            "extra_moves": 0,
        }
        for arm in ("grow", "grow4x", "grow16x")
        for seed in range(1, 6)
    ]
    assert tables.training(rows, "growth")["grow16x"]["delta_vs_grow"] == 0
    rows[0]["bpb"][0] = 6
    with pytest.raises(ValueError, match="drift"):
        tables.training(rows, "growth")


def test_saturated_residual_never_wraps():
    for bits in (4, 8, 16, 32):
        w = torch.tensor([1, -1], dtype=torch.int8)
        g = torch.tensor([-100.0, 100.0])
        state = train.pack(torch.zeros_like(w), bits)
        after, packed = train.carry(w, g, state, bits, 16, torch.Generator())
        assert torch.equal(w, after)
        assert train.unpack(packed, bits).sign().tolist() == [1, -1]


def test_splice_preserves_bf16(tmp_path):
    from safetensors.torch import load_file as load
    from safetensors.torch import save_file as save

    prefix = "model.language_model.layers.23.mlp.experts"
    frozen = torch.arange(32, dtype=torch.bfloat16)
    for n in (2, 3):
        tensors = {
            f"{prefix}.{proj}.{kind}": torch.zeros((n, 256, 2, 1), dtype=dtype)
            for proj in ("down_proj", "gate_up_proj")
            for kind, dtype in (("trits_d2", torch.uint8), ("scales", torch.float16))
        }
        save(tensors | {"preserved": frozen}, tmp_path / str(n))
    salt.build_layer(tmp_path / "2", tmp_path / "3", 23, [1], tmp_path / "out")
    got = load(tmp_path / "out")["preserved"]
    assert got.dtype == torch.bfloat16 and torch.equal(got, frozen)
