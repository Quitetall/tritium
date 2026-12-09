"""CPU tests of the Qwen4 Hadamard rotation (``tritium.torch.qwen4_rotation``)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from torch import nn  # noqa: E402

try:
    from tritium.torch import qwen4_rotation as qr
except ImportError:  # the source tree without the compiled extension: the modules are pure Python
    root = Path(__file__).resolve().parents[1] / "python" / "tritium"
    for name in [name for name in sys.modules if name == "tritium" or name.startswith("tritium.")]:
        del sys.modules[name]
    for name, path in (("tritium", root), ("tritium.torch", root / "torch")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    from tritium.torch import qwen4_rotation as qr

from tritium.torch.gpu_calibration import GpuInputStatistics, SharedInputCapture, capture_routed_experts  # noqa: E402
from tritium.torch.layer_streamed_calibration import LayerStatistics  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    FitOptions,
    TernaryCheckpointWriter,
    dequantized_overrides,
    fit_layer,
    read_ternary_layer,
)

# The first 16 signs of two seeds; ``crates/tritium-nn`` pins the same vectors, so the
# Python writer and the Rust reader regenerate one D.
SEED0_SIGNS = [-1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1]
SEED_0123_SIGNS = [1, -1, 1, -1, 1, 1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1]


def sylvester(n: int) -> torch.Tensor:
    index = torch.arange(n)
    bits = (index[:, None] & index[None, :]).tolist()
    sign = torch.tensor([[1.0 - 2.0 * (bin(v).count("1") % 2) for v in row] for row in bits], dtype=torch.float64)
    return sign / n**0.5


def test_signs_are_the_splitmix64_msb_stream():
    assert qr.splitmix64_signs(0, 16).tolist() == SEED0_SIGNS
    assert qr.splitmix64_signs(0x0123456789ABCDEF, 16).tolist() == SEED_0123_SIGNS
    # A prefix of a longer stream is the shorter stream.
    assert qr.splitmix64_signs(7, 4096)[:100].tolist() == qr.splitmix64_signs(7, 100).tolist()
    with pytest.raises(ValueError):
        qr.splitmix64_signs(-1, 4)
    with pytest.raises(ValueError):
        qr.splitmix64_signs(1 << 64, 4)


@pytest.mark.parametrize("width,block", [(256, 256), (256, 64), (512, 128), (2048, 2048), (512, 2)])
def test_rotation_is_the_signed_block_sylvester_matrix_and_orthogonal(width, block):
    rotation = qr.HadamardRotation(width=width, block=block, seed=0xC0FFEE + width)
    matrix = rotation.matrix()
    signs = rotation.signs()
    expected = torch.block_diag(*[sylvester(block)] * (width // block)) * signs[None, :]
    assert torch.allclose(matrix, expected, atol=1e-14, rtol=0)
    eye = torch.eye(width, dtype=torch.float64)
    assert float((matrix @ matrix.T - eye).abs().max()) < 1e-12
    x = torch.randn(3, width, dtype=torch.float64, generator=torch.Generator().manual_seed(width))
    assert torch.allclose(rotation.apply(x), x @ matrix.T, atol=1e-12, rtol=0)
    assert torch.allclose(rotation.apply_transpose(rotation.apply(x)), x, atol=1e-12, rtol=0)


def test_rotated_weights_reproduce_the_product_exactly_in_f64():
    generator = torch.Generator().manual_seed(3)
    for width, block in ((512, 512), (512, 128), (4096, 4096)):
        rotation = qr.HadamardRotation(width=width, block=block, seed=width * 31)
        w = torch.randn(48, width, dtype=torch.float64, generator=generator)
        w[:, 7] *= 50.0  # an outlier column
        x = torch.randn(width, 5, dtype=torch.float64, generator=generator)
        rotated = rotation.rotate_weight(w)
        y = rotated @ rotation.apply(x.T).T
        assert float(((y - w @ x).abs() / (w @ x).abs().max()).max()) < 1e-12
        assert torch.allclose(rotation.unrotate_weight(rotated), w, atol=1e-12, rtol=0)


def test_rotation_spreads_an_outlier_column():
    rotation = qr.HadamardRotation(width=2048, block=2048, seed=1)
    w = torch.randn(8, 2048, dtype=torch.float64, generator=torch.Generator().manual_seed(4)) / 45.0
    w[:, 100] = 5.0
    peak = lambda m: float((m.abs().amax(dim=1) / m.pow(2).mean(dim=1).sqrt()).mean())  # noqa: E731
    assert peak(w) > 20.0
    assert peak(rotation.rotate_weight(w)) < 6.0


def _activations(tokens: int, width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    scales = torch.exp(torch.randn(width, generator=generator, dtype=torch.float64))
    scales[torch.randperm(width, generator=generator)[:4]] *= 30.0
    low = torch.randn(tokens, 4, generator=generator, dtype=torch.float64) @ torch.randn(
        4, width, generator=generator, dtype=torch.float64
    )
    return torch.randn(tokens, width, generator=generator, dtype=torch.float64) * scales + low


@pytest.mark.parametrize("block", [64, 128, 256, 512])
def test_rotated_statistics_are_the_statistics_of_rotated_activations(block):
    width = 512
    rotation = qr.HadamardRotation(width=width, block=block, seed=block)
    x = _activations(700, width, block)
    plain = GpuInputStatistics(width, device="cpu", full=True, compute_dtype=torch.float64)
    plain.update(x)
    rotated = GpuInputStatistics(width, device="cpu", full=True, compute_dtype=torch.float64)
    rotated.update(rotation.apply(x))
    diagonal, blocks = qr.rotate_statistics(rotation, full=plain.full_gram())
    assert torch.allclose(blocks, rotated.block_gram(), rtol=1e-10, atol=1e-10)
    assert torch.allclose(diagonal, rotated.diagonal_second_moment(), rtol=1e-10, atol=1e-10)
    assert torch.allclose(rotation.transform_second_moment(plain.full_gram()), rotated.full_gram(), rtol=1e-10, atol=1e-9)
    if rotation.group_local:
        diagonal, blocks = qr.rotate_statistics(rotation, blocks=plain.block_gram())
        assert torch.allclose(blocks, rotated.block_gram(), rtol=1e-10, atol=1e-10)
        assert torch.allclose(diagonal, rotated.diagonal_second_moment(), rtol=1e-10, atol=1e-10)
    else:
        with pytest.raises(ValueError, match="full Gram"):
            qr.rotate_statistics(rotation, blocks=plain.block_gram())


def test_plan_shares_one_rotation_per_input_site():
    default = qr.RotationPlan()
    assert default.rotation(0, "self_attn.o_proj", 4096).block == 128 and not default.needs_full_gram()
    plan = qr.RotationPlan(seed=99, mixer_block=None)
    q = plan.rotation(3, "self_attn.q_proj", 2048)
    k = plan.rotation(3, "self_attn.k_proj.weight", 2048)
    o = plan.rotation(3, "self_attn.o_proj", 4096)
    gate_up = plan.rotation(3, "mlp.experts.gate_up_proj", 2048)
    shared_up = plan.rotation(3, "mlp.shared_expert.up_proj", 2048)
    down = plan.rotation(3, "mlp.experts.down_proj", 512)
    assert q == k and q.block == 2048
    assert o.block == 4096 and o.seed != q.seed
    assert gate_up == shared_up and gate_up.block == 128
    assert down.block == 128 and down.width == 512
    assert plan.rotation(4, "self_attn.q_proj", 2048).seed != q.seed
    assert plan.rotation(3, "mlp.gate", 2048) is None
    assert qr.RotationPlan(sites=("mlp_in",)).rotation(0, "self_attn.q_proj", 2048) is None
    assert plan.needs_full_gram()
    assert not qr.RotationPlan(mixer_block=64).needs_full_gram()
    with pytest.raises(ValueError):
        qr.RotationPlan(sites=("router",))
    # The MLP sites feed the routed experts, which have G128 statistics only.
    for block in (None, 256, 96):
        with pytest.raises(ValueError, match="G128"):
            qr.RotationPlan(mlp_block=block)
    assert qr.RotationPlan(mlp_block=None, sites=("mixer_in", "mixer_out")).rotation(0, "self_attn.o_proj", 4096)


def test_every_input_width_gets_a_power_of_two_block_or_a_reason():
    assert qr.block_for(2048, None) == (2048, "power-of-two width 2048: 2048-wide blocks")
    assert qr.block_for(4096, 128)[0] == 128
    assert qr.block_for(512, 4096)[0] == 512
    block, reason = qr.block_for(1536, None)  # 3 x 512
    assert block == 512 and "non-power-of-two" in reason
    assert qr.block_for(1536, 128)[0] == 128
    block, reason = qr.block_for(1000, None)  # 8 x 125
    assert block is None and "not rotated" in reason
    plan = qr.RotationPlan(seed=1, mixer_block=None)
    assert plan.rotation(0, "linear_attn.in_proj_qkv", 1000) is None
    assert plan.rotation(0, "linear_attn.in_proj_qkv", 1536).block == 512
    config = types.SimpleNamespace(
        hidden_size=2048,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        num_attention_heads=16,
        head_dim=256,
        shared_expert_intermediate_size=512,
        moe_intermediate_size=512,
    )
    widths = qr.qwen4_input_widths(config)
    audit = plan.audit(widths)
    assert set(audit) == {module for _, modules in qr.SITES for module in modules}
    assert all(entry["rotated"] for entry in audit.values())
    assert audit["linear_attn.out_proj"]["block"] == 4096 and audit["mlp.experts.down_proj"]["block"] == 128
    described = plan.describe(widths)
    assert described["input_widths"]["self_attn.o_proj"]["width"] == 4096
    json.dumps(described)


def test_record_round_trip_and_refusals():
    rotation = qr.HadamardRotation(width=4096, block=4096, seed=(1 << 64) - 1)
    record = json.loads(json.dumps(rotation.record()))
    assert qr.HadamardRotation.from_record(record, 4096) == rotation
    with pytest.raises(ValueError, match="kind"):
        qr.HadamardRotation.from_record({**record, "kind": "givens"}, 4096)
    with pytest.raises(ValueError, match="generator"):
        qr.HadamardRotation.from_record({**record, "sign_generator": "pcg32"}, 4096)
    with pytest.raises(ValueError, match="width"):
        qr.HadamardRotation.from_record(record, 2048)
    for width, block, seed in ((96, 48, 0), (256, 512, 0), (102, 4, 0), (256, 0, 0), (256, 64, -1)):
        with pytest.raises(ValueError):
            qr.HadamardRotation(width=width, block=block, seed=seed)


# ---------------------------------------------------------------------------
# The rotated fit on a tiny layer, end to end through the checkpoint writer.

H = 256
VALUE = 256
INTER = 128
EXPERTS = 4


class _Experts(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, 2 * INTER, H, generator=generator) / 16)
        self.down_proj = nn.Parameter(torch.randn(EXPERTS, H, INTER, generator=generator) / 11)
        self.act_fn = nn.functional.silu

    def forward(self, hidden, index, weights):  # replaced by the capture
        raise AssertionError("the expert capture must replace this forward")


def _tiny_layer(seed: int) -> nn.Module:
    generator = torch.Generator().manual_seed(seed)
    layer = nn.Module()
    layer.linear_attn = nn.Module()
    layer.linear_attn.in_proj_qkv = nn.Linear(H, 192, bias=False)
    layer.linear_attn.in_proj_z = nn.Linear(H, VALUE, bias=False)
    layer.linear_attn.out_proj = nn.Linear(VALUE, H, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.shared_expert = nn.Module()
    layer.mlp.shared_expert.gate_proj = nn.Linear(H, INTER, bias=False)
    layer.mlp.shared_expert.up_proj = nn.Linear(H, INTER, bias=False)
    layer.mlp.shared_expert.down_proj = nn.Linear(INTER, H, bias=False)
    layer.mlp.experts = _Experts(generator)
    with torch.no_grad():
        for module in layer.modules():
            if isinstance(module, nn.Linear):
                module.weight.copy_(torch.randn(module.weight.shape, generator=generator) / module.in_features**0.5)
        # Outlier input channels, as real mixers have.
        layer.linear_attn.in_proj_qkv.weight[:, 5] *= 12.0
        layer.mlp.experts.gate_up_proj[:, :, 17] *= 9.0
    return layer.requires_grad_(False)


def _capture(layer: nn.Module, seed: int) -> LayerStatistics:
    generator = torch.Generator().manual_seed(seed)
    names = [
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ]
    with SharedInputCapture(layer, modules=names, device="cpu", full=True, compute_dtype=torch.float64) as capture:
        with capture_routed_experts(layer.mlp.experts, device="cpu", compute_dtype=torch.float64) as experts:
            for _ in range(3):
                u = _activations(96, H, int(torch.randint(1 << 30, (1,), generator=generator))).float()
                qkv = layer.linear_attn.in_proj_qkv(u)
                z = layer.linear_attn.in_proj_z(u)
                layer.linear_attn.out_proj(torch.tanh(z) * qkv[:, :1].sigmoid())
                # The MLP reads its own hyper-connection mix, a different tensor.
                v = _activations(96, H, int(torch.randint(1 << 30, (1,), generator=generator))).float()
                gate = layer.mlp.shared_expert.gate_proj(v)
                up = layer.mlp.shared_expert.up_proj(v)
                layer.mlp.shared_expert.down_proj(nn.functional.silu(gate) * up)
                index = torch.stack([torch.randperm(EXPERTS, generator=generator)[:2] for _ in range(v.shape[0])])
                weights = torch.full(index.shape, 0.5)
                layer.mlp.experts(v, index, weights)
                capture.end_batch()
            return LayerStatistics(
                layer=2, sites=capture.sites, experts={"mlp.experts": experts}, tokens=288, seconds=0.0
            )


def test_rotated_fit_writes_a_checkpoint_the_reader_unrotates(tmp_path):
    layer = _tiny_layer(5)
    original = {name: value.clone() for name, value in layer.state_dict().items()}
    statistics = _capture(layer, 6)
    # Full-width mixer rotations (from the full Gram) and 128-wide MLP ones (from the blocks).
    plan = qr.RotationPlan(seed=1234, mixer_block=None)
    options = FitOptions(planes=2, gptq=True)
    fits = qr.fit_layer_rotated(layer, statistics, options, plan)
    by_name = {item.name: item for item in fits}
    assert sorted(by_name) == sorted(
        [
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.out_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
        ]
    )
    qkv = by_name["linear_attn.in_proj_qkv.weight"].rotation
    assert qkv == by_name["linear_attn.in_proj_z.weight"].rotation and qkv.block == H
    assert by_name["mlp.experts.gate_up_proj"].rotation == by_name["mlp.shared_expert.gate_proj.weight"].rotation
    assert by_name["mlp.experts.gate_up_proj"].rotation.block == 128
    for item in fits:
        assert 0.0 < item.block_relative_error < 0.1, item
        assert item.gptq_win is not None
    # The module now holds Q(W R^T) R, close to W.
    state = layer.state_dict()
    for name in ("linear_attn.in_proj_qkv.weight", "mlp.experts.gate_up_proj"):
        error = float((state[name] - original[name]).norm() / original[name].norm())
        assert 0.0 < error < 0.25

    writer = qr.RotatedCheckpointWriter(tmp_path, "source-dir", plan, {"linear_attn.in_proj_qkv": H})
    writer.write_layer(2, fits, state)
    writer.write_manifest(dict(planes=2))
    manifest = json.loads((tmp_path / "tritium-ternary.json").read_text())
    assert qr.ROTATION_EXTENSION in manifest["extensions"]
    assert manifest["rotation"]["input_widths"]["linear_attn.in_proj_qkv"]["block"] == H
    entry = manifest["layers"]["2"]["model.language_model.layers.2.mlp.experts.down_proj"]
    assert entry["rotation"]["kind"] == "hadamard" and entry["rotation"]["block"] == 128
    assert entry["rotation"]["sign_generator"] == "splitmix64-msb"
    rotations = qr.read_rotations(tmp_path, 2)
    assert len(rotations) == 8 and rotations["mlp.experts.down_proj"].width == INTER
    dense = qr.dequantized_layer(tmp_path, 2, dtype=torch.float32)
    for name, value in dense.items():
        assert torch.allclose(value, state[name], rtol=0, atol=1e-5 * float(state[name].abs().max())), name
    # Without the reader's unrotation the stored planes are not the weights.
    raw = dequantized_overrides(read_ternary_layer(tmp_path, 2), torch.float32)
    assert not torch.allclose(raw["linear_attn.in_proj_qkv.weight"], state["linear_attn.in_proj_qkv.weight"], atol=1e-3)


def test_rotation_lowers_the_fit_error_of_outlier_weights():
    errors = {}
    for rotate in (False, True):
        layer = _tiny_layer(8)
        original = layer.linear_attn.in_proj_qkv.weight.clone()
        statistics = _capture(layer, 9)
        statistics = LayerStatistics(
            layer=2, sites=[statistics.sites[0]], experts={}, tokens=statistics.tokens, seconds=0.0
        )
        options = FitOptions(planes=1, gptq=False)
        if rotate:
            qr.fit_layer_rotated(layer, statistics, options, qr.RotationPlan(seed=5))
        else:
            fit_layer(layer, statistics, options)
        weight = layer.linear_attn.in_proj_qkv.weight
        errors[rotate] = float((weight - original).norm() / original.norm())
    assert errors[True] < 0.9 * errors[False], errors


def test_plain_checkpoints_read_as_before_and_unknown_extensions_are_refused(tmp_path):
    layer = _tiny_layer(11)
    statistics = _capture(layer, 12)
    fits = fit_layer(layer, statistics, FitOptions(planes=1, gptq=False))
    writer = TernaryCheckpointWriter(tmp_path, "source-dir")
    writer.write_layer(2, fits, layer.state_dict())
    writer.write_manifest(dict(planes=1))
    plain = dequantized_overrides(read_ternary_layer(tmp_path, 2), torch.float32)
    dense = qr.dequantized_layer(tmp_path, 2, dtype=torch.float32)
    assert sorted(plain) == sorted(dense)
    assert all(torch.equal(plain[name], dense[name]) for name in plain)
    assert qr.read_rotations(tmp_path, 2) == {}

    manifest = json.loads((tmp_path / "tritium-ternary.json").read_text())
    manifest["extensions"] = ["hadamard-rotation", "something-newer"]
    (tmp_path / "tritium-ternary.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported extensions"):
        qr.dequantized_layer(tmp_path, 2)
    manifest["extensions"] = ["hadamard-rotation"]
    entry = manifest["layers"]["2"]["model.language_model.layers.2.linear_attn.in_proj_z.weight"]
    entry["rotation"] = dict(kind="hadamard", block=256, seed=1, sign_generator="splitmix64-msb")
    entry["format"] = "q8_0"
    (tmp_path / "tritium-ternary.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Q8_0"):
        qr.read_rotations(tmp_path, 2)
