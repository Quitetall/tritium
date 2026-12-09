"""GPU calibration statistics, S2KF interchange, batched fitting, and layer streaming."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():  # pragma: no cover - hardware dependent
    pytest.skip("GPU calibration tests require CUDA", allow_module_level=True)

from torch import nn
import torch.nn.functional as F

from tritium.torch import (
    KroneckerCalibrationWriter,
    capture_kronecker_module_group,
    fit_kronecker_group,
)
from tritium.torch.gpu_calibration import (
    EvidenceWriter,
    GpuExpertStatistics,
    GpuInputStatistics,
    SharedInputCapture,
    capture_routed_experts,
    decode_s2kf_record,
    encode_s2kf_record,
    repair_psd_blocks,
)
from tritium.torch.gpu_ternary_fit import (
    FitError,
    _block_objective,
    fit_planes_diagonal,
    fit_single_plane_diagonal,
    gptq_refine_planes,
    shrink_expert_statistics,
    rust_reference_fit,
    rust_reference_fit_planes,
)
from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator

DEVICE = torch.device("cuda")
DIGESTS = dict(
    source_model_digest="01" * 32,
    activation_cache_digest="02" * 32,
    token_stream_digest="03" * 32,
)


# ---------------------------------------------------------------------------
# Synthetic Qwen4-shaped modules (fused experts, top-k router, shared expert)


class TopKRouter(nn.Module):
    def __init__(self, hidden, experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(experts, hidden) * 0.5)

    def forward(self, hidden_states):
        logits = F.linear(hidden_states, self.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        values, indices = torch.topk(probs, self.top_k, dim=-1)
        values = values / values.sum(dim=-1, keepdim=True)
        return logits, values.to(logits.dtype), indices


class FusedExperts(nn.Module):
    """Same storage and forward as ``Qwen4MoeTextExperts``."""

    def __init__(self, hidden, intermediate, experts):
        super().__init__()
        self.num_experts = experts
        self.gate_up_proj = nn.Parameter(torch.randn(experts, 2 * intermediate, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(experts, hidden, intermediate) * 0.05)
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert in hit:
            expert = expert[0]
            if expert == self.num_experts:
                continue
            slot, token = torch.where(mask[expert])
            gate, up = F.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
            out = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            final.index_add_(0, token, out * top_k_weights[token, slot, None])
        return final


class SharedExpertMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoe(nn.Module):
    def __init__(self, hidden, intermediate, experts, top_k):
        super().__init__()
        self.gate = TopKRouter(hidden, experts, top_k)
        self.experts = FusedExperts(hidden, intermediate, experts)
        self.shared_expert = SharedExpertMLP(hidden, intermediate)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        _, weights, indices = self.gate(flat)
        return (self.experts(flat, indices, weights) + self.shared_expert(flat)).reshape(shape)


class TinyLayer(nn.Module):
    def __init__(self, hidden=256, intermediate=128, experts=8, top_k=2):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = SparseMoe(hidden, intermediate, experts, top_k)

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        attention = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        x = x + self.o_proj(attention @ v)
        return x + self.mlp(x)


def _reference_moments(rows: torch.Tensor):
    x = rows.double().cpu()
    return (x * x).mean(dim=0), x.T @ x / x.shape[0]


def _blocks(gram: torch.Tensor) -> torch.Tensor:
    groups = gram.shape[0] // 128
    return torch.stack(
        [gram[g * 128 : (g + 1) * 128, g * 128 : (g + 1) * 128] for g in range(groups)]
    )


# ---------------------------------------------------------------------------
# Statistics


@pytest.mark.parametrize(
    "compute_dtype, tolerance", [(torch.float32, 2e-6), (torch.float64, 1e-13)]
)
def test_input_statistics_match_fp64_reference(compute_dtype, tolerance):
    torch.manual_seed(0)
    stats = GpuInputStatistics(
        256, device=DEVICE, full=True, compute_dtype=compute_dtype, max_chunk_rows=300
    )
    batches = [torch.randn(4, 250, 256, device=DEVICE) * (1 + i) for i in range(3)]
    masks = [torch.rand(4, 250, device=DEVICE) > 0.3 for _ in batches]
    for batch, mask in zip(batches, masks):
        stats.update(batch.to(torch.bfloat16), token_mask=mask)
    rows = torch.cat([b.to(torch.bfloat16)[m] for b, m in zip(batches, masks)])
    diagonal, gram = _reference_moments(rows)
    scale = gram.abs().max()
    assert torch.allclose(stats.diagonal_second_moment().cpu(), diagonal, rtol=tolerance, atol=0)
    assert (stats.full_gram().cpu() - gram).abs().max() <= tolerance * scale
    assert (stats.block_gram().cpu() - _blocks(gram)).abs().max() <= tolerance * scale
    assert stats.samples == 3 * 4 * 250
    assert int(stats.total_weight) == int(sum(int(m.sum()) for m in masks))


def test_shared_input_capture_groups_tensors_that_read_one_input():
    torch.manual_seed(1)
    layer = TinyLayer().to(DEVICE)
    capture = SharedInputCapture(
        layer, modules=["q_proj", "k_proj", "v_proj", "o_proj"], device=DEVICE
    )
    inputs = [torch.randn(2, 64, 256, device=DEVICE) for _ in range(3)]
    seen = []
    handle = layer.o_proj.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))
    with capture, torch.no_grad():
        for batch in inputs:
            layer(batch)
            capture.end_batch()
    handle.remove()
    groups = sorted(tuple(site.modules) for site in capture.sites)
    assert groups == [("o_proj",), ("q_proj", "k_proj", "v_proj")]
    qkv = capture.site_of["q_proj"].statistics
    diagonal, gram = _reference_moments(torch.cat(inputs).reshape(-1, 256))
    assert torch.allclose(qkv.diagonal_second_moment().cpu(), diagonal, rtol=2e-6)
    assert (qkv.block_gram().cpu() - _blocks(gram)).abs().max() <= 2e-6 * gram.abs().max()
    assert qkv.samples == 3 * 2 * 64
    o_diagonal, _ = _reference_moments(torch.cat(seen).reshape(-1, 256))
    assert torch.allclose(
        capture.site_of["o_proj"].statistics.diagonal_second_moment().cpu(), o_diagonal, rtol=2e-6
    )


def test_routed_expert_capture_is_per_expert_and_preserves_outputs():
    torch.manual_seed(2)
    moe = SparseMoe(256, 128, experts=8, top_k=2).to(DEVICE)
    hidden = torch.randn(300, 256, device=DEVICE)
    _, weights, indices = moe.gate(hidden)
    indices[:, :] = torch.where(indices == 7, torch.full_like(indices, 6), indices)
    indices[0] = torch.tensor([6, 5], device=DEVICE)
    expected = moe.experts(hidden, indices, weights)
    with capture_routed_experts(moe.experts, device=DEVICE) as stats:
        got = moe.experts(hidden, indices, weights)
    assert "forward" not in moe.experts.__dict__
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    counts = torch.bincount(indices.reshape(-1), minlength=8)
    assert torch.equal(stats.gate_up.counts.cpu(), counts.cpu())
    assert int(stats.gate_up.counts[7]) == 0
    for expert in range(7):
        # A token routed to one expert in two slots contributes twice.
        rows = torch.repeat_interleave(hidden, (indices == expert).sum(dim=-1), dim=0)
        diagonal, gram = _reference_moments(rows)
        assert torch.allclose(
            stats.gate_up.diagonal_second_moment()[expert].cpu(), diagonal, rtol=2e-6
        )
        assert (
            stats.gate_up.block_gram()[expert].cpu() - _blocks(gram)
        ).abs().max() <= 2e-6 * gram.abs().max()
        gate, up = F.linear(rows, moe.experts.gate_up_proj[expert]).chunk(2, dim=-1)
        down_diagonal, down_gram = _reference_moments(F.silu(gate) * up)
        assert torch.allclose(
            stats.down.diagonal_second_moment()[expert].cpu(), down_diagonal, rtol=2e-6
        )
        assert (
            stats.down.block_gram()[expert].cpu() - _blocks(down_gram)
        ).abs().max() <= 2e-6 * down_gram.abs().max()
    # An unrouted expert gets an explicit, counted identity substitute.
    assert torch.equal(
        stats.gate_up.diagonal_second_moment()[7].cpu(), torch.ones(256, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="no calibration tokens"):
        stats.gate_up.block_gram(empty="error")


def test_expert_statistics_update_matches_sorted_path():
    torch.manual_seed(3)
    rows = torch.randn(500, 128, device=DEVICE)
    index = torch.randint(0, 4, (500, 2), device=DEVICE)
    stats = GpuExpertStatistics(4, 128, device=DEVICE)
    stats.update(rows, index)
    for expert in range(4):
        selected = torch.repeat_interleave(rows, (index == expert).sum(dim=-1), dim=0)
        diagonal, _ = _reference_moments(selected)
        assert torch.allclose(stats.diagonal_second_moment()[expert].cpu(), diagonal, rtol=2e-6)


# ---------------------------------------------------------------------------
# S2KF interchange with the CPU path and the Rust reader


def _cpu_records(tmp_path, layer, batches, modules):
    named = dict(layer.named_modules())
    writers = [
        KroneckerCalibrationWriter(
            tmp_path / "cpu",
            tensor_index=index,
            tensor_name=f"{name}.weight",
            rows=named[name].weight.shape[0],
            columns=named[name].weight.shape[1],
            curvature="input-hessian",
            damping=1e-6,
            objective_id="tritium.input-gram@1",
            **DIGESTS,
        )
        for index, name in enumerate(modules)
    ]
    capture_kronecker_module_group(
        layer, batches, modules=modules, writers=writers, curvature="input-hessian"
    )
    return {
        name: decode_s2kf_record((tmp_path / "cpu" / f"{index:06d}.s2kf").read_bytes())
        for index, name in enumerate(modules)
    }


S2KF_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


@pytest.fixture(scope="module")
def cpu_kronecker_case(tmp_path_factory):
    """One CPU-path capture shared by both precision cases (it is the slow side)."""

    torch.manual_seed(4)
    root = tmp_path_factory.mktemp("cpu-kronecker")
    layer = TinyLayer().to(DEVICE).eval()
    batches = [torch.randn(1, 80, 256, device=DEVICE) for _ in range(2)]
    return root, layer, batches, _cpu_records(root, layer, batches, S2KF_MODULES)


@pytest.mark.parametrize(
    "compute_dtype, tolerance", [(torch.float32, 2e-6), (torch.float64, 1e-12)]
)
def test_gpu_s2kf_records_match_cpu_kronecker_path(
    tmp_path, cpu_kronecker_case, compute_dtype, tolerance
):
    cpu_root, layer, batches, cpu = cpu_kronecker_case
    modules = S2KF_MODULES
    writer = EvidenceWriter(tmp_path / "gpu", damping=1e-6, **DIGESTS)
    with (
        SharedInputCapture(
            layer, modules=modules, device=DEVICE, compute_dtype=compute_dtype
        ) as capture,
        torch.no_grad(),
    ):
        for batch in batches:
            layer(batch)
            capture.end_batch()
    named = dict(layer.named_modules())
    for index, name in enumerate(modules):
        blocks = capture.site_of[name].statistics.block_gram()
        writer.write(index, f"{name}.weight", named[name].weight.shape[0], blocks)
    for index, name in enumerate(modules):
        path = tmp_path / "gpu" / f"{index:06d}.s2kf"
        gpu = decode_s2kf_record(path.read_bytes())
        reference = cpu[name]
        assert gpu.tensor_name == reference.tensor_name and gpu.rows == reference.rows
        scale = reference.input_blocks.abs().max()
        assert (gpu.input_blocks - reference.input_blocks).abs().max() <= tolerance * scale
        assert torch.equal(gpu.output_weights, reference.output_weights)
        # The Rust reader admits the GPU record and the fits agree.
        weight = named[name].weight.detach().cpu()[:32]
        from_gpu = fit_kronecker_group(weight, path, planes=1, row_count=32)
        from_cpu = fit_kronecker_group(
            weight, cpu_root / "cpu" / f"{index:06d}.s2kf", planes=1, row_count=32
        )
        agreement = from_gpu.projection.planes[0].trits == from_cpu.projection.planes[0].trits
        assert agreement.double().mean() >= 0.999
        assert from_gpu.objective == pytest.approx(from_cpu.objective, rel=1e-5)


def test_s2kf_encoding_round_trips_and_repairs_rank_deficient_blocks(tmp_path):
    torch.manual_seed(5)
    # 20 tokens for 128 features: rank-deficient in every block.
    rows = torch.randn(20, 256, device=DEVICE)
    stats = GpuInputStatistics(256, device=DEVICE)
    stats.update(rows)
    blocks = stats.block_gram()
    repaired, changed = repair_psd_blocks(blocks)
    assert changed == 2
    assert (repaired - blocks).abs().max() <= 1e-5 * blocks.abs().max()
    zero_blocks, zero_changed = repair_psd_blocks(torch.zeros(1, 128, 128, dtype=torch.float64))
    assert zero_changed == 1 and torch.equal(zero_blocks[0], torch.eye(128, dtype=torch.float64))
    writer = EvidenceWriter(tmp_path, **DIGESTS, damping=1e-4)
    path = writer.write(7, "rank.weight", 16, blocks)
    record = decode_s2kf_record(path.read_bytes())
    assert record.tensor_index == 7 and record.columns == 256 and record.rows == 16
    weight = torch.randn(16, 256) * 0.02
    fit = fit_kronecker_group(weight, path, planes=1)
    assert fit.projection.dense.shape == (16, 256)
    payload = path.read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        decode_s2kf_record(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="symmetric"):
        asymmetric = torch.eye(128, dtype=torch.float64)[None].clone()
        asymmetric[0, 0, 1] = 1e-3
        encode_s2kf_record(
            curvature="input-hessian",
            tensor_index=0,
            tensor_name="x",
            rows=1,
            columns=128,
            input_blocks=asymmetric,
            output_weights=None,
            damping=0.0,
            **DIGESTS,
        )


# ---------------------------------------------------------------------------
# Batched single-plane fit vs the Rust fitter


def _synthetic_weights(kind: str, rows: int, columns: int, generator) -> torch.Tensor:
    if kind == "gaussian":
        return torch.randn(rows, columns, generator=generator) * 0.02
    if kind == "bf16-ties":
        values = torch.randn(rows, columns, generator=generator) * 0.02
        return values.to(torch.bfloat16).to(torch.float32)
    if kind == "heavy-tail":
        values = torch.randn(rows, columns, generator=generator)
        return (values**3 * 0.01).to(torch.float32)
    if kind == "sparse":
        values = torch.randn(rows, columns, generator=generator) * 0.05
        return torch.where(torch.rand(rows, columns, generator=generator) < 0.7, 0.0, values)
    if kind == "levels":
        return (torch.randint(-2, 3, (rows, columns), generator=generator) * 0.25).to(torch.float32)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["gaussian", "bf16-ties", "heavy-tail", "sparse", "levels"])
def test_gpu_single_plane_fit_matches_rust_fitter(kind):
    generator = torch.Generator().manual_seed(6)
    experts, rows, columns = 3, 96, 384
    weights = torch.stack(
        [_synthetic_weights(kind, rows, columns, generator) for _ in range(experts)]
    )
    diagonal = torch.rand(experts, columns, generator=generator, dtype=torch.float64) ** 3 + 1e-6
    diagonal[1, :128] = 1.0  # one uniform group (ties in the weighted quantiles)
    fit = fit_single_plane_diagonal(weights.to(DEVICE), diagonal.to(DEVICE), max_chunk_groups=500)
    trits_equal = scales_equal = total = 0
    for expert in range(experts):
        trits, scales, objective = rust_reference_fit(weights[expert], diagonal[expert])
        trits_equal += int((fit.trits[expert].cpu() == trits).sum())
        scales_equal += int((fit.scales[expert].cpu() == scales).sum())
        total += trits.numel()
        assert float(fit.objective[expert]) == pytest.approx(objective, rel=1e-9, abs=1e-30)
    assert trits_equal / total >= 0.999
    assert scales_equal / (experts * rows * columns // 128) >= 0.999
    dense = fit.dequantize().cpu()
    error = ((weights - dense) ** 2 * diagonal[:, None, :]).sum(dim=(1, 2))
    torch.testing.assert_close(error.double(), fit.objective.cpu(), rtol=1e-6, atol=0)


@pytest.mark.parametrize("planes", [1, 2, 3])
@pytest.mark.parametrize("kind", ["gaussian", "bf16-ties", "heavy-tail", "sparse", "levels"])
def test_gpu_multi_plane_fit_matches_rust_fitter(kind, planes):
    generator = torch.Generator().manual_seed(6)
    experts, rows, columns = 2, 64, 384
    weights = torch.stack(
        [_synthetic_weights(kind, rows, columns, generator) for _ in range(experts)]
    )
    diagonal = torch.rand(experts, columns, generator=generator, dtype=torch.float64) ** 3 + 1e-6
    diagonal[1, :128] = 1.0
    fit = fit_planes_diagonal(
        weights.to(DEVICE), diagonal.to(DEVICE), planes=planes, max_chunk_groups=300
    )
    for expert in range(experts):
        trits, scales, objective = rust_reference_fit_planes(
            weights[expert], diagonal[expert], planes=planes
        )
        assert torch.equal(fit.trits[:, expert].cpu(), trits)
        assert torch.equal(fit.scales[:, expert].cpu(), scales)
        assert float(fit.objective[expert]) == pytest.approx(objective, rel=1e-9, abs=1e-30)
    if planes == 1:
        single = fit_single_plane_diagonal(weights.to(DEVICE), diagonal.to(DEVICE))
        assert torch.equal(single.trits, fit.trits[0])
        assert torch.equal(single.scales, fit.scales[0])
    dense = fit.dequantize().cpu()
    error = ((weights - dense) ** 2 * diagonal[:, None, :]).sum(dim=(1, 2))
    torch.testing.assert_close(error.double(), fit.objective.cpu(), rtol=1e-6, atol=0)


@pytest.mark.parametrize("planes", [1, 2, 3])
def test_gptq_refinement_never_loses_on_the_block_objective(planes):
    generator = torch.Generator().manual_seed(11)
    batch, rows, columns, tokens = 2, 48, 256, 600
    mix = torch.randn(columns, columns, generator=generator) / columns**0.5 + 0.5 * torch.eye(columns)
    x = torch.randn(batch, tokens, columns, generator=generator) @ mix
    x[..., 5] *= 30.0  # an outlier channel
    weights = torch.randn(batch, rows, columns, generator=generator) * 0.02
    grouped = x.reshape(batch, tokens, columns // 128, 128).double()
    blocks = torch.einsum("bngi,bngj->bgij", grouped, grouped) / tokens
    blocks[1, 1] = 0.0  # a dead block falls back to the identity metric
    diagonal = torch.diagonal(blocks, dim1=-2, dim2=-1).reshape(batch, columns)
    diagonal[1, 128:] = 1.0
    w, b, d = weights.to(DEVICE), blocks.to(DEVICE), diagonal.to(DEVICE)
    base = fit_planes_diagonal(w, d, planes=planes)
    refined, won = gptq_refine_planes(w, b, base)
    assert refined.trits.shape == base.trits.shape and refined.scales.shape == base.scales.shape
    assert set(torch.unique(refined.trits).tolist()) <= {-1, 0, 1}
    scales = refined.scales.float()
    assert bool((scales >= 0).all())
    assert bool((scales[:-1] >= scales[1:]).all()) if planes > 1 else True
    eye = torch.eye(128, dtype=torch.float64, device=DEVICE)
    h = torch.where(b.diagonal(dim1=-2, dim2=-1).amax(-1)[..., None, None] > 0, b, eye)
    damped = h + eye * (0.01 * h.diagonal(dim1=-2, dim2=-1).mean(-1))[..., None, None]

    def cells(fit):
        error = (w - fit.dequantize()).reshape(batch, rows, columns // 128, 128).permute(0, 2, 1, 3)
        return _block_objective(error, damped)

    before, after = cells(base), cells(refined)
    assert bool((after <= before * (1 + 1e-12) + 1e-30).all())
    torch.testing.assert_close(after.permute(0, 2, 1), refined.group_objective, rtol=1e-9, atol=1e-30)
    assert float(after.sum()) < float(before.sum())
    assert 0.0 < float(won) <= 1.0


def test_expert_statistics_shrink_toward_the_pooled_routed_tokens():
    sums = torch.tensor([[4.0, 8.0], [0.0, 0.0], [12.0, 0.0]], dtype=torch.float64)
    counts = torch.tensor([2, 0, 6])
    pooled = sums.sum(0) / 8.0
    shrunk = shrink_expert_statistics(sums, counts, prior_tokens=4.0)
    torch.testing.assert_close(shrunk[1], pooled)
    torch.testing.assert_close(shrunk[0], (sums[0] + 4.0 * pooled) / 6.0)
    torch.testing.assert_close(
        shrink_expert_statistics(sums, counts, prior_tokens=1e-12)[2], sums[2] / 6.0
    )
    with pytest.raises(FitError, match="no routed"):
        shrink_expert_statistics(sums, torch.zeros(3, dtype=torch.int64))


def test_gpu_fit_rejects_or_substitutes_zero_curvature_groups():
    weights = torch.randn(2, 4, 256, device=DEVICE)
    diagonal = torch.ones(2, 256, dtype=torch.float64, device=DEVICE)
    diagonal[1, 128:] = 0.0
    with pytest.raises(FitError, match="all-zero"):
        fit_single_plane_diagonal(weights, diagonal)
    fit = fit_single_plane_diagonal(weights, diagonal, zero_metric="identity")
    reference = fit_single_plane_diagonal(
        weights[1:, :, 128:], torch.ones(1, 128, dtype=torch.float64, device=DEVICE)
    )
    assert torch.equal(fit.trits[1, :, 128:], reference.trits[0])


# ---------------------------------------------------------------------------
# Layer streaming


def test_layer_streamed_calibration_matches_whole_model_capture(tmp_path):
    torch.manual_seed(7)
    layers = [TinyLayer().eval() for _ in range(3)]  # host-resident "checkpoint"
    chunks = [torch.randn(2, 48, 256) for _ in range(4)]
    resident = []
    released = []

    def _copy(layer, device):
        clone = TinyLayer().eval()
        clone.load_state_dict(layer.state_dict())
        return clone.to(device)

    def load_layer(index, device):
        resident.append(index)
        assert len(resident) - len(released) <= 2  # current + prefetched
        return _copy(layers[index], device)

    collected = {}

    def on_layer(index, layer, statistics):
        released.append(index)
        assert statistics.tokens == 4 * 2 * 48
        collected[index] = statistics
        site = statistics.sites[0]
        writer = EvidenceWriter(tmp_path / f"layer{index}", **DIGESTS, damping=1e-6)
        writer.write(0, f"layers.{index}.q_proj.weight", 256, site.statistics.block_gram())
        gate_up = statistics.experts["mlp.experts"].gate_up
        fit = fit_single_plane_diagonal(
            layer.mlp.experts.gate_up_proj.detach(),
            gate_up.diagonal_second_moment(),
        )
        assert fit.trits.shape == layer.mlp.experts.gate_up_proj.shape

    calibrator = LayerStreamedCalibrator(
        num_layers=3,
        load_layer=load_layer,
        forward_layer=lambda layer, hidden, _chunk: layer(hidden),
        on_layer=on_layer,
        device=DEVICE,
        storage="pinned",
    )
    outputs = calibrator.run(chunks)
    assert resident == [0, 1, 2] and released == [0, 1, 2]

    # Whole-model reference: run every layer in sequence with all chunks at once.
    hidden = torch.cat(chunks).to(DEVICE)
    with torch.no_grad():
        for index, layer in enumerate(layers):
            device_layer = _copy(layer, DEVICE)
            flat = hidden.reshape(-1, 256)
            diagonal, gram = _reference_moments(flat)
            stats = collected[index]
            qkv = [site for site in stats.sites if "q_proj" in site.modules][0]
            assert sorted(qkv.modules) == ["k_proj", "q_proj", "v_proj"]
            assert torch.allclose(
                qkv.statistics.diagonal_second_moment().cpu(), diagonal, rtol=1e-5
            )
            _, weights, indices = device_layer.mlp.gate(
                (
                    hidden
                    + device_layer.o_proj(
                        torch.softmax(
                            device_layer.q_proj(hidden)
                            @ device_layer.k_proj(hidden).transpose(-1, -2)
                            / 16.0,
                            dim=-1,
                        )
                        @ device_layer.v_proj(hidden)
                    )
                ).reshape(-1, 256)
            )
            counts = torch.bincount(indices.reshape(-1), minlength=8)
            assert torch.equal(stats.experts["mlp.experts"].gate_up.counts, counts)
            hidden = device_layer(hidden)
    torch.testing.assert_close(torch.cat(outputs).to(DEVICE), hidden, rtol=1e-5, atol=1e-5)
    assert len(calibrator.timings.layers) == 3
