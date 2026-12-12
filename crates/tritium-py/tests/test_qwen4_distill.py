"""Block-wise distillation of a Qwen4 ternary checkpoint, end to end on CPU.

A tiny synthetic ``Qwen4MoeForCausalLM`` (H=256, 2 layers: DeltaNet with PLE, then full
attention; 4 experts top-2) is calibrated into a 2-plane GPTQ checkpoint, its mixers and
shared expert are moved to Q8_0 (the pilot's starting point), and the distiller trains
the routed experts (scales, STE latents, low-rank) and bf16 tensors against the bf16
layers. No real weights and no GPU are involved.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_ROOT = Path(__file__).resolve().parents[1] / "python" / "tritium"
_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _pure_python_tritium() -> bool:
    """Make ``tritium.torch.*`` importable without the compiled extension; return whether
    that took the namespace shim."""

    try:
        import tritium.torch  # noqa: F401

        return False
    except ImportError:
        pass
    for name, path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    return True


_SHIMMED = _pure_python_tritium()

from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from tritium.torch.gpu_ternary_fit import _deploy, dequantize_planes  # noqa: E402
from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator  # noqa: E402
from tritium.torch.qwen4_distill import (  # noqa: E402
    DISTILLED_DENSE_EXTENSION,
    EXPERT_TENSORS,
    BlockwiseDistiller,
    DistillOptions,
    ExpertTensor,
    LossWeights,
    _ExpertMLP,
    _PlaneWeight,
    assign_codes,
    canonical_planes,
    check_extensions,
    dense_value,
    finalize_expert,
    layer_overrides,
    mixer_half,
    mlp_half,
    read_distilled_dense,
    reassign,
    routed_experts_train,
    routing_terms,
    trainable_dense_names,
)
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX,
    LAYER_PREFIX,
    MIXER_STAGE,
    MLP_STAGE,
    FitOptions,
    LowRankCorrected,
    Q8Linear,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    TernaryCheckpointWriter,
    dequantized_overrides,
    experts_filter,
    fit_layer,
    gather_ngram_rows,
    load_text_config,
    ngram_row_ids,
    read_ternary_layer,
    ternary_linear_filter,
)
from tritium.torch.ternary_corrections import planes_dense  # noqa: E402


def _swap_tritium_modules(modules: dict) -> dict:
    """Replace every ``tritium`` / ``tritium.*`` entry of ``sys.modules``; return the old ones."""

    previous = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] == "tritium"}
    sys.modules.update(modules)
    return previous


# The shim must not outlive this module: a later module's ``import tritium`` would find it
# and run instead of skipping (``conftest.py`` skips modules that need the extension).
_SHIM_MODULES = _swap_tritium_modules({}) if _SHIMMED else None


@pytest.fixture(autouse=True, scope="module")
def _shimmed_tritium():
    global _SHIM_MODULES
    if _SHIM_MODULES is None:
        yield
        return
    previous = _swap_tritium_modules(_SHIM_MODULES)
    try:
        yield
    finally:
        _SHIM_MODULES = _swap_tritium_modules(previous)

DEVICE = torch.device("cpu")
SHARDS = 2
TINY = dict(
    vocab_size=256,
    hidden_size=256,
    num_hidden_layers=2,
    layer_types=["linear_attention", "full_attention"],
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    hc_count=4,
    hc_lowrank=16,
    ple_layer_ids=[1],
    ple_embed_dim=64,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=500,
    make_ngram_vocab_size_divisible_by=8,
    split_ngram_parts=SHARDS,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=32,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    rms_norm_eps=1e-6,
    eos_token_id=7,
    bos_token_id=7,
    rope_parameters=dict(
        rope_type="default",
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        mrope_section=[3, 3, 2],
        mrope_interleaved=True,
    ),
)
LENGTH = 64


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ids(sequences, seed=1):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, TINY["vocab_size"], (sequences, LENGTH), generator=generator)
    ids[:, 20] = TINY["eos_token_id"]
    return ids


def _source(directory, ids, dtype=torch.bfloat16):
    config = load_text_config(directory)
    ckpt = SafetensorsCheckpoint(directory)
    source = Qwen4LayerSource(config, ckpt, dtype=dtype)
    rows = {}
    for index in range(config.num_hidden_layers):
        layer = source.empty_layer(index)
        if layer.ple is None:
            continue
        ngram = layer.ple.ple_embedding
        prefix = LANGUAGE_PREFIX + f"layers.{index}.ple.ple_embedding."
        buffers = ckpt.load(
            [prefix + name for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
        )
        ngram.load_state_dict({k[len(prefix) :]: v for k, v in buffers.items()}, strict=False, assign=True)
        rows[index] = gather_ngram_rows(ckpt, index, ngram_row_ids(ngram, ids))
    source.ngram_rows = rows
    return config, source


def _calibrate(directory, ids, out):
    """A 2-plane GPTQ checkpoint of the tiny model (the PTQ the distiller starts from)."""

    config, source = _source(directory, ids)
    runner = Qwen4ChunkRunner(config, ids, chunk_sequences=2, device=DEVICE)
    writer = TernaryCheckpointWriter(out, directory)
    options = FitOptions(planes=2, gptq=True, expert_batch=2, gptq_expert_batch=2)
    pending = []

    def on_layer(index, layer, statistics):
        pending.extend(fit_layer(layer, statistics, options))
        if statistics.final:
            writer.write_layer(index, list(pending), dict(layer.state_dict()))
            pending.clear()

    calibrator = LayerStreamedCalibrator(
        num_layers=config.num_hidden_layers,
        load_layer=source.load_layer,
        forward_layer=runner.forward_layer,
        on_layer=on_layer,
        device=DEVICE,
        storage="cpu",
        linear_filter=ternary_linear_filter,
        expert_filter=experts_filter,
        block=True,
        propagate="quantized",
        prefetch=False,
        stages=[MIXER_STAGE, MLP_STAGE],
    )
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    calibrator.run([runner.embed(embed, chunk) for chunk in range(runner.chunks)])
    writer.write_manifest(dict(planes=2, planes_by_layer=[2, 2], layers_written=2))
    ckpt = SafetensorsCheckpoint(directory)
    save_file(
        {
            name: value.contiguous()
            for name, value in ckpt.load(
                [LANGUAGE_PREFIX + "embed_tokens.weight", "lm_head.weight"] + ckpt.names(LANGUAGE_PREFIX + "hyper_connection_mixer.")
            ).items()
        },
        str(Path(out) / "preserved.safetensors"),
    )


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """``(bf16 model dir, 2-plane GPTQ start, Q8_0-mixer start, calibration ids)``."""

    directory = tmp_path_factory.mktemp("qwen4-distill")
    config = modeling.Qwen4MoeTextConfig(**TINY)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = modeling.Qwen4MoeForCausalLM(config).to(torch.bfloat16).eval()
    generator = torch.Generator().manual_seed(0)
    for name, parameter in model.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            continue
        scale = 0.02 if parameter.ndim > 1 else 0.1
        parameter.data = (torch.randn(parameter.shape, generator=generator) * scale).to(parameter.dtype)
    for name, parameter in model.named_parameters():
        if "experts" in name or name.endswith("embed_tokens.weight") or "ngram" in name:
            parameter.data *= 25.0
        if name.endswith("hc_norm.weight"):
            parameter.data += 1.0
        if name.endswith("embed_tokens.weight"):
            basis = torch.randn(4, parameter.shape[1], generator=generator)
            mix = torch.randn(parameter.shape[0], 4, generator=generator)
            parameter.data += (0.5 * mix @ basis).to(parameter.dtype)
    tensors = {}
    for name, value in model.state_dict().items():
        if name == "lm_head.weight":
            tensors[name] = value.clone()
            continue
        full = LANGUAGE_PREFIX + name[len("model.") :]
        if full.endswith("ngram_embedding.weight"):
            stem = full[: -len("weight")]
            for index, shard in enumerate(value.chunk(SHARDS, dim=0)):
                tensors[f"{stem}shard_{index}.weight"] = shard.clone()
        else:
            tensors[full] = value.clone()
    bf16 = directory / "bf16"
    bf16.mkdir()
    save_file({name: value.contiguous() for name, value in tensors.items()}, str(bf16 / "model.safetensors"))
    (bf16 / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={name: "model.safetensors" for name in tensors}))
    )
    (bf16 / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", text_config=TINY)))
    calibration = _ids(16, seed=1)
    start = directory / "ptq"
    _calibrate(bf16, calibration, start)
    q8 = directory / "ptq-q8"
    q8_script = _load_script("qwen4_q8_mixers_under_test", _SCRIPTS / "qwen4-q8-mixers.py")
    assert q8_script.main(["--ternary", str(start), "--source", str(bf16), "--out", str(q8), "--threads", "1"]) == 0
    return bf16, start, q8, calibration


def _distiller(model, out, work, options, *, layers=(0, 1), start=None, stop_after=None, sequences=16, held=4):
    bf16, ptq, q8, calibration = model
    ids = calibration[:sequences]
    train = [i for i in range(sequences) if i % (sequences // held) != sequences // held - 1]
    held_out = [i for i in range(sequences) if i not in train]
    ordered = torch.cat([ids[train], ids[held_out]])
    config, source = _source(bf16, ordered)
    runner = Qwen4ChunkRunner(config, ordered, options.micro_sequences, DEVICE)
    return BlockwiseDistiller(
        config=config,
        source=source,
        runner=runner,
        train_sequences=len(train),
        held_sequences=len(held_out),
        start=start or q8,
        out=out,
        work=work,
        layers=layers,
        options=options,
        device=DEVICE,
        stop_after=stop_after,
        log=lambda message: None,
    )


#: Tiny-model settings: 3 epochs of 6 steps per layer. The tiny weights are ~25x the real
#: model's, so the learning rates are larger than the real run's defaults.
FAST = dict(epochs=3, batch_sequences=2, micro_sequences=1, lr_scales=2e-3, lr_latents=5e-3, lr_lowrank=2e-3,
            lr_dense=1e-4, reassign_every=3, expert_chunk=2)


# ---------------------------------------------------------------------------
# Pieces


def _tiny_layer(index=0, dtype=torch.float32):
    config = modeling.Qwen4MoeTextConfig(**TINY)
    config._attn_implementation = "sdpa"
    torch.manual_seed(3)
    layer = modeling.Qwen4MoeTextDecoderLayer(config, index).to(dtype).eval()
    for name, parameter in layer.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            continue
        parameter.data = torch.randn_like(parameter) * (0.5 if "experts" in name else 0.05) + (1.0 if "norm" in name else 0.0)
    return config, layer


def test_the_two_halves_are_the_reference_layer_forward():
    from tritium.torch.qwen4_ptq import _fast_experts

    for index in (0, 1):
        config, layer = _tiny_layer(index)
        if layer.ple is not None:
            layer.ple = None  # the PLE path needs gathered n-gram rows; covered end to end below
        _fast_experts(layer.mlp.experts)
        ids = _ids(2)
        runner = Qwen4ChunkRunner(config, ids, 2, DEVICE)
        x = torch.randn(2, LENGTH, config.hc_count * config.hidden_size)
        with torch.no_grad():
            reference = runner.forward_layer(layer, x, 0)
            position, mask = runner._context_for(2, LENGTH, x.dtype)
            mid = mixer_half(layer, x, position, mask, ids)
            out, logits = mlp_half(layer, mid)
            trained, _ = mlp_half(
                layer, mid,
                lambda rows, i, w: routed_experts_train(rows, i, w, layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj),
            )
        assert torch.equal(out, reference)
        assert logits.shape == (2 * LENGTH, config.num_experts)
        # The training forward sums the expert slots in another order: equal up to rounding.
        assert torch.allclose(trained, reference, rtol=1e-5, atol=1e-5)


def test_the_halves_match_the_layer_with_ple(model):
    """Layer 0 of the fixture has the PLE block (gathered n-gram rows): the training split
    must reproduce the runner's forward there too."""

    bf16, _, _, calibration = model
    ids = calibration[:2]
    config, source = _source(bf16, ids)
    layer = source.load_layer(0, DEVICE)
    assert layer.ple is not None
    runner = Qwen4ChunkRunner(config, ids, 2, DEVICE)
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    with torch.no_grad():
        x = runner.embed(embed, 0)
        reference = runner.forward_layer(layer, x, 0)
        position, mask = runner._context_for(2, LENGTH, x.dtype)
        out, _ = mlp_half(layer, mixer_half(layer, x, position, mask, runner.ids(0)))
    assert torch.equal(out, reference)


def test_expert_backward_matches_autograd():
    torch.manual_seed(0)
    experts, hidden, inter, tokens, top_k = 3, 8, 6, 10, 2
    x = torch.randn(tokens, hidden, dtype=torch.float64, requires_grad=True)
    w_gu = torch.randn(experts, 2 * inter, hidden, dtype=torch.float64, requires_grad=True)
    w_dn = torch.randn(experts, hidden, inter, dtype=torch.float64, requires_grad=True)
    index = torch.stack([torch.randperm(experts)[:top_k] for _ in range(tokens)])
    weight = torch.rand(tokens, top_k, dtype=torch.float64, requires_grad=True)

    def naive(x, w_gu, w_dn, weight):
        out = torch.zeros_like(x)
        for t in range(tokens):
            for k in range(top_k):
                e = int(index[t, k])
                gate, up = (w_gu[e] @ x[t]).chunk(2)
                out = out.index_add(0, torch.tensor([t]), (weight[t, k] * (w_dn[e] @ (torch.nn.functional.silu(gate) * up)))[None])
        return out

    grad = torch.randn(tokens, hidden, dtype=torch.float64)
    expected = torch.autograd.grad((naive(x, w_gu, w_dn, weight) * grad).sum(), (x, w_gu, w_dn, weight))
    got = torch.autograd.grad((routed_experts_train(x, index, weight, w_gu, w_dn) * grad).sum(), (x, w_gu, w_dn, weight))
    for a, b in zip(got, expected):
        assert torch.allclose(a, b, atol=1e-10), (a - b).abs().max()
    assert torch.autograd.gradcheck(
        lambda a, b, c: _ExpertMLP.apply(a, b, c, [4, 0, 6]),
        (torch.randn(10, 8, dtype=torch.float64, requires_grad=True), w_gu.detach().requires_grad_(), w_dn.detach().requires_grad_()),
    )


def test_plane_weight_gradients_are_exact_and_straight_through():
    torch.manual_seed(1)
    planes, experts, rows, columns, rank = 2, 3, 4, 256, 2
    trits = torch.randint(-1, 2, (planes, experts, rows, columns), dtype=torch.int8)
    scales = torch.rand(planes, experts, rows, columns // 128, dtype=torch.float64, requires_grad=True)
    latent = torch.randn(experts, rows, columns, dtype=torch.float64, requires_grad=True)
    u = torch.randn(experts, rows, rank, dtype=torch.float64, requires_grad=True)
    v = torch.randn(experts, rank, columns, dtype=torch.float64, requires_grad=True)
    grad = torch.randn(experts, rows, columns, dtype=torch.float64)
    dense = _PlaneWeight.apply(scales, latent, u, v, trits, torch.float64, 2)
    assert torch.allclose(dense, planes_dense(trits, scales).double() + u @ v)
    got = torch.autograd.grad((dense * grad).sum(), (scales, latent, u, v))
    reference = (planes_dense(trits, scales).double() + u @ v) * grad
    expected = torch.autograd.grad(reference.sum(), (scales, u, v))
    assert torch.allclose(got[0], expected[0]) and torch.allclose(got[2], expected[1]) and torch.allclose(got[3], expected[2])
    assert torch.equal(got[1], grad)  # straight through to the latent
    # And against finite differences of the loss in one scale.
    loss = lambda s: float((_PlaneWeight.apply(s, None, u.detach(), v.detach(), trits, torch.float64, 2) * grad).sum())  # noqa: E731
    step = torch.zeros_like(scales)
    step[1, 2, 3, 1] = 1e-3
    numeric = (loss(scales.detach() + step) - loss(scales.detach() - step)) / 2e-3
    assert abs(numeric - float(got[0][1, 2, 3, 1])) <= 1e-3 * max(1.0, abs(numeric))


def test_ste_reassignment_keeps_valid_trits_and_reproduces_the_gptq_codes(model):
    _, ptq, _, _ = model
    stored = read_ternary_layer(ptq, 0)
    for name in EXPERT_TENSORS:
        trits, scales = stored[name]
        tensor = ExpertTensor(name, trits=trits.clone(), scales=scales.float(), chunk=2)
        tensor.latent = tensor.dequantized()
        # The latent starts at the dequantized GPTQ weight: re-assignment changes nothing.
        before = tensor.dequantized()
        changed = reassign(tensor)
        assert torch.equal(tensor.dequantized(), before)
        assert changed <= 1e-3  # only equal-valued codes can be renamed
        # Perturbed latents and scales: still valid trits, each the nearest code.
        generator = torch.Generator().manual_seed(4)
        tensor.latent += torch.randn(tensor.latent.shape, generator=generator) * tensor.latent.std()
        tensor.scales = tensor.scales * (1 + 0.2 * torch.rand(tensor.scales.shape, generator=generator)) - 0.05
        reassign(tensor)
        assert set(torch.unique(tensor.trits).tolist()) <= {-1, 0, 1}
        # Every weight takes the nearest of the 9 two-plane codes under the f16 scales.
        deployed = _deploy(tensor.scales)
        error = (planes_dense(tensor.trits, deployed) - tensor.latent).abs()
        best = None
        for state in itertools.product((-1, 0, 1), repeat=2):
            codes = torch.empty_like(tensor.trits)
            codes[0], codes[1] = state
            other = (planes_dense(codes, deployed) - tensor.latent).abs()
            best = other if best is None else torch.minimum(best, other)
        assert bool((error <= best + 1e-6).all())
        # Export: f16, canonical (non-negative, descending per group), value-preserving for 2 planes.
        out_trits, out_scales, _, _ = finalize_expert(tensor)
        assert out_scales.dtype == torch.float16 and bool((out_scales >= 0).all())
        assert bool((out_scales[0] >= out_scales[1]).all())
        assert set(torch.unique(out_trits).tolist()) <= {-1, 0, 1}
        nearest = assign_codes(tensor.latent, tensor.scales)
        assert torch.equal(dequantize_planes(out_trits, out_scales), planes_dense(nearest, tensor.scales.half()))


def test_chunked_dequantization_matches_the_reader(model):
    _, _, q8, _ = model
    stored = read_ternary_layer(q8, 1)
    generator = torch.Generator().manual_seed(5)
    trits, scales = stored[EXPERT_TENSORS[0]]
    experts, rows, columns = trits.shape[1:]
    stored["corrected"] = LowRankCorrected(
        (trits, scales),
        torch.randn(experts, rows, 3, generator=generator).to(torch.bfloat16),
        torch.randn(experts, 3, columns, generator=generator).to(torch.bfloat16),
    )
    assert any(isinstance(value, Q8Linear) for value in stored.values())
    reference = dequantized_overrides(stored)
    for name, value in stored.items():
        assert torch.equal(dense_value(value, chunk=3), reference[name]), name


def test_routing_terms():
    torch.manual_seed(2)
    z_t = torch.randn(50, 8)
    terms = routing_terms(z_t, z_t, 2, 0.0625)
    assert abs(float(terms["kl"])) < 1e-6 and float(terms["weight"]) < 1e-12 and float(terms["flip"]) == 0.0
    # A margin violation only counts where the teacher's own margin is at least delta.
    z_s = z_t.clone()
    top = z_t.topk(3, dim=-1)
    z_s.scatter_(1, top.indices[:, 2:3], top.values[:, :1] + 1.0)  # 3rd expert overtakes the 1st
    terms = routing_terms(z_s, z_t, 2, 0.0625)
    assert float(terms["flip"]) == 1.0
    tied = (top.values[:, 1] - top.values[:, 2]) < 0.0625
    z_t_tied = z_t.clone()
    z_t_tied.scatter_(1, top.indices[:, 2:3], top.values[:, 1:2])  # every teacher margin 0
    assert float(routing_terms(z_s, z_t_tied, 2, 0.0625)["margin"]) == 0.0
    assert float(terms["margin"]) > 0.0 and int(tied.sum()) < 50


def test_unknown_extensions_are_refused():
    check_extensions({"extensions": ["q8_0-linears", DISTILLED_DENSE_EXTENSION, "lowrank-correction"]})
    with pytest.raises(ValueError, match="something-newer"):
        check_extensions({"extensions": ["q8_0-linears", "something-newer"]})


# ---------------------------------------------------------------------------
# End to end


def _manifest(directory):
    return json.loads((Path(directory) / "tritium-ternary.json").read_text())


def test_training_reduces_held_out_block_error_vs_the_ptq_start(model, tmp_path):
    """2-plane experts (scales and STE latents) trained against the bf16 layers: the
    held-out block error of every layer drops below the GPTQ + Q8_0 start's."""

    _, _, q8, _ = model
    options = DistillOptions(train=("scales", "latents"), **FAST)
    records = _distiller(model, tmp_path / "out", tmp_path / "work", options).run()
    assert [r["layer"] for r in records] == [0, 1]
    for record in records:
        before, after = record["held_out_before"], record["held_out_after"]
        assert record["accepted"] and record["training"]["steps"] == 3 * 6
        assert not record["training"]["mixer_in_graph"]
        assert after["loss"] < before["loss"], record
        assert after["stream_relative_error"] < before["stream_relative_error"], record
        assert len(record["training"]["reassign_changed"]) == 6
    # At layer 0 the student input is the teacher's, so the local target is Y_T itself.
    # Later layers trade some local error for correcting the drift they inherit (alpha = 0).
    assert records[0]["held_out_after"]["local_update_relative_error"] < records[0]["held_out_before"]["local_update_relative_error"]
    manifest = _manifest(tmp_path / "out")
    assert manifest["extensions"] == ["q8_0-linears"]  # nothing dense trained, no factors
    assert manifest["layers_written"] == 2 and sorted(manifest["layers"]) == ["0", "1"]
    assert (tmp_path / "out" / "preserved.safetensors").exists()  # every layer written
    for index in (0, 1):
        stored = read_ternary_layer(tmp_path / "out", index)
        start = read_ternary_layer(q8, index)
        assert {name for name, value in stored.items() if isinstance(value, Q8Linear)} == {
            name for name, value in start.items() if isinstance(value, Q8Linear)
        }
        for name in EXPERT_TENSORS:
            trits, scales = stored[name]
            assert trits.dtype == torch.int8 and scales.dtype == torch.float16
            assert set(torch.unique(trits).tolist()) <= {-1, 0, 1} and bool((scales >= 0).all())
            assert not torch.equal(scales, start[name][1])  # the scales moved
        # Everything but the routed experts is copied byte for byte.
        out_file = load_file(str(tmp_path / "out" / f"layer-{index:02d}.safetensors"))
        start_file = load_file(str(q8 / f"layer-{index:02d}.safetensors"))
        assert set(out_file) == set(start_file)
        for name, value in start_file.items():
            if ".experts." not in name:
                assert torch.equal(out_file[name], value), name


def test_distilled_dense_tensors_round_trip_through_the_readers(model, tmp_path):
    bf16, _, _, _ = model
    options = DistillOptions(train=("scales", "router", "hc-mlp"), accept_on_held_out=False, **FAST)
    _distiller(model, tmp_path / "out", tmp_path / "work", options).run()
    manifest = _manifest(tmp_path / "out")
    assert manifest["extensions"] == ["q8_0-linears", DISTILLED_DENSE_EXTENSION]
    source = SafetensorsCheckpoint(bf16)
    for index in (0, 1):
        out_file = load_file(str(tmp_path / "out" / f"layer-{index:02d}.safetensors"))
        dense = read_distilled_dense(tmp_path / "out", index)
        prefix = LAYER_PREFIX.format(index)
        assert "mlp.gate.weight" in dense
        assert not torch.equal(dense["mlp.gate.weight"], source.load([prefix + "mlp.gate.weight"])[prefix + "mlp.gate.weight"])
        assert torch.equal(dense["mlp.gate.weight"], out_file[prefix + "mlp.gate.weight"])
        for name, value in dense.items():  # stored under its own name, bf16, as trained
            assert value.dtype == torch.bfloat16 and torch.equal(out_file[prefix + name], value)
        assert all(name.startswith(("mlp.gate.", "mlp_hyper_connection.")) for name in dense)
        assert prefix + "mlp.gate.weight" in manifest["distilled_dense"]
        overrides = layer_overrides(tmp_path / "out", index)
        assert torch.equal(overrides["mlp.gate.weight"], dense["mlp.gate.weight"])
        assert EXPERT_TENSORS[0] in overrides
    # Without the extension, nothing is read as distilled.
    manifest["extensions"] = ["q8_0-linears"]
    assert read_distilled_dense(tmp_path / "out", 1, manifest) == {}


def test_the_propagated_stream_is_what_the_readers_load(model, tmp_path):
    """The distiller's final student stream equals a fresh forward of the written checkpoint
    loaded through the readers (so the evaluator sees exactly what was propagated)."""

    bf16, _, _, _ = model
    options = DistillOptions(train=("scales", "router"), **FAST)
    distiller = _distiller(model, tmp_path / "out", tmp_path / "work", options)
    distiller.keep_streams = True
    distiller.run()
    from tritium.torch.qwen4_distill import StreamFile

    config = distiller.config
    width = config.hc_count * config.hidden_size
    final = StreamFile(tmp_path / "work" / "s-02.bin", (16, LENGTH, width))
    source = distiller.source
    runner = distiller.runner
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    with torch.no_grad():
        for chunk in range(16):
            hidden = runner.embed(embed, chunk)
            for index in range(config.num_hidden_layers):
                layer = source.load_layer(index, DEVICE)
                parameters = dict(layer.named_parameters())
                for name, value in layer_overrides(tmp_path / "out", index).items():
                    parameters[name].data.copy_(value)
                hidden = runner.forward_layer(layer, hidden, chunk)
            assert torch.equal(hidden, final.read(chunk, chunk + 1)), chunk
    final.close()


def test_resume_from_a_layer_checkpoint_is_identical(model, tmp_path):
    # Latents fast enough that codes flip, low-rank and the router: every kind of state.
    options = DistillOptions(
        train=("scales", "latents", "lowrank", "router"),
        lowrank_rank=4,
        accept_on_held_out=False,
        **dict(FAST, lr_latents=1e-2),
    )
    whole = _distiller(model, tmp_path / "whole", tmp_path / "whole-work", options).run()
    first = _distiller(model, tmp_path / "split", tmp_path / "split-work", options, stop_after=0).run()
    assert [r["layer"] for r in first] == [0]
    assert not (tmp_path / "split" / "layer-01.safetensors").exists()
    resumed = _distiller(model, tmp_path / "split", tmp_path / "split-work", options).run()

    def strip(records):
        return [{k: v for k, v in r.items() if k != "seconds"} for r in records]

    assert strip(resumed) == strip(whole)
    assert any(max(r["training"]["reassign_changed"]) > 0 for r in whole)
    for index in (0, 1):
        # Same tensors, bit for bit, and the same metadata (safetensors orders the metadata
        # keys by hash, so the raw file bytes can differ).
        a = load_file(str(tmp_path / "whole" / f"layer-{index:02d}.safetensors"))
        b = load_file(str(tmp_path / "split" / f"layer-{index:02d}.safetensors"))
        assert set(a) == set(b)
        for name in a:
            assert a[name].dtype == b[name].dtype and torch.equal(a[name], b[name]), (index, name)
        metadata = []
        for run in ("whole", "split"):
            with safe_open(str(tmp_path / run / f"layer-{index:02d}.safetensors"), framework="pt") as handle:
                metadata.append(handle.metadata())
        assert metadata[0] == metadata[1]
    whole_manifest, split_manifest = _manifest(tmp_path / "whole"), _manifest(tmp_path / "split")
    assert whole_manifest["layers"] == split_manifest["layers"]
    assert whole_manifest["distilled_dense"] == split_manifest["distilled_dense"]
    # Low-rank factors are written beside the planes and read back as corrections.
    stored = read_ternary_layer(tmp_path / "split", 1)
    for name in EXPERT_TENSORS:
        assert isinstance(stored[name], LowRankCorrected) and stored[name].u.shape[-1] == 4
    assert "lowrank-correction" in split_manifest["extensions"]
    # A different option set refuses the existing work directory.
    other = DistillOptions(train=("scales",), **FAST)
    with pytest.raises(SystemExit, match="different options"):
        _distiller(model, tmp_path / "split", tmp_path / "split-work", other)._load_progress()


def test_local_target_and_routing_losses(model, tmp_path):
    """``alpha`` (the local target ``f_T(X_S)``) and the three routing terms, on a shared
    stream (layer 0) and a distilled one (layer 1)."""

    loss = LossWeights(alpha=1.0, route_kl=1.0, route_margin=1.0, route_weight=1.0)
    options = DistillOptions(train=("scales", "router"), loss=loss, accept_on_held_out=False, **FAST)
    distiller = _distiller(model, tmp_path / "out", tmp_path / "work", options)
    records = distiller.run()
    for record in records:
        after = record["held_out_after"]
        assert {"local", "route_kl", "route_margin", "route_weight", "route_flip"} <= set(after)
        assert record["training"]["loss_last"] < record["training"]["loss_first"], record
    # At layer 0 the local target is Y_T itself.
    first = records[0]["held_out_before"]
    assert first["local"] == first["hidden"]
    assert not any((tmp_path / "work" / name).exists() for name in ("yts.bin", "zt.bin", "mid.bin", "y.bin"))


def test_mixer_side_groups_train_through_the_mixer(model, tmp_path):
    options = DistillOptions(train=("scales", "hc", "norms"), **FAST)
    records = _distiller(model, tmp_path / "out", tmp_path / "work", options, layers=(1, 1)).run()
    (record,) = records
    assert record["training"]["mixer_in_graph"]
    assert record["held_out_after"]["loss"] < record["held_out_before"]["loss"]
    names = [n.split("layers.1.")[-1] for n in _manifest(tmp_path / "out")["distilled_dense"]]
    assert "attn_hyper_connection.input_mix_weight_down.weight" in names
    assert "self_attn.q_norm.weight" in names
    # Only the distilled range is written; layer 0 ran as the bf16 prefix.
    assert not (tmp_path / "out" / "layer-00.safetensors").exists()


def test_a_layer_that_got_worse_keeps_the_start_weights(model, tmp_path):
    # Absurd learning rates: training makes the held-out error worse and is rejected. The
    # latents move far enough that re-assignment rewrites most codes in place.
    options = DistillOptions(
        train=("scales", "latents", "router"), **dict(FAST, lr_scales=5.0, lr_latents=5.0, lr_dense=5.0)
    )
    records = _distiller(model, tmp_path / "out", tmp_path / "work", options, layers=(0, 0)).run()
    (record,) = records
    assert not record["accepted"] and record["exported"]["rejected"]
    assert max(record["training"]["reassign_changed"]) > 0.1
    assert record["held_out_after"] == record["held_out_before"]
    _, _, q8, _ = model
    for name in EXPERT_TENSORS:
        a, b = read_ternary_layer(tmp_path / "out", 0)[name], read_ternary_layer(q8, 0)[name]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert read_distilled_dense(tmp_path / "out", 0) == {}


def test_trainable_groups_resolve_to_layer_parameters():
    config, layer = _tiny_layer(1)
    names = trainable_dense_names(layer, DistillOptions(train=("router", "shared-gate", "norms-mlp", "hc-mlp")))
    assert "mlp.gate.weight" in names and "mlp.shared_expert_gate.weight" in names
    assert all(n.startswith(("mlp.", "mlp_hyper_connection.")) for n in names)
    names = trainable_dense_names(layer, DistillOptions(train=("norms",)))
    assert set(names) == {
        "attn_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    }
    with pytest.raises(ValueError):
        DistillOptions(train=("bogus",))


# ---------------------------------------------------------------------------
# The evaluator reads distilled tensors, refuses unknown extensions, forces routing


def test_evaluator_reads_distilled_tensors_and_forced_routing(model, tmp_path):
    bf16, _, q8, _ = model
    options = DistillOptions(train=("scales", "router", "hc-mlp"), accept_on_held_out=False, **FAST)
    _distiller(model, tmp_path / "out", tmp_path / "work", options).run()
    # The same checkpoint without the extension: the evaluator then uses the source's
    # router and hyper-connections, so its numbers must differ if the tensors are read.
    plain = tmp_path / "plain"
    shutil.copytree(tmp_path / "out", plain)
    manifest = _manifest(plain)
    manifest["extensions"] = [e for e in manifest["extensions"] if e != DISTILLED_DENSE_EXTENSION]
    manifest.pop("distilled_dense")
    (plain / "tritium-ternary.json").write_text(json.dumps(manifest))
    ids = _ids(4, seed=9)
    torch.save(dict(input_ids=ids, sources=["wiki", "wiki", "blend", "blend"]), tmp_path / "eval.pt")
    config, source = _source(bf16, ids)
    torch.save({i: dict(row_ids=r.row_ids, rows=r.rows) for i, r in source.ngram_rows.items()}, tmp_path / "rows.pt")
    ptq = _load_script("qwen4_ptq_cli_for_distill", _SCRIPTS / "qwen4-ptq.py")

    def evaluate(report, *pairs, forced=False):
        argv = ["evaluate", "--model", str(bf16), "--tokens", str(tmp_path / "eval.pt"), "--ngram-rows", str(tmp_path / "rows.pt"),
                "--report", str(report), "--device", "cpu", "--chunk", "2", "--no-noise-floor",
                "--ternary", *[str(p) for _, p in pairs], "--label", *[label for label, _ in pairs]]
        if forced:
            argv.append("--forced-routing")
        ptq.main(argv)
        return json.loads(report.read_text())

    both = evaluate(tmp_path / "both.json", ("distilled", tmp_path / "out"), ("plain", plain))
    alone = evaluate(tmp_path / "alone.json", ("plain", plain))
    kl = lambda report, label: report["configs"][label]["overall"]["mean_kl_bf16_to_ternary"]  # noqa: E731
    assert kl(both, "distilled") != kl(both, "plain")
    # The distilled label's tensors do not leak into the next label.
    assert kl(both, "plain") == kl(alone, "plain")
    forced = evaluate(tmp_path / "forced.json", ("distilled", tmp_path / "out"), ("start", q8), forced=True)
    assert set(forced["configs"]) == {"distilled", "start", "distilled@forced", "start@forced"}
    assert kl(forced, "distilled") == kl(both, "distilled")
    assert forced["forced_routing"] is True
    # An unknown extension is refused before any layer runs.
    manifest["extensions"] = manifest["extensions"] + ["something-newer"]
    (plain / "tritium-ternary.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="something-newer"):
        evaluate(tmp_path / "bad.json", ("plain", plain))


def test_the_cli_runs_resumes_and_subsets(model, tmp_path, capsys):
    bf16, _, q8, calibration = model
    torch.save(dict(input_ids=calibration, sources=["blend"] * calibration.shape[0]), tmp_path / "calibration.pt")
    _, source = _source(bf16, calibration)
    torch.save({i: dict(row_ids=r.row_ids, rows=r.rows) for i, r in source.ngram_rows.items()}, tmp_path / "rows.pt")
    cli = _load_script("qwen4_distill_cli_under_test", _SCRIPTS / "qwen4-distill.py")
    argv = ["run", "--model", str(bf16), "--start", str(q8), "--tokens", str(tmp_path / "calibration.pt"),
            "--ngram-rows", str(tmp_path / "rows.pt"), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work"),
            "--device", "cpu", "--held-out", "4", "--layers", "0-1", "--train", "scales,router",
            "--epochs", "1", "--lr-scales", "2e-3", "--lr-dense", "1e-4", "--disk-limit", "1.0"]
    assert cli.main(argv + ["--dry-run"]) == 0
    assert not (tmp_path / "work").exists()
    assert cli.main(argv + ["--stop-after", "0"]) == 0
    assert (tmp_path / "out" / "layer-00.safetensors").exists() and not (tmp_path / "out" / "layer-01.safetensors").exists()
    assert cli.main(argv) == 0
    progress = json.loads((tmp_path / "work" / "progress.json").read_text())
    assert progress["next_layer"] == 2 and [r["layer"] for r in progress["records"]] == [0, 1]
    assert progress["identity"]["held_indices"] == [0, 5, 10, 15]
    assert "held-out stream / local update relative error by layer" in capsys.readouterr().out
    # The pilot's matched-baseline view: one layer of the start checkpoint.
    assert cli.main(["subset", "--checkpoint", str(q8), "--layers", "1-1", "--out", str(tmp_path / "view")]) == 0
    assert sorted(p.name for p in (tmp_path / "view").iterdir()) == ["layer-01.safetensors", "tritium-ternary.json"]
    view = _manifest(tmp_path / "view")
    assert sorted(view["layers"]) == ["1"] and view["subset_of"]["layers"] == "1-1"
    assert torch.equal(read_ternary_layer(tmp_path / "view", 1)[EXPERT_TENSORS[0]][0], read_ternary_layer(q8, 1)[EXPERT_TENSORS[0]][0])
