"""The scale-tuning / low-rank correction stage of the Qwen4 layer-streamed PTQ, end to
end on CPU: a tiny synthetic ``Qwen4MoeForCausalLM`` (no real weights) calibrated with and
without the corrections; the written checkpoint reads back as what calibration propagated
through, every per-tensor record improves, and the corrected model's logits are closer to
the bf16 model's."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_ROOT = Path(__file__).resolve().parents[1] / "python" / "tritium"


def _pure_python_tritium() -> None:
    try:
        import tritium.torch  # noqa: F401

        return
    except ImportError:
        pass
    for name, path in (("tritium", _ROOT), ("tritium.torch", _ROOT / "torch")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


_pure_python_tritium()

from safetensors.torch import save_file  # noqa: E402

from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator  # noqa: E402
from tritium.torch.qwen4_corrections import (  # noqa: E402
    LOWRANK_U_SUFFIX,
    LOWRANK_V_SUFFIX,
    SHARED,
    CorrectionOptions,
    InputSampler,
    correct_stage,
    snapshot_references,
)
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX,
    MIXER_STAGE,
    MLP_STAGE,
    FitOptions,
    LowRankCorrected,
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
from tritium.torch.ternary_corrections import ScaleTuneOptions  # noqa: E402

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


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A tiny reference model saved under the real checkpoint's names, with correlated
    hidden directions (a few large embedding components) like a trained model."""

    directory = tmp_path_factory.mktemp("qwen4-corrections")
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
    save_file({name: value.contiguous() for name, value in tensors.items()}, str(directory / "model.safetensors"))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={name: "model.safetensors" for name in tensors}))
    )
    (directory / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", text_config=TINY)))
    return directory


def _source(directory, ids):
    config = load_text_config(directory)
    ckpt = SafetensorsCheckpoint(directory)
    source = Qwen4LayerSource(config, ckpt, dtype=torch.bfloat16)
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


@torch.no_grad()
def _logits(config, source, runner, overrides=None):
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    hidden = [runner.embed(embed, chunk) for chunk in range(runner.chunks)]
    for index in range(config.num_hidden_layers):
        layer = source.load_layer(index, DEVICE)
        if overrides is not None:
            parameters = dict(layer.named_parameters())
            for name, value in overrides[index].items():
                parameters[name].data.copy_(value)
        hidden = [runner.forward_layer(layer, h, c) for c, h in enumerate(hidden)]
    mixer, lm_head = source.head(DEVICE)
    return torch.cat([mixer(h) @ lm_head.T for h in hidden]).float()


def _ids(sequences, length=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, TINY["vocab_size"], (sequences, length), generator=generator)
    ids[:, 20] = TINY["eos_token_id"]
    return ids


def _calibrate(directory, ids, out, corrections: CorrectionOptions):
    config, source = _source(directory, ids)
    runner = Qwen4ChunkRunner(config, ids, chunk_sequences=2, device=DEVICE)
    writer = TernaryCheckpointWriter(out, directory)
    options = FitOptions(planes=2, gptq=True, expert_batch=2, gptq_expert_batch=2)
    samplers = {}
    pending = dict(fits=[], tensors={}, records={})
    applied = {}

    def load_layer(index, device, *rest):
        layer = source.load_layer(index, device, *rest)
        if corrections.enabled:
            samplers[index] = InputSampler(
                layer,
                linears=[SHARED[0]],
                rows_per_call=256,
                max_rows=2048,
                expert_rows_per_call=256,
                max_expert_rows=2048,
            )
        return layer

    def on_layer(index, layer, statistics):
        references = snapshot_references(layer, statistics) if corrections.enabled else None
        fits = fit_layer(layer, statistics, options)
        if corrections.enabled:
            samples = samplers[index].take()
            if statistics.final:
                samplers.pop(index).remove()
            stage = correct_stage(layer, statistics, fits, references, samples, corrections)
            fits = stage.fits
            pending["tensors"].update(stage.tensors)
            pending["records"].update(stage.records)
        pending["fits"].extend(fits)
        if not statistics.final:
            return
        dense = dict(layer.state_dict())
        dense.update(pending["tensors"])
        writer.write_layer(index, pending["fits"], dense)
        for name, record in pending["records"].items():
            writer.layers[index][LANGUAGE_PREFIX + f"layers.{index}." + name].update(record)
        for item in pending["fits"]:
            module_name, _, parameter = item.name.rpartition(".")
            applied[(index, item.name)] = getattr(layer.get_submodule(module_name), parameter).detach().clone()
        pending.update(fits=[], tensors={}, records={})

    calibrator = LayerStreamedCalibrator(
        num_layers=config.num_hidden_layers,
        load_layer=load_layer,
        forward_layer=runner.forward_layer,
        on_layer=on_layer,
        device=DEVICE,
        storage="cpu",
        linear_filter=ternary_linear_filter,
        expert_filter=experts_filter,
        block=True,
        full=corrections.enabled,
        propagate="quantized",
        prefetch=False,
        stages=[MIXER_STAGE, MLP_STAGE],
    )
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    calibrator.run([runner.embed(embed, chunk) for chunk in range(runner.chunks)])
    writer.write_manifest({"extensions": ["lowrank-correction"]} if corrections.lowrank_rank else {})
    return config, applied


def test_corrections_stage_improves_every_tensor_and_round_trips(checkpoint, tmp_path):
    calibration = _ids(8, seed=1)
    held_out = _ids(4, seed=2)
    corrections = CorrectionOptions(
        scale_tune=True,
        tune=ScaleTuneOptions(steps=120, min_tokens=8),
        lowrank_rank=8,
        lowrank_expert_rank=4,
        expert_batch=2,
    )
    config, applied = _calibrate(checkpoint, calibration, tmp_path / "corrected", corrections)
    _, baseline_applied = _calibrate(checkpoint, calibration, tmp_path / "baseline", CorrectionOptions())

    manifest = json.loads((tmp_path / "corrected" / "tritium-ternary.json").read_text())
    tuned = lowrank = 0
    for index in range(config.num_hidden_layers):
        records = manifest["layers"][str(index)]
        for name, record in records.items():
            scale = record["scale_tune"]
            if "before" in scale and scale["before"] is not None:
                assert scale["after"] <= scale["before"] * (1 + 1e-6), (name, scale)
                tuned += scale["after"] < scale["before"]
            low = record["lowrank"]
            assert low["after"] < low["before"], (name, low)
            lowrank += 1
        stored = read_ternary_layer(tmp_path / "corrected", index)
        assert all(isinstance(value, LowRankCorrected) for value in stored.values())
        for name, value in dequantized_overrides(stored).items():
            # What the checkpoint reloads is exactly what calibration propagated through.
            assert torch.equal(value, applied[(index, name)]), name
        corrected = stored["linear_attn.in_proj_qkv.weight" if index == 0 else "self_attn.q_proj.weight"]
        assert corrected.u.dtype == torch.bfloat16 and corrected.u.shape[-1] == 8
    assert lowrank == 3 + 3 + 2 + 4 + 3 + 2  # DeltaNet + shared + experts, attention + shared + experts
    assert tuned >= 6, "scale tuning improved too few tensors"

    # Layer by layer the tensors improved; end to end the logits move toward bf16.
    _, source = _source(checkpoint, held_out)
    runner = Qwen4ChunkRunner(config, held_out, chunk_sequences=2, device=DEVICE)
    reference = _logits(config, source, runner)

    def error(applied_weights):
        overrides = {
            index: {name: value for (layer, name), value in applied_weights.items() if layer == index}
            for index in range(config.num_hidden_layers)
        }
        got = _logits(config, source, runner, overrides)
        return float((got - reference).pow(2).sum() / reference.pow(2).sum())

    baseline, corrected = error(baseline_applied), error(applied)
    assert corrected < baseline, (baseline, corrected)


def test_routed_scale_tuning_can_be_left_off(checkpoint, tmp_path):
    corrections = CorrectionOptions(
        scale_tune=True, tune=ScaleTuneOptions(steps=20, min_tokens=8), tune_experts=False, expert_batch=2
    )
    config, _ = _calibrate(checkpoint, _ids(4, seed=3), tmp_path / "mixers-only", corrections)
    manifest = json.loads((tmp_path / "mixers-only" / "tritium-ternary.json").read_text())
    for index in range(config.num_hidden_layers):
        records = manifest["layers"][str(index)]
        routed = [name for name in records if ".mlp.experts." in name]
        assert routed and not any("scale_tune" in records[name] for name in routed), records.keys()
        assert sum("scale_tune" in record for record in records.values()) >= 4  # mixers + shared expert


def test_sampler_keeps_bounded_evenly_spaced_rows():
    layer = torch.nn.Module()
    layer.proj = torch.nn.Linear(4, 2)
    sampler = InputSampler(layer, linears=["proj"], rows_per_call=3, max_rows=5)
    for call in range(3):
        layer.proj(torch.arange(40, dtype=torch.float32).reshape(10, 4) + 100 * call)
    rows = sampler.take().linears["proj"]
    assert rows.shape == (5, 4)
    # Three rows of the first call (0, 4, 9: linspace rounded half to even), then two of the second.
    assert rows[:, 0].tolist() == [0.0, 16.0, 36.0, 100.0, 136.0]
    assert sampler.take().linears == {}
    sampler.remove()
    layer.proj(torch.zeros(1, 4))
    assert sampler.take().linears == {}


def test_correction_tensors_are_named_beside_their_weight():
    assert LOWRANK_U_SUFFIX == ".lowrank_u" and LOWRANK_V_SUFFIX == ".lowrank_v"
