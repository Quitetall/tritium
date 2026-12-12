"""The scale-tuning / low-rank correction stage of the Qwen4 layer-streamed PTQ, end to
end on CPU: a tiny synthetic ``Qwen4MoeForCausalLM`` (no real weights) calibrated with and
without the corrections; the written checkpoint reads back as what calibration propagated
through, every per-tensor record improves, and the corrected model's logits are closer to
the bf16 model's."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_ROOT = Path(__file__).resolve().parents[1] / "python" / "tritium"
_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "qwen4-ptq.py"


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

from safetensors.torch import save_file  # noqa: E402

from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator  # noqa: E402
from tritium.torch.qwen4_corrections import (  # noqa: E402
    LOWRANK_EXTENSION,
    LOWRANK_MAX_EXPERT_RANK,
    LOWRANK_MAX_RANK,
    LOWRANK_U_SUFFIX,
    LOWRANK_V_SUFFIX,
    SHARED,
    CorrectionOptions,
    InputSampler,
    correct_stage,
    declare_extensions,
    snapshot_references,
)
from tritium.torch.qwen4_ptq import (  # noqa: E402
    EXPERT_EXTRA_PLANES_EXTENSION,
    EXTRA_PLANE_SLOTS,
    EXTRA_PLANE_SUFFIX,
    LANGUAGE_PREFIX,
    MIXER_STAGE,
    MLP_STAGE,
    FitOptions,
    LowRankCorrected,
    Qwen4ChunkRunner,
    ExpertExtraPlanes,
    MultiPlaneFit,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    TensorFit,
    TernaryCheckpointWriter,
    dequantized_overrides,
    expert_extra_planes_manifest,
    experts_filter,
    extra_plane_slots,
    fit_layer,
    fit_layer_expert_extra_planes,
    gather_ngram_rows,
    load_text_config,
    ngram_row_ids,
    read_ternary_layer,
    ternary_linear_filter,
)
from tritium.torch.gpu_ternary_fit import dequantize_planes as dequantize_planes_f32  # noqa: E402
from tritium.torch.ternary_corrections import ScaleTuneOptions  # noqa: E402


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


@functools.lru_cache(maxsize=None)
def _script():
    """``scripts/qwen4-ptq.py`` loaded by path (its ``calibrate`` needs CUDA; its manifest
    and oracle helpers do not)."""

    spec = importlib.util.spec_from_file_location("qwen4_ptq_script_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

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


def _calibrate(directory, ids, out, corrections: CorrectionOptions, extra_experts=None):
    """Calibrate as ``scripts/qwen4-ptq.py calibrate`` does; ``extra_experts`` (routed experts
    given one extra plane in every layer) as its ``--extra-plane-experts``."""

    config, source = _source(directory, ids)
    runner = Qwen4ChunkRunner(config, ids, chunk_sequences=2, device=DEVICE)
    writer = TernaryCheckpointWriter(out, directory)
    options = FitOptions(planes=2, gptq=True, expert_batch=2, gptq_expert_batch=2)
    samplers = {}
    pending = dict(fits=[], tensors={}, records={}, slots=None)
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
        if extra_experts:
            fits, slots = fit_layer_expert_extra_planes(layer, statistics, options, extra_experts, 1)
            if slots is not None:
                pending["slots"] = slots
        else:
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
        if pending["slots"] is not None:
            dense[EXTRA_PLANE_SLOTS] = pending["slots"]
        writer.write_layer(index, pending["fits"], dense)
        for name, record in pending["records"].items():
            writer.layers[index].setdefault(LANGUAGE_PREFIX + f"layers.{index}." + name, {}).update(record)
        for item in pending["fits"]:
            if item.name.endswith(EXTRA_PLANE_SUFFIX):  # part of its stack's weight
                continue
            module_name, _, parameter = item.name.rpartition(".")
            applied[(index, item.name)] = getattr(layer.get_submodule(module_name), parameter).detach().clone()
        pending.update(fits=[], tensors={}, records={}, slots=None)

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
    # The script's manifest path: its correction entries, the extension merged in.
    script = _script()
    extension = (
        expert_extra_planes_manifest(1, [extra_experts] * config.num_hidden_layers) if extra_experts else {}
    )
    script.write_manifest_with_extensions(
        writer, corrections.extensions, dict(**extension, **script.correction_manifest(None, corrections))
    )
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
    assert manifest["extensions"] == [LOWRANK_EXTENSION]
    assert manifest["lowrank_correction"]["rank"] == 8 and manifest["scale_tune"]["order"]
    baseline_manifest = json.loads((tmp_path / "baseline" / "tritium-ternary.json").read_text())
    assert "extensions" not in baseline_manifest and "lowrank_correction" not in baseline_manifest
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


def test_ranks_the_readers_refuse_are_refused_before_calibrating():
    CorrectionOptions(lowrank_rank=LOWRANK_MAX_RANK, lowrank_expert_rank=LOWRANK_MAX_EXPERT_RANK)
    for bad in (dict(lowrank_rank=LOWRANK_MAX_RANK + 1), dict(lowrank_expert_rank=LOWRANK_MAX_EXPERT_RANK + 1),
                dict(lowrank_rank=-1)):
        with pytest.raises(ValueError):
            CorrectionOptions(**bad)
    parse = _script().rank_argument(LOWRANK_MAX_RANK)
    assert parse("0") == 0 and parse(str(LOWRANK_MAX_RANK)) == LOWRANK_MAX_RANK
    with pytest.raises(argparse.ArgumentTypeError):
        parse(str(LOWRANK_MAX_RANK + 1))


def test_manifest_entries_and_extension_merge():
    script = _script()
    off = CorrectionOptions()
    tune = CorrectionOptions(scale_tune=True)
    lowrank = CorrectionOptions(lowrank_rank=32)
    both = CorrectionOptions(scale_tune=True, lowrank_rank=32, lowrank_expert_rank=4, tune_experts=False)
    assert script.correction_manifest(None, off) == {} and off.extensions == []
    assert set(script.correction_manifest(None, tune)) == {"scale_tune"} and tune.extensions == []
    assert "order" not in script.correction_manifest(None, tune)["scale_tune"]
    assert set(script.correction_manifest(None, lowrank)) == {"lowrank_correction"}
    entries = script.correction_manifest(None, both)
    assert entries["scale_tune"]["order"] and entries["scale_tune"]["tune_experts"] is False
    assert (entries["lowrank_correction"]["rank"], entries["lowrank_correction"]["expert_rank"]) == (32, 4)
    assert both.extensions == [LOWRANK_EXTENSION]
    # The extension is never a keyword of the manifest dict(...), so another feature's
    # `**{"extensions": [...]}` beside the correction entries does not collide; it is merged.
    other = {"extensions": ["expert-extra-planes"]}
    for options in (off, tune, lowrank, both):
        extra = dict(**other, layers_written=40, **script.correction_manifest(None, options))
        written = {}
        writer = types.SimpleNamespace(write_manifest=written.update)
        script.write_manifest_with_extensions(writer, options.extensions, extra)
        assert written["extensions"] == ["expert-extra-planes"] + options.extensions
    assert declare_extensions({}, []) == {}
    assert declare_extensions({"extensions": ["a"]}, ["a", "b"]) == {"extensions": ["a", "b"]}


def test_routed_samples_only_for_routed_tuning():
    assert CorrectionOptions(scale_tune=True).samples_routed
    assert not CorrectionOptions(scale_tune=True, tune_experts=False).samples_routed
    assert not CorrectionOptions(lowrank_rank=8, lowrank_expert_rank=4).samples_routed


def test_oracle_checksums_cover_w_hat_and_the_factors_separately():
    script = _script()
    generator = torch.Generator().manual_seed(5)
    w_hat = torch.randn(4, 6, generator=generator)
    u = torch.randn(4, 2, generator=generator).bfloat16().float()
    v = torch.randn(2, 6, generator=generator).bfloat16().float()
    experts = torch.randn(3, 4, 6, generator=generator)
    state = {
        "proj.weight": w_hat.clone(),
        "proj.weight" + LOWRANK_U_SUFFIX: u,
        "proj.weight" + LOWRANK_V_SUFFIX: v,
        "mlp.experts.down_proj": experts.clone(),
        "mlp.experts.down_proj" + LOWRANK_U_SUFFIX: torch.ones(3, 4, 1),
        "mlp.experts.down_proj" + LOWRANK_V_SUFFIX: torch.ones(3, 1, 6),
        "plain.weight": w_hat.clone(),
    }
    corrected = script.oracle_checksums(state, "proj.weight")
    # W_hat's checksum, as the Rust oracle test dequantizes it, and the factors beside it.
    assert {k: corrected[k] for k in ("shape", "sum", "sum_squares", "first8")} == script.tensor_checksum(w_hat)
    assert corrected["lowrank"] == dict(rank=2, u=script.tensor_checksum(u), v=script.tensor_checksum(v))
    assert "lowrank" not in script.oracle_checksums(state, "plain.weight")
    assert script.oracle_checksums(state, "mlp.experts.down_proj")["lowrank"]["u"]["shape"] == [3, 4, 1]
    script.fold_lowrank_corrections(state)
    assert set(state) == {"proj.weight", "mlp.experts.down_proj", "plain.weight"}
    assert torch.allclose(state["proj.weight"], w_hat + u @ v)
    assert torch.equal(state["mlp.experts.down_proj"], experts + 1.0)


def test_expert_extra_planes_compose_with_mixer_and_shared_corrections(checkpoint, tmp_path):
    """``--extra-plane-experts`` with ``--scale-tune --no-expert-scale-tune --lowrank-rank``:
    the routed experts keep their joint ``P + X``-plane fit and no correction, every other
    linear is tuned and corrected; both extensions are declared and the checkpoint reloads
    as exactly what calibration propagated through."""

    hot = [1, 3]
    corrections = CorrectionOptions(
        scale_tune=True,
        tune=ScaleTuneOptions(steps=20, min_tokens=8),
        lowrank_rank=8,
        tune_experts=False,
        expert_batch=2,
    )
    _script().check_calibration_combination(corrections, [hot, hot])
    out = tmp_path / "extra-planes-corrected"
    config, applied = _calibrate(checkpoint, _ids(4, seed=4), out, corrections, extra_experts=hot)
    manifest = json.loads((out / "tritium-ternary.json").read_text())
    assert manifest["extensions"] == [EXPERT_EXTRA_PLANES_EXTENSION, LOWRANK_EXTENSION]
    assert manifest["expert_extra_planes"]["experts_by_layer"] == [hot, hot]
    assert manifest["lowrank_correction"]["rank"] == 8
    for index in range(config.num_hidden_layers):
        stored = read_ternary_layer(out, index)
        for name, value in stored.items():
            if name.startswith("mlp.experts."):
                assert isinstance(value, ExpertExtraPlanes) and value.experts() == hot, name
            else:
                assert isinstance(value, LowRankCorrected), name
        for name, value in dequantized_overrides(stored).items():
            assert torch.equal(value, applied[(index, name)]), name


def test_extra_planes_fold_before_a_lowrank_correction(tmp_path):
    """The reader's order on a stack with both: ``W = (stack planes, then the slot's planes) + U V``,
    as the Rust reader and the resident executor compute it; a correction the manifest does not
    declare is refused."""

    generator = torch.Generator().manual_seed(11)
    experts, rows, cols, rank = 3, 8, 128, 2
    trits = torch.randint(-1, 2, (2, experts, rows, cols), generator=generator, dtype=torch.int8)
    scales = (torch.rand(2, experts, rows, 1, generator=generator) * 0.1 + 0.01).half()
    extra_trits = torch.randint(-1, 2, (1, 1, rows, cols), generator=generator, dtype=torch.int8)
    extra_scales = (torch.rand(1, 1, rows, 1, generator=generator) * 0.1 + 0.01).half()
    u = torch.randn(experts, rows, rank, generator=generator).bfloat16()
    v = torch.randn(experts, rank, cols, generator=generator).bfloat16()
    name = "mlp.experts.down_proj"
    writer = TernaryCheckpointWriter(tmp_path, tmp_path / "source")
    fits = [
        TensorFit(name, MultiPlaneFit(trits, scales, torch.zeros(experts), torch.zeros(experts, rows, 1)), 0.1),
        TensorFit(
            "mlp.experts.gate_up_proj",
            MultiPlaneFit(trits.clone(), scales.clone(), torch.zeros(experts), torch.zeros(experts, rows, 1)),
            0.1,
        ),
    ]
    for stack in ("mlp.experts.gate_up_proj", name):
        fits.append(
            TensorFit(
                stack + EXTRA_PLANE_SUFFIX,
                MultiPlaneFit(extra_trits.clone(), extra_scales.clone(), torch.zeros(1), torch.zeros(1, rows, 1)),
                0.05,
            )
        )
    dense = {
        EXTRA_PLANE_SLOTS: extra_plane_slots(experts, [2]),
        name + LOWRANK_U_SUFFIX: u,
        name + LOWRANK_V_SUFFIX: v,
    }
    writer.write_layer(0, fits, dense)
    script = _script()
    extension = expert_extra_planes_manifest(1, [[2]])
    script.write_manifest_with_extensions(writer, [LOWRANK_EXTENSION], dict(planes=2, **extension))

    stored = read_ternary_layer(tmp_path, 0)
    corrected = stored[name]
    assert isinstance(corrected, LowRankCorrected) and isinstance(corrected.base, ExpertExtraPlanes)
    assert isinstance(stored["mlp.experts.gate_up_proj"], ExpertExtraPlanes)
    got = dequantized_overrides(stored, torch.float32)[name]
    w_hat = corrected.base.dequantize()
    assert not torch.equal(w_hat[2], dequantize_planes_f32(trits[:, 2], scales[:, 2]))
    assert torch.equal(got, w_hat + u.float() @ v.float())

    # The same layer under a manifest without lowrank-correction is refused.
    path = tmp_path / "tritium-ternary.json"
    manifest = json.loads(path.read_text())
    manifest["extensions"] = [EXPERT_EXTRA_PLANES_EXTENSION]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="lowrank-correction"):
        read_ternary_layer(tmp_path, 0)


def test_routed_corrections_with_extra_planes_are_refused():
    """Routed-expert corrections would tune or correct a stack's ``P`` planes alone, dropping
    the extra planes: refused by ``calibrate`` before calibrating and by the stage itself."""

    script = _script()
    hot = [[1], []]
    allowed = (
        CorrectionOptions(scale_tune=True, tune_experts=False, lowrank_rank=8),
        CorrectionOptions(lowrank_rank=8),
        CorrectionOptions(),
    )
    for options in allowed:
        assert not options.corrects_routed
        script.check_calibration_combination(options, hot)
    refused = (
        CorrectionOptions(scale_tune=True),
        CorrectionOptions(lowrank_expert_rank=4),
        CorrectionOptions(scale_tune=True, tune_experts=False, lowrank_expert_rank=4),
    )
    extra = [types.SimpleNamespace(name="mlp.experts.gate_up_proj" + EXTRA_PLANE_SUFFIX)]
    for options in refused:
        assert options.corrects_routed
        script.check_calibration_combination(options, [[], []])  # no extra planes: fine
        with pytest.raises(SystemExit, match="extra-plane-experts"):
            script.check_calibration_combination(options, hot)
        with pytest.raises(ValueError, match="extra planes"):
            correct_stage(torch.nn.Module(), None, extra, {}, None, options)


def test_rotation_with_corrections_or_extra_planes_is_refused_in_calibrate():
    """``--rotate`` composes in the format and the readers but not yet in ``calibrate``:
    the corrections would fit ``W R^T`` against the unrotated weights (and drop the
    rotation record of a tuned fit), and the joint extra-plane fit has no rotated form."""

    from tritium.torch.qwen4_rotation import RotatedTensorFit, RotationPlan

    script = _script()
    plan = RotationPlan(seed=1)
    script.check_calibration_combination(CorrectionOptions(), [[], []], plan)
    script.check_calibration_combination(CorrectionOptions(lowrank_rank=8), [[], []], None)
    for options, extra in (
        (CorrectionOptions(lowrank_rank=8), [[], []]),
        (CorrectionOptions(scale_tune=True, tune_experts=False), [[], []]),
        (CorrectionOptions(lowrank_expert_rank=4), [[], []]),
        (CorrectionOptions(), [[1], []]),
    ):
        with pytest.raises(SystemExit, match="--rotate"):
            script.check_calibration_combination(options, extra, plan)
    rotated = [
        RotatedTensorFit(
            "linear_attn.in_proj_qkv.weight",
            MultiPlaneFit(torch.zeros(1, 2, 128), torch.ones(1, 2, 1), torch.zeros(2), torch.zeros(2, 1)),
            0.1,
            rotation=plan.rotation(0, "linear_attn.in_proj_qkv", 128),
        )
    ]
    assert rotated[0].rotation is not None
    with pytest.raises(ValueError, match="rotated"):
        correct_stage(torch.nn.Module(), None, rotated, {}, None, CorrectionOptions(lowrank_rank=8))
