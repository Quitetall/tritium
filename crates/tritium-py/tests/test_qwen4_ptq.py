"""Qwen4 layer-streamed PTQ adapter on a tiny synthetic checkpoint (no real weights)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

if not torch.cuda.is_available():  # pragma: no cover - hardware dependent
    pytest.skip("Qwen4 PTQ tests require CUDA", allow_module_level=True)

from safetensors.torch import save_file  # noqa: E402

from tritium.torch.layer_streamed_calibration import LayerStreamedCalibrator  # noqa: E402
from tritium.torch.qwen4_ptq import (  # noqa: E402
    LANGUAGE_PREFIX,
    Qwen4ChunkRunner,
    Qwen4LayerSource,
    SafetensorsCheckpoint,
    TernaryCheckpointWriter,
    MIXER_STAGE,
    MLP_STAGE,
    FitOptions,
    dequantized_overrides,
    experts_filter,
    fit_layer,
    gather_ngram_rows,
    load_text_config,
    ngram_row_ids,
    pack_trits_d2,
    read_ternary_layer,
    ternary_linear_filter,
    unpack_trits_d2,
)

DEVICE = torch.device("cuda")
SHARDS = 4
TINY = dict(
    vocab_size=512,
    hidden_size=128,
    num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    hc_count=4,
    hc_lowrank=16,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=1000,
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


def _randomize(model: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    for name, parameter in model.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            continue
        scale = 0.02 if parameter.ndim > 1 else 0.1
        parameter.data = (torch.randn(parameter.shape, generator=generator) * scale).to(parameter.dtype)
    for name, parameter in model.named_parameters():
        if "experts" in name or name.endswith("embed_tokens.weight") or "ngram" in name:
            parameter.data *= 25.0


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A tiny reference ``Qwen4MoeForCausalLM`` saved under the real checkpoint's names."""

    directory = tmp_path_factory.mktemp("qwen4")
    config = modeling.Qwen4MoeTextConfig(**TINY)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = modeling.Qwen4MoeForCausalLM(config).to(torch.bfloat16).eval()
    _randomize(model)
    tensors = {}
    for name, value in model.state_dict().items():
        if name == "lm_head.weight":
            tensors[name] = value.clone()
            continue
        assert name.startswith("model.")
        full = LANGUAGE_PREFIX + name[len("model.") :]
        if full.endswith("ngram_embedding.weight"):
            stem = full[: -len("weight")]
            for index, shard in enumerate(value.chunk(SHARDS, dim=0)):
                tensors[f"{stem}shard_{index}.weight"] = shard.clone()
        else:
            tensors[full] = value.clone()
    # Two files with a split index, like the real checkpoint.
    names = sorted(tensors)
    halves = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    weight_map = {}
    for file_name, members in halves.items():
        save_file({name: tensors[name].contiguous() for name in members}, str(directory / file_name))
        weight_map.update({name: file_name for name in members})
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    (directory / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", text_config=TINY)))
    return directory, model


def _input_ids(sequences=4, length=64):
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, TINY["vocab_size"], (sequences, length), generator=generator)
    ids[:, 20] = TINY["eos_token_id"]  # n-gram contexts restart after EOS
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
    return config, ckpt, source


@torch.no_grad()
def _streamed_logits(config, source, runner, overrides=None):
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    hidden = [runner.embed(embed, chunk) for chunk in range(runner.chunks)]
    for index in range(config.num_hidden_layers):
        layer = source.load_layer(index, DEVICE)
        if overrides is not None and index in overrides:
            parameters = dict(layer.named_parameters())
            for name, value in overrides[index].items():
                parameters[name].data.copy_(value.to(DEVICE))
        hidden = [runner.forward_layer(layer, h, c) for c, h in enumerate(hidden)]
    mixer, lm_head = source.head(DEVICE)
    return torch.cat([mixer(h) @ lm_head.T for h in hidden]).float()


def test_d2_packing_round_trips_and_matches_the_rust_layout():
    trits = torch.tensor([[-1, 0, 1, 0, 1, 1, -1, -1]], dtype=torch.int8)
    packed = pack_trits_d2(trits)
    # code = trit + 1, least-significant slot first: (0,1,2,1) -> 0b01_10_01_00
    assert packed.tolist() == [[0b01100100, 0b00001010]]
    assert torch.equal(unpack_trits_d2(packed), trits)
    random = torch.randint(-1, 2, (3, 5, 256), dtype=torch.int8)
    assert torch.equal(unpack_trits_d2(pack_trits_d2(random)), random)


def test_streamed_forward_matches_reference_model(checkpoint):
    directory, model = checkpoint
    ids = _input_ids()
    # In fp32: a random tiny bf16 model is chaotic (the reference itself moves
    # ~10% between batch sizes in bf16), so bf16 cannot test equivalence.
    config, _, source = _source(directory, ids, dtype=torch.float32)
    runner = Qwen4ChunkRunner(config, ids, chunk_sequences=2, device=DEVICE)
    streamed = _streamed_logits(config, source, runner)
    reference_model = modeling.Qwen4MoeForCausalLM(model.config).float()
    reference_model.load_state_dict(model.state_dict())
    with torch.no_grad():
        reference = reference_model.to(DEVICE).eval()(input_ids=ids.to(DEVICE)).logits.float()
    del reference_model
    error = (streamed - reference).norm() / reference.norm()
    assert error < 1e-4, float(error)


def test_compact_ngram_rows_reproduce_the_full_table(checkpoint):
    directory, model = checkpoint
    ids = _input_ids()
    config, _, source = _source(directory, ids)
    ple_layer = next(i for i in range(config.num_hidden_layers) if source.empty_layer(i).ple is not None)
    assert ple_layer == 1  # ple_layer_ids are 1-based decoder positions
    full = model.model.layers[ple_layer].ple.ple_embedding
    compact = source.ngram_rows[ple_layer]
    with torch.no_grad():
        expected = full(ids, None)
        rows = ngram_row_ids(full, ids)
        got = compact(rows).flatten(-2)
    assert torch.equal(got.cpu(), expected)


@pytest.mark.parametrize(
    "planes, gptq, staged", [(1, False, False), (2, True, True), (3, True, True)]
)
def test_layer_streamed_ptq_writes_a_loadable_ternary_checkpoint(checkpoint, tmp_path, planes, gptq, staged):
    directory, _ = checkpoint
    ids = _input_ids(sequences=6)
    config, ckpt, source = _source(directory, ids)
    runner = Qwen4ChunkRunner(config, ids, chunk_sequences=2, device=DEVICE)
    writer = TernaryCheckpointWriter(tmp_path / "ternary", directory)
    seen = {}
    applied = {}
    pending = []
    stage_names = {}
    options = FitOptions(planes=planes, gptq=gptq, expert_batch=3, gptq_expert_batch=3)

    def on_layer(index, layer, statistics):
        fits = fit_layer(layer, statistics, options)
        stage_names[(index, statistics.stage)] = sorted(item.name for item in fits)
        for item in fits:
            assert item.fit.trits.shape[0] == planes
            if gptq and item.block_relative_error is not None:
                assert item.gptq_win is not None
        pending.extend(fits)
        if statistics.experts:
            seen[index] = statistics
        if not statistics.final:
            return
        fits = list(pending)
        pending.clear()
        writer.write_layer(index, fits, layer.state_dict())
        # The resident layer now computes with the dequantized ternary weights.
        for item in fits:
            module_name, _, parameter = item.name.rpartition(".")
            weight = getattr(layer.get_submodule(module_name), parameter)
            assert torch.equal(weight, item.fit.dequantize(torch.float32).to(weight.dtype))
            applied[(index, item.name)] = weight.detach().cpu().clone()

    calibrator = LayerStreamedCalibrator(
        num_layers=config.num_hidden_layers,
        load_layer=source.load_layer,
        forward_layer=runner.forward_layer,
        on_layer=on_layer,
        device=DEVICE,
        storage="pinned",
        linear_filter=ternary_linear_filter,
        expert_filter=experts_filter,
        block=gptq,
        propagate="quantized",
        stages=[MIXER_STAGE, MLP_STAGE] if staged else None,
    )
    embed = source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", DEVICE)
    calibrator.run([runner.embed(embed, chunk) for chunk in range(runner.chunks)])
    writer.write_manifest({})

    linear_names = [
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
    ]
    attention_names = [f"self_attn.{p}_proj.weight" for p in "qkvo"]
    shared = [f"mlp.shared_expert.{p}_proj.weight" for p in ("gate", "up", "down")]
    experts = ["mlp.experts.down_proj", "mlp.experts.gate_up_proj"]
    assert sorted(seen) == list(range(config.num_hidden_layers))
    for index, statistics in seen.items():
        mixer = linear_names if config.layer_types[index] == "linear_attention" else attention_names
        if staged:
            assert stage_names[(index, 0)] == sorted(mixer)
            assert stage_names[(index, 1)] == sorted(shared + experts)
        else:
            assert stage_names[(index, 0)] == sorted(mixer + shared + experts)
        counts = statistics.experts["mlp.experts"].gate_up.counts
        assert int(counts.sum()) == ids.numel() * config.num_experts_per_tok

    manifest = json.loads((tmp_path / "ternary" / "tritium-ternary.json").read_text())
    assert sorted(manifest["layers"]) == ["0", "1", "2", "3"]
    overrides = {}
    for index in range(config.num_hidden_layers):
        stored = read_ternary_layer(tmp_path / "ternary", index)
        for name, (trits, scales) in stored.items():
            assert trits.dtype == torch.int8 and scales.dtype == torch.float16
            assert trits.shape[0] == scales.shape[0] == planes
            assert scales.shape[-1] * 128 == trits.shape[-1]
            assert set(torch.unique(trits).tolist()) <= {-1, 0, 1}
        overrides[index] = dequantized_overrides(stored)
        for name, value in overrides[index].items():
            # What the checkpoint reloads is exactly what calibration propagated through.
            assert torch.equal(value, applied[(index, name)])
        # Non-ternary tensors keep their exact bf16 value and HF name.
        from safetensors.torch import load_file

        layer_file = load_file(str(tmp_path / "ternary" / f"layer-{index:02d}.safetensors"))
        prefix = LANGUAGE_PREFIX + f"layers.{index}."
        router = ckpt.load([prefix + "mlp.gate.weight"])[prefix + "mlp.gate.weight"]
        assert torch.equal(layer_file[prefix + "mlp.gate.weight"], router)
        assert prefix + "mlp.experts.gate_up_proj" not in layer_file
        assert prefix + "mlp.experts.gate_up_proj.trits_d2" in layer_file

    # The reloaded ternary model runs. (A random tiny model is too chaotic for a
    # meaningful logit-error bound; quality is measured on the real model.)
    evaluation = Qwen4ChunkRunner(config, _input_ids(), chunk_sequences=2, device=DEVICE)
    _, _, eval_source = _source(directory, _input_ids())
    reference = _streamed_logits(config, eval_source, evaluation)
    ternary = _streamed_logits(config, eval_source, evaluation, overrides)
    assert torch.isfinite(ternary).all()
    assert not torch.equal(ternary, reference)
