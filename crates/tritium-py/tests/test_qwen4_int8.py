"""CPU tests of the Qwen4 8-bit side formats (``tritium.torch.qwen4_int8``) and their tools."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "crates" / "tritium-py" / "python" / "tritium" / "torch" / "qwen4_int8.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Loaded by path: the package ``__init__`` needs the compiled extension, this module does not.
int8 = _load("qwen4_int8_under_test", MODULE)


def test_ple_records_round_trip_within_half_a_step():
    generator = torch.Generator().manual_seed(1)
    rows = (torch.randn(64, 128, generator=generator) * torch.linspace(0.01, 3.0, 64)[:, None]).bfloat16().float()
    rows[5] = 0.0
    records = int8.ple_int8_quantize_rows(rows)
    assert records.dtype == torch.uint8 and records.shape == (64, 130)
    back = int8.ple_int8_dequantize_rows(records)
    scale = records[:, :2].contiguous().view(torch.float16).float()
    assert torch.all((back - rows).abs() <= scale * 0.5 + 1e-7)
    assert torch.equal(back[5], torch.zeros(128))
    # The record layout: little-endian f16 scale, then int8 codes, codes within +-127.
    codes = records[:, 2:].contiguous().view(torch.int8)
    assert int(codes.abs().max()) <= 127
    assert torch.equal(scale.squeeze(-1), (rows.abs().amax(-1) / 127).half().float())


def test_ple_converter_writes_a_readable_table(tmp_path):
    from safetensors.torch import save_file

    source = tmp_path / "source"
    source.mkdir()
    generator = torch.Generator().manual_seed(2)
    shards = [torch.randn(37, 128, generator=generator).bfloat16() for _ in range(3)]
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    weight_map = {}
    for index, shard in enumerate(shards):
        name = f"{prefix}.shard_{index}.weight"
        file = f"model-{index:05d}.safetensors"
        save_file({name: shard}, str(source / file))
        weight_map[name] = file
    (source / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "qwen4-ple-int8.py"), "--source", str(source), "--out", str(out),
         "--threads", "1", "--chunk-rows", "16", "--verify-rows", "10"],
        check=True,
        capture_output=True,
        timeout=300,
    )
    manifest = json.loads((out / int8.PLE_INT8_MANIFEST).read_text())
    assert manifest["format"] == int8.PLE_INT8_FORMAT
    assert manifest["rows"] == 111 and manifest["record_bytes"] == 130
    exact = torch.cat(shards).float()
    picks = [0, 36, 37, 74, 110]
    got = int8.read_ple_int8_rows(out, picks)
    assert torch.equal(got, int8.ple_int8_dequantize_rows(int8.ple_int8_quantize_rows(exact[picks])))
    stats = manifest["reconstruction_vs_bf16"]
    assert 0 < stats["global_relative_l2"] < 0.01
    assert sum(stats["row_relative_l2_histogram"]["counts"]) == 111
    with pytest.raises(IndexError):
        int8.read_ple_int8_rows(out, [111])


def _ptq_module():
    """``tritium.torch.qwen4_ptq``; without the compiled extension, through a namespace shim."""

    try:
        import tritium.torch.qwen4_ptq as module  # noqa: PLC0415
    except ImportError:
        import types

        root = ROOT / "crates" / "tritium-py" / "python" / "tritium"
        for name, path in (("tritium", root), ("tritium.torch", root / "torch")):
            shim = types.ModuleType(name)
            shim.__path__ = [str(path)]
            sys.modules[name] = shim
        import tritium.torch.qwen4_ptq as module  # noqa: PLC0415
    return module


def _ggml_q8_0_reference(weight):
    """The error study's ``q8_0_emulate`` (qwen4-error-floor.py), verbatim arithmetic."""

    x = weight.float().reshape(*weight.shape[:-1], -1, 32)
    d = x.abs().amax(-1, keepdim=True) / 127.0
    inverse = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(x * inverse).clamp(-127, 127)
    return (q * d.half().float()).reshape(weight.shape).to(weight.dtype)


def test_q8_0_matches_the_error_study_emulation():
    generator = torch.Generator().manual_seed(3)
    weight = (torch.randn(48, 256, generator=generator) * 0.02).bfloat16()
    weight[7, :32] = 0.0  # an all-zero block
    q, d = int8.q8_0_quantize(weight)
    assert q.dtype == torch.int8 and q.shape == (48, 256)
    assert d.dtype == torch.float16 and d.shape == (48, 8)
    assert torch.equal(int8.q8_0_dequantize(q, d, torch.bfloat16), _ggml_q8_0_reference(weight))
    assert torch.equal(q[7, :32], torch.zeros(32, dtype=torch.int8))
    experts = (torch.randn(5, 64, 96, generator=generator) * 0.02).bfloat16()
    q, d = int8.q8_0_quantize(experts)
    assert torch.equal(int8.q8_0_dequantize_chunked(q, d, torch.bfloat16, batch=2), _ggml_q8_0_reference(experts))
    with pytest.raises(ValueError):
        int8.q8_0_quantize(torch.zeros(4, 48))


def test_q8_mixer_exporter_rewrites_only_the_chosen_linears(tmp_path):
    from safetensors.torch import load_file, save_file

    ptq = _ptq_module()
    generator = torch.Generator().manual_seed(4)
    prefix = "model.language_model.layers.0."
    source = tmp_path / "source"
    source.mkdir()
    bf16 = {
        prefix + "linear_attn.in_proj_z.weight": (torch.randn(64, 256, generator=generator) * 0.05).bfloat16(),
        prefix + "mlp.shared_expert.down_proj.weight": (torch.randn(256, 128, generator=generator) * 0.05).bfloat16(),
    }
    save_file(bf16, str(source / "model-00001.safetensors"))
    (source / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={name: "model-00001.safetensors" for name in bf16}))
    )
    ternary = tmp_path / "ternary"
    ternary.mkdir()
    layer = {}
    entries = {}
    for name, value in bf16.items():
        trits = torch.randint(-1, 2, (2, *value.shape), generator=generator, dtype=torch.int8)
        layer[name + ".trits_d2"] = ptq.pack_trits_d2(trits)
        layer[name + ".scales"] = torch.full((2, value.shape[0], value.shape[1] // 128), 0.01, dtype=torch.float16)
        entries[name] = dict(shape=list(value.shape), planes=2, trit_bytes=layer[name + ".trits_d2"].numel(), scale_bytes=1)
    experts = ptq.pack_trits_d2(torch.randint(-1, 2, (2, 3, 32, 256), generator=generator, dtype=torch.int8))
    layer[prefix + "mlp.experts.gate_up_proj.trits_d2"] = experts
    layer[prefix + "mlp.experts.gate_up_proj.scales"] = torch.ones(2, 3, 32, 2, dtype=torch.float16)
    layer[prefix + "mlp.gate.weight"] = torch.randn(3, 256, generator=generator).bfloat16()
    save_file(layer, str(ternary / "layer-00.safetensors"))
    save_file({"lm_head.weight": torch.zeros(2, 2).bfloat16()}, str(ternary / "preserved.safetensors"))
    manifest = dict(
        format=ptq.CHECKPOINT_FORMAT,
        source=str(source),
        group_size=128,
        scale_dtype="float16",
        planes=2,
        ternary_linears=list(ptq.TERNARY_LINEARS),
        layers={"0": entries},
        layers_written=1,
    )
    (ternary / "tritium-ternary.json").write_text(json.dumps(manifest))
    out = tmp_path / "q8"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "qwen4-q8-mixers.py"), "--ternary", str(ternary), "--source", str(source),
         "--out", str(out), "--threads", "1"],
        check=True,
        capture_output=True,
        timeout=300,
    )
    written = load_file(str(out / "layer-00.safetensors"))
    for name, value in bf16.items():
        assert name + ".trits_d2" not in written and name + ".scales" not in written
        q, d = int8.q8_0_quantize(value)
        assert torch.equal(written[name + int8.Q8_0_SUFFIX], q)
        assert torch.equal(written[name + int8.Q8_0_SCALES_SUFFIX], d)
    for name in (prefix + "mlp.experts.gate_up_proj.trits_d2", prefix + "mlp.gate.weight"):
        assert torch.equal(written[name], layer[name])
    assert (out / "preserved.safetensors").stat().st_ino == (ternary / "preserved.safetensors").stat().st_ino
    new_manifest = json.loads((out / "tritium-ternary.json").read_text())
    assert new_manifest["extensions"] == ["q8_0-linears"]
    assert "linear_attn.in_proj_z" in new_manifest["q8_0_linears"]
    assert "linear_attn.in_proj_z" not in new_manifest["ternary_linears"]
    record = new_manifest["layers"]["0"][prefix + "linear_attn.in_proj_z.weight"]
    assert record["format"] == "q8_0" and record["relative_error"] < 0.01 < record["replaced_relative_error"]
    # The Python reader hands the Q8_0 linears to dequantized_overrides like ternary ones.
    read = ptq.read_ternary_layer(out, 0)
    assert isinstance(read["linear_attn.in_proj_z.weight"], ptq.Q8Linear)
    dense = ptq.dequantized_overrides(read)
    assert torch.equal(dense["linear_attn.in_proj_z.weight"], _ggml_q8_0_reference(bf16[prefix + "linear_attn.in_proj_z.weight"]))
    assert dense["mlp.experts.gate_up_proj"].shape == (3, 32, 256)
    # Refuses to convert twice.
    again = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "qwen4-q8-mixers.py"), "--ternary", str(out), "--source", str(source),
         "--out", str(tmp_path / "again")],
        capture_output=True,
        timeout=300,
    )
    assert again.returncode != 0
