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
