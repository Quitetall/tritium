"""Exercise the standalone converter with real safetensors, including interrupted writes."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")
ROOT = Path(__file__).resolve().parents[3]


def test_two_plane_table_roundtrip_and_resume(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "out"
    weight_map = {}
    expected = []
    for i in range(2):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        weight_map[name] = f"part-{i}.safetensors"
        row = torch.tensor([0., 1., -1., 2., 3., -3., -2., 4.] * 16, dtype=torch.bfloat16)
        data = torch.stack((row, -row, row / 2)) * (i + 1)
        expected.append(data)
        safetensors.save_file({name: data}, source / weight_map[name])
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    cmd = [sys.executable, str(ROOT / "scripts/qwen4-ple-t2.py"), "--source", str(source),
           "--out", str(out), "--device", "cpu", "--batch", "2"]
    subprocess.run(cmd, check=True, timeout=90)
    path = out / "ple-t2.safetensors"
    packed = safetensors.load_file(path)["ple_t2_rows"]
    assert packed.shape == (6, 68)
    digits = torch.stack([(packed[:, :64] >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1)
    assert (digits < 3).all()
    scales = packed[:, 64:].contiguous().view(torch.float16).float()
    reconstructed = ((digits.reshape(6, 2, 128).float() - 1) * scales[:, :, None]).sum(1)
    torch.testing.assert_close(reconstructed, torch.cat(expected).float(), rtol=0, atol=0)
    original = path.read_bytes()
    assert subprocess.run(cmd, capture_output=True, timeout=90).returncode != 0
    assert path.read_bytes() == original
    # Leave one complete shard followed by an interrupted record.
    progress = out / "progress.json"
    state = json.loads(progress.read_text())
    state["parts"].pop()
    progress.write_text(json.dumps(state))
    partial = path.with_suffix(".safetensors.partial")
    path.rename(partial)
    partial.write_bytes(original[:-3 * 68 + 5])
    subprocess.run(cmd, check=True, timeout=90)
    assert path.read_bytes() == original
