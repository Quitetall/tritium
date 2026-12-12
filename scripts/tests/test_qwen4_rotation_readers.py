"""CPU tests: the task bench (``mmlu``) and the expert-usage collection read
``hadamard-rotation`` checkpoints in the input basis (``qwen4_rotation.dequantized_layer``).

Layer 0's ``linear_attn.out_proj`` of a tiny random Qwen4 is stored as two rotated planes,
and the bf16 model's weight is set to exactly their fold ``Q(W R^T) R``. A reader that
folds the rotation reproduces the bf16 reference bit for bit; the same planes without the
rotation record (read as ``W``) do not.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

try:  # not ``pytest.importorskip``: unittest discovery (compatibility-matrix) imports this without torch
    import safetensors  # noqa: F401
    import torch
except ImportError:
    torch = None

pytestmark = pytest.mark.skipif(torch is None, reason="needs torch and safetensors")

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
for _path in (SCRIPTS, TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import qwen4_bench as qb  # noqa: E402
from test_qwen4_task_bench import CLI as TASK_BENCH  # noqa: E402
from test_qwen4_task_bench import tiny_qwen4  # noqa: E402

NAME = "linear_attn.out_proj.weight"


def _expert_usage():
    spec = importlib.util.spec_from_file_location("qwen4_expert_usage_rotation_test", SCRIPTS / "qwen4-expert-usage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rotated_layer0(tmp_path: Path, model: Path, layers: int) -> dict:
    """``{"rot": dir, "misread": dir}``: the same planes with and without the rotation record.

    Every layer has a file (a whole checkpoint); only layer 0 stores a ternary tensor.
    """

    qb.use_pure_python_tritium()
    from safetensors.torch import load_file, save_file
    from tritium.torch import qwen4_rotation as qr
    from tritium.torch.qwen4_ptq import CHECKPOINT_FORMAT, LAYER_PREFIX, pack_trits_d2

    full = LAYER_PREFIX.format(0) + NAME
    tensors = load_file(str(model / "model.safetensors"))
    rows, cols = tensors[full].shape
    generator = torch.Generator().manual_seed(3)
    trits = torch.randint(-1, 2, (2, rows, cols), generator=generator, dtype=torch.int8)
    scales = torch.tensor([0.08, 0.03]).half()[:, None, None].expand(2, rows, 1).contiguous()
    rotation = qr.HadamardRotation(width=cols, block=cols, seed=11)
    dirs = {}
    for label in ("rot", "misread"):
        directory = tmp_path / label
        directory.mkdir()
        save_file(
            {full + ".trits_d2": pack_trits_d2(trits), full + ".scales": scales},
            str(directory / "layer-00.safetensors"),
        )
        for index in range(1, layers):
            save_file({}, str(directory / f"layer-{index:02d}.safetensors"))
        entry = dict(shape=[rows, cols], planes=2)
        manifest = dict(
            format=CHECKPOINT_FORMAT, layers={str(index): {} for index in range(layers)} | {"0": {full: entry}}
        )
        if label == "rot":
            entry["rotation"] = rotation.record()
            manifest["extensions"] = [qr.ROTATION_EXTENSION]
        (directory / qr.MANIFEST_NAME).write_text(json.dumps(manifest))
        dirs[label] = directory
    folded = qr.dequantized_layer(dirs["rot"], 0)[NAME]
    assert folded.dtype == tensors[full].dtype and not torch.equal(
        folded, qr.dequantized_layer(dirs["misread"], 0)[NAME]
    )
    tensors[full] = folded.contiguous()
    save_file(tensors, str(model / "model.safetensors"))
    return dirs


def test_task_bench_mmlu_folds_rotated_layers(tmp_path):
    model = tmp_path / "tiny"
    config = tiny_qwen4(model)
    dirs = _rotated_layer0(tmp_path, model, config.num_hidden_layers)
    torch.manual_seed(1)
    lengths = [7, 11, 5, 9]
    ids = torch.full((len(lengths), max(lengths)), qb.PAD_ID % config.vocab_size, dtype=torch.int32)
    for row, n in enumerate(lengths):
        ids[row, :n] = torch.randint(0, config.vocab_size - 10, (n,), dtype=torch.int32)
    torch.save(
        dict(input_ids=ids, lengths=torch.tensor(lengths), gold=[0, 1, 2, 3], subjects=["a", "a", "b", "b"],
             ids=[f"i{n}" for n in range(4)], letter_ids=[290, 291, 292, 293], shots=0),
        tmp_path / "tokens.pt",
    )
    torch.save({}, tmp_path / "rows.pt")
    report = tmp_path / "report.json"
    argv = ["mmlu", "--model", str(model), "--tokens", str(tmp_path / "tokens.pt"), "--ngram-rows",
            str(tmp_path / "rows.pt"), "--report", str(report), "--device", "cpu", "--no-noise-floor",
            "--ternary", str(dirs["rot"]), str(dirs["misread"]), "--label", "rot", "misread"]
    assert TASK_BENCH.main(argv) == 0
    streams = json.loads(report.read_text())["streams"]
    assert streams["rot"]["mean_kl_vs_ref"] < 1e-12 and streams["rot"]["top1_agreement_vs_ref"] == 1.0
    assert streams["misread"]["mean_kl_vs_ref"] > 1e-6, streams["misread"]


def test_expert_usage_collect_folds_rotated_layers(tmp_path):
    model = tmp_path / "tiny"
    config = tiny_qwen4(model)
    dirs = _rotated_layer0(tmp_path, model, config.num_hidden_layers)
    ids = torch.randint(0, config.vocab_size - 10, (2, 12), generator=torch.Generator().manual_seed(2))
    torch.save(dict(input_ids=ids), tmp_path / "tokens.pt")
    torch.save({}, tmp_path / "rows.pt")
    out = tmp_path / "usage.json"
    usage = _expert_usage()
    assert usage.main(["collect", "--model", str(model), "--tokens", str(tmp_path / "tokens.pt"), "--ngram-rows",
                       str(tmp_path / "rows.pt"), "--sequences", "2", "--chunk", "1", "--device", "cpu",
                       "--nondeterministic", "--ternary", str(dirs["rot"]), "--ternary", str(dirs["misread"]),
                       "--out", str(out)]) == 0
    streams = json.loads(out.read_text())["streams"]
    assert streams["rot"]["counts"] == streams["bf16"]["counts"]
    assert streams["rot"]["mass"] == streams["bf16"]["mass"]
    assert streams["misread"]["mass"] != streams["bf16"]["mass"]
