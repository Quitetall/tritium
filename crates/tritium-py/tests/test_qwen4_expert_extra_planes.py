"""CPU tests of the Qwen4 ``expert-extra-planes`` extension: the per-expert joint fit,
the checkpoint format (writer, reader, refusals), the usage planner and the VRAM budget.

See ``docs/research/qwen4-expert-extra-planes-2026-12-09.md``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
FIXTURE_CONFIG = ROOT / "crates" / "tritium-nn" / "tests" / "fixtures" / "qwen4-35b-a3b-config.json"


_SHIMMED = False


def _ptq_module():
    """``tritium.torch.qwen4_ptq``; without the compiled extension, through a namespace shim."""

    global _SHIMMED
    try:
        import tritium.torch.qwen4_ptq as module  # noqa: PLC0415
    except ImportError:
        root = ROOT / "crates" / "tritium-py" / "python" / "tritium"
        for name, path in (("tritium", root), ("tritium.torch", root / "torch")):
            shim = types.ModuleType(name)
            shim.__path__ = [str(path)]
            sys.modules[name] = shim
        _SHIMMED = True
        import tritium.torch.qwen4_ptq as module  # noqa: PLC0415
    return module


def _swap_tritium_modules(modules: dict) -> dict:
    """Replace every ``tritium`` / ``tritium.*`` entry of ``sys.modules``; return the old ones."""

    previous = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] == "tritium"}
    sys.modules.update(modules)
    return previous


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ptq = _ptq_module()
from tritium.torch.gpu_calibration import ExpertStatistics, GpuExpertStatistics  # noqa: E402
from tritium.torch.gpu_ternary_fit import dequantize_planes  # noqa: E402
from tritium.torch.layer_streamed_calibration import LayerStatistics  # noqa: E402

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

EXPERTS = 4
HIDDEN = 256
INTER = 128
HOT = [1, 3]
# The fit test's expert matrices: small, the CPU fit costs ~0.3 ms per weight.
FIT_ROWS = 8
FIT_COLS = 128


class _Experts(torch.nn.Module):
    def __init__(self, generator) -> None:
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(EXPERTS, FIT_ROWS, FIT_COLS, generator=generator) * 0.05)
        self.down_proj = torch.nn.Parameter(torch.randn(EXPERTS, FIT_ROWS, FIT_COLS, generator=generator) * 0.05)


class _Mlp(torch.nn.Module):
    def __init__(self, generator) -> None:
        super().__init__()
        self.experts = _Experts(generator)


class _Layer(torch.nn.Module):
    def __init__(self, generator) -> None:
        super().__init__()
        self.mlp = _Mlp(generator)


def _statistics(generator, block: bool) -> LayerStatistics:
    gate_up = GpuExpertStatistics(EXPERTS, FIT_COLS, device="cpu", block=block)
    down = GpuExpertStatistics(EXPERTS, FIT_COLS, device="cpu", block=block)
    tokens = 96
    # Expert 2 never routed: it borrows the pooled statistics.
    index = torch.tensor([[0, 1], [1, 3], [3, 0]] * (tokens // 3))
    scale = torch.linspace(0.2, 3.0, FIT_COLS)
    gate_up.update(torch.randn(tokens, FIT_COLS, generator=generator) * scale, index)
    down.update(torch.randn(tokens, FIT_COLS, generator=generator), index)
    return LayerStatistics(
        layer=0,
        sites=[],
        experts={"mlp.experts": ExpertStatistics(gate_up=gate_up, down=down)},
        tokens=tokens,
        seconds=0.0,
    )


@pytest.mark.parametrize("gptq", [False, True])
def test_hot_experts_are_one_joint_fit_and_cold_ones_match_fit_layer(gptq):
    generator = torch.Generator().manual_seed(5)
    layer = _Layer(generator)
    original = {name: value.detach().clone() for name, value in layer.state_dict().items()}
    statistics = _statistics(generator, block=gptq)
    options = ptq.FitOptions(planes=2, gptq=gptq)
    with torch.no_grad():
        fits, slots = ptq.fit_layer_expert_extra_planes(layer, statistics, options, [3, 1])
        reference_layer = _Layer(torch.Generator().manual_seed(5))
        reference = {item.name: item for item in ptq.fit_layer(reference_layer, statistics, options)}
    assert slots.dtype == torch.int32 and slots.tolist() == [-1, 0, -1, 1]
    by_name = {item.name: item for item in fits}
    assert sorted(by_name) == sorted(
        f"mlp.experts.{parameter}{suffix}"
        for parameter in ("gate_up_proj", "down_proj")
        for suffix in ("", ".extra_plane")
    )
    joint = ptq.FitOptions(planes=3, gptq=gptq)
    for parameter, stats in (("gate_up_proj", statistics.experts["mlp.experts"].gate_up),
                             ("down_proj", statistics.experts["mlp.experts"].down)):
        stack = by_name[f"mlp.experts.{parameter}"].fit
        extra = by_name[f"mlp.experts.{parameter}.extra_plane"].fit
        weight = original[f"mlp.experts.{parameter}"]
        assert stack.trits.shape == (2,) + tuple(weight.shape)
        assert extra.trits.shape == (1, len(HOT)) + tuple(weight.shape[1:])
        # Hot experts: exactly the joint 3-plane fit of those experts, split 2 + 1.
        diagonal = ptq.shrink_expert_statistics(stats.diagonal_sum, stats.counts, prior_tokens=128.0)
        blocks = None
        if gptq:
            pooled = stats.block_sum.sum(dim=0) / stats.counts.sum().double()
            n = stats.counts[HOT].double()[:, None, None, None]
            blocks = (stats.block_sum[HOT] + 128.0 * pooled) / (n + 128.0)
            blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
        want, dense, _ = ptq._fit_matrix_batch(weight[HOT], diagonal[HOT], blocks, joint)
        assert torch.equal(stack.trits[:, HOT], want.trits[:2]) and torch.equal(extra.trits, want.trits[2:])
        assert torch.equal(stack.scales[:, HOT], want.scales[:2]) and torch.equal(extra.scales, want.scales[2:])
        # Cold experts: what fit_layer gives them.
        cold = [0, 2]
        plain = reference[f"mlp.experts.{parameter}"].fit
        assert torch.equal(stack.trits[:, cold], plain.trits[:, cold])
        assert torch.equal(stack.scales[:, cold], plain.scales[:, cold])
        # The module now holds the dequantization, hot experts with their extra plane.
        merged = ptq.ExpertExtraPlanes(stack.trits, stack.scales, extra.trits, extra.scales, slots).dequantize()
        assert torch.equal(getattr(layer.mlp.experts, parameter).detach(), merged)
        assert torch.equal(merged[HOT], dense)
        # The third plane cuts the hot experts' error below their 2-plane fit's.
        two_plane = plain.dequantize()[HOT].double()
        d = diagonal[HOT].double().unsqueeze(-2)
        base_error = float((((weight[HOT].double() - two_plane) ** 2) * d).sum() / ((weight[HOT].double() ** 2) * d).sum())
        assert by_name[f"mlp.experts.{parameter}.extra_plane"].relative_error < 0.5 * base_error
    # A stage without experts (the mixer stage), or no experts listed: plain fit_layer.
    mixer_stage = dataclasses.replace(statistics, experts={})
    with torch.no_grad():
        for listed in (HOT, []):
            assert ptq.fit_layer_expert_extra_planes(_Layer(generator), mixer_stage, options, listed) == ([], None)
    with pytest.raises(ValueError):
        ptq.fit_layer_expert_extra_planes(_Layer(generator), statistics, ptq.FitOptions(planes=3), [1])


def _random_planes(generator, planes, *shape):
    trits = torch.randint(-1, 2, (planes,) + shape, generator=generator, dtype=torch.int8)
    scales = (torch.rand((planes,) + shape[:-1] + (shape[-1] // 128,), generator=generator) * 0.1 + 0.01).half()
    return trits, scales


def _write_checkpoint(
    tmp_path, *, extension=True, listed=HOT, extra_names=("gate_up_proj", "down_proj"), slot_map=True
):
    generator = torch.Generator().manual_seed(9)
    writer = ptq.TernaryCheckpointWriter(tmp_path, tmp_path / "source")
    fits = []
    planes = {}
    for parameter, rows, cols in (("gate_up_proj", 2 * INTER, HIDDEN), ("down_proj", HIDDEN, INTER)):
        trits, scales = _random_planes(generator, 2, EXPERTS, rows, cols)
        extra_trits, extra_scales = _random_planes(generator, 1, len(HOT), rows, cols)
        planes[parameter] = (trits, scales, extra_trits, extra_scales)
        fit = ptq.MultiPlaneFit(trits, scales, torch.zeros(EXPERTS), torch.zeros(EXPERTS, rows, cols // 128))
        fits.append(ptq.TensorFit(f"mlp.experts.{parameter}", fit, 0.1))
        if parameter in extra_names:
            extra = ptq.MultiPlaneFit(extra_trits, extra_scales, torch.zeros(len(HOT)), torch.zeros(len(HOT), rows, 1))
            fits.append(ptq.TensorFit(f"mlp.experts.{parameter}.extra_plane", extra, 0.05))
    slots = ptq.extra_plane_slots(EXPERTS, HOT)
    dense = {"mlp.gate.weight": torch.zeros(EXPERTS, HIDDEN)}
    if slot_map:
        dense[ptq.EXTRA_PLANE_SLOTS] = slots
    writer.write_layer(0, fits, dense)
    fields = ptq.expert_extra_planes_manifest(1, [listed]) if extension else {}
    writer.write_manifest(dict(planes=2, **fields))
    return planes, slots


def test_format_round_trips_and_dequantizes_as_merged_planes(tmp_path):
    planes, slots = _write_checkpoint(tmp_path)
    manifest = json.loads((tmp_path / "tritium-ternary.json").read_text())
    assert ptq.check_extensions(manifest) == ("expert-extra-planes",)
    assert manifest["expert_extra_planes"]["planes"] == 1
    assert manifest["expert_extra_planes"]["experts_by_layer"] == [HOT]
    from safetensors.torch import load_file

    stored = load_file(str(tmp_path / "layer-00.safetensors"))
    prefix = "model.language_model.layers.0.mlp.experts."
    assert stored[prefix + "extra_plane_slots"].dtype == torch.int32
    assert tuple(stored[prefix + "gate_up_proj.extra_plane.trits_d2"].shape) == (1, 2, 2 * INTER, HIDDEN // 4)
    assert tuple(stored[prefix + "down_proj.extra_plane.scales"].shape) == (1, 2, HIDDEN, INTER // 128)

    read = ptq.read_ternary_layer(tmp_path, 0)
    assert "mlp.experts.gate_up_proj.extra_plane" not in read and "mlp.experts.extra_plane_slots" not in read
    dense = ptq.dequantized_overrides(read, torch.float32)
    for parameter, (trits, scales, extra_trits, extra_scales) in planes.items():
        value = read[f"mlp.experts.{parameter}"]
        assert isinstance(value, ptq.ExpertExtraPlanes) and value.experts() == HOT
        assert torch.equal(value.trits, trits) and torch.equal(value.extra_trits, extra_trits)
        for expert in range(EXPERTS):
            t, s = value.expert_planes(expert)
            assert t.shape[0] == (3 if expert in HOT else 2)
            # Each expert's weight is its planes (stack then slot) dequantized in order.
            assert torch.equal(dense[f"mlp.experts.{parameter}"][expert], dequantize_planes(t, s))
        cold = dequantize_planes(trits, scales)
        assert torch.equal(dense[f"mlp.experts.{parameter}"][[0, 2]], cold[[0, 2]])
    assert torch.equal(ptq.extra_plane_slots(EXPERTS, [3, 1]), slots)
    assert ptq.slot_experts(torch.tensor([1, -1, 0], dtype=torch.int32)) == [2, 0]


def _edit_manifest(tmp_path, edit):
    path = tmp_path / "tritium-ternary.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "case",
    [
        "unknown extension",
        "undeclared",
        "spec without the extension",
        "manifest disagrees",
        "listed but not stored",
        "plane count disagrees",
        "one projection",
        "duplicate slot",
    ],
)
def test_readers_refuse_malformed_or_unknown(tmp_path, case):
    if case == "unknown extension":
        _write_checkpoint(tmp_path)
        _edit_manifest(tmp_path, lambda manifest: manifest["extensions"].append("expert-extra-planes-v2"))
    elif case == "spec without the extension":
        # Refused even for a layer that stores no extra planes, as the Rust reader does.
        _write_checkpoint(tmp_path, extra_names=(), slot_map=False)
        _edit_manifest(tmp_path, lambda manifest: manifest.update(extensions=[]))
    elif case == "listed but not stored":
        # The manifest lists hot experts; the layer stores only the stacks, whose
        # planes for those experts are the first planes of a joint 3-plane fit.
        _write_checkpoint(tmp_path, extra_names=(), slot_map=False)
    elif case == "plane count disagrees":
        _write_checkpoint(tmp_path)
        _edit_manifest(tmp_path, lambda manifest: manifest["expert_extra_planes"].update(planes=2))
    elif case == "undeclared":
        _write_checkpoint(tmp_path, extension=False)
    elif case == "manifest disagrees":
        _write_checkpoint(tmp_path, listed=[1, 2])
    elif case == "one projection":
        _write_checkpoint(tmp_path, extra_names=("gate_up_proj",))
    else:
        _write_checkpoint(tmp_path)
        from safetensors.torch import load_file, save_file

        path = tmp_path / "layer-00.safetensors"
        tensors = load_file(str(path))
        tensors["model.language_model.layers.0.mlp.experts.extra_plane_slots"] = torch.tensor(
            [-1, 0, -1, 0], dtype=torch.int32
        )
        save_file(tensors, str(path))
    with pytest.raises(ValueError):
        ptq.read_ternary_layer(tmp_path, 0)
    with pytest.raises(ValueError):
        ptq.check_extensions(dict(extensions=["q8_0-linears", "something-newer"]))
    assert ptq.check_extensions(dict(extensions=["q8_0-linears"])) == ("q8_0-linears",)
    with pytest.raises(ValueError):
        ptq.extra_plane_slots(EXPERTS, [1, 1])
    with pytest.raises(ValueError):
        ptq.slot_experts(torch.tensor([0, 2], dtype=torch.int32))


def test_two_extra_planes_dequantize_in_plane_order(tmp_path):
    """``P = 1``, ``X = 2``: a hot expert is its stack plane then its slot's two, summed in f32 in
    that order. The scales are spread so far apart (2^4, 2^-10, 2^-18) that the order of the
    additions shows in the bits: stack + (sum of the extra planes) would differ."""

    generator = torch.Generator().manual_seed(13)
    writer = ptq.TernaryCheckpointWriter(tmp_path, tmp_path / "source")
    fits, planes = [], {}
    magnitude = torch.tensor([2.0**4, 2.0**-10, 2.0**-18]).reshape(3, 1, 1, 1)
    for parameter, rows, cols in (("gate_up_proj", 2 * INTER, HIDDEN), ("down_proj", HIDDEN, INTER)):
        trits = torch.randint(-1, 2, (3, EXPERTS, rows, cols), generator=generator, dtype=torch.int8)
        unit = torch.rand((3, EXPERTS, rows, cols // 128), generator=generator) * 1.5 + 0.5
        scales = (unit * magnitude).half()
        planes[parameter] = (trits, scales)
        groups = torch.zeros(EXPERTS, rows, cols // 128)
        stack = ptq.MultiPlaneFit(trits[:1], scales[:1], torch.zeros(EXPERTS), groups)
        extra = ptq.MultiPlaneFit(trits[1:, HOT], scales[1:, HOT], torch.zeros(len(HOT)), groups[HOT])
        fits.append(ptq.TensorFit(f"mlp.experts.{parameter}", stack, 0.1))
        fits.append(ptq.TensorFit(f"mlp.experts.{parameter}.extra_plane", extra, 0.05))
    writer.write_layer(0, fits, {ptq.EXTRA_PLANE_SLOTS: ptq.extra_plane_slots(EXPERTS, HOT)})
    writer.write_manifest(dict(planes=1, **ptq.expert_extra_planes_manifest(2, [HOT])))

    read = ptq.read_ternary_layer(tmp_path, 0)
    dense = ptq.dequantized_overrides(read, torch.float32)
    cold = [expert for expert in range(EXPERTS) if expert not in HOT]
    for parameter, (trits, scales) in planes.items():
        value = read[f"mlp.experts.{parameter}"]
        assert isinstance(value, ptq.ExpertExtraPlanes) and tuple(value.extra_trits.shape[:2]) == (2, len(HOT))
        for expert in range(EXPERTS):
            # Slot offsets: each hot expert gets back its own planes 1 and 2.
            t, s = value.expert_planes(expert)
            want = 3 if expert in HOT else 1
            assert torch.equal(t, trits[:want, expert]) and torch.equal(s, scales[:want, expert])
        merged = dequantize_planes(trits[:, HOT], scales[:, HOT])
        assert torch.equal(dense[f"mlp.experts.{parameter}"][HOT], merged)
        regrouped = dequantize_planes(trits[:1, HOT], scales[:1, HOT]) + dequantize_planes(
            trits[1:, HOT], scales[1:, HOT]
        )
        assert not torch.equal(regrouped, merged), "the scales no longer make the order observable"
        assert torch.equal(dense[f"mlp.experts.{parameter}"][cold], dequantize_planes(trits[:1, cold], scales[:1, cold]))


def test_planner_top_per_layer_budget_and_manifest(tmp_path):
    usage = _script("qwen4-expert-usage")
    assert usage.THIRD_PLANE_BYTES == 688_128 == usage.extra_plane_bytes(2048, 512)
    counts = [[50, 30, 10, 10], [5, 25, 40, 29], [1, 2, 3, 4]]
    usage_path = tmp_path / "usage.json"
    usage_path.write_text(json.dumps(dict(streams=dict(bf16=dict(counts=counts)))))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(planes=2, planes_by_layer=[2, 2, 3])))

    def plan(*extra):
        out = tmp_path / "plan.json"
        subprocess.run(
            [sys.executable, str(SCRIPTS / "qwen4-expert-usage.py"), "plan", str(usage_path), "--out", str(out),
             *extra],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return json.loads(out.read_text())

    # Two per layer, the third layer is already at 3 planes.
    top = plan("--top-per-layer", "2", "--manifest", str(manifest), "--plane-bytes", "100")
    assert top["experts_by_layer"] == [[0, 1], [2, 3], []]
    assert top["pairs"] == [[0, 0], [0, 1], [1, 2], [1, 3]]
    assert top["ineligible_layers"] == [2] and top["resident_bytes"] == 400
    # A 350-byte budget at 100 bytes per expert: the three hottest eligible pairs overall.
    budget = plan("--budget-bytes", "350", "--plane-bytes", "100", "--manifest", str(manifest))
    assert budget["pairs"] == [[0, 0], [0, 1], [1, 2]]
    assert budget["experts_with_third_plane"] == 3 and budget["chosen"]["2"] == []

    # calibrate reads the plan (and inline specs).
    calibrate_parse = _script("qwen4-ptq").parse_extra_plane_experts
    path = tmp_path / "top.json"
    path.write_text(json.dumps(top))
    assert calibrate_parse([str(path), "2:1,3"], 3, 4) == [[0, 1], [2, 3], [1, 3]]
    with pytest.raises(SystemExit):
        calibrate_parse(["1:4"], 3, 4)


def test_budget_prices_extra_planes_exactly(tmp_path):
    budget = _script("qwen4-resident-budget")
    config = json.loads(FIXTURE_CONFIG.read_text())
    text = config["text_config"]
    h, inter, layers = text["hidden_size"], text["moe_intermediate_size"], text["num_hidden_layers"]
    per_expert = budget.extra_plane_bytes(h, inter)
    # 2I*H/256 + H*I/256 tiles at 52 + 4 bytes each.
    assert per_expert == (2 * inter * h // 256 + h * inter // 256) * 56
    manifest = dict(planes=2)
    q8 = set(budget.MIXER_LINEARS) | set(budget.SHARED_LINEARS)
    _, base = budget.budget(tmp_path, config, manifest, q8, 0, 2048)
    by_layer = [8] * layers
    rows, total = budget.budget(tmp_path, config, manifest, q8, 0, 2048, by_layer, 1)
    assert total - base == 8 * layers * per_expert
    assert rows[f"expert extra planes (1 on {8 * layers} routed experts)"] == 8 * layers * per_expert
    # The CLI sweep on a synthetic checkpoint directory.
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    (tmp_path / "tritium-ternary.json").write_text(json.dumps(dict(planes=2, source=str(source))))
    out = tmp_path / "budget.json"
    subprocess.run(
        [sys.executable, str(SCRIPTS / "qwen4-resident-budget.py"), str(tmp_path), "--what-if-q8",
         "--sweep-top", "0", "64", "--json", str(out)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    sweep = json.loads(out.read_text())["sweep"]
    assert sweep[0]["extra_bytes"] == 0 and sweep[1]["extra_bytes"] == 64 * layers * per_expert
    assert sweep[1]["headroom"] == sweep[0]["headroom"] - 64 * layers * per_expert


def test_error_floor_study_refuses_extra_planes(tmp_path, monkeypatch):
    # Loading the study sets these two by ``setdefault``; ``delenv`` restores them afterwards.
    for name in ("CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    study = _script("qwen4-error-floor")
    (tmp_path / "layer-00.safetensors").write_bytes(b"")
    manifest = tmp_path / "tritium-ternary.json"
    for extensions in ([], [ptq.Q8_LINEARS_EXTENSION]):
        manifest.write_text(json.dumps(dict(planes=2, extensions=extensions)))
        assert study.Config(dict(label="plain", ternary=str(tmp_path)), 1).layers == {0}
    manifest.write_text(json.dumps(dict(planes=2, extensions=[ptq.EXPERT_EXTRA_PLANES_EXTENSION])))
    with pytest.raises(SystemExit, match=r"extra: .* declares format extensions \['expert-extra-planes'\]"):
        study.Config(dict(label="extra", ternary=str(tmp_path)), 1)
