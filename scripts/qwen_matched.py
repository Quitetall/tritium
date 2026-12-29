"""CPU layer-streamed Qwen4 precision pilot on pinned zero-shot MMLU inputs."""

import argparse
import gc
import json
import time
from pathlib import Path

import qwen4_bench as qb
import torch
from paper_quality import roundtrip
from safetensors import safe_open


def subset(data):
    # First archived item of every fifth subject. No selection by outcome or length.
    subjects = data["subjects"]
    keys = sorted(set(subjects))
    if len(keys) != 57 or len(set(data["ids"])) != 2850 or data["shots"] != 0:
        raise ValueError("wrong MMLU panel")
    return [subjects.index(s) for s in keys[::5]]


def integer(w, bits):
    out = torch.empty_like(w)
    x = w.flatten(0, -2)
    for a, b in zip(x.split(1024), out.view_as(x).split(1024), strict=True):
        b.copy_(roundtrip(a, bits))
    return out


def decode(d, s):
    if (
        d.dtype != torch.uint8
        or s.dtype != torch.float16
        or d.shape[:-1] != s.shape[:-1]
        or d.shape[-1] != s.shape[-1] * 32
    ):
        raise ValueError("invalid packed shape")
    v = torch.zeros((*s.shape[1:-1], s.shape[-1], 128), dtype=torch.float32)
    for packed, scale in zip(d, s, strict=True):
        codes = (
            (packed[..., None] >> torch.arange(0, 8, 2, dtype=torch.uint8)) & 3
        ).reshape_as(v)
        if (codes == 3).any():
            raise ValueError("reserved D2 code")
        v += (codes.float() - 1) * scale.float().unsqueeze(-1)
    return v.flatten(-2).bfloat16()


def weights(path, i, selected, params):
    prefix = f"model.language_model.layers.{i}."
    with safe_open(path, "pt", device="cpu") as f:
        slots = prefix + "mlp.experts.extra_plane_slots"
        if (slots in list(f.keys())) != bool(selected):
            raise ValueError("slot presence")
        if selected:
            slot = f.get_tensor(slots)
            expected = torch.full((256,), -1, dtype=torch.int32)
            expected[selected] = torch.arange(len(selected), dtype=torch.int32)
            if slot.dtype != expected.dtype or not torch.equal(slot, expected):
                raise ValueError("slot drift")
        for k in list(f.keys()):
            if not k.endswith(".trits_d2") or ".extra_plane." in k:
                continue
            name = k.removeprefix(prefix).removesuffix(".trits_d2")
            base = k.removesuffix(".trits_d2")
            d = f.get_tensor(k)
            s = f.get_tensor(base + ".scales")
            if d.shape[0] != 2:
                raise ValueError(base)
            out = torch.empty_like(params[name])
            if name.startswith("mlp.experts."):
                for start in range(0, 256, 4):
                    out[start : start + 4] = decode(
                        d[:, start : start + 4], s[:, start : start + 4]
                    )
                if selected:
                    e = f.get_tensor(base + ".extra_plane.trits_d2")
                    z = f.get_tensor(base + ".extra_plane.scales")
                    for j, x in enumerate(selected):
                        out[x] = decode(
                            torch.cat((d[:, x], e[:, j])), torch.cat((s[:, x], z[:, j]))
                        )
            else:
                out.copy_(decode(d, s))
            yield name, out


@torch.inference_mode()
def main(a):
    qb.use_pure_python_tritium()
    import transformers
    from tritium.torch import qwen4_ptq as ptq

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    stamps = {}
    for p, expected in json.loads(a.inputs.read_text())["assets"].items():
        if Path(p).name in (
            "mmlu-tokens.pt",
            "mmlu-ngram-rows.pt",
            "config.json",
            "model.safetensors.index.json",
        ):
            path = (a.data if p.endswith(".pt") else a.model) / Path(p).name
            stamps[path.name] = qb.sha256_file(path)
            if stamps[path.name] != expected:
                raise ValueError(path)
    if len(stamps) != 4:
        raise ValueError("missing pin")
    data = torch.load(a.data / "mmlu-tokens.pt", weights_only=True, map_location="cpu")
    expanded = a.third is not None
    frontier = getattr(a, "frontier", False)
    projected = getattr(a, "projected", False)
    if projected and (not expanded or frontier or a.resume):
        raise ValueError("projected pilot requires --third and no other modes")
    if frontier and not expanded:
        raise ValueError("--frontier requires --third")
    if expanded:
        import qwen_allocation as alloc

        idx, cal = alloc.panel(data, frontier)
        trials = alloc.FRONTIER if frontier else alloc.TRIALS
        if projected:
            idx = [
                [j for j, s in enumerate(data["subjects"]) if s == data["subjects"][i]][
                    3
                ]
                for i in idx[::5]
            ]
            if (
                len(idx) != 12
                or len({data["subjects"][i] for i in idx}) != 12
                or set(idx) & set(cal)
            ):
                raise ValueError("projected panel")
            trials = ("weighted", "projected", "random")
    else:
        idx = subset(data)
    lengths = data["lengths"][idx]
    ids = data["input_ids"][idx, : int(lengths.max())].long()
    gold = [data["gold"][x] for x in idx]
    cases = [data["ids"][x] for x in idx]
    device = torch.device("cpu")
    cfg = ptq.load_text_config(a.model)
    saved = torch.load(
        a.data / "mmlu-ngram-rows.pt", weights_only=True, map_location="cpu"
    )
    rows = {
        i: ptq.CompactRowEmbedding(v["row_ids"], v["rows"]) for i, v in saved.items()
    }
    source = ptq.Qwen4LayerSource(
        cfg, ptq.SafetensorsCheckpoint(a.model), ngram_rows=rows
    )
    batches = (
        qb.pack_by_length(lengths.tolist(), 3000, 24)
        if expanded
        else [list(range(len(idx)))]
    )
    runners = [
        ptq.Qwen4ChunkRunner(
            cfg, ids[group, : int(lengths[group].max())], len(group), device
        )
        for group in batches
    ]
    if expanded:
        cal_lengths = data["lengths"][cal]
        cal_ids = data["input_ids"][cal, : int(cal_lengths.max())].long()
        calibrator = ptq.Qwen4ChunkRunner(cfg, cal_ids, len(cal), device)
    manifest = a.adaptive / "tritium-ternary.json"
    stamps["adaptive"] = qb.sha256_file(manifest)
    receipt = json.loads(a.receipt.read_text().splitlines()[-1])
    if stamps["adaptive"] != receipt["manifest"]:
        raise ValueError("wrong adaptive manifest")
    selected = json.loads(manifest.read_bytes())["expert_extra_planes"][
        "experts_by_layer"
    ]
    start = time.monotonic()
    print(
        json.dumps(
            {
                "cases": cases,
                "calibration": [data["ids"][x] for x in cal] if expanded else [],
                "batches": batches,
                "lengths": lengths.tolist(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "inputs": stamps,
            }
        ),
        flush=True,
    )
    directions = None
    if projected:
        directions = source.head(device)[1][data["letter_ids"]].clone()
    table = source.dense(ptq.LANGUAGE_PREFIX + "embed_tokens.weight", device)
    initial = [r.embed(table, 0) for r in runners]
    streams = dict.fromkeys(
        ["bf16", "p2", "adaptive"]
        if projected
        else ["bf16", "int8", "int4", "p2", "adaptive"],
        initial,
    )
    if expanded:
        streams.update(dict.fromkeys(trials, initial))
        calibration = calibrator.embed(table, 0)
    del table
    first = 0
    if expanded and a.resume and a.resume.exists():
        saved_state = torch.load(a.resume, weights_only=True, map_location="cpu")
        if saved_state["inputs"] != stamps or saved_state["cases"] != cases:
            raise ValueError("resume drift")
        streams = saved_state.pop("streams")
        calibration = saved_state.pop("calibration")
        first = saved_state["next"]
        del saved_state
    for i in range(first, cfg.num_hidden_layers):
        if (
            int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            < 12000000
        ):
            raise RuntimeError("host pressure")
        layer = source.load_layer(i, device)
        params = dict(layer.named_parameters())
        name = f"layer-{i:02}.safetensors"
        path = a.p2 / name
        adaptive = a.adaptive / name
        if selected[i]:
            if qb.sha256_file(adaptive) != receipt["files"][name]:
                raise ValueError(name)
        elif not path.samefile(adaptive):
            raise ValueError("base mismatch")
        with safe_open(path, "pt", device="cpu") as f:
            names = {
                k.removeprefix(f"model.language_model.layers.{i}.").removesuffix(
                    ".trits_d2"
                )
                for k in list(f.keys())
                if k.endswith(".trits_d2")
            }
        if not names or not names <= params.keys():
            raise ValueError("target mismatch")
        originals = {k: params[k].data for k in names}

        def advance(arm, layer=layer, i=i):
            h = [
                r.forward_layer(layer, x, 0)
                for r, x in zip(runners, streams[arm], strict=True)
            ]
            if not all(torch.isfinite(z).all() for z in h):
                raise ValueError((i, arm))
            streams[arm] = h

        advance("bf16")
        for bits in () if projected else (8, 4):
            for k, v in originals.items():
                params[k].data = integer(v, bits)
            advance(f"int{bits}")
        diagnostics = {}
        for arm, source_path, extra in [
            ("p2", path, []),
            ("adaptive", adaptive, selected[i]),
        ]:
            if expanded and arm == "adaptive":
                if i <= 23:
                    captured = []

                    def capture(
                        module,
                        args,
                        cl=cal_lengths,
                        seq=cal_ids.shape[1],
                        dest=captured,
                    ):
                        mask = (torch.arange(seq)[None, :] < cl[:, None]).flatten()
                        dest.append(tuple(x[mask] for x in args))

                    hook = (
                        layer.mlp.experts.register_forward_pre_hook(capture)
                        if extra
                        else None
                    )
                    calibration = calibrator.forward_layer(layer, calibration, 0)
                    if hook:
                        hook.remove()
                if extra:
                    before = streams["adaptive"]
                    diagnostics = alloc.update(
                        layer,
                        originals,
                        params,
                        a.third / name,
                        i,
                        extra,
                        lambda got=captured: got[0],
                        advance,
                        frontier,
                        directions,
                    )
                    diagnostics["third_sha256"] = qb.sha256_file(a.third / name)
                    for k, t in weights(adaptive, i, extra, params):
                        if k.startswith("mlp.experts."):
                            # Check that the restored P2 source differs only on upgraded experts.
                            cold = sorted(set(range(256)) - set(extra))
                            if not torch.equal(params[k].data[cold], t[cold]):
                                raise ValueError("cold drift")
                        params[k].data = t
                    replay = streams["adaptive"]
                    streams["adaptive"] = before
                    advance("adaptive")
                    if not all(
                        torch.equal(x, y)
                        for x, y in zip(replay, streams["adaptive"], strict=True)
                    ):
                        raise ValueError("adaptive replay drift")
                else:
                    for trial in ("adaptive", *trials):
                        if i < 11:
                            streams[trial] = streams["p2"]
                        else:
                            advance(trial)
                continue
            if arm == "adaptive" and not extra:
                if i < 11:
                    streams[arm] = streams["p2"]
                else:
                    advance(arm)
                continue
            seen = set()
            for k, value in weights(source_path, i, extra, params):
                params[k].data = value
                seen.add(k)
            if seen != names:
                raise ValueError("unmatched projections")
            advance(arm)
        print(
            json.dumps(
                {
                    "layer": i,
                    **diagnostics,
                    "elapsed": time.monotonic() - start,
                    "targets": sorted(names),
                    "p2_sha256": qb.sha256_file(path),
                }
            ),
            flush=True,
        )
        del params, originals, advance, value
        if not projected:
            del v
        gc.collect()
        if expanded and a.resume and i in (9, 10, 11, 21, 22, 23, 30, 36, 39):
            temp = a.resume.with_suffix(".tmp")
            torch.save(
                {
                    "streams": streams,
                    "calibration": calibration,
                    "inputs": stamps,
                    "cases": cases,
                    "next": i + 1,
                },
                temp,
            )
            temp.replace(a.resume)
    mixer, head = source.head(device)
    letters = data["letter_ids"]
    head = head.float()
    logits = {}
    for k, parts in streams.items():
        last = torch.empty((len(idx), head.shape[1]), dtype=torch.float32)
        for group, h in zip(batches, parts, strict=True):
            last[group] = mixer(h)[torch.arange(len(group)), lengths[group] - 1].float()
        logits[k] = last @ head.T
    result = {}
    for k, x in logits.items():
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite")
        scores = x[:, letters]
        pred = scores.argmax(-1).tolist()
        result[k] = {
            "pred": pred,
            "choices": scores.tolist(),
            "correct": sum(y == z for y, z in zip(gold, pred, strict=True)),
            "top": x.argmax(-1).tolist(),
            "kl": torch.nn.functional.kl_div(
                x.log_softmax(-1), logits["bf16"].softmax(-1), reduction="none"
            )
            .sum(-1)
            .tolist(),
        }
    print(json.dumps({"gold": gold, "results": result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "p2", "adaptive", "data", "inputs", "receipt"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--third", type=Path, help="run expanded matched allocation panel with P3 fits"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="trusted local restart state for the same immutable campaign",
    )
    parser.add_argument(
        "--frontier",
        action="store_true",
        help="third-item panel and joint versus five random draws",
    )
    parser.add_argument("--projected", action="store_true")
    main(parser.parse_args())
