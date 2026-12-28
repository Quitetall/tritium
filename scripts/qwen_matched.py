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
    runner = ptq.Qwen4ChunkRunner(cfg, ids, len(idx), device)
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
                "lengths": lengths.tolist(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "inputs": stamps,
            }
        ),
        flush=True,
    )
    initial = runner.embed(
        source.dense(ptq.LANGUAGE_PREFIX + "embed_tokens.weight", device), 0
    )
    streams = dict.fromkeys(["bf16", "int8", "int4", "p2", "adaptive"], initial)
    for i in range(cfg.num_hidden_layers):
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
            h = runner.forward_layer(layer, streams[arm], 0)
            if not torch.isfinite(h).all():
                raise ValueError((i, arm))
            streams[arm] = h

        advance("bf16")
        for bits in (8, 4):
            for k, v in originals.items():
                params[k].data = integer(v, bits)
            advance(f"int{bits}")
        for arm, source_path, extra in [
            ("p2", path, []),
            ("adaptive", adaptive, selected[i]),
        ]:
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
                    "elapsed": time.monotonic() - start,
                    "targets": sorted(names),
                    "p2_sha256": qb.sha256_file(path),
                }
            ),
            flush=True,
        )
        del params, originals, advance, value, v
        gc.collect()
    mixer, head = source.head(device)
    letters = data["letter_ids"]
    logits = {
        k: mixer(h)[torch.arange(len(idx)), lengths - 1].float() @ head.float().T
        for k, h in streams.items()
    }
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
    main(parser.parse_args())
