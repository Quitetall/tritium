"""Materialize the two-layer Qwen4 expert ablation from previously fitted stacks."""

import argparse
import json
from pathlib import Path

import numpy as np
import qwen4_bench as qb
import torch
from safetensors.torch import load_file, save_file
from salt_expert_budget import allocate, scan


def choose(plan):
    gains = {int(k): np.asarray(v) for k, v in plan["gains_even_odd"].items()}
    if set(gains) != {11, 23} or any(
        v.shape != (256, 2) or not np.isfinite(v).all() for v in gains.values()
    ):
        raise ValueError("expected both complete expert layers")
    result = allocate(
        {k: v[:, 0].tolist() for k, v in gains.items()}, plan["budget"], 835584
    )
    for key in ("payload_bytes", "experts_by_layer"):
        if result[key] != plan[key]:
            raise ValueError("plan differs from allocation")
    return result["experts_by_layer"] + [[]] * (40 - len(result["experts_by_layer"]))


def build_layer(base, third, layer, ids, out):
    stack = load_file(base)
    extra = load_file(third)
    prefix = f"model.language_model.layers.{layer}.mlp.experts"
    slots = torch.full((256,), -1, dtype=torch.int32)
    slots[ids] = torch.arange(len(ids), dtype=torch.int32)
    stack[prefix + ".extra_plane_slots"] = slots
    for proj in ("gate_up_proj", "down_proj"):
        for kind in ("scales", "trits_d2"):
            name = f"{prefix}.{proj}.{kind}"
            stack[name][:, ids] = extra[name][:2, ids]
            stack[f"{prefix}.{proj}.extra_plane.{kind}"] = extra[name][
                2:3, ids
            ].contiguous()
    save_file(stack, out)


def check_layer(ptq, root, base, third, layer, ids):
    loaded = ptq.read_ternary_layer(root, layer)
    for proj in ("gate_up_proj", "down_proj"):
        name = "mlp.experts." + proj
        stack = loaded[name]
        if stack.experts() != ids:
            raise ValueError("slot mismatch")
        for source, selected in ((base, False), (third, True)):
            from safetensors import safe_open

            key = f"model.language_model.layers.{layer}." + name
            with safe_open(source, "pt", device="cpu") as f:
                for expert in range(256):
                    if (expert in ids) != selected:
                        continue
                    trits, scales = stack.expert_planes(expert)
                    if not torch.equal(
                        ptq.pack_trits_d2(trits),
                        f.get_slice(key + ".trits_d2")[:, expert],
                    ) or not torch.equal(
                        scales, f.get_slice(key + ".scales")[:, expert]
                    ):
                        raise ValueError(f"failed {key} expert {expert}")


def main():
    qb.use_pure_python_tritium()
    from tritium.torch import qwen4_ptq as ptq

    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bf16", "p2", "p3", "plan", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    plan = json.loads(a.plan.read_bytes())
    choices = choose(plan)
    if any(not choices[i] for i in (11, 23)):
        raise ValueError("this pilot requires both layers")
    manifest = json.loads((a.p2 / "tritium-ternary.json").read_bytes())
    if (
        manifest.get("extensions")
        or manifest["planes"] != 2
        or manifest["layers_written"] != 40
    ):
        raise ValueError("expected base P2")
    index = json.loads((a.bf16 / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    tmp = a.output.with_name(a.output.name + ".partial")
    if a.output.exists():
        raise FileExistsError(a.output)
    tmp.mkdir(mode=0o700)
    results = {}
    for layer in (11, 23):
        size, err, digest = scan(a.bf16, a.p2, a.p3, layer, index)
        if (
            size != 835584
            or digest != plan["input_sha256"][str(layer)]
            or not np.array_equal(err[0] - err[1], plan["gains_even_odd"][str(layer)])
        ):
            raise ValueError("source drift")
        ids = choices[layer]
        mask = np.zeros(256, dtype=int)
        mask[ids] = 1
        results[layer] = {
            "p2": float(err[0, :, 1].sum()),
            "p3": float(err[1, :, 1].sum()),
            "adaptive": float(err[mask, np.arange(256), 1].sum()),
            "input": digest,
        }
        print(json.dumps(results[layer]), flush=True)
    manifest.update(ptq.expert_extra_planes_manifest(1, choices))
    manifest["study"] = {
        "method": "splice selected joint P3 fits into P2, no sequential refit",
        "base_statistics": "base only",
        "plan_sha256": qb.sha256_file(a.plan),
    }
    (tmp / "tritium-ternary.json").write_text(json.dumps(manifest, indent=2))
    hashes = {}
    for layer in range(40):
        name = f"layer-{layer:02}.safetensors"
        if not choices[layer]:
            (tmp / name).symlink_to((a.p2 / name).resolve(strict=True))
            continue
        base, third = a.p2 / name, a.p3 / name
        build_layer(base, third, layer, choices[layer], tmp / name)
        check_layer(ptq, tmp, base, third, layer, choices[layer])
        hashes[name] = qb.sha256_file(tmp / name)
    (tmp / "preserved.safetensors").symlink_to(
        (a.p2 / "preserved.safetensors").resolve(strict=True)
    )
    old = sum(f.stat().st_size for f in a.p2.glob("*.safetensors"))
    new = sum(f.stat().st_size for f in tmp.glob("*.safetensors"))
    print(
        json.dumps(
            {
                "layers": results,
                "payload": plan["payload_bytes"],
                "safetensors_delta": new - old,
                "files": hashes,
                "manifest": qb.sha256_file(tmp / "tritium-ternary.json"),
            }
        ),
        flush=True,
    )
    tmp.rename(a.output)


if __name__ == "__main__":
    main()
