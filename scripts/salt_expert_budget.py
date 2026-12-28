"""Compare paired P2/P3 fits against original BF16 expert rows. CPU development only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def allocate(scores, budget, payload):
    # Equal size experts. Charge a slot table only for enabled layers.
    if budget < 0 or payload <= 0 or not scores:
        raise ValueError("invalid budget, payload or layers")
    states = {0: (0.0, {})}
    for layer, gains in sorted(scores.items()):
        if layer < 0 or not gains or not np.isfinite(gains).all():
            raise ValueError("invalid gains")
        order = sorted(
            (i for i, x in enumerate(gains) if x > 0), key=lambda i: -gains[i]
        )
        options = dict(states)
        gain = 0.0
        for count, expert in enumerate(order, 1):
            gain += gains[expert]
            for cost, (value, prev) in states.items():
                total = cost + count * payload + 4 * len(gains)
                if total <= budget and (
                    total not in options or options[total][0] < value + gain
                ):
                    options[total] = (
                        value + gain,
                        prev | {layer: sorted(order[:count])},
                    )
        states = options
    used = max(states, key=lambda n: (states[n][0], -n))
    value, chosen = states[used]
    return {
        "experts_by_layer": [chosen.get(i, []) for i in range(max(scores) + 1)],
        "payload_bytes": used,
        "estimated_sse_gain": value,
    }


def decode(packed, scales):
    codes = (packed[..., None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
    if (codes == 3).any() or not np.isfinite(scales).all():
        raise ValueError("invalid D2 or scale")
    trits = codes.astype(np.float32).reshape(*scales.shape, 128) - 1
    return (trits * scales[..., None]).sum(axis=0).reshape(len(scales[0]), -1)


def scan(root, p2, p3, layer, index):
    # Score even rows and reserve odd rows for an unseen reconstruction check.
    errors = np.zeros((2, 256, 2))
    digest = hashlib.sha256()
    payload = 0
    with (
        safe_open(p2 / f"layer-{layer:02}.safetensors", "np") as a,
        safe_open(p3 / f"layer-{layer:02}.safetensors", "np") as b,
    ):
        for proj, rows, cols in [
            ("gate_up_proj", 1024, 2048),
            ("down_proj", 2048, 512),
        ]:
            key = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
            payload += rows * (cols // 4 + 2 * (cols // 128))
            with safe_open(root / index[key], "pt", device="cpu") as source:
                ref = source.get_slice(key)
                if ref.get_shape() != [256, rows, cols] or ref.get_dtype() != "BF16":
                    raise ValueError(key)
                for expert in range(256):
                    target = ref[expert].float().numpy()
                    digest.update(target.tobytes())
                    for j, f in enumerate((a, b)):
                        packed = f.get_slice(key + ".trits_d2")[:, expert]
                        scales = f.get_slice(key + ".scales")[:, expert]
                        if (
                            packed.shape != (j + 2, rows, cols // 4)
                            or scales.shape != (j + 2, rows, cols // 128)
                            or scales.dtype != np.float16
                            or packed.dtype != np.uint8
                        ):
                            raise ValueError(key)
                        digest.update(packed.tobytes())
                        digest.update(scales.tobytes())
                        diff = (target - decode(packed, scales)) ** 2
                        errors[j, expert] += diff.reshape(rows // 2, 2, cols).sum(
                            axis=(0, 2), dtype=np.float64
                        )
    return payload, errors, digest.hexdigest()


def main():
    import torch

    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "p2", "p3"):
        p.add_argument(name, type=Path)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--bytes", type=int, required=True)
    args = p.parse_args()
    index = json.loads((args.source / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    data = {}
    hashes = {}
    for layer in args.layers:
        if not 0 <= layer < 40 or layer in data:
            raise ValueError("duplicate or invalid layer")
        payload, data[layer], hashes[layer] = scan(
            args.source, args.p2, args.p3, layer, index
        )
    gains = {k: v[0] - v[1] for k, v in data.items()}
    plan = allocate(
        {k: v[:, 0].tolist() for k, v in gains.items()}, args.bytes, payload
    )
    selection = plan["experts_by_layer"]
    held = sum(v[selection[k], 1].sum() for k, v in gains.items())
    random = sum(len(selection[k]) * v[:, 1].mean() for k, v in gains.items())
    print(
        json.dumps(
            dict(
                **plan,
                scope="routed expert tensor payload plus slots, excluding file headers",
                budget=args.bytes,
                expert_bytes=payload,
                held_odd_sse_gain=held,
                random_same_counts_expected_gain=random,
                held_p2_sse=sum(v[0, :, 1].sum() for v in data.values()),
                input_sha256=hashes,
                gains_even_odd={k: v.tolist() for k, v in gains.items()},
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
