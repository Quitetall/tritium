"""Resident Qwen4 MTP benchmark. All timings include live target IPC.

No proposal replay, sampling, external service, or mutations to the checkpoint.
Only for the 2048 dense-equivalent text profile.
"""

import argparse
import importlib.util
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from qwen4_mtp_policy import generate, policy
from safetensors.torch import load_file, save_file

_spec = importlib.util.spec_from_file_location(
    "replay", Path(__file__).with_name("qwen4-mtp-replay.py")
)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)
require = ref.require
STOP = ref.STOP
now = time.perf_counter
EXPERTS = ("layers.0.mlp.experts.gate_up_proj", "layers.0.mlp.experts.down_proj")


def norm(x, w, width):
    shape = x.shape
    v = x.float().reshape(-1, width)
    v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + 1e-6)
    return (v.reshape(shape) * (1 + w.float())).to(x.dtype)


class Resident:
    def __init__(self, draft, shared, rotary, compact=None):
        self.w = dict(draft.named_parameters())
        self.embedding, self.head = shared
        self.compact = compact
        self.pos = 0
        opts = {"device": self.head.device, "dtype": self.head.dtype}
        self.k = torch.empty((2048, 2, 256), **opts)
        self.v = torch.empty_like(self.k)
        self.cos, self.sin = rotary(
            self.k, torch.arange(1, 2049, device=self.k.device)[None]
        )

    def mix(self, x, name):
        w = self.w
        y = norm(x, w[name + ".hc_norm.weight"], 2048)
        low = F.silu(F.linear(y, w[name + ".input_mix_weight_down.weight"]) / 4)
        gate = F.linear(low, w[name + ".input_mix_weight_up.weight"]).sigmoid()
        mixed = (gate * y).reshape(-1, 4, 2048).mean(1)
        inject = w.get(name + ".block_inject_weight.weight")
        return mixed, None if inject is None else 2 * (
            F.linear(y, inject) / 4
        ).sigmoid()

    def attention(self, x):
        w = self.w
        n = len(x)
        start = self.pos
        end = start + n
        require(0 < n and end <= 2048, "draft context overflow")

        def linear(name, values):
            return F.linear(values, w["layers.0.self_attn." + name + ".weight"])

        q, gate = linear("q_proj", x).view(n, 16, 512).chunk(2, -1)

        def rotate(v, kind):
            t = norm(v, w["layers.0.self_attn." + kind + "_norm.weight"], 256)
            a, b = t[..., :64].chunk(2, -1)
            c = self.cos[0, start:end, None, :]
            s = self.sin[0, start:end, None, :]
            return torch.cat(
                (t[..., :64] * c + torch.cat((-b, a), -1) * s, t[..., 64:]), -1
            )

        q = rotate(q, "q")
        self.k[start:end].copy_(rotate(linear("k_proj", x).view(n, 2, 256), "k"))
        self.v[start:end].copy_(linear("v_proj", x).view(n, 2, 256))
        self.pos = end
        # QSA's 2048-token budget includes the complete causal prefix.
        k = self.k[:end].repeat_interleave(8, 1).transpose(0, 1)
        v = self.v[:end].repeat_interleave(8, 1).transpose(0, 1)
        logits = (q.transpose(0, 1) @ k.transpose(1, 2)) / 16
        if n > 1:
            mask = torch.ones(n, end, device=x.device, dtype=torch.bool).triu(start + 1)
            logits.masked_fill_(mask, float("-inf"))
        y = (logits.float().softmax(-1).to(x.dtype) @ v).transpose(0, 1)
        return linear("o_proj", (y * gate.sigmoid()).reshape(n, 4096))

    def project(self, name, ids, x):
        # Select just the eight routed experts, never expand all D2 planes.
        if self.compact is None:
            weights = self.w[name].index_select(0, ids)
            return torch.bmm(weights, x.unsqueeze(-1)).squeeze(-1)
        codes = self.compact[name + ".d2"].index_select(0, ids)
        scale = self.compact[name + ".scale"].index_select(0, ids)
        digits = torch.stack([(codes >> k) & 3 for k in (0, 2, 4, 6)], -1)
        weights = (
            digits.float().view(*scale.shape, 128) - 1
        ) * scale.float().unsqueeze(-1)
        weights = weights.sum(1).flatten(-2).to(x.dtype)
        return torch.bmm(weights, x.unsqueeze(-1)).squeeze(-1)

    def moe(self, x):
        w = self.w

        def linear(name, y):
            return F.linear(y, w["layers.0.mlp." + name + ".weight"])

        probs = linear("gate", x).float().softmax(-1)
        scores, ids = probs.topk(8)
        scores = (scores / scores.sum(-1, keepdim=True)).to(x.dtype)
        shared = linear(
            "shared_expert.down_proj",
            F.silu(linear("shared_expert.gate_proj", x))
            * linear("shared_expert.up_proj", x),
        )
        shared = shared * linear("shared_expert_gate", x).sigmoid()
        # Bound peak storage to a single row's selected matrices.
        rows = []
        for row, ix, sc in zip(x, ids, scores, strict=True):
            gate, up = self.project(EXPERTS[0], ix, row.expand(8, -1)).chunk(2, -1)
            y = self.project(EXPERTS[1], ix, F.silu(gate) * up)
            rows.append((y * sc[:, None]).sum(0))
        return torch.stack(rows) + shared

    def advance(self, h, ids, predict=True):
        require(len(ids) == len(h) > 0, "shifted HC length")
        w = self.w
        emb = self.embedding[torch.tensor(ids, device=self.head.device)]
        e = F.linear(
            norm(emb, w["pre_fc_norm_embedding.weight"], 2048), w["fc_embedding.weight"]
        )
        hc = norm(h.to(e), w["pre_fc_norm_hidden.weight"], 8192)
        x = (
            F.linear(hc.reshape(-1, 4, 2048), w["fc_hidden.weight"]) + e[:, None, :]
        ).flatten(1)
        mixed, inject = self.mix(x, "layers.0.attn_hyper_connection")
        # The persistent cache is attention-only. No earlier position's
        # MoE output is needed for a one-layer drafter.
        attn = self.attention(mixed)
        if not predict:
            return None, None
        x = x[-1:] + (attn[-1:, None, :] * inject[-1:, :, None]).flatten(1)
        mixed, inject = self.mix(x, "layers.0.mlp_hyper_connection")
        state = x + (self.moe(mixed)[:, None, :] * inject[:, :, None]).flatten(1)
        mixed, _ = self.mix(state, "hyper_connection_mixer")
        logits = F.linear(mixed, self.head)[0]
        return state, logits

    def propose(self, h, ids, k):
        state, logits = self.advance(h, ids)
        committed = self.pos
        chain = []
        for j in range(k):
            token = logits.argmax().item()
            chain.append(token)
            if token in STOP or j + 1 == k:
                break
            state, logits = self.advance(state, [token])
        # Re-align from target residuals at the next round. No speculative
        # KV row is part of the input to the next proposal.
        self.pos = committed
        return chain


def check_oracle(model, args):
    expected = json.loads(args.oracle.read_text())
    require(
        expected["trace_sha256"] == ref.digest(args.trace)
        and expected["states_sha256"] == ref.digest(args.states),
        "oracle inputs changed",
    )
    total = hits = prefix_hits = 0
    first = []
    with args.states.open("rb") as f:
        for trace, control in zip(
            ref.traces(args.trace), expected["results"], strict=True
        ):
            n = trace["rows"]
            h = torch.frombuffer(
                bytearray(f.read(n * 32768)), dtype=torch.float32
            ).reshape(n, 8192)
            model.pos = 0
            p = trace["prompt"]
            ids = trace["tokens"]
            require(trace["id"] == control["id"], "oracle order changed")
            for end in range(p, n):
                _, logits = model.advance(
                    h[model.pos : end], ids[model.pos + 1 : end + 1]
                )
                token = logits.argmax().item()
                want = control["chains"][end - p][0]
                if end == p:
                    first.append((trace["id"], want, token))
                hits += int(token == ids[end + 1])
                prefix_hits += int(token == want)
                total += 1
    return {
        "first": first,
        "first_matches": sum(a == b for _, a, b in first),
        "total": total,
        "reference_matches": prefix_hits,
        "target_matches": hits,
    }


class Target:
    def __init__(self, exe, path):
        self.proc = subprocess.Popen(
            [exe, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.meta = json.loads(self.proc.stdout.readline())

    def ask(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd).encode() + b"\n")
        self.proc.stdin.flush()
        msg = json.loads(self.proc.stdout.readline())
        n = msg["rows"]
        if n:
            buf = bytearray(self.proc.stdout.read(32768 * n))
            require(len(buf) == 32768 * n, "short HC response")
            msg["h"] = torch.frombuffer(buf, dtype=torch.float32).view(n, 8192)
        return msg

    def close(self):
        self.proc.stdin.close()
        try:
            require(self.proc.wait(timeout=20) == 0, "target failed")
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
            raise


def fit_experts(model):
    # Preserve shared parameters. A separate child of the exact BF16 draft.
    import qwen4_bench

    qwen4_bench.use_pure_python_tritium()
    from tritium.torch.qwen4_ptq import pack_trits_d2

    child = {}
    for key in EXPERTS:
        w = model.w[key]
        pieces = []
        scales = []
        for part in w.split(2, dim=0):
            residual = part.float().reshape(*part.shape[:-1], -1, 128)
            planes = []
            gains = []
            for _ in range(2):
                gain = residual.abs().mean(-1, keepdim=True)
                for _ in range(4):
                    mask = residual.abs() > gain * 0.5
                    gain = (residual.abs() * mask).sum(-1, keepdim=True) / mask.sum(
                        -1, keepdim=True
                    ).clamp_min(1)
                trits = residual.sign() * mask
                gain = gain.half()
                require(torch.isfinite(gain).all().item(), "invalid ternary scales")
                residual = residual - trits * gain.float()
                planes.append(pack_trits_d2(trits.flatten(-2)))
                gains.append(gain.squeeze(-1))
            pieces.append(torch.stack(planes, dim=1))
            scales.append(torch.stack(gains, dim=1))
        child[key + ".d2"] = torch.cat(pieces)
        child[key + ".scale"] = torch.cat(scales)
        print("fit", key, flush=True)
    return child


def compact_model(model, args):
    metadata = json.loads(args.compact.read_text())
    data = args.compact.with_suffix(".safetensors")
    require(
        metadata["geometry"] == "shifted-mtp-P2-G128-routed-v1"
        and metadata["parent"] == ref.digest(args.sidecar)
        and metadata["digest"] == ref.digest(data),
        "wrong compact draft parent or tensor digest",
    )
    model.compact = load_file(data, device=args.device)
    for key in EXPERTS:
        e, m, n = model.w.pop(key).shape
        codes = model.compact[key + ".d2"]
        scale = model.compact[key + ".scale"]
        require(
            codes.shape == (e, 2, m, n // 4)
            and codes.dtype == torch.uint8
            and scale.shape == (e, 2, m, n // 128)
            and scale.dtype == torch.float16
            and torch.isfinite(scale).all().item(),
            "invalid compact draft",
        )
        for part in codes.split(8):
            require(not (part & (part >> 1) & 0x55).any().item(), "reserved D2 digit")
    if args.device == "cuda":
        torch.cuda.empty_cache()


def make_model(args):
    draft, shared, rotary, inventory = ref.load(
        args.source, args.device, args.sidecar, args.preserved
    )
    expected = json.loads(args.oracle.read_text())
    require(expected["tensors"] == inventory, "draft or shared weights changed")
    model = Resident(draft, shared, rotary)
    return model


def check_target(target, args):
    # Identical forced decisions, final residual bytes and subsequent
    # continuation after every possible rollback point, including a full hit.
    for refrow in ref.traces(args.trace):
        seq = refrow["tokens"]
        target.ask(op="reset")
        for i in range(0, len(seq) - 1, 4):
            response = target.ask(op="forced", tokens=seq[i:-1][:4])
            for j, h in enumerate(response["h"]):
                require(
                    ref.blake3.blake3(
                        h.numpy().astype("<f4", copy=False).tobytes()
                    ).hexdigest()
                    == refrow["hc"][i + j],
                    f"forced state differs: {refrow['id']} position {i + j}",
                )
            offset = max(0, refrow["prompt"] - 1 - i)
            if offset < len(response["tokens"]):
                require(
                    response["tokens"][offset:] == seq[i + 1 + offset : i + 5],
                    "forced target mismatch",
                )
    prefix = [45, 77, 112, 413, 380, 18, 20, 42, 203]
    for hits in range(4):
        target.ask(op="reset")
        expected = target.ask(op="serial_step", tokens=prefix[:4])["tokens"]
        chain = [prefix[4]]
        for _ in range(3):
            chain.extend(target.ask(op="serial_step", tokens=chain[-1:])["tokens"])
        continuation = target.ask(op="serial_step", tokens=chain[-1:] + prefix[5:8])[
            "tokens"
        ]
        target.ask(op="reset")
        require(
            target.ask(op="serial_step", tokens=prefix[:4])["tokens"] == expected,
            "reset differs",
        )
        inputs = chain.copy()
        if hits < 3:
            inputs[hits + 1] = (inputs[hits + 1] + 1) % 248320
        result = target.ask(op="verify", tokens=inputs)
        require(
            result["position"] == 5 + hits
            and result["tokens"][:hits] == chain[1 : hits + 1],
            "incorrect state after verification",
        )
        seen = result["tokens"][-1:]
        for x in chain[hits + 1 :] + prefix[5:8]:
            seen.extend(target.ask(op="serial_step", tokens=[x])["tokens"])
        require(
            seen == chain[hits + 1 :] + continuation,
            "continuation after rollback differs",
        )
    print("forced replay and rollback pass", flush=True)


def compare(ref_row, row):
    require(
        ref_row["tokens"] == row["tokens"]
        and ref_row["prompt"] == row["prompt"]
        and ref_row["position"] == row["position"],
        "verified output or position mismatch",
    )


def bench(args, model):
    # These calibration requests are deliberately outside the measured inputs.
    calibration = [
        {"messages": [{"role": "user", "content": text}], "max_new_tokens": 40}
        for text in (
            "Give a four line poem about the ocean.",
            "Output the first 25 square numbers separated by spaces.",
            "Write a function to compute the sum of squares in Rust.",
        )
    ]
    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    require(requests and args.blocks > 0, "empty workload")
    target = Target(args.target, args.checkpoint)
    try:
        with args.out.open("x") as f:

            def record(**data):
                print(json.dumps(data, allow_nan=False), file=f, flush=True)

            record(
                load=target.meta,
                binary=ref.digest(args.target),
                draft=ref.digest(args.sidecar),
                compact=ref.digest(args.compact) if args.compact else None,
                requests=ref.digest(args.requests),
                gpu=torch.cuda.get_device_name(),
            )
            # Forced replay and deliberate mismatches at all three depths.
            check_target(target, args)
            for k in (0, 1, 2, 3):
                generate(target, model, calibration[0], k)
            costs = [0.0] * 4
            survival = [0.0] * 3
            seen = [0] * 4
            for request in calibration:
                control = generate(target, model, request, 0)
                times = control["times"]
                costs[0] += times[-1] - times[0]
                seen[0] += len(times) - 1
                for k in (1, 2, 3):
                    candidate = generate(target, model, request, k)
                    compare(control, candidate)
                    record(stage="calibration", **candidate)
                    for item in candidate["rounds"]:
                        if item["depth"] != k:
                            continue
                        costs[k] += item["seconds"]
                        seen[k] += 1
                        if k == 3:
                            for j in range(item["accepted"]):
                                survival[j] += 1
            costs = [c / n for c, n in zip(costs, seen, strict=True)]
            prior = [x / seen[3] for x in survival]
            # Always time a forced candidate too, even if adaptive selects off.
            chosen = max((1, 2, 3), key=lambda k: (1 + sum(prior[:k])) / costs[k])
            record(
                stage="policy",
                costs=costs,
                prior=prior,
                selected=policy(costs, prior, 100),
                forced=chosen,
            )
            print(
                "policy",
                costs,
                prior,
                policy(costs, prior, 100),
                "forced",
                chosen,
                flush=True,
            )
            for block in range(args.blocks):
                for leg, k in enumerate((0, chosen, chosen, 0)):
                    if leg == 0:
                        refs = []
                    for i, req in enumerate(requests):
                        row = generate(target, model, req, k)
                        record(stage="bench", block=block, leg=leg, id=req["id"], **row)
                        if leg == 0:
                            refs.append(row)
                        else:
                            compare(refs[i], row)
                    print("block", block, "leg", leg, "depth", k, flush=True)
            for req, control in zip(requests, refs, strict=True):
                candidate = generate(target, model, req, "auto", costs, prior)
                record(stage="adaptive", id=req["id"], **candidate)
                compare(control, candidate)
            record(stage="complete", peak=torch.cuda.max_memory_allocated())
    finally:
        target.close()


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sidecar", "preserved", "oracle", "trace", "states", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("target", "checkpoint", "requests", "compact"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--action", choices=["oracle", "bench", "fit"], required=True)
    parser.add_argument("--blocks", type=int, default=1)
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse()
    require(not args.out.exists(), "output already exists")
    if args.action == "bench":
        info = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,uuid,driver_version,vbios_version,power.limit,clocks.gr,clocks.mem,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=6,
            text=True,
        ).strip()
        jobs = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-compute-apps=pid,name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=6,
            text=True,
        ).splitlines()
        print("admission", info, jobs, flush=True)
        free, busy = map(int, info.split(",")[-2:])
        require(
            free >= 22000 and busy < 30 and all("kwin_wayland" in j for j in jobs),
            "4090 occupied: close other model sessions first",
        )
    model = make_model(args)
    if args.action == "fit":
        gate = check_oracle(model, args)
        require(
            gate["total"] and gate["reference_matches"] == gate["total"],
            "prefix parity failed",
        )
        path = args.out.with_suffix(".safetensors")
        require(not path.exists(), "refuse to overwrite draft")
        child = fit_experts(model)
        save_file(child, path)
        with args.out.open("x") as out:
            json.dump(
                {
                    "geometry": "shifted-mtp-P2-G128-routed-v1",
                    "parent": ref.digest(args.sidecar),
                    "digest": ref.digest(path),
                    "bytes": path.stat().st_size,
                    "control": gate,
                },
                out,
            )
        return
    if args.compact:
        compact_model(model, args)
    if args.action == "oracle":
        result = check_oracle(model, args)
        print(result, flush=True)
        with args.out.open("x") as out:
            json.dump(result, out)
        return
    require(
        args.device == "cuda" and args.target and args.checkpoint and args.requests,
        "bench needs CUDA target, checkpoint and requests",
    )
    bench(args, model)
    print(json.dumps(summarize(args.out)), flush=True)


def summarize(path):
    """Use paired *blocks*, not tokens, as independent time observations."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows[-1].get("stage") == "complete", "incomplete benchmark")
    measured = [r for r in rows if r.get("stage") == "bench"]
    runs = []
    for block in range(1 + max(r["block"] for r in measured)):
        legs = []
        for leg in range(4):
            batch = [r for r in measured if r["block"] == block and r["leg"] == leg]
            require(batch, "missing leg")
            n = sum(len(r["tokens"]) - int(r["tokens"][-1] in STOP) for r in batch)
            legs.append(n / sum(r["seconds"] for r in batch))
        runs.append(((legs[0] + legs[3]) / 2, (legs[1] + legs[2]) / 2))
    baseline, trial = map(statistics.mean, zip(*runs, strict=True))
    result = {
        "serial_tps": baseline,
        "trial_tps": trial,
        "ratio": trial / baseline,
        "blocks": runs,
    }
    if len(runs) == 5:
        delta = [b - a for a, b in runs]
        err = 2.776445 * statistics.stdev(delta) / (5**0.5)
        result["delta_ci95_tps"] = [
            statistics.mean(delta) - err,
            statistics.mean(delta) + err,
        ]
    return result


if __name__ == "__main__":
    main()
