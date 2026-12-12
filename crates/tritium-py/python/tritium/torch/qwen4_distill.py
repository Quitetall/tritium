"""Block-wise distillation of a Qwen4 ternary checkpoint, one decoder layer at a time.

The local option of ``docs/research/qwen4-distillation-plan-2026-12-09.md`` (section 8):
for each decoder layer ``i`` in a range, with the bf16 model as the teacher,

1. **teacher pass** -- the bf16 layer runs on the teacher stream ``X_T`` and writes its
   output ``Y_T`` (the next teacher stream) and, for the routing loss, its router logits;
2. **student** -- the same layer with the start checkpoint's tensors (trits and f16
   scales, Q8_0 linears, low-rank corrections) loaded through the checkpoint readers;
3. **train** the student's trainable parameters on the student stream ``X_S`` against
   ``Y_T`` (``||f_S(X_S) - Y_T||^2 / ||Y_T||^2``), optionally plus ``alpha`` times the
   local target ``f_T(X_S)`` and a routing-consistency loss (router-softmax KL,
   a top-k margin hinge on tokens whose teacher margin is at least ``delta``, and
   the top-k weight MSE);
4. **export** the layer to the output checkpoint (format v2; the routed experts'
   trits and canonical f16 scales, ``lowrank-correction`` factors, and the
   ``distilled-dense`` extension for trained bf16 tensors), read it back through the
   readers, and **propagate**: ``X_S <- f_S(X_S)`` with the written weights,
   ``X_T <- Y_T``. The next layer trains on the already-distilled student stream.

What can train (``DistillOptions.train``, groups of :data:`TRAINABLE_GROUPS`):

* ``scales``: the routed experts' G128 plane scales (exact gradient
  ``dL/ds_p = sum_group dL/dw * t_p``);
* ``latents``: straight-through estimation on a latent weight that starts at the
  *dequantized start checkpoint* (so the GPTQ codes are reproduced exactly, not
  re-derived from bf16), with the trits re-assigned to the exact nearest 2-plane code
  (:func:`.gpu_ternary_fit._assign_planes`) every ``reassign_every`` steps;
* ``lowrank``: a rank-``r`` ``U V`` per routed expert (LQER initialisation from the
  routed-token second moments, zero, or the start checkpoint's factors);
* ``router``, ``shared-gate``, ``norms`` / ``norms-mlp``, ``hc`` / ``hc-mlp``,
  ``deltanet-gates``: bf16 tensors with fp32 masters.

When nothing in the mixer half (PLE, the attention hyper-connection, attention /
DeltaNet) trains, the mixer half's output is computed once per layer and cached, and
training runs only the MLP half (:func:`mlp_half`); otherwise the whole layer runs
with autograd, the mixer half under activation checkpointing.

Streams live in memory-mapped files on the work directory (16 KiB per token each, so
they need not fit in host memory); a ``progress.json`` written after every layer makes
the run resumable per layer, and every layer's training is seeded by ``(seed, layer)``
so a resumed run is identical to an uninterrupted one.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from .gpu_ternary_fit import (
    GROUP_SIZE,
    MultiPlaneFit,
    _assign_planes,
    _canonical_scales,
    _deploy,
    _state_table,
    shrink_expert_statistics,
)
from .qwen4_corrections import (
    LOWRANK_EXTENSION,
    LOWRANK_MAX_RANK,
    LOWRANK_SCHEME,
    LOWRANK_U_SUFFIX,
    LOWRANK_V_SUFFIX,
    declare_extensions,
)
from .qwen4_ptq import (
    CHECKPOINT_FORMAT,
    LANGUAGE_PREFIX,
    DISTILLED_DENSE_EXTENSION,
    LAYER_PREFIX,
    LowRankCorrected,
    Q8Linear,
    TensorFit,
    TernaryCheckpointWriter,
    dequantized_overrides,
    read_ternary_layer,
)
from .ternary_corrections import fit_lowrank_correction, planes_dense

Pathish = Union[str, Path]

# ``DISTILLED_DENSE_EXTENSION`` (from :mod:`.qwen4_ptq`): the bf16 tensors listed in
# ``distilled_dense`` were trained and differ from the source checkpoint; readers must take
# them from the layer files.
DISTILL_ALGORITHM = "tritium.qwen4-blockwise-distill-1"
#: Manifest extensions :func:`layer_overrides` implements (the distiller's start checkpoint
#: is read through it). Anything else is refused, so a checkpoint feature this reader does
#: not implement is never silently read as something else.
READER_EXTENSIONS = ("q8_0-linears", LOWRANK_EXTENSION, DISTILLED_DENSE_EXTENSION)

EXPERTS = "mlp.experts"
EXPERT_TENSORS = (f"{EXPERTS}.gate_up_proj", f"{EXPERTS}.down_proj")
EXPERT_GROUPS = ("scales", "latents", "lowrank")

#: Trainable bf16 parameter groups, as regular expressions over layer-relative names.
#: The QSA indexer, the PLE projections / convolution and the frozen linears never train.
TRAINABLE_GROUPS: Dict[str, str] = {
    "router": r"^mlp\.gate\.weight$",
    "shared-gate": r"^mlp\.shared_expert_gate\.weight$",
    "norms": r"^(attn|mlp)_hyper_connection\.hc_norm\.weight$|^linear_attn\.norm\.weight$"
    r"|^self_attn\.(q|k)_norm\.weight$|^ple\.norm_(key|query|conv)\.weight$",
    "norms-mlp": r"^mlp_hyper_connection\.hc_norm\.weight$",
    "hc": r"^(attn|mlp)_hyper_connection\.",
    "hc-mlp": r"^mlp_hyper_connection\.",
    "deltanet-gates": r"^linear_attn\.(in_proj_a\.weight|in_proj_b\.weight|A_log|dt_bias)$",
}
#: Layer-relative prefixes of the MLP half (everything else is the mixer half).
MLP_HALF = ("mlp_hyper_connection.", "mlp.")


def _log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Checkpoint readers (the ``distilled-dense`` extension)


def read_manifest(directory: Pathish) -> dict:
    return json.loads((Path(directory) / "tritium-ternary.json").read_text())


def check_extensions(manifest: Mapping[str, object], known: Sequence[str] = READER_EXTENSIONS, *, where="") -> List[str]:
    """The manifest's ``extensions``; raises ``ValueError`` on any this reader does not know."""

    listed = list(manifest.get("extensions") or ())
    unknown = [name for name in listed if name not in known]
    if unknown:
        raise ValueError(f"{where or 'checkpoint'}: unsupported extensions {unknown} (this reader knows {list(known)})")
    return listed


def distilled_dense_names(manifest: Mapping[str, object], index: int) -> List[str]:
    """Layer-relative names of layer ``index``'s trained bf16 tensors (empty without the extension)."""

    if DISTILLED_DENSE_EXTENSION not in (manifest.get("extensions") or ()):
        return []
    prefix = LAYER_PREFIX.format(index)
    return [name[len(prefix) :] for name in manifest.get("distilled_dense") or () if name.startswith(prefix)]


def read_distilled_dense(directory: Pathish, index: int, manifest: Optional[Mapping[str, object]] = None) -> Dict[str, torch.Tensor]:
    """``{layer-relative name: tensor}`` of the ``distilled-dense`` tensors of layer ``index``
    (empty when the manifest does not declare the extension)."""

    from safetensors import safe_open

    manifest = read_manifest(directory) if manifest is None else manifest
    names = distilled_dense_names(manifest, index)
    if not names:
        return {}
    prefix = LAYER_PREFIX.format(index)
    out = {}
    with safe_open(str(Path(directory) / f"layer-{index:02d}.safetensors"), framework="pt") as handle:
        present = set(handle.keys())
        for name in names:
            if prefix + name not in present:
                raise ValueError(f"layer {index}: distilled tensor {name} is listed but not stored")
            out[name] = handle.get_tensor(prefix + name)
    return out


def apply_distilled_dense(
    parameters: Mapping[str, nn.Parameter], directory: Pathish, index: int, manifest: Optional[Mapping[str, object]] = None
) -> Dict[str, torch.Tensor]:
    """Copy layer ``index``'s ``distilled-dense`` tensors into ``parameters`` (a layer's
    ``named_parameters()``); returns the replaced values for :func:`restore_parameters`."""

    saved = {}
    for name, value in read_distilled_dense(directory, index, manifest).items():
        parameter = parameters[name]
        saved[name] = parameter.detach().clone()
        parameter.data.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
    return saved


def restore_parameters(parameters: Mapping[str, nn.Parameter], saved: Mapping[str, torch.Tensor]) -> None:
    for name, value in saved.items():
        parameters[name].data.copy_(value)


def _moved(value, device):
    if isinstance(value, tuple):
        return tuple(_moved(item, device) for item in value)
    if isinstance(value, Q8Linear):
        return Q8Linear(value.q.to(device), value.d.to(device))
    if isinstance(value, LowRankCorrected):
        return LowRankCorrected(_moved(value.base, device), value.u.to(device), value.v.to(device))
    return value.to(device)


def _expert_slice(value, start: int, stop: int):
    """Experts ``start:stop`` of a stored routed-expert tensor (planes first)."""

    if isinstance(value, LowRankCorrected):
        return LowRankCorrected(_expert_slice(value.base, start, stop), value.u[start:stop], value.v[start:stop])
    trits, scales = value
    return trits[:, start:stop], scales[:, start:stop]


def dense_value(value, dtype=torch.bfloat16, device=None, chunk: int = 16) -> torch.Tensor:
    """:func:`.qwen4_ptq.dequantized_overrides` of one stored value, computed on ``device``;
    routed experts go ``chunk`` experts at a time, bounding the f32 transients."""

    device = torch.device(device) if device is not None else None
    base = value.base if isinstance(value, LowRankCorrected) else value
    if isinstance(base, tuple) and base[0].ndim == 4:
        experts = base[0].shape[1]
        out = torch.empty(base[0].shape[1:], dtype=dtype, device=device or base[0].device)
        for start in range(0, experts, chunk):
            part = _expert_slice(value, start, min(experts, start + chunk))
            if device is not None:
                part = _moved(part, device)
            out[start : start + chunk] = dequantized_overrides({"w": part}, dtype)["w"]
        return out
    if device is not None:
        value = _moved(value, device)
    return dequantized_overrides({"w": value}, dtype)["w"]


def layer_overrides(
    directory: Pathish,
    index: int,
    manifest: Optional[Mapping[str, object]] = None,
    dtype=torch.bfloat16,
    device=None,
) -> Dict[str, torch.Tensor]:
    """Every tensor of layer ``index`` that a checkpoint replaces: the dequantized ternary /
    Q8_0 tensors (low-rank corrections folded in) and the ``distilled-dense`` tensors,
    dequantized on ``device`` (default: where they were read, the CPU)."""

    out = {name: dense_value(value, dtype, device) for name, value in read_ternary_layer(directory, index).items()}
    for name, value in read_distilled_dense(directory, index, manifest).items():
        out[name] = value.to(device=device, dtype=dtype) if device is not None else value.to(dtype)
    return out


# ---------------------------------------------------------------------------
# Routing capture for the evaluator (forced routing)


@contextlib.contextmanager
def record_routes(layer: nn.Module):
    """Collect ``(scores, indices)`` of every call of the layer's router, in call order."""

    routes: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def hook(_module, _args, output):
        routes.append((output[1].detach(), output[2].detach()))

    handle = layer.mlp.gate.register_forward_hook(hook)
    try:
        yield routes
    finally:
        handle.remove()


@contextlib.contextmanager
def forced_routes(layer: nn.Module, route: Tuple[torch.Tensor, torch.Tensor]):
    """Make the router return ``route`` (reference expert weights and indices) while
    still computing its own logits: the error study's ``route: forced``."""

    scores, indices = route

    def hook(_module, _args, output):
        return output[0], scores, indices

    handle = layer.mlp.gate.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# The decoder layer in two halves


def mixer_half(layer: nn.Module, hidden: torch.Tensor, position_embeddings, attention_mask, ple_ids) -> torch.Tensor:
    """``Qwen4MoeTextDecoderLayer.forward`` up to the MLP hyper-connection (no cache)."""

    if layer.ple is not None:
        hidden = hidden + layer.ple(hidden, ple_ids, None, conv_mask=None)
    hidden, hyper_input, injection_weights = layer.attn_hyper_connection(hidden)
    if layer.layer_type == "linear_attention":
        hidden = layer.linear_attn(hidden, cache=None, attention_mask=None)
    else:
        hidden, _ = layer.self_attn(hidden, position_embeddings, attention_mask=attention_mask, cache=None)
    injection = hidden.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def mlp_half(
    layer: nn.Module,
    hidden: torch.Tensor,
    experts: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rest of the layer: ``(output, router logits [tokens, experts])``. ``experts``
    replaces the routed-expert call (default: the module's own forward)."""

    hidden, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden)
    mlp = layer.mlp
    batch, length, width = hidden.shape
    rows = hidden.view(-1, width)
    shared = mlp.shared_expert(rows)
    logits, weights, selected = mlp.gate(rows)
    routed = (experts or mlp.experts)(rows, selected, weights)
    shared = torch.sigmoid(mlp.shared_expert_gate(rows)) * shared
    out = (routed + shared).reshape(batch, length, width)
    injection = out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2), logits


def is_mlp_half(name: str) -> bool:
    return name.startswith(MLP_HALF)


# ---------------------------------------------------------------------------
# Differentiable routed experts


class _Permute(torch.autograd.Function):
    """Row permutation whose backward is the inverse permutation (no atomics)."""

    @staticmethod
    def forward(ctx, x, permutation, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, permutation)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


class _ExpertMLP(torch.autograd.Function):
    """SwiGLU experts over rows sorted by expert: ``down(silu(gate x) * up x)``.

    ``w_gu [E, 2I, H]`` (gate rows first) and ``w_dn [E, H, I]``. The backward writes
    each expert's weight gradient into one buffer per tensor, so the cost is one
    gradient of the weights' size, not one per expert (autograd through per-expert
    slices would allocate a full-size gradient for every expert)."""

    @staticmethod
    def forward(ctx, x, w_gu, w_dn, counts):
        out = x.new_empty(x.shape[0], w_dn.shape[1])
        pre = x.new_empty(x.shape[0], w_gu.shape[1])
        offset = 0
        for expert, count in enumerate(counts):
            if count:
                segment = x[offset : offset + count]
                gate_up = nn.functional.linear(segment, w_gu[expert])
                pre[offset : offset + count] = gate_up
                gate, up = gate_up.chunk(2, dim=-1)
                out[offset : offset + count] = nn.functional.linear(nn.functional.silu(gate) * up, w_dn[expert])
            offset += count
        ctx.counts = counts
        ctx.save_for_backward(x, w_gu, w_dn, pre)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w_gu, w_dn, pre = ctx.saved_tensors
        want_x, want_gu, want_dn = ctx.needs_input_grad[:3]
        grad_x = torch.zeros_like(x) if want_x else None
        grad_gu = torch.zeros_like(w_gu) if want_gu else None
        grad_dn = torch.zeros_like(w_dn) if want_dn else None
        compute = torch.promote_types(x.dtype, torch.float32)  # the SiLU derivative at >= fp32
        offset = 0
        for expert, count in enumerate(ctx.counts):
            if not count:
                continue
            rows = slice(offset, offset + count)
            offset += count
            gate, up = pre[rows].to(compute).chunk(2, dim=-1)
            sigmoid = torch.sigmoid(gate)
            silu = gate * sigmoid
            d_out = grad_out[rows]
            if want_dn:
                grad_dn[expert] = d_out.T @ (silu * up).to(d_out.dtype)
            d_hidden = (d_out @ w_dn[expert]).to(compute)
            d_gate = d_hidden * up * (sigmoid * (1 + gate * (1 - sigmoid)))
            d_gate_up = torch.cat([d_gate, d_hidden * silu], dim=-1).to(x.dtype)
            if want_gu:
                grad_gu[expert] = d_gate_up.T @ x[rows]
            if want_x:
                grad_x[rows] = d_gate_up @ w_gu[expert]
        return grad_x, grad_gu, grad_dn, None


def routed_experts_train(
    hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
) -> torch.Tensor:
    """Differentiable, deterministic routed-expert forward (``Qwen4MoeTextExperts`` math):
    rows are sorted by expert, run by :class:`_ExpertMLP`, permuted back to their (token,
    slot) order and summed over the slots, so no atomic scatter is involved."""

    tokens, top_k = top_k_index.shape
    experts = w_gu.shape[0]
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    counts = torch.bincount(flat, minlength=experts)[:experts].tolist()
    slots = hidden[:, None, :].expand(tokens, top_k, hidden.shape[-1]).reshape(tokens * top_k, -1)
    out = _ExpertMLP.apply(_Permute.apply(slots, order, inverse), w_gu, w_dn, counts)
    out = _Permute.apply(out, inverse, order).view(tokens, top_k, -1)
    return (out * top_k_weights[..., None].to(out.dtype)).sum(dim=1)


class _PlaneWeight(torch.autograd.Function):
    """``W = sum_p s_p t_p (+ U V)`` per G128 group, materialised in ``dtype``.

    Gradients: the scales get the exact ``sum_group dL/dW * t_p`` (LSQ-style); the latent
    weight gets ``dL/dW`` straight through (the trits are a function of the latent only at
    re-assignment); ``U`` and ``V`` get ``dL/dW V^T`` and ``U^T dL/dW``. The trits stay
    int8 and nothing of the weights' size is saved for the backward."""

    @staticmethod
    def forward(ctx, scales, latent, u, v, trits, dtype, chunk):
        experts = trits.shape[1]
        out = torch.empty(trits.shape[1:], dtype=dtype, device=trits.device)
        for start in range(0, experts, chunk):
            stop = min(experts, start + chunk)
            weight = planes_dense(trits[:, start:stop], scales[:, start:stop])
            if u is not None:
                weight = weight + torch.matmul(u[start:stop], v[start:stop])
            out[start:stop] = weight.to(dtype)
        ctx.chunk = chunk
        ctx.has_latent = latent is not None
        ctx.save_for_backward(scales, trits, u, v)
        return out

    @staticmethod
    def backward(ctx, grad):
        scales, trits, u, v = ctx.saved_tensors
        want_scales, want_latent, want_u, want_v = ctx.needs_input_grad[:4]
        planes, experts, rows, columns = trits.shape
        groups = columns // GROUP_SIZE
        grad_scales = torch.zeros_like(scales) if want_scales else None
        compute = torch.promote_types(scales.dtype, torch.float32)
        grad_latent = grad.to(compute) if want_latent else None
        grad_u = torch.zeros_like(u) if want_u else None
        grad_v = torch.zeros_like(v) if want_v else None
        for start in range(0, experts, ctx.chunk):
            stop = min(experts, start + ctx.chunk)
            g = grad[start:stop].to(compute)
            if want_scales:
                grouped = g.reshape(stop - start, rows, groups, GROUP_SIZE)
                for plane in range(planes):
                    t = trits[plane, start:stop].reshape(stop - start, rows, groups, GROUP_SIZE).to(compute)
                    grad_scales[plane, start:stop] = (grouped * t).sum(dim=-1)
            if want_u:
                grad_u[start:stop] = torch.matmul(g, v[start:stop].transpose(-1, -2))
            if want_v:
                grad_v[start:stop] = torch.matmul(u[start:stop].transpose(-1, -2), g)
        return grad_scales, grad_latent, grad_u, grad_v, None, None, None


@dataclass
class ExpertTensor:
    """One routed-expert tensor under training: int8 trits ``[P, E, R, C]``, fp32 master
    scales ``[P, E, R, C/128]``, the optional STE latent ``[E, R, C]`` and the optional
    fp32 factors ``U [E, R, r]``, ``V [E, r, C]``."""

    name: str
    trits: torch.Tensor
    scales: torch.Tensor
    latent: Optional[torch.Tensor] = None
    u: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    #: Experts per chunk in the element-wise passes (bounds the transient memory).
    chunk: int = 16

    def dense(self, dtype=torch.bfloat16) -> torch.Tensor:
        return _PlaneWeight.apply(self.scales, self.latent, self.u, self.v, self.trits, dtype, self.chunk)

    @torch.no_grad()
    def dequantized(self) -> torch.Tensor:
        """f32 ``sum_p s_p t_p`` (no low-rank term), chunked."""

        out = torch.empty(self.trits.shape[1:], dtype=torch.float32, device=self.trits.device)
        for start in range(0, self.trits.shape[1], self.chunk):
            stop = min(self.trits.shape[1], start + self.chunk)
            out[start:stop] = planes_dense(self.trits[:, start:stop], self.scales[:, start:stop])
        return out


def _groups_last(tensor: torch.Tensor) -> torch.Tensor:
    """``[P, n, R, G(, L)] -> [n * R * G, P(, L)]`` (planes moved last, or before ``L``)."""

    if tensor.ndim == 4:
        return tensor.permute(1, 2, 3, 0).reshape(-1, tensor.shape[0])
    planes, n, rows, groups, length = tensor.shape
    return tensor.permute(1, 2, 3, 0, 4).reshape(-1, planes, length)


@torch.no_grad()
def assign_codes(latent: torch.Tensor, scales: torch.Tensor, chunk: int = 16) -> torch.Tensor:
    """Exact nearest-code trits ``[P, E, R, C]`` of ``latent [E, R, C]`` under the f16-deployed
    ``scales [P, E, R, G]`` (:func:`.gpu_ternary_fit._assign_planes`, lowest state on ties)."""

    planes, experts, rows, groups = scales.shape
    table = _state_table(planes, latent.device)
    deployed = _deploy(scales.detach())
    out = torch.empty(planes, experts, rows, groups * GROUP_SIZE, dtype=torch.int8, device=latent.device)
    for start in range(0, experts, chunk):
        stop = min(experts, start + chunk)
        count = stop - start
        weights = latent[start:stop].detach().reshape(-1, GROUP_SIZE)
        codes = _assign_planes(weights, _groups_last(deployed[:, start:stop]), table)  # [N, P, 128]
        codes = codes.reshape(count, rows, groups, planes, GROUP_SIZE).permute(3, 0, 1, 2, 4)
        out[:, start:stop] = codes.reshape(planes, count, rows, groups * GROUP_SIZE)
    return out


@torch.no_grad()
def reassign(tensor: ExpertTensor) -> float:
    """Re-ternarize ``tensor``'s trits from its latent; returns the fraction of weights
    whose code changed."""

    new = assign_codes(tensor.latent, tensor.scales, tensor.chunk)
    changed = float((new != tensor.trits).any(dim=0).double().mean())
    tensor.trits.copy_(new)
    return changed


@torch.no_grad()
def canonical_planes(trits: torch.Tensor, scales: torch.Tensor, chunk: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Canonical form of a fit (format v2): f16 scales non-negative and descending per
    group, the trit planes permuted and signed to match (the same value for 1-2 planes)."""

    planes, experts, rows, columns = trits.shape
    groups = columns // GROUP_SIZE
    out_trits = torch.empty_like(trits)
    out_scales = torch.empty(scales.shape, dtype=torch.float16, device=scales.device)
    for start in range(0, experts, chunk):
        stop = min(experts, start + chunk)
        count = stop - start
        s = _groups_last(scales[:, start:stop].double())  # [N, P]
        t = _groups_last(trits[:, start:stop].reshape(planes, count, rows, groups, GROUP_SIZE))  # [N, P, L]
        deployed, permuted = _canonical_scales(s, t.transpose(1, 2))  # [N, P], [N, L, P]
        out_scales[:, start:stop] = deployed.to(torch.float16).reshape(count, rows, groups, planes).permute(3, 0, 1, 2)
        out_trits[:, start:stop] = (
            permuted.reshape(count, rows, groups, GROUP_SIZE, planes).permute(4, 0, 1, 2, 3).reshape(planes, count, rows, columns)
        )
    return out_trits, out_scales


@torch.no_grad()
def finalize_expert(tensor: ExpertTensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """What is exported: ``(trits int8, scales f16, U bf16 | None, V bf16 | None)``. The
    scales are rounded to f16 first and, with a latent, the trits re-assigned under the
    rounded scales, so the exported model is the exact nearest-code model."""

    trits = tensor.trits
    if tensor.latent is not None:
        trits = assign_codes(tensor.latent, tensor.scales, tensor.chunk)
    trits, scales = canonical_planes(trits, _deploy(tensor.scales.detach()), tensor.chunk)
    u = tensor.u.detach().to(torch.bfloat16).contiguous() if tensor.u is not None else None
    v = tensor.v.detach().to(torch.bfloat16).contiguous() if tensor.v is not None else None
    return trits, scales, u, v


class LatentAdam:
    """Adam for the STE latents with moments in ``moment_dtype`` (bf16 halves their
    memory: 805 M latents per layer), updated chunk by chunk over the experts."""

    def __init__(self, params: Sequence[torch.Tensor], *, betas=(0.9, 0.95), eps=1e-12, moment_dtype=torch.bfloat16, chunk=16):
        self.params = list(params)
        self.betas = betas
        self.eps = eps
        self.chunk = chunk
        self.m = [torch.zeros_like(p, dtype=moment_dtype) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=moment_dtype) for p in self.params]
        self.steps = 0

    @torch.no_grad()
    def step(self, lr: float) -> None:
        self.steps += 1
        b1, b2 = self.betas
        c1 = 1 - b1**self.steps
        c2 = 1 - b2**self.steps
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            for start in range(0, p.shape[0], self.chunk):
                rows = slice(start, start + self.chunk)
                g = p.grad[rows].float()
                m32 = m[rows].float().mul_(b1).add_(g, alpha=1 - b1)
                v32 = v[rows].float().mul_(b2).addcmul_(g, g, value=1 - b2)
                m[rows] = m32.to(m.dtype)
                v[rows] = v32.to(v.dtype)
                p[rows] -= lr * (m32 / c1) / ((v32 / c2).sqrt() + self.eps)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


# ---------------------------------------------------------------------------
# Objective


@dataclass(frozen=True)
class LossWeights:
    alpha: float = 0.0
    route_kl: float = 0.0
    route_margin: float = 0.0
    route_weight: float = 0.0
    route_delta: float = 0.0625

    @property
    def routing(self) -> bool:
        return bool(self.route_kl or self.route_margin or self.route_weight)


def routing_terms(z_s: torch.Tensor, z_t: torch.Tensor, top_k: int, delta: float) -> Dict[str, torch.Tensor]:
    """Per the plan's ``R_l``, from router logits ``[tokens, experts]``: ``kl`` =
    ``KL(softmax z_T || softmax z_S)``; ``margin`` = the hinge
    ``max(0, delta - (min_{K_T} z_S - max_{not K_T} z_S))`` on tokens whose teacher
    k/k+1 margin is at least ``delta`` (summed over those, divided by all tokens); ``weight``
    = MSE of the top-k weights renormalised over the teacher's set ``K_T``; and, without
    gradient, ``flip`` = share of tokens whose top-k set differs."""

    zs = z_s.float()
    zt = z_t.float()
    log_t = torch.log_softmax(zt, dim=-1)
    log_s = torch.log_softmax(zs, dim=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1).mean()
    top = zt.topk(top_k + 1, dim=-1)
    chosen = top.indices[:, :top_k]
    teacher_margin = top.values[:, top_k - 1] - top.values[:, top_k]
    inside = torch.zeros_like(zs, dtype=torch.bool).scatter_(1, chosen, True)
    lowest_in = zs.masked_fill(~inside, float("inf")).amin(dim=-1)
    highest_out = zs.masked_fill(inside, float("-inf")).amax(dim=-1)
    hinge = torch.relu(delta - (lowest_in - highest_out)) * (teacher_margin >= delta)
    p_t = log_t.exp().gather(1, chosen)
    p_s = log_s.exp().gather(1, chosen)
    weight = ((p_s / p_s.sum(-1, keepdim=True) - p_t / p_t.sum(-1, keepdim=True)) ** 2).sum(-1).mean()
    with torch.no_grad():
        own = zs.topk(top_k, dim=-1).indices.sort(dim=-1).values
        flip = (own != chosen.sort(dim=-1).values).any(dim=-1).float().mean()
    return dict(kl=kl, margin=hinge.sum() / max(1, zs.shape[0]), weight=weight, flip=flip)


def block_objective(
    y: torch.Tensor,
    target: torch.Tensor,
    weights: LossWeights,
    *,
    local_target: Optional[torch.Tensor] = None,
    z_s: Optional[torch.Tensor] = None,
    z_t: Optional[torch.Tensor] = None,
    top_k: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """``||y - Y_T||^2 / ||Y_T||^2 + alpha ||y - f_T(X_S)||^2 / ||f_T(X_S)||^2 + R``."""

    y32 = y.float()
    t32 = target.float()
    hidden = ((y32 - t32) ** 2).sum() / (t32 * t32).sum().clamp_min(1e-30)
    total = hidden
    terms = dict(hidden=float(hidden.detach()))
    if weights.alpha and local_target is not None:
        l32 = local_target.float()
        local = ((y32 - l32) ** 2).sum() / (l32 * l32).sum().clamp_min(1e-30)
        total = total + weights.alpha * local
        terms["local"] = float(local.detach())
    if weights.routing and z_s is not None and z_t is not None:
        r = routing_terms(z_s, z_t, top_k, weights.route_delta)
        total = total + weights.route_kl * r["kl"] + weights.route_margin * r["margin"] + weights.route_weight * r["weight"]
        terms.update({f"route_{key}": float(value.detach()) for key, value in r.items()})
    terms["total"] = float(total.detach())
    return total, terms


# ---------------------------------------------------------------------------
# Memory-mapped streams


class StreamFile:
    """A ``[sequences, length, width]`` bf16 array in a file (``numpy.memmap``)."""

    def __init__(self, path: Pathish, shape: Sequence[int], *, create: bool = False) -> None:
        self.path = Path(path)
        self.shape = tuple(int(d) for d in shape)
        if not create and self.path.stat().st_size != math.prod(self.shape) * 2:
            raise ValueError(f"{self.path}: size does not match {self.shape}")
        self.array = np.memmap(self.path, dtype=np.int16, mode="w+" if create else "r+", shape=self.shape)

    def read(self, start: int, stop: int) -> torch.Tensor:
        return torch.from_numpy(np.array(self.array[start:stop])).view(torch.bfloat16)

    def write(self, start: int, value: torch.Tensor) -> None:
        rows = value.detach().to("cpu", torch.bfloat16).contiguous().view(torch.int16).numpy()
        self.array[start : start + rows.shape[0]] = rows

    def close(self) -> None:
        if self.array is not None:
            self.array.flush()
            self.array = None


# ---------------------------------------------------------------------------
# Options


def parse_groups(spec: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    names = [name.strip() for name in (spec.split(",") if isinstance(spec, str) else spec) if name.strip()]
    unknown = [name for name in names if name not in EXPERT_GROUPS and name not in TRAINABLE_GROUPS]
    if unknown:
        raise ValueError(f"unknown trainable groups {unknown}; known: {list(EXPERT_GROUPS) + list(TRAINABLE_GROUPS)}")
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True)
class DistillOptions:
    """Hyperparameters (defaults: EfficientQAT Block-AP's 2-bit setting where it has one)."""

    train: Tuple[str, ...] = ("scales", "latents", "router")
    epochs: int = 2
    batch_sequences: int = 2
    micro_sequences: int = 1
    lr_scales: float = 1e-4
    lr_latents: float = 2e-5
    lr_lowrank: float = 1e-4
    lr_dense: float = 2e-5
    #: Cosine schedule floor, as a fraction of each learning rate.
    final_lr: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    reassign_every: int = 16
    lowrank_rank: int = 0
    #: ``lqer`` (activation-weighted SVD of ``W - W_hat``), ``zero`` (``U = 0``), or
    #: ``checkpoint`` (the start checkpoint's factors; refused if it has none).
    lowrank_init: str = "lqer"
    lowrank_damp: float = 1e-4
    expert_prior_tokens: float = 128.0
    loss: LossWeights = LossWeights()
    grad_clip: float = 0.0
    latent_moments: str = "bfloat16"
    #: Keep the start layer if training made its held-out objective worse.
    accept_on_held_out: bool = True
    checkpoint_mixer: bool = True
    seed: int = 0
    expert_chunk: int = 16

    def __post_init__(self) -> None:
        object.__setattr__(self, "train", parse_groups(self.train))
        if self.batch_sequences % self.micro_sequences:
            raise ValueError("batch_sequences must be a multiple of micro_sequences")
        if "lowrank" in self.train and not 0 < self.lowrank_rank <= LOWRANK_MAX_RANK:
            raise ValueError(f"lowrank needs 0 < lowrank_rank <= {LOWRANK_MAX_RANK}")
        if "lowrank" not in self.train and self.lowrank_rank:
            raise ValueError("lowrank_rank without the lowrank group")
        if self.lowrank_init not in ("lqer", "zero", "checkpoint"):
            raise ValueError("lowrank_init must be lqer, zero or checkpoint")
        if "latents" in self.train and self.reassign_every <= 0:
            raise ValueError("latents need reassign_every > 0")
        if self.latent_moments not in ("bfloat16", "float32"):
            raise ValueError("latent_moments must be bfloat16 or float32")

    def dense_patterns(self) -> List[str]:
        return [TRAINABLE_GROUPS[name] for name in self.train if name in TRAINABLE_GROUPS]

    def describe(self) -> dict:
        out = dataclasses.asdict(self)
        out["train"] = list(self.train)
        out["betas"] = list(self.betas)
        return out


def trainable_dense_names(layer: nn.Module, options: DistillOptions) -> List[str]:
    patterns = [re.compile(pattern) for pattern in options.dense_patterns()]
    return [
        name
        for name, _ in layer.named_parameters()
        if not name.startswith(EXPERTS + ".") and any(p.search(name) for p in patterns)
    ]


# ---------------------------------------------------------------------------
# Small helpers


@contextlib.contextmanager
def _swapped(layer: nn.Module, tensors: Mapping[str, torch.Tensor]):
    """Temporarily replace parameters by (differentiable) tensors, as ``functional_call``."""

    saved = []
    for name, value in tensors.items():
        module_name, _, parameter = name.rpartition(".")
        module = layer.get_submodule(module_name) if module_name else layer
        saved.append((module, parameter, module._parameters[parameter]))
        module._parameters[parameter] = value
    try:
        yield
    finally:
        for module, parameter, old in reversed(saved):
            module._parameters[parameter] = old


@contextlib.contextmanager
def deterministic(enabled: bool):
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def _layer_seed(seed: int, layer: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{layer}".encode()).digest()[:8], "little") & ((1 << 63) - 1)


def _cosine(step: int, total: int, floor: float) -> float:
    if total <= 1:
        return 1.0
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * step / (total - 1)))


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def parse_layer_range(spec: str, layers: int) -> Tuple[int, int]:
    first, _, last = spec.partition("-")
    first, last = int(first), int(last or first)
    if not 0 <= first <= last < layers:
        raise ValueError(f"layer range {spec!r} outside 0..{layers - 1}")
    return first, last


def held_out_split(sequences: int, held_out: int) -> Tuple[List[int], List[int]]:
    """``(train, held)`` sequence indices: ``held_out`` evenly spaced sequences are held out."""

    if not 0 < held_out < sequences:
        raise ValueError("need 0 < held_out < sequences")
    held = sorted(set(torch.linspace(0, sequences - 1, held_out).round().long().tolist()))
    train = [index for index in range(sequences) if index not in set(held)]
    return train, held


# ---------------------------------------------------------------------------
# The driver


@dataclass
class _Layer:
    """Per-layer working state."""

    index: int
    experts: Dict[str, ExpertTensor] = field(default_factory=dict)
    masters: Dict[str, torch.Tensor] = field(default_factory=dict)
    start: Dict[str, object] = field(default_factory=dict)
    held_target: List[torch.Tensor] = field(default_factory=list)
    held_local: List[torch.Tensor] = field(default_factory=list)
    held_logits: List[torch.Tensor] = field(default_factory=list)
    statistics: Optional[object] = None
    start_dense: Dict[str, torch.Tensor] = field(default_factory=dict)
    seconds: Dict[str, float] = field(default_factory=dict)


class BlockwiseDistiller:
    """Runs the block-wise distillation over ``layers`` (``(first, last)``).

    ``source`` is a :class:`.qwen4_ptq.Qwen4LayerSource` over the bf16 model (with the
    n-gram rows of every token used); ``runner`` a :class:`.qwen4_ptq.Qwen4ChunkRunner`
    over the training sequences followed by the held-out sequences, ``micro_sequences``
    per chunk. Layers before ``first`` run as the bf16 model on both streams.
    """

    def __init__(
        self,
        *,
        config,
        source,
        runner,
        train_sequences: int,
        held_sequences: int,
        start: Pathish,
        out: Pathish,
        work: Pathish,
        layers: Tuple[int, int],
        options: DistillOptions,
        device: Union[str, torch.device] = "cuda",
        run_deterministic: bool = True,
        identity: Optional[Mapping[str, object]] = None,
        stop_after: Optional[int] = None,
        keep_streams: bool = False,
        log: Callable[[str], None] = _log,
    ) -> None:
        self.config = config
        self.source = source
        self.runner = runner
        self.options = options
        self.device = torch.device(device)
        self.start = Path(start)
        self.out = Path(out)
        self.work = Path(work)
        self.first, self.last = layers
        self.det = run_deterministic
        self.stop_after = stop_after
        self.keep_streams = keep_streams
        self.log = log
        micro = options.micro_sequences
        if train_sequences % micro or held_sequences % micro:
            raise ValueError("the training and held-out sequence counts must be multiples of micro_sequences")
        self.train_chunks = list(range(train_sequences // micro))
        self.held_chunks = list(range(train_sequences // micro, (train_sequences + held_sequences) // micro))
        self.sequences = train_sequences + held_sequences
        self.length = int(runner.input_ids.shape[1])
        self.width = config.hc_count * config.hidden_size
        self.top_k = config.num_experts_per_tok
        self.dtype = getattr(source, "dtype", torch.bfloat16)
        if getattr(config, "hidden_act", "silu") != "silu":
            raise ValueError("the expert backward assumes SiLU")
        self.start_manifest = read_manifest(self.start)
        check_extensions(self.start_manifest, where=str(self.start))
        identity = dict(identity or {})
        identity.update(
            start=str(self.start),
            first=self.first,
            train_sequences=train_sequences,
            held_sequences=held_sequences,
            length=self.length,
            options=options.describe(),
        )
        self.identity = identity
        self.hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.work / "progress.json"
        self.writer = TernaryCheckpointWriter(self.out, self.start_manifest.get("source", ""))
        #: Per written layer: full names of its ``distilled-dense`` tensors.
        self.layer_distilled: Dict[int, List[str]] = {}

    # -- streams ------------------------------------------------------------

    def _stream(self, name: str, *, create: bool = False, width: Optional[int] = None) -> StreamFile:
        return StreamFile(self.work / name, (self.sequences, self.length, width or self.width), create=create)

    def _rows(self, chunk: int) -> Tuple[int, int]:
        micro = self.options.micro_sequences
        return chunk * micro, (chunk + 1) * micro

    def _read(self, stream: StreamFile, chunk: int) -> torch.Tensor:
        return stream.read(*self._rows(chunk)).to(device=self.device, dtype=self.dtype)

    def _write(self, stream: StreamFile, chunk: int, value: torch.Tensor) -> None:
        stream.write(self._rows(chunk)[0], value)

    @property
    def all_chunks(self) -> List[int]:
        return self.train_chunks + self.held_chunks

    # -- progress -----------------------------------------------------------

    def _load_progress(self) -> dict:
        if self.progress_path.exists():
            progress = json.loads(self.progress_path.read_text())
            if progress.get("hash") != self.hash:
                raise SystemExit(
                    f"{self.progress_path} belongs to a run with different options or data; "
                    "use a new --work directory (or delete it to start over)"
                )
            self.log(f"resuming at layer {progress['next_layer']} ({len(progress['records'])} layers distilled)")
            manifest_path = self.out / "tritium-ternary.json"
            if manifest_path.exists():
                written = json.loads(manifest_path.read_text())
                for key, records in (written.get("layers") or {}).items():
                    self.writer.layers[int(key)] = records
                for index in self.writer.layers:
                    prefix = LAYER_PREFIX.format(index)
                    self.layer_distilled[index] = [n for n in written.get("distilled_dense") or () if n.startswith(prefix)]
            return progress
        if self.out.resolve() == self.start.resolve():
            raise SystemExit("--out must not be the start checkpoint")
        if any(self.out.glob("layer-*.safetensors")) or (self.out / "tritium-ternary.json").exists():
            raise SystemExit(f"{self.out} already holds a checkpoint and {self.work} no progress for it; use an empty --out")
        progress = dict(hash=self.hash, identity=self.identity, next_layer=0, teacher="t-00.bin", student=None, records=[])
        self._embed(self._stream("t-00.bin", create=True))
        _atomic_json(self.progress_path, progress)
        return progress

    @torch.no_grad()
    def _embed(self, stream: StreamFile) -> None:
        embed = self.source.dense(LANGUAGE_PREFIX + "embed_tokens.weight", self.device)
        for chunk in self.all_chunks:
            self._write(stream, chunk, self.runner.embed(embed, chunk))
        stream.close()
        del embed

    def _remove(self, *names: Optional[str]) -> None:
        if self.keep_streams:
            return
        for name in names:
            if name:
                (self.work / name).unlink(missing_ok=True)

    # -- the run ------------------------------------------------------------

    def run(self) -> List[dict]:
        progress = self._load_progress()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = None
        try:
            while progress["next_layer"] <= self.last:
                index = progress["next_layer"]
                started = time.perf_counter()
                state = future.result() if future is not None else self.source.layer_state(index)
                future = executor.submit(self.source.layer_state, index + 1) if index < self.last else None
                layer = self.source.load_layer(index, self.device, state)
                del state
                loaded = time.perf_counter() - started
                with deterministic(self.det and self.device.type == "cuda"):
                    if index < self.first:
                        self._teacher_layer(index, layer, progress)
                    else:
                        record = self._distill_layer(index, layer, progress)
                        record["seconds"]["load"] = round(loaded, 1)
                        self.log(json.dumps(record))
                del layer
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if self.stop_after is not None and index >= self.stop_after:
                    self.log(f"stopping after layer {index} (--stop-after)")
                    break
        finally:
            executor.shutdown(wait=True)
        if progress["next_layer"] > self.last:
            self._finish(progress)
        return progress["records"]

    @torch.no_grad()
    def _teacher_layer(self, index: int, layer: nn.Module, progress: dict) -> None:
        """A layer before the distilled range: the bf16 layer on the shared stream."""

        teacher = self._stream(progress["teacher"])
        out = self._stream("y.bin", create=True)
        for chunk in self.all_chunks:
            self._write(out, chunk, self.runner.forward_layer(layer, self._read(teacher, chunk), chunk))
        out.close()
        teacher.close()
        name = f"t-{index + 1:02d}.bin"
        os.replace(self.work / "y.bin", self.work / name)
        old = progress["teacher"]
        progress.update(next_layer=index + 1, teacher=name, student=None)
        _atomic_json(self.progress_path, progress)
        self._remove(old)
        self.log(f"layer {index}: bf16 prefix layer done")

    # -- one distilled layer --------------------------------------------------

    def _distill_layer(self, index: int, layer: nn.Module, progress: dict) -> dict:
        options = self.options
        work = _Layer(index)
        timer = time.perf_counter()
        student_name = progress["student"] or progress["teacher"]
        teacher = self._stream(progress["teacher"])
        student = self._stream(student_name)
        shared_stream = progress["student"] is None
        self._teacher_pass(work, layer, teacher, student, shared_stream)
        teacher.close()
        work.seconds["teacher"] = time.perf_counter() - timer

        timer = time.perf_counter()
        self._build_student(work, layer)
        before = self._held_metrics(work, layer, student)
        work.seconds["build"] = time.perf_counter() - timer

        timer = time.perf_counter()
        training = self._train(work, layer, student) if self._has_trainables(work) else dict(steps=0)
        work.seconds["train"] = time.perf_counter() - timer

        timer = time.perf_counter()
        exported = self._export(work, layer)
        after = self._held_metrics(work, layer, student)
        accepted = True
        if options.accept_on_held_out and training.get("steps") and after["loss"] > before["loss"]:
            accepted = False
            exported = self._export_start(work, layer)
            after = self._held_metrics(work, layer, student)
        work.seconds["export"] = time.perf_counter() - timer

        timer = time.perf_counter()
        next_student = f"s-{index + 1:02d}.bin"
        out = self._stream(next_student, create=True)
        with torch.no_grad():
            for chunk in self.all_chunks:
                self._write(out, chunk, self.runner.forward_layer(layer, self._read(student, chunk), chunk))
        out.close()
        student.close()
        next_teacher = f"t-{index + 1:02d}.bin"
        os.replace(self.work / "y.bin", self.work / next_teacher)
        work.seconds["propagate"] = time.perf_counter() - timer

        record = dict(
            layer=index,
            type=self.config.layer_types[index],
            accepted=accepted,
            held_out_before=before,
            held_out_after=after,
            training=training,
            exported=exported,
            seconds={key: round(value, 1) for key, value in work.seconds.items()},
        )
        old = [progress["teacher"], progress["student"], "mid.bin", "zt.bin", "yts.bin"]
        progress["records"] = [r for r in progress["records"] if r["layer"] != index] + [record]
        progress.update(next_layer=index + 1, teacher=next_teacher, student=next_student)
        self._write_manifest(progress)
        _atomic_json(self.progress_path, progress)
        self._remove(*old)
        return record

    @torch.no_grad()
    def _teacher_pass(self, work: _Layer, layer: nn.Module, teacher: StreamFile, student: StreamFile, shared_stream: bool) -> None:
        """``Y_T`` (and router logits) on the teacher stream; the local target ``f_T(X_S)``
        on the held-out (and, with ``alpha``, the training) chunks; LQER statistics."""

        options = self.options
        routing = options.loss.routing
        logits: List[torch.Tensor] = []
        handle = layer.mlp.gate.register_forward_hook(lambda _m, _a, output: logits.append(output[0].detach()))
        capture = contextlib.nullcontext()
        if "lowrank" in options.train and options.lowrank_init == "lqer" and not self._start_has_lowrank(work.index):
            from .gpu_calibration import capture_routed_experts

            capture = capture_routed_experts(layer.mlp.experts, device=self.device, diagonal=True, block=False)
        y = self._stream("y.bin", create=True)
        z = self._stream("zt.bin", create=True, width=self.config.num_experts) if routing else None
        try:
            with capture as statistics:
                for chunk in self.all_chunks:
                    logits.clear()
                    out = self.runner.forward_layer(layer, self._read(teacher, chunk), chunk)
                    self._write(y, chunk, out)
                    route = logits[0].view(-1, self.length, self.config.num_experts)
                    if z is not None:
                        self._write(z, chunk, route)
                    if chunk in self.held_chunks:
                        work.held_target.append(out.cpu())
                        work.held_logits.append(route.cpu())
                        if shared_stream:
                            work.held_local.append(out.cpu())
            work.statistics = statistics
            logits.clear()
            handle.remove()
            handle = None
            if not shared_stream:
                for chunk in self.held_chunks:
                    work.held_local.append(self.runner.forward_layer(layer, self._read(student, chunk), chunk).cpu())
            if options.loss.alpha:
                if shared_stream:
                    shutil.copyfile(self.work / "y.bin", self.work / "yts.bin")
                else:
                    local = self._stream("yts.bin", create=True)
                    for chunk in self.train_chunks:
                        self._write(local, chunk, self.runner.forward_layer(layer, self._read(student, chunk), chunk))
                    local.close()
        finally:
            if handle is not None:
                handle.remove()
            y.close()
            if z is not None:
                z.close()

    def _start_has_lowrank(self, index: int) -> bool:
        from safetensors import safe_open

        prefix = LAYER_PREFIX.format(index)
        with safe_open(str(self.start / f"layer-{index:02d}.safetensors"), framework="pt") as handle:
            names = set(handle.keys())
        return any(prefix + name + LOWRANK_U_SUFFIX in names for name in EXPERT_TENSORS)

    @torch.no_grad()
    def _build_student(self, work: _Layer, layer: nn.Module) -> None:
        """Load the start checkpoint's layer into the resident (bf16 teacher) layer and set
        up the trainable state."""

        options = self.options
        index = work.index
        stored = read_ternary_layer(self.start, index)
        missing = [name for name in EXPERT_TENSORS if name not in stored]
        if missing:
            raise ValueError(f"start checkpoint layer {index} has no ternary {missing}")
        parameters = dict(layer.named_parameters())
        references = {}
        if "lowrank" in options.train and options.lowrank_init == "lqer":
            references = {name: parameters[name].detach().clone() for name in EXPERT_TENSORS if not isinstance(stored[name], LowRankCorrected)}
        for name, value in layer_overrides(self.start, index, self.start_manifest, device=self.device).items():
            parameters[name].data.copy_(value.to(dtype=parameters[name].dtype))
        work.start = stored
        rank = options.lowrank_rank if "lowrank" in options.train else 0
        generator = torch.Generator(device="cpu").manual_seed(_layer_seed(options.seed, index))
        for name in EXPERT_TENSORS:
            value = stored[name]
            u = v = None
            if isinstance(value, LowRankCorrected):
                (trits, scales), u, v = value.base, value.u, value.v
            else:
                trits, scales = value
            # Copies: re-assignment writes the trits in place, and the start's tensors
            # must stay intact for a rejected layer.
            tensor = ExpertTensor(
                name,
                trits=trits.to(device=self.device, copy=True).contiguous(),
                scales=scales.to(device=self.device, dtype=torch.float32, copy=True).contiguous(),
                chunk=options.expert_chunk,
            )
            if "latents" in options.train:
                tensor.latent = tensor.dequantized()
            if rank:
                if u is not None and u.shape[-1] == rank and options.lowrank_init in ("checkpoint", "lqer"):
                    tensor.u = u.to(device=self.device, dtype=torch.float32, copy=True)
                    tensor.v = v.to(device=self.device, dtype=torch.float32, copy=True)
                elif options.lowrank_init == "checkpoint":
                    raise ValueError(f"layer {index} {name}: no rank-{rank} correction in the start checkpoint")
                elif options.lowrank_init == "lqer" and name in references:
                    tensor.u, tensor.v = self._lqer(work, name, tensor, references[name], rank)
                else:
                    experts, rows, columns = tensor.trits.shape[1:]
                    tensor.u = torch.zeros(experts, rows, rank, device=self.device)
                    tensor.v = (torch.randn(experts, rank, columns, generator=generator) / math.sqrt(columns)).to(self.device)
            elif u is not None:
                # The start's correction stays as it is (frozen) when low-rank is not trained.
                tensor.u = u.to(device=self.device, dtype=torch.float32, copy=True)
                tensor.v = v.to(device=self.device, dtype=torch.float32, copy=True)
            work.experts[name] = tensor
        del references
        for name in trainable_dense_names(layer, options):
            work.masters[name] = parameters[name].detach().float().clone()
            work.start_dense[name] = parameters[name].detach().clone()

    def _lqer(self, work: _Layer, name: str, tensor: ExpertTensor, reference: torch.Tensor, rank: int):
        """LQER of ``reference - W_hat`` under the routed tokens' shrunk ``E[x^2]`` (as
        :mod:`.qwen4_corrections` does for the PTQ)."""

        statistics = work.statistics
        stats = statistics.gate_up if name.endswith("gate_up_proj") else statistics.down
        diagonal = shrink_expert_statistics(stats.diagonal_sum, stats.counts, prior_tokens=self.options.expert_prior_tokens)
        us, vs = [], []
        compute = torch.float32 if self.device.type == "cuda" else torch.float64
        for start in range(0, tensor.trits.shape[1], tensor.chunk):
            stop = min(tensor.trits.shape[1], start + tensor.chunk)
            approx = planes_dense(tensor.trits[:, start:stop], tensor.scales[:, start:stop])
            correction = fit_lowrank_correction(
                reference[start:stop].float() - approx,
                rank,
                diagonal=diagonal[start:stop].to(approx.device),
                damp=self.options.lowrank_damp,
                dtype=torch.float32,
                compute_dtype=compute,
            )
            us.append(correction.u)
            vs.append(correction.v)
        return torch.cat(us), torch.cat(vs)

    def _has_trainables(self, work: _Layer) -> bool:
        groups = set(self.options.train)
        return bool(work.masters) or bool(groups & set(EXPERT_GROUPS))

    def _mixer_trainable(self, work: _Layer) -> bool:
        return any(not is_mlp_half(name) for name in work.masters)

    # -- training -------------------------------------------------------------

    def _train(self, work: _Layer, layer: nn.Module, student: StreamFile) -> dict:
        options = self.options
        index = work.index
        groups = set(options.train)
        experts = list(work.experts.values())
        param_groups = []
        if "scales" in groups:
            for tensor in experts:
                tensor.scales.requires_grad_(True)
            param_groups.append(dict(params=[t.scales for t in experts], lr=options.lr_scales, base_lr=options.lr_scales))
        if "lowrank" in groups:
            factors = [f for t in experts for f in (t.u, t.v)]
            for factor in factors:
                factor.requires_grad_(True)
            param_groups.append(dict(params=factors, lr=options.lr_lowrank, base_lr=options.lr_lowrank))
        if work.masters:
            for master in work.masters.values():
                master.requires_grad_(True)
            param_groups.append(dict(params=list(work.masters.values()), lr=options.lr_dense, base_lr=options.lr_dense))
        optimizer = torch.optim.Adam(param_groups, betas=options.betas, eps=1e-12) if param_groups else None
        latent_optimizer = None
        if "latents" in groups:
            for tensor in experts:
                tensor.latent.requires_grad_(True)
            latent_optimizer = LatentAdam(
                [t.latent for t in experts],
                betas=options.betas,
                moment_dtype=torch.bfloat16 if options.latent_moments == "bfloat16" else torch.float32,
                chunk=options.expert_chunk,
            )
        # The resident expert weights are rebuilt from the trainable state every step.
        parameters = dict(layer.named_parameters())
        for name in EXPERT_TENSORS:
            parameters[name].data = torch.empty(0, dtype=parameters[name].dtype, device=self.device)

        mixer_trainable = self._mixer_trainable(work)
        inputs = student
        if not mixer_trainable:
            inputs = self._stream("mid.bin", create=True)
            with torch.no_grad():
                for chunk in self.train_chunks:
                    ids = self.runner.ids(chunk).to(self.device)
                    position, mask = self.runner._context_for(ids.shape[0], ids.shape[1], self.dtype)
                    x = self._read(student, chunk).to(self.dtype)
                    self._write(inputs, chunk, mixer_half(layer, x, position, mask, ids))
        target = self._stream("y.bin")
        routes = self._stream("zt.bin", width=self.config.num_experts) if options.loss.routing else None
        local = self._stream("yts.bin") if options.loss.alpha else None

        micro_per_step = options.batch_sequences // options.micro_sequences
        steps_per_epoch = math.ceil(len(self.train_chunks) / micro_per_step)
        total = options.epochs * steps_per_epoch
        generator = torch.Generator(device="cpu").manual_seed(_layer_seed(options.seed, index))
        step = 0
        losses = []
        changed = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        def fetch(chunk):
            return (
                inputs.read(*self._rows(chunk)),
                target.read(*self._rows(chunk)),
                routes.read(*self._rows(chunk)) if routes is not None else None,
                local.read(*self._rows(chunk)) if local is not None else None,
            )

        try:
            schedule = []
            for _ in range(options.epochs):
                order = torch.randperm(len(self.train_chunks), generator=generator).tolist()
                schedule.extend(
                    [self.train_chunks[i] for i in order[s : s + micro_per_step]] for s in range(0, len(order), micro_per_step)
                )
            flat = [chunk for group in schedule for chunk in group]
            pending = executor.submit(fetch, flat[0]) if flat else None
            position_in_flat = 0
            for group in schedule:
                factor = _cosine(step, total, options.final_lr)
                if optimizer is not None:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = param_group["base_lr"] * factor
                step_terms = []
                for chunk in group:
                    data = pending.result()
                    position_in_flat += 1
                    pending = executor.submit(fetch, flat[position_in_flat]) if position_in_flat < len(flat) else None
                    loss, terms = self._micro_loss(work, layer, chunk, data, mixer_trainable)
                    (loss / len(group)).backward()
                    step_terms.append(terms)
                if options.grad_clip:
                    clip = [p for g in param_groups for p in g["params"]]
                    clip += [t.latent for t in experts if t.latent is not None]
                    torch.nn.utils.clip_grad_norm_(clip, options.grad_clip)
                if optimizer is not None:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if latent_optimizer is not None:
                    latent_optimizer.step(options.lr_latents * factor)
                    latent_optimizer.zero_grad()
                step += 1
                if latent_optimizer is not None and step % options.reassign_every == 0:
                    changed.append(sum(reassign(t) * t.trits[0].numel() for t in experts) / sum(t.trits[0].numel() for t in experts))
                losses.append(sum(t["total"] for t in step_terms) / len(step_terms))
        finally:
            executor.shutdown(wait=True)
            for stream in (target, routes, local):
                if stream is not None:
                    stream.close()
            if inputs is not student:
                inputs.close()
                self._remove("mid.bin")  # not needed again: frees a stream before propagation
        for tensor in experts:
            for value in (tensor.scales, tensor.latent, tensor.u, tensor.v):
                if value is not None:
                    value.requires_grad_(False)
                    value.grad = None
        for master in work.masters.values():
            master.requires_grad_(False)
            master.grad = None
        window = max(1, len(losses) // 10)
        return dict(
            steps=step,
            mixer_in_graph=mixer_trainable,
            loss_first=round(sum(losses[:window]) / window, 6) if losses else None,
            loss_last=round(sum(losses[-window:]) / window, 6) if losses else None,
            reassign_changed=[round(value, 6) for value in changed],
        )

    def _micro_loss(self, work: _Layer, layer: nn.Module, chunk: int, data, mixer_trainable: bool):
        inputs, target, z_t, local = (value.to(self.device) if value is not None else None for value in data)
        inputs = inputs.to(self.dtype)
        options = self.options
        ids = self.runner.ids(chunk).to(self.device)
        position, mask = self.runner._context_for(ids.shape[0], ids.shape[1], self.dtype)
        casts = {name: master.to(work.start_dense[name].dtype) for name, master in work.masters.items()}
        mixer_names = [name for name in casts if not is_mlp_half(name)]
        mlp_casts = {name: value for name, value in casts.items() if is_mlp_half(name)}
        if mixer_trainable:

            def run_mixer(x, *tensors):
                with _swapped(layer, dict(zip(mixer_names, tensors))):
                    return mixer_half(layer, x, position, mask, ids)

            tensors = [casts[name] for name in mixer_names]
            if options.checkpoint_mixer:
                from torch.utils.checkpoint import checkpoint

                hidden = checkpoint(run_mixer, inputs, *tensors, use_reentrant=False)
            else:
                hidden = run_mixer(inputs, *tensors)
        else:
            hidden = inputs
        w_gu, w_dn = (work.experts[name].dense(self.dtype) for name in EXPERT_TENSORS)
        with _swapped(layer, mlp_casts):
            y, z_s = mlp_half(layer, hidden, lambda rows, index, weight: routed_experts_train(rows, index, weight, w_gu, w_dn))
        return block_objective(
            y,
            target,
            options.loss,
            local_target=local,
            z_s=z_s,
            z_t=z_t.reshape(-1, z_t.shape[-1]) if z_t is not None else None,
            top_k=self.top_k,
        )

    # -- held-out metrics -----------------------------------------------------

    @torch.no_grad()
    def _held_metrics(self, work: _Layer, layer: nn.Module, student: StreamFile) -> dict:
        """The resident layer (standard forward) on the held-out student stream: stream error
        against ``Y_T``, local update error against ``f_T(X_S)``, the training objective and
        the router's agreement with the teacher router on the teacher stream."""

        logits: List[torch.Tensor] = []
        handle = layer.mlp.gate.register_forward_hook(lambda _m, _a, output: logits.append(output[0].detach()))
        sums = dict(err=0.0, ref=0.0, local=0.0, update=0.0)
        totals: Dict[str, float] = {}
        try:
            for slot, chunk in enumerate(self.held_chunks):
                logits.clear()
                x = self._read(student, chunk)
                y = self.runner.forward_layer(layer, x, chunk)
                target = work.held_target[slot].to(self.device)
                local = work.held_local[slot].to(self.device)
                z_t = work.held_logits[slot].to(self.device).reshape(-1, self.config.num_experts)
                sums["err"] += float(((y.float() - target.float()) ** 2).sum())
                sums["ref"] += float((target.float() ** 2).sum())
                sums["local"] += float(((y.float() - local.float()) ** 2).sum())
                sums["update"] += float(((local.float() - x.float()) ** 2).sum())
                _, terms = block_objective(
                    y, target, self.options.loss, local_target=local, z_s=logits[0], z_t=z_t, top_k=self.top_k
                )
                routing = routing_terms(logits[0], z_t, self.top_k, self.options.loss.route_delta)
                terms.update(router_kl=float(routing["kl"]), router_flip=float(routing["flip"]))
                for key, value in terms.items():
                    totals[key] = totals.get(key, 0.0) + value
        finally:
            handle.remove()
        count = max(1, len(self.held_chunks))
        out = {key: round(value / count, 6) for key, value in totals.items()}
        out.update(
            loss=out.pop("total"),
            stream_relative_error=round(math.sqrt(sums["err"] / max(sums["ref"], 1e-30)), 6),
            local_update_relative_error=round(math.sqrt(sums["local"] / max(sums["update"], 1e-30)), 6),
        )
        return out

    # -- export ---------------------------------------------------------------

    def _dense_trained(self, work: _Layer) -> Dict[str, torch.Tensor]:
        return {name: master.to(torch.bfloat16).cpu() for name, master in work.masters.items()}

    def _export(self, work: _Layer, layer: nn.Module) -> dict:
        experts = {name: finalize_expert(tensor) for name, tensor in work.experts.items()}
        info = self._write_layer(work.index, experts, self._dense_trained(work))
        self._load_written(work.index, layer)
        return info

    def _export_start(self, work: _Layer, layer: nn.Module) -> dict:
        """Write the start checkpoint's layer unchanged (training was rejected)."""

        experts = {}
        for name in EXPERT_TENSORS:
            value = work.start[name]
            u = v = None
            if isinstance(value, LowRankCorrected):
                value, u, v = value.base, value.u, value.v
            experts[name] = (value[0], value[1], u, v)
        start_dense = read_distilled_dense(self.start, work.index, self.start_manifest)
        info = self._write_layer(work.index, experts, start_dense, rejected=True)
        parameters = dict(layer.named_parameters())
        with torch.no_grad():
            for name, value in work.start_dense.items():
                parameters[name].data.copy_(value)
        self._load_written(work.index, layer)
        return info

    @torch.no_grad()
    def _load_written(self, index: int, layer: nn.Module) -> None:
        """Load the written layer through the readers, as the evaluator does."""

        parameters = dict(layer.named_parameters())
        manifest = dict(self.start_manifest, extensions=self._extensions(), distilled_dense=self._distilled_names)
        for name, value in layer_overrides(self.out, index, manifest, device=self.device).items():
            parameter = parameters[name]
            if parameter.numel() == value.numel():
                parameter.data.copy_(value.to(device=self.device, dtype=parameter.dtype))
            else:
                parameter.data = value.to(device=self.device, dtype=parameter.dtype)

    @property
    def _distilled_names(self) -> List[str]:
        return sorted(name for names in self.layer_distilled.values() for name in names)

    def _extensions(self) -> List[str]:
        """The start checkpoint's extensions, plus ``lowrank-correction`` when low-rank
        factors are trained and ``distilled-dense`` when bf16 tensors are."""

        names = list(self.start_manifest.get("extensions") or ())
        if "lowrank" in self.options.train:
            names.append(LOWRANK_EXTENSION)
        if self.options.dense_patterns() or DISTILLED_DENSE_EXTENSION in names:
            names.append(DISTILLED_DENSE_EXTENSION)
        return list(dict.fromkeys(names))

    def _write_layer(self, index: int, experts: Mapping[str, tuple], trained: Mapping[str, torch.Tensor], rejected: bool = False) -> dict:
        from safetensors.torch import load_file

        prefix = LAYER_PREFIX.format(index)
        start = load_file(str(self.start / f"layer-{index:02d}.safetensors"))
        skip = {name + suffix for name in EXPERT_TENSORS for suffix in (".trits_d2", ".scales", LOWRANK_U_SUFFIX, LOWRANK_V_SUFFIX)}
        dense: Dict[str, torch.Tensor] = {}
        source_values: Dict[str, torch.Tensor] = {}
        for full, value in start.items():
            name = full[len(prefix) :]
            if name in skip:
                continue
            if name in trained:
                source_values[name] = value
                continue
            dense[name] = value
        distilled = []
        for name, value in trained.items():
            if name not in source_values:
                raise ValueError(f"layer {index}: trained tensor {name} is not in the start checkpoint")
            stored = value.to(source_values[name].dtype).contiguous()
            dense[name] = stored
            if not torch.equal(stored, self._source_tensor(index, name, source_values[name])):
                distilled.append(prefix + name)
        fits = []
        info = {}
        for name, (trits, scales, u, v) in experts.items():
            trits, scales = trits.cpu(), scales.cpu()
            fits.append(TensorFit(name, MultiPlaneFit(trits, scales, torch.zeros(0), torch.zeros(0)), None))
            if u is not None:
                dense[name + LOWRANK_U_SUFFIX] = u.cpu().to(torch.bfloat16).contiguous()
                dense[name + LOWRANK_V_SUFFIX] = v.cpu().to(torch.bfloat16).contiguous()
            info[name] = dict(
                zero_fraction=[round(float((plane == 0).float().mean()), 5) for plane in trits],
                lowrank_rank=int(u.shape[-1]) if u is not None else 0,
            )
        self.writer.write_layer(index, fits, dense)
        records = {}
        start_records = (self.start_manifest.get("layers") or {}).get(str(index)) or {}
        records.update(start_records)
        for full, record in self.writer.layers[index].items():
            entry = dict(start_records.get(full, {}))
            entry.update(record)
            relative = full[len(prefix) :]
            entry["distill"] = dict(algorithm=DISTILL_ALGORITHM, rejected=rejected, trained=list(self.options.train))
            if dense.get(relative + LOWRANK_U_SUFFIX) is not None:
                u = dense[relative + LOWRANK_U_SUFFIX]
                entry["lowrank"] = dict(rank=int(u.shape[-1]), trained="lowrank" in self.options.train, u_bytes=u.numel() * 2,
                                        v_bytes=dense[relative + LOWRANK_V_SUFFIX].numel() * 2)
            else:
                entry.pop("lowrank", None)
            records[full] = entry
        self.writer.layers[index] = records
        self.layer_distilled[index] = distilled
        info["distilled_dense"] = [name[len(prefix) :] for name in distilled]
        info["rejected"] = rejected
        return info

    def _source_tensor(self, index: int, name: str, fallback: torch.Tensor) -> torch.Tensor:
        full = LAYER_PREFIX.format(index) + name
        try:
            value = self.source.checkpoint.load([full])[full]
        except KeyError:
            return fallback
        return value.to(fallback.dtype)

    def _write_manifest(self, progress: dict) -> None:
        manifest = {key: value for key, value in self.start_manifest.items() if key != "layers"}
        written = sorted(self.writer.layers)
        manifest["layers"] = {str(index): self.writer.layers[index] for index in written}
        manifest["layers_written"] = len(written)
        manifest["derived_from"] = dict(
            checkpoint=str(self.start),
            tool="scripts/qwen4-distill.py",
            previous=self.start_manifest.get("derived_from"),
        )
        extensions = self._extensions()
        if DISTILLED_DENSE_EXTENSION in extensions:
            manifest["distilled_dense"] = self._distilled_names
            manifest["distilled_dense_scheme"] = (
                "the listed bf16 tensors were trained; readers take them from the layer files instead of the source"
            )
        if LOWRANK_EXTENSION in extensions and "lowrank" in self.options.train:
            previous = dict(manifest.get("lowrank_correction") or {})
            previous.update(scheme=LOWRANK_SCHEME, expert_rank=self.options.lowrank_rank, trained_by=DISTILL_ALGORITHM)
            manifest["lowrank_correction"] = previous
        manifest = declare_extensions(manifest, extensions)
        manifest["distillation"] = dict(
            algorithm=DISTILL_ALGORITHM,
            identity=self.identity,
            layers=[
                dict(
                    layer=r["layer"],
                    accepted=r["accepted"],
                    before=r["held_out_before"],
                    after=r["held_out_after"],
                    steps=r["training"].get("steps"),
                )
                for r in progress["records"]
            ],
        )
        _atomic_json(self.out / "tritium-ternary.json", manifest)

    def _finish(self, progress: dict) -> None:
        self._write_manifest(progress)
        layers = self.config.num_hidden_layers
        if all((self.out / f"layer-{index:02d}.safetensors").exists() for index in range(layers)):
            preserved = self.start / "preserved.safetensors"
            target = self.out / "preserved.safetensors"
            if preserved.exists() and not target.exists():
                try:
                    os.link(preserved, target)
                except OSError:
                    shutil.copyfile(preserved, target)
        self._remove(progress.get("teacher"), progress.get("student"))
        self.log(f"done: layers {self.first}-{self.last} written to {self.out}")


def estimate(tokens: int, layers: int, options: DistillOptions, *, length: int = 2048, width: int = 8192, experts: int = 256) -> dict:
    """Disk and step counts of a run (``tokens`` = training + held-out tokens): four
    streams are live at the peak of a layer (teacher in / out and student in, plus the
    mixer cache while training or the student out while propagating), plus ``f_T(X_S)``
    with ``alpha`` and the router logits with a routing loss."""

    stream = tokens * width * 2
    buffers = 4 + (1 if options.loss.alpha else 0)
    steps = options.epochs * math.ceil(tokens / (options.batch_sequences * length))
    return dict(
        stream_gib=round(stream / 2**30, 2),
        peak_work_gib=round((buffers * stream + (tokens * experts * 2 if options.loss.routing else 0)) / 2**30, 1),
        steps_per_layer=steps,
        layers=layers,
    )


__all__ = [
    "BlockwiseDistiller",
    "DISTILLED_DENSE_EXTENSION",
    "DISTILL_ALGORITHM",
    "DistillOptions",
    "READER_EXTENSIONS",
    "EXPERT_TENSORS",
    "ExpertTensor",
    "LatentAdam",
    "LossWeights",
    "apply_distilled_dense",
    "StreamFile",
    "TRAINABLE_GROUPS",
    "assign_codes",
    "block_objective",
    "canonical_planes",
    "check_extensions",
    "dense_value",
    "distilled_dense_names",
    "estimate",
    "finalize_expert",
    "forced_routes",
    "held_out_split",
    "layer_overrides",
    "mixer_half",
    "mlp_half",
    "parse_groups",
    "parse_layer_range",
    "read_distilled_dense",
    "read_manifest",
    "reassign",
    "restore_parameters",
    "record_routes",
    "routed_experts_train",
    "routing_terms",
    "trainable_dense_names",
]
