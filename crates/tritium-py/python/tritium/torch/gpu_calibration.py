"""GPU-resident input-curvature statistics for post-training ternarization.

The CPU calibration path (:class:`tritium.torch.ptq.KroneckerCalibrationWriter`)
copies every activation batch to host memory and feeds it to the Rust
``SaltV2KroneckerEvidenceBuilder``, which forms one f64 outer product per
sample, hashes every sample, and reduces the products through a dyadic tree.
That is exact and auditable but costs most of a calibration run. This module
keeps the activations on the GPU and accumulates the same statistics there:

* ``diagonal``: ``sum_t w_t x_t^2`` per input column (the live-module PTQ
  ``diagonal-second-moment-f64le`` evidence, and the ``DiagonalF64`` metric of
  the default single-plane joint fit).
* ``block``: the G128 block diagonal of ``sum_t w_t x_t x_t^T`` (one 128x128
  block per input-column group), which is exactly what an ``input-hessian``
  S2KF record stores.
* ``full``: the full ``sum_t w_t x_t x_t^T`` (QTEA's ``InputGram``), optional
  because it is ``C^2`` per site.

Precision: each batch is reduced on the GPU in ``compute_dtype`` (fp32 by
default, with TF32 disabled) and the per-batch sums are added to fp64 running
sums, so the cross-batch accumulation never loses precision; only the in-batch
reduction is fp32. ``compute_dtype=torch.float64`` reproduces the CPU path's
f64 products (f32*f32 products are exact in f64) up to summation order.

One statistic is kept per *input site*: every tensor that reads the same input
tensor (q/k/v, gate/up, a router and the shared expert) shares one forward pass
and one accumulator. MoE experts are accumulated per expert from the router's
token assignment, each expert seeing only its routed tokens, with a count.

Records are written in the existing S2KF format (``NNNNNN.s2kf``) that the
Rust fitters read (``fit_kronecker_group``, ``salt_v2_model``), with an
upstream-evidence digest in a GPU-specific domain because per-sample traces
are not computed. See ``docs/research/qwen4-gpu-calibration-2026-12-04.md``.
"""

from __future__ import annotations

import contextlib
import math
import os
import struct
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

Pathish = Union[str, "os.PathLike[str]"]

GROUP_SIZE = 128
_S2KF_MAGIC = b"S2KF"
_S2KF_VERSION = 1
_S2KF_CHECKSUM_CONTEXT = "tritium salt v2 kronecker evidence checksum v1"
_GPU_UPSTREAM_CONTEXT = "tritium gpu calibration evidence v1"
_S2KF_KIND_TAGS = {"input-hessian": 1, "guided-fisher": 2, "forward-kl-kronecker": 3}
_S2KF_FIXED_PAYLOAD_BYTES = 184


@contextlib.contextmanager
def _exact_fp32_matmul() -> Iterator[None]:
    """Disable TF32 so fp32 Gram products are IEEE fp32, not 10-bit mantissa."""

    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.set_float32_matmul_precision(previous_precision)


def _selection_weights(
    samples: int,
    device: torch.device,
    token_weights: Optional[torch.Tensor],
    token_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Return per-sample fp64 weights, or ``None`` for unit weights."""

    weights = None
    if token_weights is not None:
        weights = token_weights.reshape(-1).to(device=device, dtype=torch.float64)
        if weights.numel() != samples:
            raise ValueError("token_weights must have one value per sample")
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("token_weights must be finite and nonnegative")
    if token_mask is not None:
        mask = token_mask.reshape(-1).to(device=device)
        if mask.numel() != samples:
            raise ValueError("token_mask must have one value per sample")
        mask = mask.to(torch.float64)
        weights = mask if weights is None else weights * mask
    return weights


class GpuInputStatistics:
    """Running input statistics for one input site (one or more tensors)."""

    def __init__(
        self,
        features: int,
        *,
        device: Union[str, torch.device] = "cuda",
        diagonal: bool = True,
        block: bool = True,
        full: bool = False,
        compute_dtype: torch.dtype = torch.float32,
        max_chunk_rows: int = 16384,
    ) -> None:
        if features <= 0:
            raise ValueError("features must be positive")
        if block and features % GROUP_SIZE:
            raise ValueError(f"block statistics need features divisible by {GROUP_SIZE}")
        if compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("compute_dtype must be float32 or float64")
        self.features = features
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype
        self.max_chunk_rows = max_chunk_rows
        self.diagonal_sum = (
            torch.zeros(features, dtype=torch.float64, device=self.device) if diagonal else None
        )
        groups = features // GROUP_SIZE
        self.block_sum = (
            torch.zeros(groups, GROUP_SIZE, GROUP_SIZE, dtype=torch.float64, device=self.device)
            if block
            else None
        )
        self.full_sum = (
            torch.zeros(features, features, dtype=torch.float64, device=self.device)
            if full
            else None
        )
        self.total_weight = torch.zeros((), dtype=torch.float64, device=self.device)
        self.samples = 0

    def update(
        self,
        activations: torch.Tensor,
        *,
        token_weights: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Add one batch of ``[..., features]`` activations (any float dtype)."""

        if activations.shape[-1] != self.features:
            raise ValueError(
                f"activations last dimension must be {self.features}, got {activations.shape[-1]}"
            )
        rows = activations.detach().reshape(-1, self.features)
        samples = rows.shape[0]
        if samples == 0:
            return
        weights = _selection_weights(samples, self.device, token_weights, token_mask)
        with torch.no_grad(), _exact_fp32_matmul():
            for start in range(0, samples, self.max_chunk_rows):
                stop = min(samples, start + self.max_chunk_rows)
                chunk = rows[start:stop].to(device=self.device, dtype=self.compute_dtype)
                chunk_weights = None if weights is None else weights[start:stop]
                self._accumulate(chunk, chunk_weights)
        self.samples += samples

    def _accumulate(self, chunk: torch.Tensor, weights: Optional[torch.Tensor]) -> None:
        if weights is None:
            weighted = chunk
            self.total_weight += chunk.shape[0]
        else:
            weighted = chunk * weights.to(self.compute_dtype)[:, None]
            self.total_weight += weights.sum()
        if self.diagonal_sum is not None:
            self.diagonal_sum += (weighted * chunk).sum(dim=0, dtype=self.compute_dtype).double()
        if self.block_sum is not None:
            groups = self.features // GROUP_SIZE
            left = weighted.reshape(-1, groups, GROUP_SIZE).transpose(0, 1)
            right = chunk.reshape(-1, groups, GROUP_SIZE).transpose(0, 1)
            self.block_sum += torch.bmm(left.transpose(1, 2), right).double()
        if self.full_sum is not None:
            self.full_sum += (weighted.T @ chunk).double()

    def _normalizer(self) -> torch.Tensor:
        if float(self.total_weight) <= 0.0:
            raise ValueError("no selected calibration samples were accumulated")
        return self.total_weight

    def diagonal_second_moment(self) -> torch.Tensor:
        """Normalized ``E[x^2]`` per input column (fp64)."""

        if self.diagonal_sum is None:
            raise ValueError("diagonal statistics were not enabled")
        return self.diagonal_sum / self._normalizer()

    def block_gram(self) -> torch.Tensor:
        """Normalized, exactly symmetric G128 block diagonal ``[G, 128, 128]`` (fp64)."""

        if self.block_sum is None:
            raise ValueError("block statistics were not enabled")
        blocks = self.block_sum / self._normalizer()
        return 0.5 * (blocks + blocks.transpose(1, 2))

    def full_gram(self) -> torch.Tensor:
        """Normalized, exactly symmetric full Gram ``[C, C]`` (fp64)."""

        if self.full_sum is None:
            raise ValueError("full statistics were not enabled")
        gram = self.full_sum / self._normalizer()
        return 0.5 * (gram + gram.T)


class GpuExpertStatistics:
    """Per-expert input statistics for ``experts`` same-shape tensors.

    Expert ``e`` accumulates only the tokens routed to it; ``counts[e]`` is its
    number of (token, expert) assignments and its unit-weight normalizer.
    """

    def __init__(
        self,
        experts: int,
        features: int,
        *,
        device: Union[str, torch.device] = "cuda",
        diagonal: bool = True,
        block: bool = True,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        if experts <= 0 or features <= 0:
            raise ValueError("experts and features must be positive")
        if block and features % GROUP_SIZE:
            raise ValueError(f"block statistics need features divisible by {GROUP_SIZE}")
        if compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("compute_dtype must be float32 or float64")
        self.experts = experts
        self.features = features
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype
        self.diagonal_sum = (
            torch.zeros(experts, features, dtype=torch.float64, device=self.device)
            if diagonal
            else None
        )
        self.block_sum = (
            torch.zeros(
                experts,
                features // GROUP_SIZE,
                GROUP_SIZE,
                GROUP_SIZE,
                dtype=torch.float64,
                device=self.device,
            )
            if block
            else None
        )
        self.counts = torch.zeros(experts, dtype=torch.int64, device=self.device)

    def update_sorted(self, rows: torch.Tensor, counts: torch.Tensor) -> None:
        """Add expert-sorted rows: ``rows[offsets[e]:offsets[e+1]]`` belong to expert ``e``."""

        if rows.shape[-1] != self.features or counts.numel() != self.experts:
            raise ValueError("expert batch geometry differs from the accumulator")
        with torch.no_grad(), _exact_fp32_matmul():
            values = rows.detach().to(device=self.device, dtype=self.compute_dtype)
            counts = counts.to(device=self.device, dtype=torch.int64)
            self.counts += counts
            expert_ids = torch.repeat_interleave(
                torch.arange(self.experts, device=self.device), counts
            )
            if self.diagonal_sum is not None:
                squares = (values * values).to(torch.float64)
                self.diagonal_sum.index_add_(0, expert_ids, squares)
            if self.block_sum is not None:
                groups = self.features // GROUP_SIZE
                host_counts = counts.tolist()
                offset = 0
                for expert, count in enumerate(host_counts):
                    if count:
                        segment = values[offset : offset + count].reshape(count, groups, GROUP_SIZE)
                        segment = segment.transpose(0, 1)
                        self.block_sum[expert] += torch.bmm(
                            segment.transpose(1, 2), segment
                        ).double()
                    offset += count

    def update(self, activations: torch.Tensor, expert_index: torch.Tensor) -> None:
        """Add ``[tokens, features]`` inputs routed by ``expert_index`` ``[tokens, top_k]``."""

        rows = activations.detach().reshape(-1, self.features)
        index = expert_index.reshape(rows.shape[0], -1).to(rows.device)
        flat = index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tokens = torch.div(order, index.shape[1], rounding_mode="floor")
        valid = flat[order] < self.experts
        order_rows = rows[tokens[valid]]
        counts = torch.bincount(flat[order][valid], minlength=self.experts)[: self.experts]
        self.update_sorted(order_rows, counts)

    def diagonal_second_moment(self, *, empty: str = "identity") -> torch.Tensor:
        """Normalized ``[experts, features]`` second moment; unrouted experts use ``empty``."""

        if self.diagonal_sum is None:
            raise ValueError("diagonal statistics were not enabled")
        counts = self.counts.to(torch.float64).clamp_min(1.0)[:, None]
        moment = self.diagonal_sum / counts
        return _fill_empty(moment, self.counts == 0, empty, lambda: torch.ones_like(moment[0]))

    def block_gram(self, *, empty: str = "identity") -> torch.Tensor:
        """Normalized symmetric ``[experts, G, 128, 128]`` blocks; ``empty`` for unrouted."""

        if self.block_sum is None:
            raise ValueError("block statistics were not enabled")
        counts = self.counts.to(torch.float64).clamp_min(1.0)[:, None, None, None]
        blocks = self.block_sum / counts
        blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
        eye = torch.eye(GROUP_SIZE, dtype=torch.float64, device=self.device)
        return _fill_empty(
            blocks, self.counts == 0, empty, lambda: eye.expand_as(blocks[0]).clone()
        )


def _fill_empty(
    values: torch.Tensor,
    empty_mask: torch.Tensor,
    policy: str,
    identity: Callable[[], torch.Tensor],
) -> torch.Tensor:
    if not bool(empty_mask.any()):
        return values
    if policy == "error":
        raise ValueError(f"{int(empty_mask.sum())} experts received no calibration tokens")
    if policy != "identity":
        raise ValueError("empty must be 'identity' or 'error'")
    values = values.clone()
    values[empty_mask] = identity()
    return values


# ---------------------------------------------------------------------------
# Shared-input capture for ordinary Linear tensors


@dataclass
class InputSite:
    """One distinct input tensor and every Linear module that reads it."""

    name: str
    modules: List[str]
    statistics: GpuInputStatistics


@dataclass
class _BatchSlot:
    tensor: torch.Tensor
    version: int
    site: InputSite


class SharedInputCapture:
    """Accumulate one statistic per distinct Linear input through forward pre-hooks.

    Linear modules that receive the *same* tensor object within one forward
    (q/k/v, gate/up, router + shared expert) are grouped into one
    :class:`InputSite` on the first batch and share one accumulation from then
    on. Within a batch, every seen input is kept alive in a slot, so its
    storage cannot be reused by a different tensor and ``data_ptr`` identity is
    sound. Call :meth:`end_batch` after each forward to release the slots.
    """

    def __init__(
        self,
        root: nn.Module,
        *,
        modules: Optional[Sequence[str]] = None,
        device: Union[str, torch.device] = "cuda",
        diagonal: bool = True,
        block: bool = True,
        full: bool = False,
        compute_dtype: torch.dtype = torch.float32,
        token_mask: Optional[Callable[[], Optional[torch.Tensor]]] = None,
    ) -> None:
        self.root = root
        self.device = torch.device(device)
        self._options = dict(diagonal=diagonal, full=full, compute_dtype=compute_dtype)
        self._block = block
        self._token_mask = token_mask
        named = dict(root.named_modules())
        if modules is None:
            modules = [name for name, module in named.items() if isinstance(module, nn.Linear)]
        self.module_names = list(modules)
        self.sites: List[InputSite] = []
        self.site_of: Dict[str, InputSite] = {}
        self._slots: Dict[
            Tuple[int, Tuple[int, ...], Tuple[int, ...], torch.dtype], _BatchSlot
        ] = {}
        self._handles = []
        for name in self.module_names:
            module = named.get(name)
            if module is None:
                raise ValueError(f"no module named {name!r}")
            self._handles.append(module.register_forward_pre_hook(self._hook_for(name)))

    def _hook_for(self, name: str):
        def hook(_module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                raise ValueError(f"{name} did not receive a tensor input")
            self._observe(name, args[0])

        return hook

    def _observe(self, name: str, value: torch.Tensor) -> None:
        key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype)
        slot = self._slots.get(key)
        if slot is not None and slot.version == value._version:
            site = slot.site
            known = self.site_of.get(name)
            if known is None:
                site.modules.append(name)
                self.site_of[name] = site
            elif known is not site:
                raise ValueError(
                    f"{name} shares an input with {site.modules} but is in {known.modules}"
                )
            return
        site = self.site_of.get(name)
        if site is None:
            features = value.shape[-1]
            stats = GpuInputStatistics(
                features,
                device=self.device,
                block=self._block and features % GROUP_SIZE == 0,
                **self._options,
            )
            site = InputSite(name=name, modules=[name], statistics=stats)
            self.sites.append(site)
            self.site_of[name] = site
        elif site.modules[0] != name:
            # A grouped follower saw a fresh tensor: its leader did not run on this input.
            raise ValueError(f"{name} received an input not shared with {site.modules[0]}")
        mask = None if self._token_mask is None else self._token_mask()
        if mask is not None:
            mask = mask.reshape(value.shape[:-1])
        site.statistics.update(value, token_mask=mask)
        self._slots[key] = _BatchSlot(tensor=value, version=value._version, site=site)

    def end_batch(self) -> None:
        self._slots.clear()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._slots.clear()

    def __enter__(self) -> "SharedInputCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Routed-expert capture


@dataclass
class ExpertStatistics:
    """Per-expert statistics for one fused-expert MoE module."""

    gate_up: GpuExpertStatistics
    down: GpuExpertStatistics


def routed_expert_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    statistics: Optional[ExpertStatistics] = None,
) -> torch.Tensor:
    """Grouped fused-expert forward that also accumulates per-expert statistics.

    Mirrors ``Qwen4MoeTextExperts.forward``: expert weights are
    ``gate_up_proj [E, 2I, H]`` (gate rows first) and ``down_proj [E, H, I]``.
    Tokens are sorted by expert once; each expert's gate/up input is its routed
    hidden states and its down input is ``act(gate) * up`` for those tokens, so
    collecting statistics costs no extra expert matmuls.
    """

    experts = gate_up_proj.shape[0]
    rows = hidden_states.reshape(-1, hidden_states.shape[-1])
    top_k = top_k_index.shape[-1]
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sorted_experts = flat[order]
    valid = sorted_experts < experts
    order = order[valid]
    sorted_experts = sorted_experts[valid]
    tokens = torch.div(order, top_k, rounding_mode="floor")
    slots = order - tokens * top_k
    counts = torch.bincount(sorted_experts, minlength=experts)[:experts]
    routed = rows[tokens]
    intermediates = torch.empty(
        routed.shape[0], down_proj.shape[-1], dtype=routed.dtype, device=routed.device
    )
    outputs = torch.empty(routed.shape[0], rows.shape[-1], dtype=routed.dtype, device=routed.device)
    offset = 0
    for expert, count in enumerate(counts.tolist()):
        if count:
            segment = routed[offset : offset + count]
            gate, up = nn.functional.linear(segment, gate_up_proj[expert]).chunk(2, dim=-1)
            hidden = act_fn(gate) * up
            intermediates[offset : offset + count] = hidden
            outputs[offset : offset + count] = nn.functional.linear(hidden, down_proj[expert])
        offset += count
    if statistics is not None:
        statistics.gate_up.update_sorted(routed, counts)
        statistics.down.update_sorted(intermediates, counts)
    weights = top_k_weights.reshape(-1, top_k)[tokens, slots]
    final = torch.zeros_like(rows)
    final.index_add_(0, tokens, (outputs * weights[:, None]).to(final.dtype))
    return final.reshape(hidden_states.shape)


@contextlib.contextmanager
def capture_routed_experts(
    experts_module: nn.Module,
    *,
    device: Union[str, torch.device] = "cuda",
    diagonal: bool = True,
    block: bool = True,
    compute_dtype: torch.dtype = torch.float32,
) -> Iterator[ExpertStatistics]:
    """Temporarily route a fused-expert module through :func:`routed_expert_forward`.

    The module must expose ``gate_up_proj [E, 2I, H]``, ``down_proj [E, H, I]``
    and ``act_fn`` and be called as ``forward(hidden, top_k_index, top_k_weights)``
    (the ``Qwen4MoeTextExperts`` contract).
    """

    gate_up_proj = experts_module.gate_up_proj
    down_proj = experts_module.down_proj
    experts, _, hidden = gate_up_proj.shape
    intermediate = down_proj.shape[-1]
    statistics = ExpertStatistics(
        gate_up=GpuExpertStatistics(
            experts,
            hidden,
            device=device,
            diagonal=diagonal,
            block=block and hidden % GROUP_SIZE == 0,
            compute_dtype=compute_dtype,
        ),
        down=GpuExpertStatistics(
            experts,
            intermediate,
            device=device,
            diagonal=diagonal,
            block=block and intermediate % GROUP_SIZE == 0,
            compute_dtype=compute_dtype,
        ),
    )
    had_instance_forward = "forward" in experts_module.__dict__
    previous = experts_module.__dict__.get("forward")

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return routed_expert_forward(
            hidden_states,
            top_k_index,
            top_k_weights,
            self.gate_up_proj,
            self.down_proj,
            self.act_fn,
            statistics,
        )

    experts_module.forward = types.MethodType(forward, experts_module)
    try:
        yield statistics
    finally:
        if had_instance_forward:
            experts_module.forward = previous
        else:
            del experts_module.forward


# ---------------------------------------------------------------------------
# S2KF records


def _blake3_derive_key(context: str):
    try:
        import blake3
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ImportError("writing S2KF records requires the 'blake3' package") from error
    return blake3.blake3(derive_key_context=context)


def _digest_bytes(value: str, field_name: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field_name} must be 64 hexadecimal characters")
    raw = bytes.fromhex(value)
    if raw == bytes(32):
        raise ValueError(f"{field_name} must not be all zero")
    return raw


def _canonical_f64(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("S2KF factors must be finite")
    return values + 0.0  # -0.0 + 0.0 == +0.0, matching Rust's canonical_zero


def repair_psd_blocks(blocks: torch.Tensor, *, max_attempts: int = 8) -> Tuple[torch.Tensor, int]:
    """Make fp32-accumulated G128 blocks pass the Rust PSD admission check.

    Rank-deficient blocks (fewer than 128 effective samples, dead channels)
    accumulated in fp32 can carry ``~1e-7``-relative negative curvature, which
    ``DensePsdMetric::new`` rejects at ``~1e-12``. Add the smallest diagonal
    jitter, ``10^k * eps_f32 * max|block|``, that lets an fp64 Cholesky
    succeed. Exactly-PSD singular blocks get the same jitter (a ``1.2e-7``
    relative change, inside fp32 accumulation error). Returns the repaired
    blocks and the number of blocks changed.
    """

    blocks = blocks.to(torch.float64)
    eye = torch.eye(blocks.shape[-1], dtype=blocks.dtype, device=blocks.device)
    repaired = blocks.clone()
    scale = blocks.abs().amax(dim=(-1, -2))
    # An all-zero block (dead channels, or no tokens) is rejected as a zero
    # metric; plain squared error is the neutral substitute.
    zero = scale == 0
    repaired[zero] = eye
    scale = torch.where(zero, torch.ones_like(scale), scale)
    changed = zero.clone()
    jitter = torch.finfo(torch.float32).eps
    for _ in range(max_attempts + 1):
        # Cholesky of a slightly shrunk block proves PSD with margin over the
        # Rust admission tolerance (~1.8e-12 relative to the block's scale).
        probe = repaired - eye * (scale * 1e-11)[:, None, None]
        _, info = torch.linalg.cholesky_ex(probe)
        failed = info != 0
        if not bool(failed.any()):
            return repaired, int(changed.sum())
        repaired[failed] = blocks[failed] + eye * (scale[failed] * jitter)[:, None, None]
        changed |= failed
        jitter *= 10.0
    raise ValueError("could not repair non-PSD calibration blocks")


def encode_s2kf_record(
    *,
    curvature: str,
    tensor_index: int,
    tensor_name: str,
    rows: int,
    columns: int,
    input_blocks: torch.Tensor,
    output_weights: Optional[torch.Tensor],
    damping: float,
    source_model_digest: str,
    activation_cache_digest: str,
    token_stream_digest: str,
    upstream_evidence_digest: Optional[bytes] = None,
) -> bytes:
    """Encode one canonical S2KF record (layout of ``SaltV2KroneckerEvidence``)."""

    kind = _S2KF_KIND_TAGS.get(curvature)
    if kind is None:
        raise ValueError("unsupported S2KF curvature")
    if rows <= 0 or columns <= 0 or columns % GROUP_SIZE:
        raise ValueError("S2KF geometry must be positive and G128-aligned")
    if not math.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")
    groups = columns // GROUP_SIZE
    blocks = _canonical_f64(input_blocks)
    if tuple(blocks.shape) != (groups, GROUP_SIZE, GROUP_SIZE):
        raise ValueError("input_blocks must have shape [columns/128, 128, 128]")
    if not torch.equal(blocks, blocks.transpose(1, 2)):
        raise ValueError("input_blocks must be exactly symmetric")
    outputs = (
        torch.ones(rows, dtype=torch.float64)
        if output_weights is None
        else _canonical_f64(output_weights).reshape(-1)
    )
    if outputs.numel() != rows or bool((outputs < 0).any()):
        raise ValueError("output_weights must be rows nonnegative values")
    if damping == 0.0 and bool((outputs == 0).any()):
        raise ValueError("zero output curvature requires positive damping")
    name = tensor_name.encode("utf-8")
    if not name:
        raise ValueError("tensor_name must be nonempty")
    source = (
        _digest_bytes(source_model_digest, "source_model_digest")
        + _digest_bytes(activation_cache_digest, "activation_cache_digest")
        + _digest_bytes(token_stream_digest, "token_stream_digest")
    )
    block_bytes = blocks.numpy().astype("<f8", copy=False).tobytes()
    output_bytes = outputs.numpy().astype("<f8", copy=False).tobytes()
    if upstream_evidence_digest is None:
        hasher = _blake3_derive_key(_GPU_UPSTREAM_CONTEXT)
        hasher.update(bytes([kind]))
        hasher.update(source)
        hasher.update(struct.pack("<QQ", tensor_index, len(name)))
        hasher.update(name)
        hasher.update(struct.pack("<QQd", rows, columns, damping + 0.0))
        hasher.update(block_bytes)
        hasher.update(output_bytes)
        upstream_evidence_digest = hasher.digest()
    if len(upstream_evidence_digest) != 32 or upstream_evidence_digest == bytes(32):
        raise ValueError("upstream_evidence_digest must be 32 nonzero bytes")
    header = (
        _S2KF_MAGIC
        + struct.pack("<HBB", _S2KF_VERSION, 0, kind)
        + struct.pack("<QQQ", tensor_index, rows, columns)
        + struct.pack("<II", len(name), groups)
        + struct.pack("<Q", rows)
        + struct.pack("<d", damping + 0.0)
        + source
        + upstream_evidence_digest
    )
    assert len(header) == _S2KF_FIXED_PAYLOAD_BYTES
    group_header = struct.pack("<I", GROUP_SIZE)
    stride = GROUP_SIZE * GROUP_SIZE * 8
    parts = [header, name]
    for group in range(groups):
        parts.append(group_header)
        parts.append(block_bytes[group * stride : (group + 1) * stride])
    parts.append(output_bytes)
    payload = b"".join(parts)
    checksum = _blake3_derive_key(_S2KF_CHECKSUM_CONTEXT)
    checksum.update(payload)
    return payload + checksum.digest()


@dataclass(frozen=True)
class S2kfRecord:
    """Decoded S2KF record (values only; the Rust reader is authoritative)."""

    curvature: str
    tensor_index: int
    tensor_name: str
    rows: int
    columns: int
    damping: float
    input_blocks: torch.Tensor
    output_weights: torch.Tensor
    upstream_evidence_digest: bytes


def decode_s2kf_record(payload: bytes) -> S2kfRecord:
    """Decode an S2KF record and verify its checksum."""

    body, checksum = payload[:-32], payload[-32:]
    hasher = _blake3_derive_key(_S2KF_CHECKSUM_CONTEXT)
    hasher.update(body)
    if hasher.digest() != checksum:
        raise ValueError("S2KF checksum mismatch")
    if body[:4] != _S2KF_MAGIC:
        raise ValueError("not an S2KF record")
    _version, _reserved, kind = struct.unpack_from("<HBB", body, 4)
    tensor_index, rows, columns = struct.unpack_from("<QQQ", body, 8)
    name_len, groups = struct.unpack_from("<II", body, 32)
    (outputs,) = struct.unpack_from("<Q", body, 40)
    (damping,) = struct.unpack_from("<d", body, 48)
    upstream = body[152:184]
    offset = _S2KF_FIXED_PAYLOAD_BYTES
    name = body[offset : offset + name_len].decode("utf-8")
    offset += name_len
    blocks = []
    for _ in range(groups):
        offset += 4
        size = GROUP_SIZE * GROUP_SIZE * 8
        blocks.append(
            torch.frombuffer(bytearray(body[offset : offset + size]), dtype=torch.float64)
        )
        offset += size
    output = torch.frombuffer(bytearray(body[offset : offset + outputs * 8]), dtype=torch.float64)
    curvature = {tag: name for name, tag in _S2KF_KIND_TAGS.items()}[kind]
    return S2kfRecord(
        curvature=curvature,
        tensor_index=tensor_index,
        tensor_name=name,
        rows=rows,
        columns=columns,
        damping=damping,
        input_blocks=torch.stack(blocks).reshape(groups, GROUP_SIZE, GROUP_SIZE),
        output_weights=output,
        upstream_evidence_digest=upstream,
    )


@dataclass
class EvidenceWriter:
    """Write ``NNNNNN.s2kf`` input-Hessian records for GPU statistics.

    ``activation_cache_digest`` is bound to ``objective_id`` with the same
    function the CPU writer uses, so records are interchangeable at the
    provenance level (their upstream digests differ by domain).
    """

    evidence_dir: Path
    source_model_digest: str
    activation_cache_digest: str
    token_stream_digest: str
    damping: float = 0.0
    objective_id: Optional[str] = "tritium.input-gram@1"
    repair_psd: bool = True
    repaired_blocks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.evidence_dir = Path(self.evidence_dir)
        if self.objective_id is not None:
            from .ptq import bind_kronecker_activation_cache_digest

            self.activation_cache_digest = bind_kronecker_activation_cache_digest(
                self.activation_cache_digest, self.objective_id
            )

    def write(
        self,
        tensor_index: int,
        tensor_name: str,
        rows: int,
        input_blocks: torch.Tensor,
    ) -> Path:
        blocks = input_blocks
        if self.repair_psd:
            blocks, changed = repair_psd_blocks(blocks)
            self.repaired_blocks += changed
        payload = encode_s2kf_record(
            curvature="input-hessian",
            tensor_index=tensor_index,
            tensor_name=tensor_name,
            rows=rows,
            columns=blocks.shape[0] * GROUP_SIZE,
            input_blocks=blocks,
            output_weights=None,
            damping=self.damping,
            source_model_digest=self.source_model_digest,
            activation_cache_digest=self.activation_cache_digest,
            token_stream_digest=self.token_stream_digest,
        )
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        target = self.evidence_dir / f"{tensor_index:06d}.s2kf"
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
        return target
