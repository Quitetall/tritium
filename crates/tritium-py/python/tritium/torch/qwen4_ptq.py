"""Layer-streamed post-training ternarization of Qwen4-MoE checkpoints.

This adapter drives :class:`~.layer_streamed_calibration.LayerStreamedCalibrator`
over a Hugging Face ``qwen4_moe`` safetensors checkpoint using the reference
``transformers`` modules (``Qwen4MoeTextDecoderLayer`` and friends, transformers
commit 6259c23), so the forward is the reference forward. Only one decoder layer
is materialized at a time; the full bf16 model never has to fit in host memory.

Recipe (see ``docs/research/qwen4-ptq-2026-12-04.md``):

* P additive ternary planes (P = 1..3), G128 f16 scales per plane, fitted by
  :func:`~.gpu_ternary_fit.fit_planes_diagonal` (bit-identical to the Rust
  ``fit_joint_ternary`` diagonal fit) against the diagonal input second moment
  ``E[x^2]`` of each tensor's input, optionally refined by GPTQ-style error
  feedback inside each G128 block (:func:`~.gpu_ternary_fit.gptq_refine_planes`);
* routed experts use their routed-token statistics shrunk toward the layer's
  pooled routed-token statistics, so rarely or never routed experts borrow
  curvature instead of being fitted unweighted;
* ternarized: routed experts (``mlp.experts.gate_up_proj`` / ``down_proj``,
  per-expert statistics from routed tokens only), the shared expert, DeltaNet
  ``in_proj_qkv`` / ``in_proj_z`` / ``out_proj`` and full-attention
  ``q/k/v/o_proj``;
* kept in bf16: embeddings, ``lm_head``, the PLE n-gram table and its
  projections/norms/conv, the router, ``shared_expert_gate``, DeltaNet
  ``in_proj_a`` / ``in_proj_b`` (gate/decay heads, 32 rows each), norms,
  hyper-connection weights, conv kernels and the QSA indexer;
* sequential (GPTQ-style) propagation: layer ``i`` calibrates on the outputs of
  the already-ternarized layers ``0..i-1``; inside a layer the mixer (attention
  or DeltaNet) is fitted first and the MLP / experts are calibrated on the
  quantized mixer's output (:data:`MIXER_STAGE`, :data:`MLP_STAGE`).

Checkpoints may carry the ``q8_0-linears`` extension (``scripts/qwen4-q8-mixers.py``,
``docs/research/qwen4-q8-mixers-2026-12-05.md``): listed linears are stored as
``<name>.q8_0`` / ``<name>.q8_0_scales`` instead of planes; :func:`read_ternary_layer`
returns them as :class:`Q8Linear` and :func:`dequantized_overrides` dequantizes them.
They may also carry the ``lowrank-correction`` extension (``scripts/qwen4-ptq.py calibrate
--lowrank-rank``, :mod:`.qwen4_corrections`): a corrected tensor gains ``<name>.lowrank_u``
(bf16 ``[..., rows, r]``) and ``<name>.lowrank_v`` (bf16 ``[..., r, cols]``), ``W = W_hat + U V``;
:func:`read_ternary_layer` returns it as :class:`LowRankCorrected` and
:func:`dequantized_overrides` folds the correction in. On a routed-expert stack with
extra planes (below), ``W_hat`` is the stack with its extra planes folded in, and ``U V``
comes after them.

Checkpoints may carry the ``expert-extra-planes`` extension
(``docs/research/qwen4-expert-extra-planes-2026-12-09.md``): selected routed experts
of a layer have ``X`` more planes than the layer's stack, fitted jointly at
``P + X`` planes by :func:`fit_layer_expert_extra_planes`. The stack keeps its
``[P, E, ...]`` shape (those experts hold the first ``P`` planes of the joint
fit); ``mlp.experts.<param>.extra_plane.trits_d2`` / ``.scales`` hold the other
``X`` planes, ``[X, n, ...]``, one entry per slot, and the int32
``mlp.experts.extra_plane_slots`` ``[E]`` maps expert -> slot (``-1``: none). The
expert's weight is its stack planes then its slot's, accumulated in f32 in that
order. :func:`read_ternary_layer` returns such a stack as
:class:`ExpertExtraPlanes`; readers refuse extensions they do not know
(:func:`check_extensions`) and extra planes that disagree with the manifest
(:func:`check_layer_extra_planes`).

The PLE n-gram table (160M x 128 bf16, ~41 GB) is never loaded whole: the rows
that the calibration and evaluation tokens hash to are gathered once with
:func:`gather_ngram_rows` and served by :class:`CompactRowEmbedding`.

The written checkpoint (:class:`TernaryCheckpointWriter`) is one safetensors
file per decoder layer plus ``preserved-*.safetensors`` for the global dense
tensors. Every ternary tensor ``<hf name>`` is stored as ``<hf name>.trits_d2``
(uint8, SALT V2 D2 code ``trit + 1``, four trits per byte least-significant
first, row-major over the last dimension, shape ``[P, ..., rows, columns / 4]``)
and ``<hf name>.scales`` (float16 ``[P, ..., rows, columns / 128]``), planes
leading; the weight is ``sum_p scales[p] * trits[p]`` accumulated in f32 in
plane order. Every other
tensor of the layer keeps its HF name and bf16 value. ``<hf name>`` is exactly
the checkpoint's name, so fused experts stay ``[E, 2I, H]`` / ``[E, H, I]``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .gpu_ternary_fit import (
    GROUP_SIZE,
    MultiPlaneFit,
    _block_objective,
    dequantize_planes,
    fit_planes_diagonal,
    gptq_refine_planes,
    shrink_expert_statistics,
)
from .layer_streamed_calibration import LayerStatistics

Pathish = Union[str, Path]

LANGUAGE_PREFIX = "model.language_model."
LAYER_PREFIX = LANGUAGE_PREFIX + "layers.{}."
NGRAM_SHARD = re.compile(r"ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
NGRAM_MODULE = "ple.ple_embedding.ngram_embedding"
EXPERTS_MODULE = "mlp.experts"
EXPERT_PARAMETERS = ("gate_up_proj", "down_proj")

#: Layer-relative ``nn.Linear`` modules that are ternarized.
TERNARY_LINEARS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

#: Fit configuration of the live-module PTQ path (``tritium.salt-v2-joint-diagonal-catq-relays-1@1``).
FIT_ALGORITHM = "tritium.salt-v2-joint-diagonal-catq-relays-1@1"
CHECKPOINT_FORMAT = "tritium.qwen4-ternary-ptq-safetensors-v2"
GPTQ_ALGORITHM = "tritium.g128-block-gptq-act-order-refit-best-of-1"
Q8_LINEARS_EXTENSION = "q8_0-linears"
EXPERT_EXTRA_PLANES_EXTENSION = "expert-extra-planes"
#: The low-rank corrections of :mod:`.qwen4_corrections` (``<name>.lowrank_u`` / ``.lowrank_v``).
LOWRANK_EXTENSION = "lowrank-correction"
LOWRANK_U_SUFFIX = ".lowrank_u"
LOWRANK_V_SUFFIX = ".lowrank_v"
#: The Hadamard rotations of :mod:`.qwen4_rotation`. :func:`read_ternary_layer` returns a
#: rotated tensor's stored planes (``W R^T``); readers that need the weights in the input
#: basis go through :func:`.qwen4_rotation.dequantized_layer`.
ROTATION_EXTENSION = "hadamard-rotation"
#: Trained bf16 tensors in the layer files (:mod:`.qwen4_distill`); the planes read as before.
DISTILLED_DENSE_EXTENSION = "distilled-dense"
KNOWN_EXTENSIONS = (
    Q8_LINEARS_EXTENSION,
    EXPERT_EXTRA_PLANES_EXTENSION,
    LOWRANK_EXTENSION,
    ROTATION_EXTENSION,
    DISTILLED_DENSE_EXTENSION,
)
EXTRA_PLANE_SUFFIX = ".extra_plane"
EXTRA_PLANE_SLOTS = EXPERTS_MODULE + ".extra_plane_slots"
NO_EXTRA_PLANE = -1


def MIXER_STAGE(name: str) -> bool:
    """Stage 0 of a layer: everything outside the MLP (attention / DeltaNet linears)."""

    return not name.startswith("mlp.")


def MLP_STAGE(name: str) -> bool:
    """Stage 1: shared expert and routed experts, calibrated on the quantized mixer."""

    return name.startswith("mlp.")


def ternary_linear_filter(name: str, module: nn.Module) -> bool:
    """``linear_filter`` for the calibrator: only the tensors that are ternarized."""

    return isinstance(module, nn.Linear) and name in TERNARY_LINEARS


def experts_filter(name: str, module: nn.Module) -> bool:
    return name == EXPERTS_MODULE


# ---------------------------------------------------------------------------
# Checkpoint access


class SafetensorsCheckpoint:
    """Name-addressed reads from a (sharded) safetensors checkpoint directory."""

    def __init__(self, directory: Pathish) -> None:
        self.directory = Path(directory)
        index = self.directory / "model.safetensors.index.json"
        if index.exists():
            self.weight_map: Dict[str, str] = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            single = self.directory / "model.safetensors"
            with safe_open(str(single), framework="pt") as handle:
                self.weight_map = {name: single.name for name in handle.keys()}

    def names(self, prefix: str = "") -> List[str]:
        return [name for name in self.weight_map if name.startswith(prefix)]

    def load(self, names: Iterable[str]) -> Dict[str, torch.Tensor]:
        from safetensors import safe_open

        by_file: Dict[str, List[str]] = {}
        for name in names:
            by_file.setdefault(self.weight_map[name], []).append(name)
        tensors: Dict[str, torch.Tensor] = {}
        for file_name, members in sorted(by_file.items()):
            with safe_open(str(self.directory / file_name), framework="pt") as handle:
                for name in members:
                    tensors[name] = handle.get_tensor(name)
        return tensors

    def layer_names(self, index: int) -> List[str]:
        return self.names(LAYER_PREFIX.format(index))

    def ngram_shards(self, index: int) -> List[str]:
        """The layer's n-gram table shards in concatenation (natural) order."""

        prefix = LAYER_PREFIX.format(index)
        shards = []
        for name in self.layer_names(index):
            match = NGRAM_SHARD.search(name[len(prefix) :])
            if match:
                shards.append((int(match.group(1)), name))
        return [name for _, name in sorted(shards)]


def load_text_config(directory: Pathish, *, attn_implementation: str = "sdpa"):
    """``Qwen4MoeTextConfig`` from a checkpoint's ``config.json`` (multimodal or text-only)."""

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    raw = json.loads((Path(directory) / "config.json").read_text())
    text = raw.get("text_config", raw)
    config = Qwen4MoeTextConfig(**text)
    config._attn_implementation = attn_implementation
    return config


# ---------------------------------------------------------------------------
# PLE n-gram rows


class _IdCapture(nn.Module):
    # The reference forward reads ``ngram_embedding.weight.device`` for placement.
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Buffer(torch.empty(0, device=device), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return ids.unsqueeze(-1)


@torch.no_grad()
def ngram_row_ids(ngram: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Global n-gram table rows ``[batch, seq, heads]`` for whole sequences (no cache).

    Runs the reference ``Qwen4MoeTextNGramEmbedding.forward`` with its table
    swapped for an id capture, so the hashing is the reference hashing.
    """

    table = ngram.ngram_embedding
    ngram.ngram_embedding = _IdCapture(input_ids.device)
    try:
        return ngram(input_ids.long(), None)
    finally:
        ngram.ngram_embedding = table


class CompactRowEmbedding(nn.Module):
    """An embedding table that holds only selected rows of a much larger table."""

    def __init__(self, row_ids: torch.Tensor, rows: torch.Tensor) -> None:
        super().__init__()
        if row_ids.ndim != 1 or rows.ndim != 2 or rows.shape[0] != row_ids.shape[0]:
            raise ValueError("row_ids must be [n] and rows [n, dim]")
        if row_ids.numel() > 1 and not bool((row_ids[1:] > row_ids[:-1]).all()):
            raise ValueError("row_ids must be strictly increasing")
        self.row_ids = nn.Buffer(row_ids.long(), persistent=False)
        self.rows = nn.Buffer(rows, persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        # Read by the reference forward for device placement only.
        return self.rows

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.row_ids.device).contiguous()
        position = torch.searchsorted(self.row_ids, ids).clamp_max(self.row_ids.numel() - 1)
        if not bool((self.row_ids[position] == ids).all()):
            raise KeyError("an n-gram row was requested that was not gathered")
        return self.rows[position]


def gather_ngram_rows(
    checkpoint: SafetensorsCheckpoint,
    layer: int,
    row_ids: torch.Tensor,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> CompactRowEmbedding:
    """Read the layer's sharded n-gram table once (sequentially) and keep ``row_ids``."""

    from safetensors import safe_open

    wanted = torch.unique(row_ids.reshape(-1).long().cpu())
    rows: Optional[torch.Tensor] = None
    offset = 0
    for count, name in enumerate(checkpoint.ngram_shards(layer)):
        path = checkpoint.directory / checkpoint.weight_map[name]
        with safe_open(str(path), framework="pt") as handle:
            shard = handle.get_tensor(name)
        if rows is None:
            rows = torch.empty(wanted.numel(), shard.shape[1], dtype=shard.dtype)
        lo = int(torch.searchsorted(wanted, offset))
        hi = int(torch.searchsorted(wanted, offset + shard.shape[0]))
        if hi > lo:
            rows[lo:hi] = shard[wanted[lo:hi] - offset]
        offset += shard.shape[0]
        del shard
        if log is not None and count % 16 == 15:
            log(f"ngram shards read: {count + 1}")
    if rows is None:
        raise ValueError(f"layer {layer} has no n-gram table shards")
    if wanted.numel() and int(wanted[-1]) >= offset:
        raise ValueError("an n-gram row id is beyond the table")
    return CompactRowEmbedding(wanted, rows)


# ---------------------------------------------------------------------------
# Layers


def _fast_experts(module: nn.Module) -> None:
    """Route a fused-expert module through the grouped forward (same math, no Python loop per hit)."""

    import weakref

    from .gpu_calibration import routed_expert_forward

    # A weak reference: a bound method stored on the module would be a reference
    # cycle, keeping every streamed layer's ~2 GB of weights alive until a full GC.
    owner = weakref.ref(module)

    def forward(hidden_states, top_k_index, top_k_weights):
        self = owner()
        return routed_expert_forward(
            hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj, self.act_fn
        )

    module.forward = forward


class Qwen4LayerSource:
    """Materializes Qwen4 decoder layers (and the embedding/head) from a checkpoint."""

    def __init__(
        self,
        config,
        checkpoint: SafetensorsCheckpoint,
        *,
        dtype: torch.dtype = torch.bfloat16,
        ngram_rows: Optional[Mapping[int, CompactRowEmbedding]] = None,
        overrides: Optional[Callable[[int], Mapping[str, torch.Tensor]]] = None,
    ) -> None:
        self.config = config
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.ngram_rows = dict(ngram_rows or {})
        self.overrides = overrides

    def empty_layer(self, index: int) -> nn.Module:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

        with torch.device("meta"):
            return Qwen4MoeTextDecoderLayer(self.config, index)

    def layer_state(self, index: int) -> Dict[str, torch.Tensor]:
        prefix = LAYER_PREFIX.format(index)
        names = [name for name in self.checkpoint.layer_names(index) if not NGRAM_SHARD.search(name)]
        state = {name[len(prefix) :]: value for name, value in self.checkpoint.load(names).items()}
        if self.overrides is not None:
            for name, value in self.overrides(index).items():
                if name not in state:
                    raise KeyError(f"override {name!r} is not a layer {index} tensor")
                state[name] = value
        return state

    def load_layer(
        self, index: int, device: torch.device, state: Optional[Dict[str, torch.Tensor]] = None
    ) -> nn.Module:
        """Layer ``index`` on ``device``; ``state`` is a prefetched :meth:`layer_state`."""

        layer = self.empty_layer(index)
        if layer.ple is not None:
            rows = self.ngram_rows.get(index)
            if rows is None:
                raise ValueError(f"layer {index} has a PLE table: gather its n-gram rows first")
            layer.ple.ple_embedding.ngram_embedding = rows
        if state is None:
            state = self.layer_state(index)
        state = {
            name: value.to(device=device, dtype=self.dtype if value.is_floating_point() else value.dtype)
            for name, value in state.items()
        }
        missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
        missing = [name for name in missing if not name.startswith(NGRAM_MODULE)]
        if missing or unexpected:
            raise ValueError(f"layer {index}: missing {missing}, unexpected {unexpected}")
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.to(device=device, dtype=self.dtype)
        # Non-persistent buffers (none expected) would still be on the meta device.
        for name, buffer in layer.named_buffers():
            if buffer.is_meta:
                raise ValueError(f"layer {index}: buffer {name} was not materialized")
        _fast_experts(layer.mlp.experts)
        return layer.eval()

    def dense(self, name: str, device: torch.device) -> torch.Tensor:
        return self.checkpoint.load([name])[name].to(device=device, dtype=self.dtype)

    def head(self, device: torch.device) -> Tuple[nn.Module, torch.Tensor]:
        """``(hyper_connection_mixer, lm_head weight)`` on ``device``."""

        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

        with torch.device("meta"):
            mixer = Qwen4MoeTextGatedResidual(self.config, use_combine=False)
        prefix = LANGUAGE_PREFIX + "hyper_connection_mixer."
        names = self.checkpoint.names(prefix)
        state = {
            name[len(prefix) :]: value.to(device=device, dtype=self.dtype)
            for name, value in self.checkpoint.load(names).items()
        }
        mixer.load_state_dict(state, strict=True, assign=True)
        return mixer.eval(), self.dense("lm_head.weight", device)


class Qwen4ChunkRunner:
    """Per-chunk forward context: token ids, M-RoPE position embeddings and masks.

    ``input_ids`` is ``[sequences, length]`` (unpadded, every sequence starts a
    fresh context); chunk ``c`` is sequences ``c*chunk .. (c+1)*chunk``.
    """

    def __init__(self, config, input_ids: torch.Tensor, chunk_sequences: int, device) -> None:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [sequences, length]")
        self.config = config
        self.input_ids = input_ids.long()
        self.chunk = chunk_sequences
        self.device = torch.device(device)
        self.rotary = Qwen4MoeTextRotaryEmbedding(config).to(self.device)
        self._context: Dict[Tuple[int, int], tuple] = {}

    @property
    def chunks(self) -> int:
        return math.ceil(self.input_ids.shape[0] / self.chunk)

    def ids(self, chunk: int) -> torch.Tensor:
        return self.input_ids[chunk * self.chunk : (chunk + 1) * self.chunk]

    def _context_for(self, batch: int, length: int, dtype: torch.dtype) -> tuple:
        from transformers.masking_utils import create_compression_mask

        key = (batch, length)
        if key not in self._context:
            probe = torch.zeros(batch, length, 1, dtype=dtype, device=self.device)
            positions = torch.arange(length, device=self.device).view(1, 1, -1).expand(3, batch, -1)
            position_embeddings = self.rotary(probe, positions)
            mask = create_compression_mask(
                config=self.config, inputs_embeds=probe, attention_mask=None, cache=None
            )
            self._context[key] = (position_embeddings, mask)
        return self._context[key]

    def embed(self, embed_tokens: torch.Tensor, chunk: int) -> torch.Tensor:
        ids = self.ids(chunk).to(self.device)
        hidden = nn.functional.embedding(ids, embed_tokens)
        return hidden.repeat(1, 1, self.config.hc_count)

    def forward_layer(self, layer: nn.Module, hidden: torch.Tensor, chunk: int) -> torch.Tensor:
        ids = self.ids(chunk).to(self.device)
        position_embeddings, mask = self._context_for(ids.shape[0], ids.shape[1], hidden.dtype)
        return layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=mask,
            conv_mask=None,
            cache=None,
            ple_input_ids=ids,
        )


# ---------------------------------------------------------------------------
# Fitting


@dataclass
class TensorFit:
    """One fitted tensor: HF-relative name, fit, and reconstruction errors.

    ``relative_error`` is curvature-diagonal weighted, ``block_relative_error``
    uses the G128 block second moments (``sum e^T H e / sum w^T H w``), which is
    the layer-output error proxy; ``gptq_win`` is the fraction of (row, group)
    cells where GPTQ refinement beat the diagonal fit (``None`` without GPTQ).
    """

    name: str
    fit: MultiPlaneFit
    relative_error: float
    block_relative_error: Optional[float] = None
    gptq_win: Optional[float] = None


def _relative_error(weight: torch.Tensor, dequantized: torch.Tensor, diagonal: torch.Tensor) -> float:
    """``sum d (w - q)^2 / sum d w^2`` over all rows (curvature-weighted)."""

    weight = weight.double()
    d = diagonal.double().unsqueeze(-2)
    numerator = (((weight - dequantized.double()) ** 2) * d).sum()
    denominator = ((weight**2) * d).sum().clamp_min(1e-300)
    return float(numerator / denominator)


def _block_terms(weight: torch.Tensor, dequantized: torch.Tensor, blocks: torch.Tensor) -> Tuple[float, float]:
    batch, rows, columns = weight.shape
    groups = columns // GROUP_SIZE

    def grouped(x):
        return x.float().reshape(batch, rows, groups, GROUP_SIZE).permute(0, 2, 1, 3)

    w = grouped(weight)
    error = float(_block_objective(w - grouped(dequantized), blocks).sum())
    return error, float(_block_objective(w, blocks).sum())


@dataclass(frozen=True)
class FitOptions:
    planes: int = 1
    gptq: bool = False
    gptq_damp: float = 0.01
    gptq_rounds: int = 2
    expert_prior_tokens: float = 128.0
    expert_batch: int = 64
    gptq_expert_batch: int = 16


def _fit_matrix_batch(weight, diagonal, blocks, options: FitOptions):
    """Fit ``weight [B, R, C]``; returns ``(fit, dequantized f32, gptq win or None)``."""

    fit = fit_planes_diagonal(weight, diagonal, planes=options.planes, zero_metric="identity")
    won = None
    if options.gptq and blocks is not None:
        fit, won = gptq_refine_planes(
            weight, blocks, fit, damp=options.gptq_damp, rounds=options.gptq_rounds
        )
        won = float(won)
    return fit, fit.dequantize(torch.float32), won


def _cat_fits(parts: Sequence[MultiPlaneFit]) -> MultiPlaneFit:
    return MultiPlaneFit(
        trits=torch.cat([p.trits for p in parts], dim=1),
        scales=torch.cat([p.scales for p in parts], dim=1),
        objective=torch.cat([p.objective for p in parts]),
        group_objective=torch.cat([p.group_objective for p in parts]),
    )


def fit_layer(
    layer: nn.Module,
    statistics: LayerStatistics,
    options: FitOptions = FitOptions(),
) -> List[TensorFit]:
    """Fit every captured ternary tensor of a resident layer and replace it by its dequantization.

    Shared-input linears use their site's diagonal (and, with GPTQ, G128 block)
    second moments. Routed experts use per-expert statistics shrunk toward the
    layer's pooled routed-token statistics (``expert_prior_tokens`` pseudo-tokens),
    so experts with few or no calibration tokens borrow the pooled curvature
    instead of being fitted unweighted.
    """

    fits: List[TensorFit] = []
    modules = dict(layer.named_modules())
    for site in statistics.sites:
        diagonal = site.statistics.diagonal_second_moment()
        has_blocks = site.statistics.block_sum is not None
        blocks = site.statistics.block_gram()[None] if has_blocks else None
        for name in site.modules:
            weight = modules[name].weight
            fit, dequantized, won = _fit_matrix_batch(weight[None], diagonal[None], blocks, options)
            fit = MultiPlaneFit(
                trits=fit.trits[:, 0],
                scales=fit.scales[:, 0],
                objective=fit.objective[0],
                group_objective=fit.group_objective[0],
            )
            block_error = None
            if blocks is not None:
                numerator, denominator = _block_terms(weight[None], dequantized, blocks)
                block_error = numerator / max(denominator, 1e-300)
            fits.append(
                TensorFit(
                    name + ".weight",
                    fit,
                    _relative_error(weight, dequantized[0], diagonal),
                    block_error,
                    won,
                )
            )
            weight.copy_(dequantized[0].to(weight.dtype))
            del dequantized
    for path, expert_stats in statistics.experts.items():
        module = modules[path]
        for parameter, stats in (("gate_up_proj", expert_stats.gate_up), ("down_proj", expert_stats.down)):
            weight = getattr(module, parameter)
            counts = stats.counts
            diagonal = shrink_expert_statistics(
                stats.diagonal_sum, counts, prior_tokens=options.expert_prior_tokens
            )
            block_sum = stats.block_sum
            pooled_block = None
            if block_sum is not None:
                pooled_block = block_sum.sum(dim=0) / counts.sum().double()
            batch_size = options.gptq_expert_batch if options.gptq else options.expert_batch
            parts = []
            terms = [0.0, 0.0, 0.0, 0.0]
            wins = []
            for start in range(0, weight.shape[0], batch_size):
                stop = min(weight.shape[0], start + batch_size)
                blocks = None
                if block_sum is not None:
                    n = counts[start:stop].double()[:, None, None, None]
                    tau = options.expert_prior_tokens
                    blocks = (block_sum[start:stop] + tau * pooled_block) / (n + tau)
                    blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
                part, dequantized, won = _fit_matrix_batch(
                    weight[start:stop], diagonal[start:stop], blocks, options
                )
                d = diagonal[start:stop].double().unsqueeze(-2)
                w = weight[start:stop].double()
                terms[0] += float((((w - dequantized.double()) ** 2) * d).sum())
                terms[1] += float(((w**2) * d).sum())
                if blocks is not None:
                    numerator, denominator = _block_terms(weight[start:stop], dequantized, blocks)
                    terms[2] += numerator
                    terms[3] += denominator
                if won is not None:
                    wins.append(won * (stop - start))
                weight[start:stop] = dequantized.to(weight.dtype)
                parts.append(part)
                del dequantized, d, w, blocks
            fits.append(
                TensorFit(
                    f"{path}.{parameter}",
                    _cat_fits(parts),
                    terms[0] / max(terms[1], 1e-300),
                    terms[2] / max(terms[3], 1e-300) if block_sum is not None else None,
                    sum(wins) / weight.shape[0] if wins else None,
                )
            )
    return fits


def _fit_expert_subset(weight, diagonal, block_sum, pooled_block, counts, index, options: FitOptions):
    """Fit experts ``index`` (ascending) of ``weight [E, R, C]`` at ``options.planes`` planes, in
    batches, as :func:`fit_layer` fits the whole stack, and write their dequantization back.

    Returns ``(fit over index or None, [diag num, diag den, block num, block den], wins)``.
    """

    batch_size = options.gptq_expert_batch if options.gptq else options.expert_batch
    parts = []
    terms = [0.0, 0.0, 0.0, 0.0]
    wins = []
    for start in range(0, len(index), batch_size):
        chosen = index[start : start + batch_size]
        rows = torch.tensor(chosen, dtype=torch.long, device=weight.device)
        w = weight[rows]
        d_batch = diagonal[rows.to(diagonal.device)]
        blocks = None
        if block_sum is not None:
            n = counts[rows.to(counts.device)].double()[:, None, None, None]
            tau = options.expert_prior_tokens
            blocks = (block_sum[rows.to(block_sum.device)] + tau * pooled_block) / (n + tau)
            blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
        part, dequantized, won = _fit_matrix_batch(w, d_batch, blocks, options)
        d = d_batch.double().unsqueeze(-2)
        terms[0] += float((((w.double() - dequantized.double()) ** 2) * d).sum())
        terms[1] += float(((w.double() ** 2) * d).sum())
        if blocks is not None:
            numerator, denominator = _block_terms(w, dequantized, blocks)
            terms[2] += numerator
            terms[3] += denominator
        if won is not None:
            wins.append(won * len(chosen))
        weight[rows] = dequantized.to(weight.dtype)
        parts.append(part)
        del dequantized, d, w, blocks
    return (_cat_fits(parts) if parts else None), terms, wins


def _scatter_expert_fits(planes: int, experts: int, pieces) -> MultiPlaneFit:
    """One ``[planes, E, ...]`` stack fit from ``[(ascending expert ids, fit), ...]`` covering
    every expert once; a fit with more planes contributes its first ``planes``."""

    first = next(fit for _, fit in pieces if fit is not None)
    device = first.trits.device

    def empty(like, leading):
        return torch.empty(leading + tuple(like.shape[len(leading) :]), dtype=like.dtype, device=device)

    trits = empty(first.trits, (planes, experts))
    scales = empty(first.scales, (planes, experts))
    objective = empty(first.objective, (experts,))
    group_objective = empty(first.group_objective, (experts,))
    for index, fit in pieces:
        if fit is None:
            continue
        rows = torch.tensor(index, dtype=torch.long, device=device)
        trits[:, rows] = fit.trits[:planes].to(device)
        scales[:, rows] = fit.scales[:planes].to(device)
        objective[rows] = fit.objective.to(device)
        group_objective[rows] = fit.group_objective.to(device)
    return MultiPlaneFit(trits=trits, scales=scales, objective=objective, group_objective=group_objective)


def fit_layer_expert_extra_planes(
    layer: nn.Module,
    statistics: LayerStatistics,
    options: FitOptions,
    extra_experts: Sequence[int],
    extra_planes: int = 1,
) -> Tuple[List[TensorFit], Optional[torch.Tensor]]:
    """:func:`fit_layer`, with routed experts ``extra_experts`` fitted jointly at
    ``options.planes + extra_planes`` planes (the ``expert-extra-planes`` extension).

    Every other tensor is fitted exactly as :func:`fit_layer` fits it. An expert with extra
    planes is one joint ``P + X``-plane fit (diagonal fit, then GPTQ refinement over all
    ``P + X`` planes) -- not a ``P``-plane fit plus a residual plane. Its first ``P`` planes
    (largest scales first, the fit's canonical order) go into the stack's TensorFit
    ``mlp.experts.<param>``, its last ``X`` into ``mlp.experts.<param>.extra_plane``
    (``[X, n, ...]``, experts in ascending order). The module's weights become the
    dequantization, as :func:`fit_layer` leaves them, so propagation sees the extra planes.

    Returns ``(fits, slots)``: ``slots`` is the int32 expert -> slot map
    (:func:`extra_plane_slots`) to store as ``mlp.experts.extra_plane_slots``, or ``None``
    when nothing got extra planes (no listed experts, or a stage without experts).
    """

    if not extra_experts or not statistics.experts:
        return fit_layer(layer, statistics, options), None
    planes = options.planes
    if extra_planes < 1 or planes + extra_planes > 3:
        raise ValueError(f"{planes} planes + {extra_planes} extra planes: need 1..3 in all")
    fits = fit_layer(layer, dataclasses.replace(statistics, experts={}), options)
    joint = dataclasses.replace(options, planes=planes + extra_planes)
    modules = dict(layer.named_modules())
    slots = None
    for path, expert_stats in statistics.experts.items():
        module = modules[path]
        experts = getattr(module, EXPERT_PARAMETERS[0]).shape[0]
        slots = extra_plane_slots(experts, extra_experts)
        hot = slot_experts(slots)
        hot_set = set(hot)
        cold = [expert for expert in range(experts) if expert not in hot_set]
        for parameter, stats in (("gate_up_proj", expert_stats.gate_up), ("down_proj", expert_stats.down)):
            weight = getattr(module, parameter)
            counts = stats.counts
            diagonal = shrink_expert_statistics(
                stats.diagonal_sum, counts, prior_tokens=options.expert_prior_tokens
            )
            block_sum = stats.block_sum
            pooled_block = None
            if block_sum is not None:
                pooled_block = block_sum.sum(dim=0) / counts.sum().double()
            cold_fit, cold_terms, cold_wins = _fit_expert_subset(
                weight, diagonal, block_sum, pooled_block, counts, cold, options
            )
            hot_fit, hot_terms, hot_wins = _fit_expert_subset(
                weight, diagonal, block_sum, pooled_block, counts, hot, joint
            )
            terms = [a + b for a, b in zip(cold_terms, hot_terms)]
            has_blocks = block_sum is not None
            wins = cold_wins + hot_wins
            fits.append(
                TensorFit(
                    f"{path}.{parameter}",
                    _scatter_expert_fits(planes, experts, [(cold, cold_fit), (hot, hot_fit)]),
                    terms[0] / max(terms[1], 1e-300),
                    terms[2] / max(terms[3], 1e-300) if has_blocks else None,
                    sum(wins) / experts if wins else None,
                )
            )
            # The extra planes' record carries the errors of the experts that have them.
            fits.append(
                TensorFit(
                    f"{path}.{parameter}{EXTRA_PLANE_SUFFIX}",
                    MultiPlaneFit(
                        trits=hot_fit.trits[planes:],
                        scales=hot_fit.scales[planes:],
                        objective=hot_fit.objective,
                        group_objective=hot_fit.group_objective,
                    ),
                    hot_terms[0] / max(hot_terms[1], 1e-300),
                    hot_terms[2] / max(hot_terms[3], 1e-300) if has_blocks else None,
                    sum(hot_wins) / len(hot) if hot_wins else None,
                )
            )
    return fits, slots


@dataclass(frozen=True)
class Q8Linear:
    """A linear stored as ggml-style Q8_0 (:mod:`.qwen4_int8`): int8 ``q`` and f16 ``d`` per 32 columns."""

    q: torch.Tensor
    d: torch.Tensor


@dataclass(frozen=True)
class LowRankCorrected:
    """A stored tensor (``(trits, scales)`` or :class:`Q8Linear`) with its low-rank
    correction (the ``lowrank-correction`` extension): ``W = W_hat + U V``, ``U`` bf16
    ``[..., rows, r]``, ``V`` bf16 ``[..., r, cols]``."""

    base: object
    u: torch.Tensor
    v: torch.Tensor


def dequantized_overrides(fits: Mapping[str, object], dtype=torch.bfloat16):
    """``{name: dense}`` from ``{name: (trits int8 [P, ...], scales f16 [P, ..., groups])}``
    (or :class:`Q8Linear` values, the Q8_0 extension; :class:`LowRankCorrected` values fold
    ``U V`` in, in f32, before the cast)."""

    from .qwen4_int8 import q8_0_dequantize_chunked

    out = {}
    for name, value in fits.items():
        if isinstance(value, LowRankCorrected):
            base = dequantized_overrides({name: value.base}, torch.float32)[name]
            out[name] = (base + value.u.float() @ value.v.float()).to(dtype)
        elif isinstance(value, Q8Linear):
            out[name] = q8_0_dequantize_chunked(value.q, value.d, dtype)
        elif isinstance(value, ExpertExtraPlanes):
            out[name] = value.dequantize().to(dtype)
        else:
            trits, scales = value
            out[name] = dequantize_planes(trits, scales).to(dtype)
    return out


# ---------------------------------------------------------------------------
# Checkpoint format


def check_extensions(manifest: Mapping[str, object]) -> Tuple[str, ...]:
    """The manifest's format extensions; raises ``ValueError`` on one this reader does not know."""

    extensions = tuple(manifest.get("extensions") or ())
    unknown = [name for name in extensions if name not in KNOWN_EXTENSIONS]
    if unknown:
        raise ValueError(f"unsupported ternary checkpoint extensions {unknown} (known: {list(KNOWN_EXTENSIONS)})")
    return extensions


def extra_plane_slots(experts: int, extra_experts: Iterable[int]) -> torch.Tensor:
    """The int32 ``[experts]`` expert -> slot map giving ``extra_experts`` slots in ascending order."""

    chosen = sorted(int(expert) for expert in extra_experts)
    if len(set(chosen)) != len(chosen) or any(not 0 <= expert < experts for expert in chosen):
        raise ValueError(f"extra-plane experts {chosen} must be distinct and below {experts}")
    slots = torch.full((experts,), NO_EXTRA_PLANE, dtype=torch.int32)
    for slot, expert in enumerate(chosen):
        slots[expert] = slot
    return slots


def slot_experts(slots: torch.Tensor) -> List[int]:
    """The expert in each slot of an expert -> slot map; raises ``ValueError`` unless the
    non-negative entries are exactly ``0..n`` once each."""

    values = [int(value) for value in slots.reshape(-1).tolist()]
    present = [(slot, expert) for expert, slot in enumerate(values) if slot != NO_EXTRA_PLANE]
    if sorted(slot for slot, _ in present) != list(range(len(present))):
        raise ValueError(f"malformed extra-plane slot map {values}")
    return [expert for _, expert in sorted(present)]


def fold_extra_planes(
    stack: torch.Tensor, extra_trits: torch.Tensor, extra_scales: torch.Tensor, slots: torch.Tensor
) -> torch.Tensor:
    """Dense f32 stack ``[E, ...]`` (:func:`dequantize_planes` of its ``P`` planes) with each
    slot's ``X`` extra planes (int8 ``[X, n, ...]``, f16 ``[X, n, ..., groups]``) added to its
    expert one plane at a time, in plane order: the same bits as :func:`dequantize_planes` of
    that expert's ``P + X`` planes. (That loop accumulates from +0, so its sum is never -0, and
    one plane dequantized alone is exactly the term it adds, up to the sign of a zero.)"""

    experts = slot_experts(slots)
    if len(experts) != extra_trits.shape[1] or slots.numel() != stack.shape[0]:
        raise ValueError(f"{len(experts)} slots for {extra_trits.shape[1]} extra-plane entries")
    out = stack.clone()
    if experts:
        rows = torch.tensor(experts, dtype=torch.long, device=stack.device)
        for plane in range(extra_trits.shape[0]):
            term = dequantize_planes(extra_trits[plane : plane + 1], extra_scales[plane : plane + 1])
            out[rows] = out[rows] + term.to(device=stack.device, dtype=stack.dtype)
    return out


@dataclass(frozen=True)
class ExpertExtraPlanes:
    """A routed-expert stack with per-expert extra planes (``expert-extra-planes``)."""

    trits: torch.Tensor  # int8 [P, E, rows, columns]
    scales: torch.Tensor  # f16 [P, E, rows, groups]
    extra_trits: torch.Tensor  # int8 [X, n, rows, columns]
    extra_scales: torch.Tensor  # f16 [X, n, rows, groups]
    slots: torch.Tensor  # int32 [E]

    def experts(self) -> List[int]:
        return slot_experts(self.slots)

    def expert_planes(self, expert: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expert ``expert``'s planes, ``P`` or ``P + X`` (stack then slot), as ``(trits, scales)``."""

        trits, scales = self.trits[:, expert], self.scales[:, expert]
        slot = int(self.slots[expert])
        if slot != NO_EXTRA_PLANE:
            trits = torch.cat([trits, self.extra_trits[:, slot]])
            scales = torch.cat([scales, self.extra_scales[:, slot]])
        return trits, scales

    def dequantize(self) -> torch.Tensor:
        """Dense f32 ``[E, rows, columns]``."""

        return fold_extra_planes(
            dequantize_planes(self.trits, self.scales), self.extra_trits, self.extra_scales, self.slots
        )


def pack_trits_d2(trits: torch.Tensor) -> torch.Tensor:
    """SALT V2 D2: ``code = trit + 1``, four per byte, least-significant slot first."""

    if trits.shape[-1] % 4:
        raise ValueError("the last dimension must be divisible by 4")
    codes = (trits.to(torch.int16) + 1).to(torch.uint8).reshape(*trits.shape[:-1], -1, 4)
    packed = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
    return packed.contiguous()


def unpack_trits_d2(packed: torch.Tensor) -> torch.Tensor:
    codes = torch.stack([(packed >> shift) & 0b11 for shift in (0, 2, 4, 6)], dim=-1)
    if bool((codes == 0b11).any()):
        raise ValueError("reserved D2 code 11")
    return (codes.to(torch.int8) - 1).reshape(*packed.shape[:-1], packed.shape[-1] * 4)


class TernaryCheckpointWriter:
    """Writes the ternary checkpoint described in the module docstring."""

    def __init__(self, directory: Pathish, source: Pathish) -> None:
        self.directory = Path(directory)
        self.source = Path(source)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.layers: Dict[int, dict] = {}

    def layer_path(self, index: int) -> Path:
        return self.directory / f"layer-{index:02d}.safetensors"

    def write_layer(
        self,
        index: int,
        fits: Sequence[TensorFit],
        dense: Mapping[str, torch.Tensor],
    ) -> None:
        from safetensors.torch import save_file

        prefix = LAYER_PREFIX.format(index)
        tensors: Dict[str, torch.Tensor] = {}
        ternary = {}
        for item in fits:
            full = prefix + item.name
            trits = item.fit.trits.cpu()
            tensors[full + ".trits_d2"] = pack_trits_d2(trits)
            tensors[full + ".scales"] = item.fit.scales.cpu().contiguous()
            ternary[full] = dict(
                shape=list(trits.shape[1:]),
                planes=int(trits.shape[0]),
                group_size=GROUP_SIZE,
                weighted_relative_error=item.relative_error,
                block_relative_error=item.block_relative_error,
                gptq_win_fraction=item.gptq_win,
                zero_fraction=[float((plane == 0).float().mean()) for plane in trits],
                trit_bytes=int(tensors[full + ".trits_d2"].numel()),
                scale_bytes=int(tensors[full + ".scales"].numel() * 2),
            )
        for name, value in dense.items():
            full = prefix + name
            if full in ternary:
                continue
            tensors[full] = value.detach().cpu().contiguous()
        temporary = self.layer_path(index).with_suffix(".tmp")
        save_file(tensors, str(temporary), metadata={"format": CHECKPOINT_FORMAT, "layer": str(index)})
        temporary.replace(self.layer_path(index))
        self.layers[index] = ternary

    def write_manifest(self, extra: Mapping[str, object]) -> None:
        manifest = dict(
            format=CHECKPOINT_FORMAT,
            source=str(self.source),
            fit_algorithm=FIT_ALGORITHM,
            group_size=GROUP_SIZE,
            trit_codec="salt-v2-d2 (code = trit + 1, 4 per byte, LSB first, row-major)",
            plane_layout="planes leading: trits_d2 [P, ..., cols/4], scales [P, ..., cols/128]; "
            "weight = sum_p scales[p] (per G128 group) * trits[p], accumulated in f32 in plane order",
            scale_dtype="float16",
            ternary_linears=list(TERNARY_LINEARS),
            ternary_experts=[f"{EXPERTS_MODULE}.{name}" for name in EXPERT_PARAMETERS],
            layers={str(index): tensors for index, tensors in sorted(self.layers.items())},
            **extra,
        )
        (self.directory / "tritium-ternary.json").write_text(json.dumps(manifest, indent=1) + "\n")


def expert_extra_planes_manifest(extra_planes: int, experts_by_layer: Sequence[Sequence[int]]) -> dict:
    """Manifest fields of the ``expert-extra-planes`` extension, for :meth:`TernaryCheckpointWriter.write_manifest`
    (merge ``extensions`` with any others the checkpoint declares)."""

    return dict(
        extensions=[EXPERT_EXTRA_PLANES_EXTENSION],
        expert_extra_planes=dict(
            planes=int(extra_planes),
            experts_by_layer=[sorted(int(expert) for expert in experts) for experts in experts_by_layer],
            layout="per layer: mlp.experts.extra_plane_slots int32 [E] (expert -> slot, -1 none); "
            "mlp.experts.<gate_up_proj|down_proj>.extra_plane.trits_d2 / .scales [X, n, rows, cols/4 | cols/128]; "
            "an expert with a slot is its stack planes then its slot's, accumulated in f32 in that order",
        ),
    )


def read_ternary_layer(directory: Pathish, index: int) -> Dict[str, object]:
    """``{layer-relative name: (trits int8, scales f16)}`` for one written layer; linears of
    the Q8_0 extension (``<name>.q8_0`` / ``<name>.q8_0_scales``) come back as :class:`Q8Linear`,
    expert stacks with extra planes as :class:`ExpertExtraPlanes`, and a tensor with a low-rank
    correction as :class:`LowRankCorrected` around what it would be without one. Refuses extra
    planes or corrections the directory's manifest (when it has one) does not declare."""

    from safetensors.torch import load_file

    from .qwen4_int8 import Q8_0_SCALES_SUFFIX, Q8_0_SUFFIX

    prefix = LAYER_PREFIX.format(index)
    tensors = load_file(str(Path(directory) / f"layer-{index:02d}.safetensors"))
    out: Dict[str, object] = {}
    for name, value in tensors.items():
        if name.endswith(".trits_d2"):
            base = name[: -len(".trits_d2")]
            out[base[len(prefix) :]] = (unpack_trits_d2(value), tensors[base + ".scales"])
        elif name.endswith(Q8_0_SUFFIX):
            base = name[: -len(Q8_0_SUFFIX)]
            out[base[len(prefix) :]] = Q8Linear(value, tensors[base + Q8_0_SCALES_SUFFIX])
    manifest = _read_manifest(directory)
    # expert-extra-planes first: a stack's W_hat is its planes with its extra planes.
    _fold_extra_plane_entries(manifest, index, out, tensors.get(prefix + EXTRA_PLANE_SLOTS))
    # lowrank-correction: W = W_hat + U V, after any extra planes.
    corrected = []
    for name, value in tensors.items():
        if name.endswith(LOWRANK_U_SUFFIX):
            base = name[: -len(LOWRANK_U_SUFFIX)]
            key = base[len(prefix) :]
            if key not in out or base + LOWRANK_V_SUFFIX not in tensors:
                raise ValueError(f"{name}: a low-rank correction without its tensor or its V factor")
            out[key] = LowRankCorrected(out[key], value, tensors[base + LOWRANK_V_SUFFIX])
            corrected.append(key)
        elif name.endswith(LOWRANK_V_SUFFIX) and name[: -len(LOWRANK_V_SUFFIX)] + LOWRANK_U_SUFFIX not in tensors:
            raise ValueError(f"{name}: a low-rank V factor without its U factor")
    if corrected and manifest is not None and LOWRANK_EXTENSION not in check_extensions(manifest):
        raise ValueError(
            f"layer {index} carries low-rank corrections ({corrected}) but the manifest does not declare "
            f"the {LOWRANK_EXTENSION} extension"
        )
    return out


def manifest_extra_plane_experts(manifest: Optional[Mapping[str, object]], index: int) -> Tuple[int, List[int]]:
    """``(X, experts)`` the manifest's ``expert-extra-planes`` gives decoder layer ``index``:
    ``(0, [])`` without a manifest or the extension. Raises ``ValueError`` on an unknown
    extension, on ``expert_extra_planes`` without the extension, or on a malformed spec."""

    if manifest is None:
        return 0, []
    if EXPERT_EXTRA_PLANES_EXTENSION not in check_extensions(manifest):
        if manifest.get("expert_extra_planes") is not None:
            raise ValueError(f"manifest has expert_extra_planes without the {EXPERT_EXTRA_PLANES_EXTENSION} extension")
        return 0, []
    spec = manifest.get("expert_extra_planes")
    by_layer = spec.get("experts_by_layer") if isinstance(spec, Mapping) else None
    planes = spec.get("planes") if isinstance(spec, Mapping) else None
    valid_planes = type(planes) is int and planes in (1, 2)
    if not valid_planes or not isinstance(by_layer, list) or not 0 <= index < len(by_layer):
        raise ValueError(f"manifest expert_extra_planes {spec!r} gives no plane count (1 or 2) or no layer {index}")
    return planes, sorted(int(expert) for expert in by_layer[index])


def check_layer_extra_planes(
    manifest: Optional[Mapping[str, object]],
    index: int,
    slots: Optional[torch.Tensor],
    extra: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
) -> List[int]:
    """Check decoder layer ``index``'s stored expert extra planes against ``manifest`` (``None``:
    a directory without one, checked for structure only). ``slots`` is the stored slot map or
    ``None``; ``extra`` maps each stack name (``mlp.experts.<param>``) to its stored
    ``.extra_plane`` ``(trits [X, n, ...], scales)``. Returns the experts in slot order.

    Raises ``ValueError`` unless the layer stores either nothing or the slot map and both
    projections' extra planes, and, with a manifest, the extension is declared, the slot map's
    experts are the manifest's list for the layer and every projection has its ``X`` planes;
    a layer the manifest lists experts for must store them."""

    names = sorted(f"{EXPERTS_MODULE}.{parameter}" for parameter in EXPERT_PARAMETERS)
    planes, listed = manifest_extra_plane_experts(manifest, index)
    if not extra and slots is None:
        if listed:
            raise ValueError(f"layer {index}: the manifest gives experts {listed} extra planes; the layer stores none")
        return []
    if manifest is not None and not planes:
        raise ValueError(f"layer {index} stores expert extra planes; the manifest lacks {EXPERT_EXTRA_PLANES_EXTENSION}")
    if slots is None or sorted(extra) != names:
        raise ValueError(f"layer {index}: expert extra planes need the slot map and both projections, not {sorted(extra)}")
    experts = slot_experts(slots)
    if manifest is not None and sorted(experts) != listed:
        raise ValueError(f"layer {index}: slot map experts {sorted(experts)} vs manifest {listed}")
    for name, (trits, _) in extra.items():
        if trits.shape[1] != len(experts) or (manifest is not None and trits.shape[0] != planes):
            raise ValueError(
                f"layer {index}: {name} extra planes {tuple(trits.shape)} for {len(experts)} slots "
                f"(manifest: {planes} planes)"
            )
    return experts


def _read_manifest(directory: Pathish) -> Optional[dict]:
    """The checkpoint directory's manifest, or ``None`` before the writer has written one."""

    path = Path(directory) / "tritium-ternary.json"
    return json.loads(path.read_text()) if path.exists() else None


def _fold_extra_plane_entries(manifest: Optional[Mapping[str, object]], index: int, out: Dict[str, object], slots) -> None:
    """Replace a stack and its ``.extra_plane`` entry of ``out`` by one :class:`ExpertExtraPlanes`,
    after :func:`check_layer_extra_planes` (against the directory's manifest, when it has one)."""

    stacks = [f"{EXPERTS_MODULE}.{parameter}" for parameter in EXPERT_PARAMETERS]
    extra = {name: out.pop(name + EXTRA_PLANE_SUFFIX) for name in stacks if name + EXTRA_PLANE_SUFFIX in out}
    check_layer_extra_planes(manifest, index, slots, extra)
    for name, (extra_trits, extra_scales) in extra.items():
        trits, scales = out[name]
        if extra_trits.shape[2:] != trits.shape[2:]:
            raise ValueError(f"layer {index}: {name} extra planes {tuple(extra_trits.shape)} vs stack {tuple(trits.shape)}")
        if trits.shape[0] + extra_trits.shape[0] > 3:
            raise ValueError(f"layer {index}: {name} would have more than 3 planes")
        out[name] = ExpertExtraPlanes(trits, scales, extra_trits, extra_scales, slots)
