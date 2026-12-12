"""Hadamard incoherence processing for the Qwen4 ternary linears (QuIP#/QuaRot style).

For a linear ``y = W x`` the checkpoint stores ``Q(W R^T)`` and the executor feeds it
``R x``, with ``R = H D``:

* ``D`` is a fixed diagonal of +/-1 signs over the input width, generated from a
  recorded 64-bit seed by :func:`splitmix64_signs`;
* ``H`` is the normalized Sylvester-Walsh-Hadamard transform applied independently
  to each ``block``-wide slice of the input (``block`` a power of two dividing the
  width; ``block == width`` is the full transform).

``R`` is orthogonal, so ``(W R^T)(R x) = W x`` exactly in exact arithmetic. The
point is that ``W R^T`` has its outliers spread over the block ("incoherent"),
which a per-group ternary code represents with less error. ``R x`` is the transform
of the Bonsai/PrismML basis (``SignedBlockHadamard::rotate`` on the host,
``q35_signed_fwht_rows`` on the device): signs first, then the butterfly.

Calibration statistics follow the basis change. The fitter consumes the input
second moment ``S = E[x x^T]`` (its diagonal and its G128 diagonal blocks); in the
rotated basis it is ``R S R^T``. :func:`rotate_statistics` computes both pieces:

* from the full Gram ``S`` (any block), or
* from the G128 diagonal blocks alone when ``block`` divides 128: then ``R`` maps
  every 128-column group to itself, so the rotated group block is
  ``R_g S_gg R_g^T`` exactly.

The rotated diagonal is the diagonal of ``R S R^T`` (it depends on the
off-diagonal terms of ``S``), so a rotated fit always needs block (or full)
statistics, even without GPTQ. GPTQ then runs on the rotated G128 blocks.

The calibrator can capture full Grams for ordinary linears (``full=True``) but only
G128 blocks for the routed experts (a per-expert full Gram of ``gate_up`` would be
256 x 2048^2 x 8 B = 8.6 GB per layer), so the MLP sites (shared and routed experts
share one input) rotate over blocks dividing 128. The default :class:`RotationPlan`
uses 128-wide blocks everywhere: they need no full Gram, and the CPU proxy found them
at least as good as full-width rotations for the G128 fitter.

**Format extension** ``hadamard-rotation`` (``docs/research/qwen4-rotation-2026-12-09.md``):
the manifest lists the extension, a ``rotation`` summary, and each rotated tensor's
entry carries ``rotation = {kind, block, seed, sign_generator, ...}``. Tensor bytes
and names are unchanged; they hold the planes of ``W R^T``. Readers must refuse an
extension, kind or sign generator they do not know: :func:`read_manifest`,
:func:`read_rotations` and :func:`dequantized_layer` refuse rotation records without
the declared extension, and extensions whose composition with the rotation is not
defined (:data:`KNOWN_EXTENSIONS`) on a rotated checkpoint. With the other weight
extensions a linear's weight is ``W = unrotate(stack planes, then any expert extra
planes) + U V``; ``U`` / ``V`` act on the unrotated input.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .gpu_ternary_fit import GROUP_SIZE, MultiPlaneFit, shrink_expert_statistics
from .layer_streamed_calibration import LayerStatistics
from .qwen4_ptq import (
    CHECKPOINT_FORMAT,
    EXPERT_EXTRA_PLANES_EXTENSION,
    EXTRA_PLANE_SUFFIX,
    LAYER_PREFIX,
    LOWRANK_EXTENSION,
    Q8_LINEARS_EXTENSION,
    ROTATION_EXTENSION,
    FitOptions,
    LowRankCorrected,
    TensorFit,
    TernaryCheckpointWriter,
    _block_terms,
    _cat_fits,
    _fit_matrix_batch,
    _relative_error,
    dequantized_overrides,
    fit_layer,
    read_ternary_layer,
)

Pathish = Union[str, Path]

#: The only rotation kind: signed block Walsh-Hadamard, ``R = H_block D``.
ROTATION_KIND = "hadamard"
#: ``D[i] = -1`` iff the top bit of the ``i``-th SplitMix64 output of the seed is set.
SIGN_GENERATOR = "splitmix64-msb"
#: Extensions a rotated checkpoint may carry: those whose composition with the rotation
#: is defined and tested. A Q8_0 linear carries no rotation record and reads the
#: unrotated input. Expert extra planes are planes of their stack's ``W R^T`` and take
#: its rotation (a rotation record of their own is refused). A low-rank correction acts
#: on the unrotated input: ``W = unrotate(W_hat') + U V`` (:func:`dequantized_layer`).
#: Another extension joins this set only once its composition with the rotation is
#: defined and tested; until then a rotated checkpoint that carries it is refused.
KNOWN_EXTENSIONS = frozenset(
    {ROTATION_EXTENSION, Q8_LINEARS_EXTENSION, EXPERT_EXTRA_PLANES_EXTENSION, LOWRANK_EXTENSION}
)

ROTATION_SCHEME = (
    "y = (W R^T)(R x) with R = H_block D: D = diag(+/-1) from the recorded seed "
    "(sign_generator splitmix64-msb: state += 0x9E3779B97F4A7C15, z = mix(state), "
    "sign = -1 if z >> 63 else +1, one output per input column in order), H_block the "
    "normalized Sylvester-Walsh-Hadamard transform (entries (-1)^popcount(i & j) / sqrt(block)) "
    "applied to each block-wide slice; R x = H_block (D x). The planes store W R^T; "
    "W = (W R^T) R, i.e. each stored row w' maps back to D (H_block w')."
)

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _splitmix64_mix(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


@functools.lru_cache(maxsize=256)
def _signs_cached(seed: int, width: int) -> Tuple[int, ...]:
    state = seed & _MASK64
    out = []
    for _ in range(width):
        state = (state + _GOLDEN) & _MASK64
        out.append(-1 if _splitmix64_mix(state) >> 63 else 1)
    return tuple(out)


def splitmix64_signs(seed: int, width: int) -> torch.Tensor:
    """``width`` signs (int8 +/-1) from ``seed`` (generator ``splitmix64-msb``)."""

    if not 0 <= seed <= _MASK64:
        raise ValueError("the sign seed must be an unsigned 64-bit integer")
    if width <= 0:
        raise ValueError("width must be positive")
    return torch.tensor(_signs_cached(int(seed), int(width)), dtype=torch.int8)


#: How :func:`derive_seed` derives a site's seed (written into the manifest's plan).
SEED_DERIVATION = (
    "per (layer, site): the first SplitMix64 output of state base_seed ^ ((layer & 0xFFFFFF) << 8) "
    "^ (site_index & 0xFF), i.e. splitmix64_mix(((base_seed ^ (layer << 8) ^ site_index) + "
    "0x9E3779B97F4A7C15) mod 2^64); site_index is the site's position in mixer_in, mixer_out, "
    "mlp_in, mlp_down. Readers use the per-tensor recorded seeds, not this rule"
)


def derive_seed(base_seed: int, layer: int, site: int) -> int:
    """The sign seed of input site ``site`` of layer ``layer``: the first SplitMix64 output
    of the state ``base_seed ^ (layer << 8) ^ site`` (see :data:`SEED_DERIVATION`)."""

    state = (base_seed ^ ((layer & 0xFFFFFF) << 8) ^ (site & 0xFF)) & _MASK64
    return _splitmix64_mix((state + _GOLDEN) & _MASK64)


def _inverse_sqrt_power_of_two(n: int) -> float:
    """``1/sqrt(n)`` for ``n = 2^k``, computed as the Rust host does (exact for even ``k``)."""

    k = n.bit_length() - 1
    whole = 1.0 / float(1 << (k // 2))
    return whole if k % 2 == 0 else whole * math.sqrt(0.5)


def fwht_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform of every ``block``-wide slice of the last dimension.

    The butterfly runs ``half = 1, 2, 4, ...`` with ``(a + b, a - b)`` pairs and one final
    scale, the order of ``tritium_core::fwht_normalized`` and the CUDA kernel.
    """

    width = x.shape[-1]
    if block <= 0 or block & (block - 1) or width % block:
        raise ValueError(f"block {block} must be a power of two dividing the width {width}")
    shape = x.shape
    y = x.reshape(-1, width // block, block)
    half = 1
    while half < block:
        y = y.reshape(y.shape[0], width // block, block // (2 * half), 2, half)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        half *= 2
    scale = _inverse_sqrt_power_of_two(block)
    if x.dtype == torch.float32:
        scale = torch.tensor(scale, dtype=torch.float32, device=x.device)
    return (y.reshape(shape) * scale).to(x.dtype)


@dataclass(frozen=True)
class HadamardRotation:
    """``R = H_block D`` over an input of ``width`` columns; see the module docstring."""

    width: int
    block: int
    seed: int

    def __post_init__(self) -> None:
        if self.block <= 0 or self.block & (self.block - 1):
            raise ValueError(f"rotation block {self.block} is not a power of two")
        if self.width <= 0 or self.width % self.block:
            raise ValueError(f"rotation width {self.width} is not a whole number of {self.block}-blocks")
        if not 0 <= self.seed <= _MASK64:
            raise ValueError("the sign seed must be an unsigned 64-bit integer")

    def signs(self, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
        return splitmix64_signs(self.seed, self.width).to(device=device, dtype=dtype)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """``R x`` along the last dimension: signs, then the block transform."""

        return fwht_blocks(x * self.signs(x.dtype, x.device), self.block)

    def apply_transpose(self, y: torch.Tensor) -> torch.Tensor:
        """``R^T y = D (H y)`` along the last dimension (``H`` is symmetric)."""

        return fwht_blocks(y, self.block) * self.signs(y.dtype, y.device)

    def rotate_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """``W R^T`` for ``weight [..., rows, width]`` (each row ``w`` becomes ``R w``)."""

        return self.apply(weight)

    def unrotate_weight(self, rotated: torch.Tensor) -> torch.Tensor:
        """``W' R`` (each stored row ``w'`` becomes ``R^T w'``): the weight in the input basis."""

        return self.apply_transpose(rotated)

    def matrix(self, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
        """The explicit ``[width, width]`` matrix ``R`` (tests and small widths only)."""

        eye = torch.eye(self.width, dtype=dtype, device=device)
        # Column j of R is R e_j; ``apply`` rotates rows, so rotate the identity's rows and transpose.
        return self.apply(eye).T.contiguous()

    def transform_second_moment(self, second_moment: torch.Tensor) -> torch.Tensor:
        """``R S R^T`` for ``S [..., width, width]`` (exactly symmetric on return)."""

        left = self.apply(second_moment.double())  # rows rotated: S R^T
        both = self.apply(left.transpose(-1, -2))  # (R S R^T)^T
        both = both.transpose(-1, -2)
        return 0.5 * (both + both.transpose(-1, -2))

    @property
    def group_local(self) -> bool:
        """Whether ``R`` maps every G128 column group to itself (``block`` divides 128)."""

        return self.block <= GROUP_SIZE and GROUP_SIZE % self.block == 0

    def transform_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        """The G128 diagonal blocks of ``R S R^T`` from those of ``S`` (``[..., G, 128, 128]``).

        Exact only when :attr:`group_local`; otherwise the rotated blocks depend on the
        off-diagonal blocks of ``S`` and the full Gram is needed.
        """

        if not self.group_local:
            raise ValueError(
                f"a {self.block}-wide rotation mixes G128 groups: the rotated blocks need the full Gram"
            )
        groups = self.width // GROUP_SIZE
        if blocks.shape[-3:] != (groups, GROUP_SIZE, GROUP_SIZE):
            raise ValueError(f"blocks must end with [{groups}, 128, 128], got {tuple(blocks.shape)}")
        signs = self.signs(torch.float64, blocks.device).reshape(groups, GROUP_SIZE)
        s = blocks.double()
        # Rows: S_g R_g^T (each row of S_g rotated), then columns.
        left = fwht_blocks(s * signs[:, None, :], self.block)
        both = fwht_blocks(left.transpose(-1, -2) * signs[:, None, :], self.block)
        both = both.transpose(-1, -2)
        return 0.5 * (both + both.transpose(-1, -2))

    def record(self) -> Dict[str, object]:
        """The per-tensor manifest record."""

        return dict(
            kind=ROTATION_KIND,
            block=self.block,
            seed=self.seed,
            sign_generator=SIGN_GENERATOR,
            width=self.width,
        )

    @classmethod
    def from_record(cls, record: Mapping[str, object], width: Optional[int] = None) -> "HadamardRotation":
        """Parse a manifest record, refusing any kind or generator this reader does not know."""

        if record.get("kind") != ROTATION_KIND:
            raise ValueError(f"unsupported rotation kind {record.get('kind')!r}")
        if record.get("sign_generator") != SIGN_GENERATOR:
            raise ValueError(f"unsupported sign generator {record.get('sign_generator')!r}")
        recorded = record.get("width")
        if width is None:
            width = recorded
        elif recorded is not None and int(recorded) != width:
            raise ValueError(f"rotation width {recorded} does not match the tensor's {width} columns")
        if width is None:
            raise ValueError("rotation record has no width and none was given")
        return cls(width=int(width), block=int(record["block"]), seed=int(record["seed"]))


def _diagonal_of_blocks(blocks: torch.Tensor) -> torch.Tensor:
    """``[..., G, 128, 128]`` blocks -> the ``[..., G * 128]`` diagonal."""

    diagonal = torch.diagonal(blocks, dim1=-2, dim2=-1)
    return diagonal.reshape(*blocks.shape[:-3], -1)


def _blocks_of_full(full: torch.Tensor) -> torch.Tensor:
    """The G128 diagonal blocks ``[G, 128, 128]`` of a ``[C, C]`` Gram."""

    columns = full.shape[-1]
    groups = columns // GROUP_SIZE
    grouped = full.reshape(groups, GROUP_SIZE, groups, GROUP_SIZE)
    index = torch.arange(groups, device=full.device)
    return grouped[index, :, index, :].contiguous()


def rotate_statistics(
    rotation: HadamardRotation,
    *,
    blocks: Optional[torch.Tensor] = None,
    full: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(diagonal, G128 blocks)`` of ``R S R^T`` (float64).

    From ``full`` (``[C, C]``) for any block, else from ``blocks`` (``[..., G, 128, 128]``)
    when the rotation is :attr:`~HadamardRotation.group_local`.
    """

    if full is not None:
        rotated = rotation.transform_second_moment(full)
        rotated_blocks = _blocks_of_full(rotated)
        return torch.diagonal(rotated).clone(), rotated_blocks
    if blocks is None:
        raise ValueError("rotating statistics needs the G128 blocks or the full Gram")
    rotated_blocks = rotation.transform_blocks(blocks)
    return _diagonal_of_blocks(rotated_blocks), rotated_blocks


# ---------------------------------------------------------------------------
# Plan: which linears share an input site, and their rotations


#: Input sites of a Qwen4 decoder layer. Every ternary linear of one site reads the
#: same activation, so they share one rotation (the executor rotates it once).
SITES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "mixer_in",
        (
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ),
    ),
    ("mixer_out", ("linear_attn.out_proj", "self_attn.o_proj")),
    ("mlp_in", ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.experts.gate_up_proj")),
    ("mlp_down", ("mlp.shared_expert.down_proj", "mlp.experts.down_proj")),
)
_SITE_OF = {module: (index, site) for index, (site, modules) in enumerate(SITES) for module in modules}


#: Narrowest Walsh-Hadamard block worth rotating over (a narrower one barely spreads outliers).
MIN_BLOCK = 16


def block_for(width: int, requested: Optional[int]) -> Tuple[Optional[int], str]:
    """``(block, reason)`` for an input of ``width`` columns.

    The block is the largest power of two that divides ``width`` and is at most
    ``requested`` (``None``: the width), so a non-power-of-two width gets a block
    Hadamard over power-of-two blocks. ``(None, reason)`` when that block is under
    :data:`MIN_BLOCK`: the input is left unrotated and the reason recorded.
    """

    if width <= 0:
        raise ValueError("width must be positive")
    divisor = width & -width
    limit = width if requested is None else min(requested, width)
    block = min(divisor, 1 << (limit.bit_length() - 1))
    if block < MIN_BLOCK:
        return None, (
            f"input width {width}: the largest power-of-two block dividing it within {limit} "
            f"is {block} (< {MIN_BLOCK}); not rotated"
        )
    if divisor == width:
        return block, f"power-of-two width {width}: {block}-wide blocks"
    return block, f"non-power-of-two width {width}: block Hadamard over {block}-wide blocks"


def qwen4_input_widths(config) -> Dict[str, int]:
    """Every ternary linear's input width for a Qwen4 text config (``layer-relative module: width``)."""

    hidden = config.hidden_size
    return {
        "linear_attn.in_proj_qkv": hidden,
        "linear_attn.in_proj_z": hidden,
        "linear_attn.out_proj": config.linear_num_value_heads * config.linear_value_head_dim,
        "self_attn.q_proj": hidden,
        "self_attn.k_proj": hidden,
        "self_attn.v_proj": hidden,
        "self_attn.o_proj": config.num_attention_heads * config.head_dim,
        "mlp.shared_expert.gate_proj": hidden,
        "mlp.shared_expert.up_proj": hidden,
        "mlp.shared_expert.down_proj": config.shared_expert_intermediate_size,
        "mlp.experts.gate_up_proj": hidden,
        "mlp.experts.down_proj": config.moe_intermediate_size,
    }


def site_of(name: str) -> Optional[Tuple[int, str]]:
    """``(site index, site name)`` of a layer-relative module or expert-parameter path."""

    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    return _SITE_OF.get(stem)


@dataclass(frozen=True)
class RotationPlan:
    """Rotations per (layer, site); ``mixer_block`` of ``None`` = the input width.

    The default rotates every site over 128-wide blocks: group-local, so the
    rotated statistics follow exactly from the G128 blocks, and in the CPU proxy
    (``docs/research/qwen4-rotation-2026-12-09.md``) at least as good as a
    full-width rotation, because GPTQ only sees each 128-wide group. A wider
    mixer block (exact from the full Gram the calibrator captures for ordinary
    linears) is available; the MLP block must divide 128 because the routed
    experts share those sites and have no full Gram. ``sites`` restricts the
    rotation to the named sites; any subset works (``mlp_in`` and ``mlp_down`` are
    independent, so a routed expert may have one projection rotated and not the other).
    """

    seed: int = 0x51A7_0D1E_C0DE_0001
    mixer_block: Optional[int] = GROUP_SIZE
    mlp_block: Optional[int] = GROUP_SIZE
    sites: Tuple[str, ...] = tuple(site for site, _ in SITES)

    def __post_init__(self) -> None:
        unknown = set(self.sites) - {site for site, _ in SITES}
        if unknown:
            raise ValueError(f"unknown rotation sites {sorted(unknown)}")
        rotates_mlp = any(site.startswith("mlp") for site in self.sites)
        if rotates_mlp and (self.mlp_block is None or self.mlp_block > GROUP_SIZE or GROUP_SIZE % self.mlp_block):
            # The routed experts share the MLP sites (one rotated activation feeds the
            # whole expert stack) and the calibrator keeps only their G128 blocks: a
            # per-expert full Gram of gate_up would be 256 x 2048^2 x 8 B = 8.6 GB per layer.
            raise ValueError(
                f"the MLP rotation block must be a power of two dividing {GROUP_SIZE} "
                f"(the routed experts have G128 statistics only), got {self.mlp_block}"
            )

    def rotation(self, layer: int, name: str, width: int) -> Optional[HadamardRotation]:
        found = site_of(name)
        if found is None or found[1] not in self.sites:
            return None
        index, site = found
        block, _ = block_for(width, self.mixer_block if site.startswith("mixer") else self.mlp_block)
        if block is None:
            return None
        return HadamardRotation(width=width, block=block, seed=derive_seed(self.seed, layer, index))

    def audit(self, widths: Mapping[str, int]) -> Dict[str, Dict[str, object]]:
        """Per module: its site, input width and block, or why it is not rotated."""

        out = {}
        for name, width in widths.items():
            found = site_of(name)
            if found is None or found[1] not in self.sites:
                out[name] = dict(width=width, rotated=False, reason="site not in the plan")
                continue
            requested = self.mixer_block if found[1].startswith("mixer") else self.mlp_block
            block, reason = block_for(width, requested)
            out[name] = dict(site=found[1], width=width, rotated=block is not None, block=block, reason=reason)
        return out

    def describe(self, widths: Optional[Mapping[str, int]] = None) -> Dict[str, object]:
        described = dict(
            kind=ROTATION_KIND,
            sign_generator=SIGN_GENERATOR,
            base_seed=self.seed,
            seed_derivation=SEED_DERIVATION,
            sites={site: list(modules) for site, modules in SITES if site in self.sites},
            mixer_block=self.mixer_block or "input width",
            mlp_block=self.mlp_block or "input width",
            block_rule="largest power of two dividing the input width, at most the site's block; "
            f"inputs whose block would be under {MIN_BLOCK} stay unrotated",
            scheme=ROTATION_SCHEME,
        )
        if widths is not None:
            described["input_widths"] = self.audit(widths)
        return described

    def needs_full_gram(self) -> bool:
        """Whether some rotated ordinary-linear site needs its full input Gram."""

        blocks = []
        if any(site.startswith("mixer") for site in self.sites):
            blocks.append(self.mixer_block)
        if any(site.startswith("mlp") for site in self.sites):
            blocks.append(self.mlp_block)
        return any(block is None or block > GROUP_SIZE or GROUP_SIZE % block for block in blocks)


# ---------------------------------------------------------------------------
# Fitting in the rotated basis


@dataclass
class RotatedTensorFit(TensorFit):
    """A :class:`TensorFit` of ``W R^T`` (errors in the rotated basis) and its rotation."""

    rotation: Optional[HadamardRotation] = None


def fit_layer_rotated(
    layer: nn.Module,
    statistics: LayerStatistics,
    options: FitOptions,
    plan: RotationPlan,
) -> List[TensorFit]:
    """:func:`~.qwen4_ptq.fit_layer` with every planned tensor fitted as ``W R^T``.

    Rotated sites need block statistics (``block=True`` capture) and, unless the
    rotation is group-local, the site's full Gram (``full=True``). Each fitted
    module weight is replaced by ``Q(W R^T) R``, the quantized weight in the input
    basis, so propagation through the layer stays the reference forward.
    Unrotated sites and experts go through :func:`~.qwen4_ptq.fit_layer` unchanged;
    an expert projection whose site is not in the plan, next to one whose site is, is
    fitted with fit_layer's arithmetic (:func:`_fit_expert_parameter`).
    """

    modules = dict(layer.named_modules())
    plain_sites = []
    rotated_sites = []
    for site in statistics.sites:
        width = site.statistics.features
        rotations = {plan.rotation(statistics.layer, name, width) for name in site.modules}
        if rotations == {None}:
            plain_sites.append(site)
        elif len(rotations) == 1:
            rotated_sites.append((site, rotations.pop()))
        else:
            raise ValueError(f"layer {statistics.layer}: linears {site.modules} share an input but not a rotation")
    plain_experts = {}
    rotated_experts = []
    for path, expert_stats in statistics.experts.items():
        gate_up = plan.rotation(statistics.layer, f"{path}.gate_up_proj", expert_stats.gate_up.features)
        down = plan.rotation(statistics.layer, f"{path}.down_proj", expert_stats.down.features)
        if gate_up is None and down is None:
            plain_experts[path] = expert_stats
        else:
            rotated_experts.append((path, expert_stats, gate_up, down))

    fits: List[TensorFit] = []
    if plain_sites or plain_experts:
        fits.extend(fit_layer(layer, replace(statistics, sites=plain_sites, experts=plain_experts), options))

    for site, rotation in rotated_sites:
        stats = site.statistics
        if stats.block_sum is None and stats.full_sum is None:
            raise ValueError("a rotated fit needs block (or full) input statistics")
        full = stats.full_gram() if stats.full_sum is not None else None
        blocks = stats.block_gram() if stats.block_sum is not None else None
        diagonal, rotated_blocks = rotate_statistics(rotation, blocks=blocks, full=full)
        rotated_blocks = rotated_blocks[None]
        for name in site.modules:
            weight = modules[name].weight
            rotated = rotation.rotate_weight(weight.detach().double()).float()
            fit, dequantized, won = _fit_matrix_batch(rotated[None], diagonal[None], rotated_blocks, options)
            fit = MultiPlaneFit(
                trits=fit.trits[:, 0],
                scales=fit.scales[:, 0],
                objective=fit.objective[0],
                group_objective=fit.group_objective[0],
            )
            numerator, denominator = _block_terms(rotated[None], dequantized, rotated_blocks)
            fits.append(
                RotatedTensorFit(
                    name + ".weight",
                    fit,
                    _relative_error(rotated, dequantized[0], diagonal),
                    numerator / max(denominator, 1e-300),
                    won,
                    rotation=rotation,
                )
            )
            weight.copy_(rotation.unrotate_weight(dequantized[0].double()).to(weight.dtype))
            del dequantized, rotated

    for path, expert_stats, gate_up_rotation, down_rotation in rotated_experts:
        module = modules[path]
        for parameter, stats, rotation in (
            ("gate_up_proj", expert_stats.gate_up, gate_up_rotation),
            ("down_proj", expert_stats.down, down_rotation),
        ):
            # ``mlp_in`` and ``mlp_down`` are independent sites: a projection whose site
            # is not in the plan is fitted exactly as fit_layer fits it.
            weight = getattr(module, parameter)
            fits.append(_fit_expert_parameter(f"{path}.{parameter}", weight, stats, options, rotation))
    return fits


def _fit_expert_parameter(
    name: str,
    weight: torch.Tensor,
    stats,
    options: FitOptions,
    rotation: Optional[HadamardRotation],
) -> TensorFit:
    """Fit one routed-expert projection ``[E, rows, cols]`` in place.

    With ``rotation`` the experts are fitted as ``W R^T`` on the rotated, shrunk G128
    blocks (the rotated diagonal is the diagonal of those blocks) and the weight is
    replaced by ``Q(W R^T) R``. Without, this is the per-projection body of
    :func:`~.qwen4_ptq.fit_layer` (same statistics, same arithmetic, same result).
    """

    counts = stats.counts
    tau = options.expert_prior_tokens
    block_sum = stats.block_sum
    if rotation is None:
        diagonal_all = shrink_expert_statistics(stats.diagonal_sum, counts, prior_tokens=tau)
        pooled = None if block_sum is None else block_sum.sum(dim=0) / counts.sum().double()
    else:
        if block_sum is None:
            raise ValueError(f"{name}: a rotated expert fit needs block statistics")
        total = counts.sum().double()
        if float(total) <= 0:
            raise ValueError(f"{name}: no routed calibration tokens in this layer")
        pooled = block_sum.sum(dim=0) / total
    batch_size = options.gptq_expert_batch if options.gptq else options.expert_batch
    parts = []
    terms = [0.0, 0.0, 0.0, 0.0]
    wins = []
    for start in range(0, weight.shape[0], batch_size):
        stop = min(weight.shape[0], start + batch_size)
        blocks = None
        if block_sum is not None:
            n = counts[start:stop].double()[:, None, None, None]
            blocks = (block_sum[start:stop] + tau * pooled) / (n + tau)
            blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
        if rotation is None:
            diagonal = diagonal_all[start:stop]
            target = weight[start:stop]
        else:
            blocks = rotation.transform_blocks(blocks)
            diagonal = _diagonal_of_blocks(blocks)
            target = rotation.rotate_weight(weight[start:stop].detach().double()).float()
        part, dequantized, won = _fit_matrix_batch(target, diagonal, blocks, options)
        d = diagonal.double().unsqueeze(-2)
        w = target.double()
        terms[0] += float((((w - dequantized.double()) ** 2) * d).sum())
        terms[1] += float(((w**2) * d).sum())
        if blocks is not None:
            numerator, denominator = _block_terms(target, dequantized, blocks)
            terms[2] += numerator
            terms[3] += denominator
        if won is not None:
            wins.append(won * (stop - start))
        if rotation is None:
            weight[start:stop] = dequantized.to(weight.dtype)
        else:
            weight[start:stop] = rotation.unrotate_weight(dequantized.double()).to(weight.dtype)
        parts.append(part)
        del dequantized, d, w, blocks, target
    relative_error = terms[0] / max(terms[1], 1e-300)
    block_error = terms[2] / max(terms[3], 1e-300) if block_sum is not None else None
    win = sum(wins) / weight.shape[0] if wins else None
    if rotation is None:
        return TensorFit(name, _cat_fits(parts), relative_error, block_error, win)
    return RotatedTensorFit(name, _cat_fits(parts), relative_error, block_error, win, rotation=rotation)


# ---------------------------------------------------------------------------
# Checkpoint extension


#: The checkpoint manifest's file name.
MANIFEST_NAME = "tritium-ternary.json"


class RotatedCheckpointWriter(TernaryCheckpointWriter):
    """:class:`~.qwen4_ptq.TernaryCheckpointWriter` plus the ``hadamard-rotation`` records.

    The base writer writes the manifest once, after the last layer. This writer also
    writes it when it is created and after every layer, marked ``"in_progress": true``
    until the final :meth:`write_manifest`. A rotated layer file is therefore never on
    disk without a manifest that declares the extension, so reading a calibration that
    is still running (``evaluate --ternary-layers``) folds the rotations or refuses; it
    never reads ``W R^T`` as ``W``. A layer file missing from the manifest (the writer
    stopped between the two writes) is refused by :func:`read_rotations`.
    """

    def __init__(
        self,
        directory: Pathish,
        source: Pathish,
        plan: RotationPlan,
        input_widths: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__(directory, source)
        self.plan = plan
        self.input_widths = None if input_widths is None else dict(input_widths)
        self._write_progress()

    def write_layer(self, index: int, fits: Sequence[TensorFit], dense: Mapping[str, torch.Tensor]) -> None:
        super().write_layer(index, fits, dense)
        prefix = LAYER_PREFIX.format(index)
        for item in fits:
            rotation = getattr(item, "rotation", None)
            if rotation is not None:
                self.layers[index][prefix + item.name]["rotation"] = rotation.record()
        self._write_progress()

    def _write_progress(self) -> None:
        self.write_manifest(dict(in_progress=True))

    def write_manifest(self, extra: Mapping[str, object]) -> None:
        extra = dict(extra)
        extra["extensions"] = sorted(set(extra.get("extensions", ())) | {ROTATION_EXTENSION})
        extra["rotation"] = self.plan.describe(self.input_widths)
        super().write_manifest(extra)


def check_manifest(manifest: Mapping[str, object], where: object = "manifest") -> None:
    """Refuse a manifest that a rotation-aware reader could misread.

    * a format other than :data:`~.qwen4_ptq.CHECKPOINT_FORMAT`;
    * a ``rotation`` record on any tensor while ``hadamard-rotation`` is not declared
      (its planes hold ``W R^T``; reading them as ``W`` would be silently wrong);
    * ``hadamard-rotation`` together with an extension outside :data:`KNOWN_EXTENSIONS`,
      whose composition with the rotation is not defined.

    A manifest without ``hadamard-rotation`` and without rotation records is the base
    format. Its other extensions are left to the base reader
    (:func:`~.qwen4_ptq.read_ternary_layer`), exactly as without this module.
    """

    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{where}: format {manifest.get('format')!r}, expected {CHECKPOINT_FORMAT}")
    extensions = manifest.get("extensions", [])
    if not isinstance(extensions, (list, tuple)):
        raise ValueError(f"{where}: extensions must be a list, got {extensions!r}")
    if ROTATION_EXTENSION in extensions:
        unknown = set(extensions) - KNOWN_EXTENSIONS
        if unknown:
            raise ValueError(
                f"{where}: unsupported extensions {sorted(unknown)} alongside {ROTATION_EXTENSION} "
                "(their composition with the rotation is not defined)"
            )
        return
    for entries in (manifest.get("layers") or {}).values():
        for name, entry in entries.items():
            if isinstance(entry, Mapping) and "rotation" in entry:
                raise ValueError(
                    f"{where}: {name} has a rotation record but the manifest does not declare {ROTATION_EXTENSION}"
                )


def read_manifest(directory: Pathish, *, required: bool = True) -> Optional[dict]:
    """The checkpoint manifest, checked by :func:`check_manifest`.

    Without one: ``FileNotFoundError``, or ``None`` when not ``required``. The base
    writer writes the manifest after the last layer, so an unrotated calibration that is
    still running has none; :class:`RotatedCheckpointWriter` writes one before its first
    layer, so a missing manifest means no rotation.
    """

    path = Path(directory) / MANIFEST_NAME
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path}: no checkpoint manifest")
        return None
    manifest = json.loads(path.read_text())
    check_manifest(manifest, directory)
    return manifest


def read_rotations(directory: Pathish, index: int, manifest: Optional[dict] = None) -> Dict[str, HadamardRotation]:
    """``{layer-relative tensor name: rotation}`` of layer ``index``.

    Empty for a checkpoint without the extension. Refuses what :func:`check_manifest`
    refuses (also for a caller-supplied ``manifest``), a layer missing from a rotated
    checkpoint's manifest, a rotation record on a Q8_0 linear, and any record kind,
    sign generator or width this reader does not know.
    """

    if manifest is None:
        manifest = read_manifest(directory)
    else:
        check_manifest(manifest, directory)
    if ROTATION_EXTENSION not in manifest.get("extensions", ()):
        return {}
    entries = (manifest.get("layers") or {}).get(str(index))
    if entries is None:
        raise ValueError(
            f"{directory}: layer {index} is not in the manifest of a rotated checkpoint "
            "(its calibration has not recorded it yet)"
        )
    prefix = LAYER_PREFIX.format(index)
    out = {}
    for name, entry in entries.items():
        record = entry.get("rotation")
        if record is None:
            continue
        if entry.get("format") == "q8_0":
            raise ValueError(f"{name}: a Q8_0 linear carries a rotation record")
        if name.endswith(EXTRA_PLANE_SUFFIX):
            raise ValueError(f"{name}: expert extra planes carry a rotation record (they take their stack's)")
        width = int(entry["shape"][-1]) if "shape" in entry else None
        out[name[len(prefix) :]] = HadamardRotation.from_record(record, width)
    return out


def unrotate_chunked(
    rotation: HadamardRotation,
    rotated: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device=None,
    rows_per_chunk: int = 1 << 14,
) -> torch.Tensor:
    """``W' R`` of a (possibly huge) ``[..., rows, width]`` weight, in f32 row chunks on ``device``."""

    flat = rotated.reshape(-1, rotated.shape[-1])
    out = torch.empty(flat.shape, dtype=dtype, device=device if device is not None else flat.device)
    for start in range(0, flat.shape[0], rows_per_chunk):
        chunk = flat[start : start + rows_per_chunk].to(device=out.device, dtype=torch.float32)
        out[start : start + rows_per_chunk] = rotation.unrotate_weight(chunk).to(dtype)
    return out.reshape(rotated.shape)


def dequantized_layer(
    directory: Pathish,
    index: int,
    dtype=torch.bfloat16,
    manifest: Optional[dict] = None,
    device=None,
):
    """``{name: dense weight}`` of layer ``index`` in the input basis (rotations undone).

    Same contract as ``dequantized_overrides(read_ternary_layer(directory, index))``,
    which it equals for a checkpoint without rotation, including a directory with no
    manifest yet (an unrotated calibration still running). Rotated tensors are undone
    in f32 on ``device`` (default: where they were read) and returned there; a rotated
    stack's expert extra planes are folded in before, and a low-rank correction, which
    acts on the unrotated input, is added after (``W = unrotate(W_hat') + U V``). Every
    reader of ternary layers that needs the weights in the input basis should come
    through here (or :func:`read_rotations`), not ``read_ternary_layer`` alone.
    """

    if manifest is None:
        manifest = read_manifest(directory, required=False)
    rotations = {} if manifest is None else read_rotations(directory, index, manifest)
    stored = read_ternary_layer(directory, index)
    plain = {name: value for name, value in stored.items() if name not in rotations}
    dense = dequantized_overrides(plain, dtype)
    for name, rotation in rotations.items():
        if name not in stored:
            raise KeyError(f"layer {index}: rotation recorded for {name!r}, which the layer does not store")
        value = stored[name]
        correction = value if isinstance(value, LowRankCorrected) else None
        if correction is not None:
            value = correction.base
        rotated = dequantized_overrides({name: value}, torch.float32)[name]
        if correction is None:
            dense[name] = unrotate_chunked(rotation, rotated, dtype=dtype, device=device)
        else:
            weight = unrotate_chunked(rotation, rotated, dtype=torch.float32, device=device)
            u, v = correction.u.to(weight.device).float(), correction.v.to(weight.device).float()
            dense[name] = (weight + u @ v).to(dtype)
            del weight, u, v
        del rotated
    return dense
