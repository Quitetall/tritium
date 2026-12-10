"""8-bit side formats for the Qwen4-35B-A3B ternary checkpoints.

Two formats live here; both are produced on the CPU from the bf16 source and
need no calibration.

**Q8_0 linears** (:func:`q8_0_quantize`, :func:`q8_0_dequantize`). The ggml
``Q8_0`` scheme, the one the error study emulated when it measured "mixers and
shared expert at Q8_0" (``qwen4-error-floor.py`` ``q8_0_emulate``): blocks of 32
consecutive weights along the input (last) dimension, ``d = amax / 127``
computed in f32 and stored as f16, ``q = round(x / d)`` with the **f32**
inverse (``ggml_quantize_row_q8_0_ref``), clamped to [-127, 127]; the weight is
``q * f32(d_f16)``. Stored in a checkpoint as ``<name>.q8_0`` (int8
``[..., rows, cols]``) and ``<name>.q8_0_scales`` (float16
``[..., rows, cols / 32]``).

**PLE int8 table** (:func:`ple_int8_quantize_rows`, :func:`ple_int8_dequantize_rows`).
The 160,003,584 x 128 bf16 PLE n-gram table as one 130-byte record per row: a
little-endian f16 scale ``d = f16(amax / 127)`` followed by 128 int8 codes
``q = clamp(round_half_even(x / f32(d)), -127, 127)`` (quantized against the
*stored* f16 scale). ``x = q * f32(d)``. One file
``ple-int8.safetensors`` holds the records as a single ``U8 [rows, 130]``
tensor named :data:`PLE_INT8_TENSOR`, rows in the source's global row order
(``shard * rows_per_shard + local``).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Mapping, Union

import torch

Pathish = Union[str, Path]

Q8_0_BLOCK = 32
Q8_0_SUFFIX = ".q8_0"
Q8_0_SCALES_SUFFIX = ".q8_0_scales"

PLE_INT8_FORMAT = "tritium.qwen4-ple-int8-rows-v1"
PLE_INT8_TENSOR = "ple_int8_rows"
PLE_INT8_FILE = "ple-int8.safetensors"
PLE_INT8_MANIFEST = "ple-int8.json"


def q8_0_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q int8 [..., cols], d f16 [..., cols / 32])`` of a weight, ggml Q8_0 along the last dim."""

    if weight.shape[-1] % Q8_0_BLOCK:
        raise ValueError(f"the last dimension ({weight.shape[-1]}) must be a multiple of {Q8_0_BLOCK}")
    x = weight.float().reshape(*weight.shape[:-1], -1, Q8_0_BLOCK)
    d = x.abs().amax(-1, keepdim=True) / 127.0
    inverse = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.round(x * inverse).clamp(-127, 127).to(torch.int8)
    return q.reshape(weight.shape).contiguous(), d.squeeze(-1).to(torch.float16).contiguous()


def q8_0_dequantize(q: torch.Tensor, d: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """The weight of a Q8_0 pair: ``q * f32(d)`` per block of 32."""

    x = q.float().reshape(*q.shape[:-1], -1, Q8_0_BLOCK) * d.float().unsqueeze(-1)
    return x.reshape(q.shape).to(dtype)


def q8_0_dequantize_chunked(q: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16, batch: int = 16):
    """:func:`q8_0_dequantize` over the leading dim in slices (bounds the f32 temporary for experts)."""

    if q.ndim < 3:
        return q8_0_dequantize(q, d, dtype)
    return torch.cat([q8_0_dequantize(q[i : i + batch], d[i : i + batch], dtype) for i in range(0, q.shape[0], batch)])


def ple_int8_quantize_rows(rows: torch.Tensor) -> torch.Tensor:
    """``uint8 [n, 2 + D]`` records (f16 scale bytes, then D int8 codes) for ``[n, D]`` rows."""

    x = rows.float()
    d16 = (x.abs().amax(-1, keepdim=True) / 127.0).to(torch.float16)
    if bool(((d16 == 0) & (x.abs().amax(-1, keepdim=True) > 0)).any()):
        raise ValueError("a non-zero row's scale underflows f16")
    d = d16.float()
    inverse = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.round(x * inverse).clamp(-127, 127).to(torch.int8)
    return torch.cat([d16.view(torch.uint8), q.view(torch.uint8)], dim=-1).contiguous()


def ple_int8_dequantize_rows(records: torch.Tensor) -> torch.Tensor:
    """f32 ``[n, D]`` rows from ``uint8 [n, 2 + D]`` records."""

    d = records[:, :2].contiguous().view(torch.float16).float()
    q = records[:, 2:].contiguous().view(torch.int8).float()
    return q * d


def safetensors_header(tensors: Mapping[str, tuple[str, list]], metadata: Mapping[str, str]) -> bytes:
    """A safetensors header (length prefix included) for tensors written back to back in order."""

    header: dict = {"__metadata__": dict(metadata)}
    offset = 0
    sizes = {"U8": 1, "I8": 1, "F16": 2, "BF16": 2, "F32": 4}
    for name, (dtype, shape) in tensors.items():
        length = sizes[dtype]
        for dim in shape:
            length *= int(dim)
        header[name] = dict(dtype=dtype, shape=[int(dim) for dim in shape], data_offsets=[offset, offset + length])
        offset += length
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def read_ple_int8_rows(directory: Pathish, row_ids) -> torch.Tensor:
    """f32 rows ``row_ids`` of an int8 PLE table directory (for checks; reads by position)."""

    path = Path(directory) / PLE_INT8_FILE
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
        entry = header[PLE_INT8_TENSOR]
        rows, width = entry["shape"]
        start = 8 + length + entry["data_offsets"][0]
        out = []
        for row in row_ids:
            if not 0 <= int(row) < rows:
                raise IndexError(f"row {row} outside [0, {rows})")
            handle.seek(start + int(row) * width)
            out.append(torch.frombuffer(bytearray(handle.read(width)), dtype=torch.uint8))
    return ple_int8_dequantize_rows(torch.stack(out))
