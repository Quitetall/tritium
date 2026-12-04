"""Layer-streamed GPU calibration for models larger than the GPU.

Only one decoder layer's weights are resident at a time. Calibration hidden
states for *every* calibration sequence live in pinned host memory (or on the
GPU when they fit) and stream through the resident layer in chunks; the
layer's outputs become the next layer's inputs. While a layer is resident its
input statistics are accumulated on the GPU (:mod:`.gpu_calibration`) and a
callback consumes them, typically writing S2KF records and/or fitting the
layer's ternary planes on the GPU (:mod:`.gpu_ternary_fit`) before the
weights are released.

For Qwen4-35B-A3B (40 layers, ~1.7 GB of bf16 experts per layer) one resident
layer plus the next layer's prefetch, a chunk of hidden states
(``4 x 2048`` bf16 per token because of the four hyper-connection streams)
and the per-expert statistics fit a 24 GB GPU. The model-specific part is
three callables (load a layer, run a layer on one chunk, and the callback),
so this driver does not depend on any ``transformers`` version; see
``docs/research/qwen4-gpu-calibration-2026-12-04.md`` for the Qwen4 adapter.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch
from torch import nn

from .gpu_calibration import (
    ExpertStatistics,
    InputSite,
    SharedInputCapture,
    capture_routed_experts,
)

LayerLoader = Callable[[int, torch.device], nn.Module]
LayerForward = Callable[[nn.Module, torch.Tensor, int], torch.Tensor]


@dataclass
class LayerStatistics:
    """Everything accumulated while one layer was resident."""

    layer: int
    sites: List[InputSite]
    experts: Dict[str, ExpertStatistics]
    tokens: int
    seconds: float
    stage: int = 0
    final: bool = True


@dataclass
class StreamTimings:
    load: float = 0.0
    forward: float = 0.0
    callback: float = 0.0
    layers: List[float] = field(default_factory=list)


def _default_linear_filter(name: str, module: nn.Module) -> bool:
    return isinstance(module, nn.Linear)


def _default_expert_filter(name: str, module: nn.Module) -> bool:
    return all(hasattr(module, attribute) for attribute in ("gate_up_proj", "down_proj", "act_fn"))


class LayerStreamedCalibrator:
    """Stream calibration hidden states through one resident layer at a time.

    ``load_layer(index, device)`` returns layer ``index`` with its weights on
    ``device``. ``forward_layer(layer, hidden, chunk)`` runs it on one chunk of
    hidden states (the closure owns any per-chunk context: positions, masks,
    token ids for per-layer embeddings) and returns the new hidden states.
    ``on_layer(index, layer, statistics)`` runs while the layer is still
    resident and may replace its weights (e.g. by the ternary dequantization)
    when ``propagate="quantized"``, in which case the layer is re-run so the
    next layer calibrates on quantized-model activations (GPTQ-style).

    ``stages`` (quantized propagation only) splits a layer's capture into
    sequential passes: stage ``s`` captures the linears / expert modules whose
    layer-relative path satisfies ``stages[s]`` (and no earlier stage), then
    calls ``on_layer`` with ``statistics.stage == s``. Fitting the mixer in
    stage 0 makes stage 1 capture the MLP / expert inputs produced by the
    already-quantized mixer. ``statistics.final`` marks the last stage.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        load_layer: LayerLoader,
        forward_layer: LayerForward,
        on_layer: Optional[Callable[[int, nn.Module, LayerStatistics], None]] = None,
        device: Union[str, torch.device] = "cuda",
        storage: str = "pinned",
        linear_filter: Callable[[str, nn.Module], bool] = _default_linear_filter,
        expert_filter: Callable[[str, nn.Module], bool] = _default_expert_filter,
        diagonal: bool = True,
        block: bool = True,
        full: bool = False,
        compute_dtype: torch.dtype = torch.float32,
        propagate: str = "original",
        prefetch: bool = True,
        stages: Optional[Sequence[Callable[[str], bool]]] = None,
    ) -> None:
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if storage not in ("pinned", "cpu", "device"):
            raise ValueError("storage must be 'pinned', 'cpu', or 'device'")
        if propagate not in ("original", "quantized"):
            raise ValueError("propagate must be 'original' or 'quantized'")
        if stages is not None and (not stages or propagate != "quantized"):
            raise ValueError("stages need propagate='quantized' and at least one stage")
        self.stages = list(stages) if stages is not None else [lambda name: True]
        self.num_layers = num_layers
        self.load_layer = load_layer
        self.forward_layer = forward_layer
        self.on_layer = on_layer
        self.device = torch.device(device)
        self.storage = storage
        self.linear_filter = linear_filter
        self.expert_filter = expert_filter
        self.options = dict(diagonal=diagonal, block=block, compute_dtype=compute_dtype)
        self.full = full
        self.propagate = propagate
        self.prefetch = prefetch
        self.timings = StreamTimings()

    def _store(self, value: torch.Tensor) -> torch.Tensor:
        if self.storage == "device":
            return value
        if self.storage == "pinned" and self.device.type == "cuda":
            host = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
            host.copy_(value, non_blocking=True)
            return host
        return value.to("cpu")

    def _stream(
        self,
        layer: nn.Module,
        inputs: Sequence[torch.Tensor],
        end_batch: Optional[Callable[[], None]] = None,
        keep: bool = True,
    ) -> List[torch.Tensor]:
        outputs: List[torch.Tensor] = []
        copy_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        def upload(chunk: torch.Tensor) -> torch.Tensor:
            if copy_stream is None:
                return chunk.to(self.device)
            with torch.cuda.stream(copy_stream):
                staged = chunk.to(self.device, non_blocking=True)
            return staged

        pending = upload(inputs[0]) if inputs else None
        for position in range(len(inputs)):
            current = pending
            if copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(copy_stream)
                current.record_stream(torch.cuda.current_stream(self.device))
            # Overlap the next chunk's host-to-device copy with this chunk's compute.
            pending = upload(inputs[position + 1]) if position + 1 < len(inputs) else None
            output = self.forward_layer(layer, current, position)
            if keep:
                outputs.append(self._store(output.detach()))
            del current, output
            if end_batch is not None:
                end_batch()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return outputs

    @torch.no_grad()
    def run(self, hidden_states: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Run every layer; ``hidden_states`` are layer-0 input chunks. Returns final outputs."""

        inputs = [self._store(chunk.detach()) for chunk in hidden_states]
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if self.prefetch else None
        future = None
        try:
            for index in range(self.num_layers):
                started = time.perf_counter()
                if future is not None:
                    layer = future.result()
                else:
                    layer = self.load_layer(index, self.device)
                if executor is not None and index + 1 < self.num_layers:
                    future = executor.submit(self._load_on_side_stream, index + 1)
                else:
                    future = None
                loaded = time.perf_counter()
                inputs = self._run_layer(index, layer, inputs, started, loaded)
                del layer
                # Collect reference cycles (e.g. bound-method forwards) holding layer weights.
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
        return inputs

    def _load_on_side_stream(self, index: int) -> nn.Module:
        if self.device.type != "cuda":
            return self.load_layer(index, self.device)
        stream = torch.cuda.Stream(self.device)
        with torch.cuda.stream(stream):
            layer = self.load_layer(index, self.device)
        stream.synchronize()
        return layer

    def _run_layer(
        self,
        index: int,
        layer: nn.Module,
        inputs: List[torch.Tensor],
        started: float,
        loaded: float,
    ) -> List[torch.Tensor]:
        named = list(layer.named_modules())
        all_experts = [name for name, module in named if self.expert_filter(name, module)]
        all_linears = [
            name
            for name, module in named
            if self.linear_filter(name, module)
            and not any(name == path or name.startswith(path + ".") for path in all_experts)
        ]
        taken: set = set()
        outputs: List[torch.Tensor] = []
        forwarded = loaded
        tokens = sum(chunk[..., 0].numel() for chunk in inputs)
        for stage, select in enumerate(self.stages):
            final = stage + 1 == len(self.stages)
            expert_paths = [name for name in all_experts if name not in taken and select(name)]
            linear_names = [name for name in all_linears if name not in taken and select(name)]
            taken.update(expert_paths, linear_names)
            stage_started = time.perf_counter()
            with contextlib.ExitStack() as stack:
                capture = stack.enter_context(
                    SharedInputCapture(
                        layer,
                        modules=linear_names,
                        device=self.device,
                        full=self.full,
                        **self.options,
                    )
                )
                experts = {
                    path: stack.enter_context(
                        capture_routed_experts(dict(named)[path], device=self.device, **self.options)
                    )
                    for path in expert_paths
                }
                # With quantized propagation the original-weight outputs are never
                # used: do not hold a second host copy of every hidden state.
                outputs = self._stream(
                    layer, inputs, capture.end_batch, keep=self.propagate == "original"
                )
            stage_forwarded = time.perf_counter()
            forwarded += stage_forwarded - stage_started
            statistics = LayerStatistics(
                layer=index,
                sites=capture.sites,
                experts=experts,
                tokens=tokens,
                seconds=stage_forwarded - stage_started,
                stage=stage,
                final=final,
            )
            if self.on_layer is not None:
                self.on_layer(index, layer, statistics)
            del capture, experts, statistics
        if self.propagate == "quantized":
            outputs = self._stream(layer, inputs)
        finished = time.perf_counter()
        self.timings.load += loaded - started
        self.timings.forward += forwarded - loaded
        self.timings.callback += finished - forwarded
        self.timings.layers.append(finished - started)
        return outputs
