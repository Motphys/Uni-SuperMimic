"""Explicit CUDA graph replay for fixed-shape update steps.

On ROCm the same graphs work, with two workarounds for its runtime (:func:`capture_stream`,
:class:`ReplayGuard`) and a size limit (:func:`over_rocm_node_budget`); on NVIDIA CUDA none
of them changes what runs.
"""

from __future__ import annotations

import ctypes
import gc
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

Inputs = Mapping[str, Any]  # tensors, or nested mappings of tensors


def is_rocm() -> bool:
    """Whether torch runs on ROCm (HIP), where CUDA graphs need the workarounds of this module."""
    return getattr(torch.version, "hip", None) is not None


def capture_stream(warmup: torch.cuda.Stream) -> torch.cuda.Stream | None:
    """The stream to capture on: the warm-up stream on ROCm, torch's own capture stream elsewhere.

    The ROCm BLAS libraries allocate their per-(thread, stream) workspace lazily with
    ``hipMalloc``, and a backward's GEMMs run on autograd's thread, which torch does not warm
    up before the capture. On a fresh capture stream that first allocation happens inside the
    capture (``hipErrorStreamCaptureUnsupported``; with hipBLASLt the process then hangs).
    Capturing on the stream the warm-ups just ran on finds every workspace in place.
    """
    return warmup if is_rocm() else None


@contextmanager
def _override_stale_capture_stream() -> Iterator[None]:
    """Redirect stale autograd streams during capture, restoring the process-global setting."""
    set_override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
    if set_override is None:  # PyTorch before 2.13
        yield
        return
    get_override = getattr(torch._C, "_override_stale_capture_stream", None)
    previous = get_override() if get_override is not None else False
    set_override(True)
    try:
        yield
    finally:
        set_override(previous)


# Graphs of about 20k nodes crash the ROCm 7.2 runtime on replay (a use-after-free in its
# deferred signal handling, a SIGSEGV in the process). A graph above the budget stays eager.
ROCM_GRAPH_NODE_BUDGET = 16384


def rocm_graph_node_count(graph: torch.cuda.CUDAGraph) -> int | None:
    """The node count of a kept graph on ROCm; ``None`` wherever the runtime does not tell."""
    raw_graph = getattr(graph, "raw_cuda_graph", None)
    if raw_graph is None:
        return None
    try:
        hip = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return None
    count = ctypes.c_size_t(0)
    status = hip.hipGraphGetNodes(ctypes.c_void_p(raw_graph()), None, ctypes.byref(count))
    return count.value if status == 0 else None


def over_rocm_node_budget(graph: torch.cuda.CUDAGraph) -> bool:
    """Whether ``graph`` is too large for the ROCm runtime to replay (warns once, here)."""
    if not is_rocm():
        return False
    nodes = rocm_graph_node_count(graph)
    if nodes is None or nodes <= ROCM_GRAPH_NODE_BUDGET:
        return False
    warnings.warn(
        f"a CUDA graph of {nodes} nodes exceeds the ROCm budget of {ROCM_GRAPH_NODE_BUDGET}: "
        "the step runs eagerly (the ROCm runtime crashes on replaying larger graphs)",
        stacklevel=2,
    )
    return True


class ReplayGuard:
    """Replay a CUDA graph; on ROCm never relaunch it while its previous replay is in flight.

    ``hipGraphLaunch`` of an execution whose last launch has not completed is a use-after-free
    in the ROCm 7.2 runtime (SIGSEGV in its ``InterceptQueue::StoreRelaxed``), and the training
    loop replays the world-model graphs five times in a row. One event per graph: waited for
    before the launch, recorded after it. On NVIDIA CUDA this is the plain ``graph.replay()``.
    """

    def __init__(self) -> None:
        """One graph's guard, with no launch recorded yet."""
        self._event: torch.cuda.Event | None = None

    def replay(self, graph: torch.cuda.CUDAGraph) -> None:
        """Launch ``graph`` on the current stream, behind its previous launch on ROCm."""
        if not is_rocm():
            graph.replay()
            return
        if self._event is not None:
            self._event.synchronize()
        graph.replay()
        if self._event is None:
            self._event = torch.cuda.Event()
        self._event.record()

    def reset(self) -> None:
        """Forget the pending launch of a graph that was dropped."""
        self._event = None


def _flatten(value: Inputs) -> list[torch.Tensor]:
    """Return the tensor leaves of a nested mapping in order."""
    return [
        leaf
        for item in value.values()
        for leaf in (_flatten(item) if isinstance(item, Mapping) else [item])
    ]


def _map_leaves(value: Inputs, function: Callable[[str, torch.Tensor], Any]) -> dict[str, Any]:
    """Apply ``function`` to every tensor leaf, keeping the structure."""
    return {
        key: _map_leaves(item, function) if isinstance(item, Mapping) else function(key, item)
        for key, item in value.items()
    }


def _reverse_cumsum(values: torch.Tensor) -> torch.Tensor:
    """The exclusive-from-the-end cumulative sum: ``flip(cumsum(flip))``."""
    return values.flip(0).cumsum(0).flip(0)


class _CumprodNoHostSync(torch.autograd.Function):
    """``torch.cumprod(values, 0)`` whose backward never synchronizes with the host.

    ATen's cumprod backward reads the number of zeros in the input on the host to choose
    between two formulas, which CUDA graph capture forbids. Without zeros the VJP is
    ``reverse_cumsum(grad * result) / values``, op for op what ATen computes. With the
    first zero at ``z``: the same expression for positions before ``z``,
    ``exclusive_cumprod[z] * reverse_cumsum(grad * tail)[z]`` at ``z`` (``tail`` is the
    cumprod of ``values`` with positions up to ``z`` replaced by one) and zero after it.
    """

    @staticmethod
    def forward(ctx, values: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
        """Return ``result`` (the caller's ``cumprod``) and save the inputs for the backward."""
        ctx.save_for_backward(values, result)
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        """The cumprod VJP, with the zero cases selected on the device."""
        (grad_output,) = grad_outputs  # one output, one upstream gradient
        values, result = ctx.saved_tensors
        out = _reverse_cumsum(grad_output * result) / values
        zero = values == 0
        has_zero = zero.any(0, keepdim=True)
        first = torch.argmax(zero.to(torch.uint8), 0, keepdim=True)
        position = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
        exclusive = torch.cat((torch.ones_like(result[:1]), result[:-1]), 0)
        tail = torch.cumprod(torch.where(position <= first, torch.ones_like(values), values), 0)
        at_zero = (
            exclusive.gather(0, first) * _reverse_cumsum(grad_output * tail).gather(0, first)
        ).expand_as(out)
        patched = torch.where(
            position == first, at_zero, torch.where(position < first, out, torch.zeros_like(out))
        )
        return torch.where(has_zero, patched, out), None


def cumprod_without_host_sync(values: torch.Tensor) -> torch.Tensor:
    """``torch.cumprod(values, 0)`` for a body that is captured in a CUDA graph."""
    return _CumprodNoHostSync.apply(values, torch.cumprod(values, 0))


def snapshot_tensors(tensors: list[torch.Tensor]) -> Callable[[], None]:
    """Copy ``tensors`` now; return what writes the copies back.

    The ``snapshot`` of a ``CapturedUpdate`` whose body only mutates tensors at fixed
    addresses (normalizers, histories, optimizer state). Call it at the capture, so the
    copies are of the state right before the capture's warm-ups run the body for real.
    """
    saved = [tensor.detach().clone() for tensor in tensors]

    def restore() -> None:
        """Write the saved copies back."""
        with torch.no_grad():
            for tensor, copy in zip(tensors, saved, strict=True):
                tensor.copy_(copy)

    return restore


class CapturedUpdate:
    """Run a fixed-shape learner update step, replayed from a CUDA graph after a warmup.

    :meth:`step` behaves like ``body(inputs)``:

    * the first ``warmup`` calls run ``body`` eagerly, reading the persistent input
      buffers, so lazy ``torch.compile`` work finishes before anything is captured;
    * the next call snapshots the CUDA RNG state, runs ``body`` three more times on a
      side stream, captures it into a CUDA graph, restores the RNG state and replays
      the graph, so this call — like every later one — performs exactly one update;
    * afterwards every call copies ``inputs`` into the persistent buffers and replays.

    ``body`` must be a pure function of its inputs and of state that lives at a fixed
    address (parameters, buffers, gradients): it must not synchronize with the host and
    must not read Python values that change between calls, because the graph freezes
    them. Random draws go through the default CUDA generator, which PyTorch registers
    with the graph so each replay consumes fresh offsets, and a replay consumes exactly
    what the eager body would.

    The returned tensors live in the graph's private memory pool and are overwritten by
    the next replay, so they may only be consumed before it. Positions listed in
    ``clone_outputs`` are cloned after every replay for tensors that outlive the call.

    ``snapshot`` is for bodies that mutate state (an optimizer step): it is called before
    the capture, because the capture runs the body three times on a side stream for real,
    and what it returns is called once the graph exists, so that the replay below is the
    single update this call performs.

    On ROCm the capture runs on the warm-up stream (:func:`capture_stream`), every replay
    waits for the previous one (:class:`ReplayGuard`), and a graph over the runtime's size
    budget leaves the step eager (:func:`over_rocm_node_budget`).
    """

    def __init__(
        self,
        warmup: int = 3,
        clone_outputs: tuple[int, ...] = (),
        snapshot: Callable[[], Callable[[], None]] | None = None,
    ) -> None:
        """Set the eager warm-up calls, the cloned output positions and the optional snapshot hook."""
        if warmup < 1:
            raise ValueError(f"CapturedUpdate warmup must be positive, got {warmup}")
        self.warmup = warmup
        self.clone_outputs = clone_outputs
        self.snapshot = snapshot
        self.calls = 0
        self.inputs: dict[str, Any] | None = None
        self.body: Callable[[Any], Any] | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: Any = None
        self._refused = False  # the captured graph was over ROCm's node budget: stay eager
        self._replay = ReplayGuard()

    @property
    def replaying(self) -> bool:
        """Whether the graph exists, so the next call replays."""
        return self.graph is not None

    @property
    def warming_up(self) -> bool:
        """Whether the next call still runs ``body`` in Python (before the capture).

        A body may keep host-side state of its own (a call counter); that advances only
        while the Python runs, never on a replay.
        """
        return self.graph is None and self.calls < self.warmup

    def reset(self) -> None:
        """Drop the graph; the next call runs ``warmup`` eager steps and captures again.

        For a body bound to optimizer state that ``load_state_dict`` may have moved.
        """
        self.calls = 0
        self.inputs = None
        self.body = None
        self.graph = None
        self.outputs = None
        self._refused = False
        self._replay.reset()

    def step(self, body: Callable[[Any], Any], inputs: Inputs) -> Any:
        """Run ``body(inputs)`` eagerly during the warm-up, then from the captured graph."""
        if self.inputs is None:
            self.inputs = _map_leaves(inputs, lambda _key, value: torch.empty_like(value))
            self.body = body
        elif body != self.body:  # bound methods compare by instance and function
            raise ValueError("CapturedUpdate cannot switch bodies after its first call")
        targets = _flatten(self.inputs)
        for target, source in zip(targets, _flatten(inputs), strict=True):
            if target.shape != source.shape or target.dtype != source.dtype:
                raise ValueError(
                    f"CapturedUpdate input changed shape or dtype: "
                    f"{tuple(target.shape)}/{target.dtype} -> "
                    f"{tuple(source.shape)}/{source.dtype}"
                )
            target.copy_(source)
        if self.graph is None:
            self.calls += 1
            if self.calls <= self.warmup or self._refused:
                assert self.body is not None
                return self.body(self.inputs)
            if not self._capture():
                return self.outputs
        graph = self.graph
        assert graph is not None
        self._replay.replay(graph)
        if not self.clone_outputs:
            return self.outputs
        outputs = list(self.outputs)
        for index in self.clone_outputs:
            outputs[index] = outputs[index].clone()
        return tuple(outputs)

    def _capture(self) -> bool:
        """Warm the body up on a side stream, capture it, restore the snapshot and rewind the RNG.

        Returns ``False`` when the captured graph is over ROCm's node budget: the body then
        ran eagerly once more, as the replay would have, and the step stays eager for good.
        """
        assert self.inputs is not None and self.body is not None
        flattened = _flatten(self.inputs)
        device = (
            flattened[0].device if flattened else torch.device("cuda", torch.cuda.current_device())
        )
        rng_state = torch.cuda.get_rng_state(device)
        restore = self.snapshot() if self.snapshot is not None else None
        try:
            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            # Drop the previous outputs first: their autograd graph keeps the parameters'
            # AccumulateGrad nodes bound to the default stream, which the backward below
            # runs on other streams (PyTorch warns and inserts stream synchronizations).
            # A reference cycle can keep that graph alive until the cyclic collector runs.
            self.outputs = None
            gc.collect()
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.outputs = None
                    assert self.body is not None
                    self.outputs = self.body(self.inputs)
                self.outputs = None
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph(keep_graph=is_rocm())  # kept: its size is checked below
            with _override_stale_capture_stream():
                with torch.cuda.graph(graph, stream=capture_stream(side)):
                    self.outputs = self.body(self.inputs)
        finally:
            if restore is not None:
                restore()
        # The side-stream warmup and the capture consumed random numbers for steps that
        # the replay below redoes: rewind so the replayed update sees the eager sequence.
        torch.cuda.set_rng_state(rng_state, device)
        if over_rocm_node_budget(graph):
            graph.reset()
            self._refused = True
            self.outputs = self.body(self.inputs)
            return False
        self.graph = graph
        return True


__all__ = [
    "ROCM_GRAPH_NODE_BUDGET",
    "CapturedUpdate",
    "ReplayGuard",
    "capture_stream",
    "cumprod_without_host_sync",
    "is_rocm",
    "over_rocm_node_budget",
    "rocm_graph_node_count",
    "snapshot_tensors",
]
