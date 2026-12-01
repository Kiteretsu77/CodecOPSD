"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The extreme path's pinned model offload: `codecopsd.offload` (one model on the GPU at a time from page-locked CPU
memory, a block list streamed layer by layer) plus resident layers. With `resident`, only the layers of a streamed
block list from a given index on are streamed and the first ones move with their model, a count that can change between
calls (`LayerStream.set_resident`): the transformer's blocks, set per request from its token count (auto_stream.py).
A copy of the standard classes with that one addition, so that the standard path keeps its own offload unchanged; the
hooks (`OneOnGPU`, `InParts`), the page-locking (`pin`) and `offload_all` are the standard ones. A second addition,
`StreamLog.reset`, hands the whole GPU back after a request that failed inside a model (pipeline.py).
"""

import functools
import time

import torch
from accelerate.hooks import add_hook_to_module
from torch import nn

from codecopsd.offload import InParts, MoveLog, OneOnGPU, _tensors, pin


class StreamLog(MoveLog):
    """`MoveLog` that also keeps the `LayerStream` of every model whose layers are streamed (`streams`) and every
    `PinnedSwap` (`swaps`), so that `reset` can hand the GPU back after a failed request."""

    def __init__(self):
        super().__init__()
        self.streams = {}
        self.swaps = []

    def reset(self):
        """Every model and every streamed layer back on its CPU copy, prefetched layers dropped: the state between
        requests, also after a request stopped by an exception (out of memory) inside a model, where the streamed
        layer that ran and the one fetched ahead keep their GPU copies (the hook after a layer never runs) and a model
        copied in part keeps the part copied. Returns the GPU bytes handed back (tensors on the GPU before)."""
        freed = 0
        for stream in self.streams.values():
            freed += stream.reset()
        for swap in self.swaps:
            freed += swap.reset()
        self.now = None
        return freed


def gpu_bytes(tensor):
    """The bytes a copy of `tensor` takes in PyTorch's CUDA allocator: its size rounded up to 512 bytes."""
    return -(-tensor.numel() * tensor.element_size() // 512) * 512


class PinnedSwap:
    """A model's weights in page-locked CPU memory, with a GPU copy made on `load` and dropped on `drop`. Tensors in
    `exclude` (ids; streamed layers) stay where they are, except the resident layers of `stream` (a `LayerStream` of
    this model), which move with it; with `pageable` its file-mapped weights stay in the page cache (`pin`)."""

    def __init__(self, name, module, device, log, exclude=(), pageable=False, stream=None):
        pin(module, pageable)
        self.name, self.device, self.log = name, torch.device(device), log
        self.host = [(t, t.data) for t in _tensors(module) if id(t) not in exclude]
        self.nbytes = sum(h.numel() * h.element_size() for _, h in self.host)
        self.stream = stream
        if stream is not None:
            stream.swap = self
        self.moved = []  # the (tensor, CPU copy) pairs of the last `load`, which `drop` hands back
        self.loaded = False

    def gpu_bytes(self):
        """The bytes this model's GPU copy takes without its streamed layers (`gpu_bytes` of each tensor)."""
        return sum(gpu_bytes(h) for _, h in self.host)

    def load(self):
        if self.loaded:
            return
        torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        self.log.now = (self.name, t)
        self.moved = self.host + (self.stream.resident_pairs() if self.stream is not None else [])
        for tensor, host in self.moved:
            tensor.data = host.to(self.device, non_blocking=True)
        torch.cuda.synchronize(self.device)
        self.log.now = None
        self.log.add(self.name, time.perf_counter() - t, sum(h.numel() * h.element_size() for _, h in self.moved))
        self.loaded = True

    def drop(self):
        if self.loaded:
            for tensor, host in self.moved:
                tensor.data = host
            self.moved = []
            self.loaded = False

    def reset(self):
        """`drop` whatever the state: also a `load` stopped part way (out of memory), which leaves `loaded` False with
        some tensors on the GPU. The resident layers of `stream` are reset by `LayerStream.reset`. Returns the GPU
        bytes handed back."""
        freed = 0
        for tensor, host in self.host:
            if tensor.data.device != host.device:
                freed += gpu_bytes(tensor.data)
                tensor.data = host
        self.moved = []
        self.loaded = False
        return freed


class LayerStream:
    """The layers of a block list in page-locked CPU memory, each copied to the GPU just before it runs (the next one
    ahead on a side stream) and dropped after it. Same weights, same products: exact. The first `resident` layers are
    not streamed: they move with their model (`PinnedSwap` with `stream=`), a count `set_resident` changes between
    calls."""

    def __init__(self, layers, device, log=None, name="layers", resident=0):
        self.device, self.log, self.name = torch.device(device), log, name
        self.layers = [[(t, t.data) for t in _tensors(layer)] for layer in layers]
        self.stream = torch.cuda.Stream(self.device)
        self.ready = {}
        self.resident = max(0, min(int(resident), len(self.layers)))
        self.swap = None  # the `PinnedSwap` of the model these layers belong to, which moves the resident ones
        for i, layer in enumerate(layers):
            layer.register_forward_pre_hook(functools.partial(self._before, i))
            layer.register_forward_hook(functools.partial(self._after, i))

    def tensor_ids(self):
        return {id(t) for layer in self.layers for t, _ in layer}

    def layer_bytes(self):
        """The bytes each layer's GPU copy takes (`gpu_bytes` of each of its tensors), in order."""
        return [sum(gpu_bytes(h) for _, h in layer) for layer in self.layers]

    def resident_pairs(self):
        """The (tensor, CPU copy) pairs of the resident layers, which their model's `PinnedSwap.load` moves."""
        return [pair for layer in self.layers[: self.resident] for pair in layer]

    def set_resident(self, count):
        """Keep the first `count` layers with the model and stream the others. When the model is on the GPU it leaves
        first (its next run copies it in with the new resident layers). Returns whether the count changed."""
        count = max(0, min(int(count), len(self.layers)))
        if count == self.resident:
            return False
        if self.swap is not None and self.swap.loaded:
            self.swap.drop()
            torch.cuda.empty_cache()
        for copies, event in self.ready.values():  # a prefetched layer that may become resident
            event.synchronize()
        self.ready.clear()
        self.resident = count
        return True

    def reset(self):
        """Every layer back on its CPU copy and the layers fetched ahead dropped: after an exception inside a streamed
        layer its GPU copy stays (`_after` never runs) and so does the next one, fetched ahead (together 0.8 GiB for
        the INT8 DiT, which the next request did not plan for). Returns the GPU bytes handed back."""
        self.stream.synchronize()  # copies still in flight on the side stream
        freed = sum(gpu_bytes(c) for copies, _ in self.ready.values() for c in copies)
        self.ready.clear()
        for layer in self.layers:
            for tensor, host in layer:
                if tensor.data.device != host.device:
                    freed += gpu_bytes(tensor.data)
                    tensor.data = host
        return freed

    def _fetch(self, i):
        if i >= len(self.layers) or i < self.resident or i in self.ready:
            return
        with torch.cuda.stream(self.stream):
            copies = [host.to(self.device, non_blocking=True) for _, host in self.layers[i]]
            event = torch.cuda.Event()
            event.record(self.stream)
        self.ready[i] = (copies, event)

    def _before(self, i, module, args):
        if i < self.resident:  # on the GPU with its model
            return
        self._fetch(i)
        copies, event = self.ready.pop(i)
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(event)
        for (tensor, _), copy in zip(self.layers[i], copies, strict=True):
            copy.record_stream(compute)  # its memory is reused only after this layer's work on the compute stream
            tensor.data = copy
        self._fetch(i + 1)

    def _after(self, i, module, args, output):
        if i < self.resident:
            return
        for tensor, host in self.layers[i]:
            tensor.data = host


def pinned_model_offload(models, device="cuda", log=None, stream=None, parts=None, pageable=(), resident=None):
    """`codecopsd.offload.pinned_model_offload` with resident layers: place `models` ({name: nn.Module}, in CPU
    memory) for pinned model offload on `device`; `stream` ({name: block list}) streams those layers of a model one by
    one (`LayerStream`, kept in `log.streams`) instead of moving them with it, except the first `resident[name]` of
    them, which move with the model until `LayerStream.set_resident` changes the count (`resident`: {name: count},
    default 0); `pageable` (names) leaves the file-mapped weights of those models in the page cache instead of
    page-locking them; `parts` ({name: [[module, ...], ...]}) moves a model in parts instead of whole, each part copied
    in when one of its modules runs. Returns the `StreamLog`."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    log = log or StreamLog()
    swaps = log.swaps = []  # every swap, for `StreamLog.reset`
    for name, module in models.items():
        if not isinstance(module, nn.Module):
            continue
        module.to("cpu")
        if parts and name in parts:
            groups = [nn.ModuleList(part) for part in parts[name]]
            if {id(t) for g in groups for t in _tensors(g)} != {id(t) for t in _tensors(module)}:
                raise ValueError(f"the parts of {name!r} must hold every tensor of it")
            own = []
            for group in groups:
                swap = PinnedSwap(name, group, device, log, pageable=name in pageable)
                swap.group = group  # keeps the page-locked buffer registered: `pin` unregisters it with its module
                own.append(swap)
                for part in group:
                    add_hook_to_module(part, OneOnGPU(device, swap, swaps))
            swaps.extend(own)
            add_hook_to_module(module, InParts(device, own))
            continue
        exclude, layers = (), None
        if stream and name in stream:
            pin(module, name in pageable)
            layers = log.streams[name] = LayerStream(stream[name], device, log, name, (resident or {}).get(name, 0))
            exclude = layers.tensor_ids()
        swap = PinnedSwap(name, module, device, log, exclude, name in pageable, layers)
        swaps.append(swap)
        add_hook_to_module(module, OneOnGPU(device, swap, swaps))
    return log
