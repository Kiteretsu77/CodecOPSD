"""Keep the full sequence, reduce FFN temporary size, and move large saved inputs to host memory."""

import torch
from torch.utils.checkpoint import checkpoint


def chunk_ff(ff, chunk_size, threshold, checkpointing=True):
    inner = ff.forward

    def run(x):
        if x.shape[1] <= threshold:
            return inner(x)
        out = []
        recompute = checkpointing and torch.is_grad_enabled()
        for chunk in x.split(chunk_size, dim=1):
            out.append(checkpoint(inner, chunk, use_reentrant=False) if recompute else inner(chunk))
        return torch.cat(out, dim=1)

    ff.forward = run


def configure(transformer, cfg):
    stats = {"bytes": 0}
    checkpointing = cfg.get("gradient_checkpointing", True)
    for block in transformer.transformer_blocks:
        chunk_ff(block.ff, cfg["chunk_size"], cfg["chunk_above"], checkpointing)
    if not checkpointing:
        return stats
    original = transformer._gradient_checkpointing_func
    early = {id(b) for b in transformer.transformer_blocks[: cfg["host_blocks"]]}

    def run(block, hidden, *other):
        if id(block) not in early or hidden.shape[1] <= cfg["host_above"]:
            return original(block, hidden, *other)

        # Only the outer checkpoint input is moved. FSDP and the default non-reentrant recompute remain intact.
        def pack(x):
            if x is hidden:
                stats["bytes"] += x.numel() * x.element_size()
                return x.detach().to("cpu", copy=True), x.device
            return x.detach(), None

        def unpack(data):
            tensor, device = data
            return tensor.to(device) if device is not None else tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            return original(block, hidden, *other)

    transformer._gradient_checkpointing_func = run
    return stats
