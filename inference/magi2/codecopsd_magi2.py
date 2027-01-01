"""Optional SGLang plugin. Profiling can run independently of the student hooks."""

import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

TARGETS = ("attention.linear_qkv", "attention.linear_proj", "mlp.shared_gate_up_proj", "mlp.shared_down_proj")
VIDEO = ("mlp.modality_gate_up_proj", "mlp.modality_down_proj")
EXPANDED = TARGETS + VIDEO + ("mlp.split_linear", "mlp.merge_linear")
LAYERS = range(2, 38)


def register():
    adapters = os.getenv("CODECOPSD_MAGI2_RUN")
    profile = os.getenv("CODECOPSD_MAGI2_PROFILE")
    if not (adapters or profile):
        return

    from sglang.multimodal_gen.runtime.platforms.plugins import HookType, plugin_hook

    runtime = "sglang.multimodal_gen.runtime"
    loader = f"{runtime}.loader.component_loaders.magi2_packed.Magi2PackedCheckpoint"
    stage = f"{runtime}.pipelines_core.stages.model_specific_stages.magi2.base_denoising"
    if adapters:
        plugin_hook(f"{loader}.load", HookType.AFTER)(after_load)
        plugin_hook(f"{stage}._reference_rows", HookType.AFTER)(after_rows)
    if profile:
        refs = stage.rsplit(".", 1)[0] + ".base_references"
        cls = refs + ".Magi2BaseReferenceStage"
        plugin_hook(f"{refs}._decode_visual_item", HookType.AROUND)(trace_decode)
        plugin_hook(f"{cls}._encode_visual_item_gpu", HookType.AROUND)(trace_encode)
        plugin_hook(f"{cls}.forward", HookType.AROUND)(trace_references)


_encodes = []


def trace_decode(original, kind, *args, **kwargs):
    import torch.distributed as dist

    start = time.monotonic()
    result = original(kind, *args, **kwargs)
    print(f"[references] rank={dist.get_rank()} {kind} decode+resize={time.monotonic()-start:.4f}s", flush=True)
    return result


def trace_encode(original, vae, kind, decoded, device):
    import torch

    # Defer synchronization until after SGLang finishes dispatch and exchange.
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    result = original(vae, kind, decoded, device)
    end.record()
    _encodes.append((kind, tuple(result.shape), begin, end))
    return result


def trace_references(original, *args, **kwargs):
    import torch.distributed as dist

    start = time.monotonic()
    rank = dist.get_rank()
    _encodes.clear()
    result = original(*args, **kwargs)
    for kind, shape, begin, end in _encodes:
        end.synchronize()
        print(f"[references] rank={rank} {kind} latent={shape} vae={begin.elapsed_time(end)/1000:.4f}s", flush=True)
    print(f"[references] rank={rank} count={len(_encodes)} stage={time.monotonic()-start:.4f}s", flush=True)
    _encodes.clear()
    if rank == 0:
        (Path(os.environ["CODECOPSD_MAGI2_PROFILE"]) / "reference_profiled").touch()
    return result


def _spec(weights, dmd2):
    meta = weights.metadata() or {}
    if dmd2:
        identity = (meta.get("version"), meta.get("gen_step"), int(meta.get("lora_rank", 0)))
        if identity != ("v3", "42", 32) or float(meta.get("lora_alpha", 0)) != 32:
            raise ValueError("expected DMD2 v3 g0042, rank and alpha 32")
        rank, alpha, targets = 32, 32, TARGETS
    else:
        rank, alpha = int(meta.get("rank", 0)), float(meta.get("alpha", 0))
        if rank == 128 and meta.get("layout") == "magi2_visual_444_v1":
            targets = EXPANDED
        elif rank == 64 and meta.get("layout") in (None, "magi2_v1"):
            targets = TARGETS
        else:
            raise ValueError("expected a MAGI-2 CodecOPSD rank-128 visual or legacy rank-64 adapter")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("expected a positive finite alpha")
    keys = {f"block.layers.{i}.{name}.lora_{side}" for i in LAYERS for name in targets for side in "AB"}
    if set(weights.keys()) != keys:
        raise ValueError(f"expected exactly {len(keys)} adapter tensors for blocks 2 through 37")
    return weights, targets, rank, alpha / rank


def merge(model, path, dmd2=None):
    """Accumulate DMD2 and CodecOPSD in FP32, rounding each projection to BF16 once."""
    import torch
    from safetensors import safe_open

    if any(getattr(model, flag, False) for flag in
           ("_codecopsd_applied", "_codecopsd_merged", "_dmd_loaded", "_c61_active")):
        raise RuntimeError("MAGI-2 adapter already applied")
    with torch.inference_mode(), ExitStack() as stack:
        parts = []
        for filename, is_dmd in ((dmd2, True), (path, False)):
            if filename:
                weights = stack.enter_context(safe_open(str(filename), framework="pt", device="cpu"))
                parts.append(_spec(weights, is_dmd))
        if not parts:
            raise ValueError("no adapter supplied")
        # Validate the entire stack before touching the first model weight.
        plan = []
        # CodecOPSD covers all DMD2 targets and comes last when both are present.
        targets = parts[-1][1]
        for i in LAYERS:
            block = model.blocks[i]
            for name in targets:
                layer = block.get_submodule(name)
                w = layer.weight
                if w.dtype != torch.bfloat16 or getattr(layer, "_w_fp8", None) is not None:
                    raise TypeError(f"expected a BF16 projection for block {i}, {name}")
                out, inp = w.shape
                if name in VIDEO:
                    if out % 3:
                        raise ValueError(f"expected packed video, audio and text rows at {name}")
                    out //= 3
                prefix = f"block.layers.{i}.{name}.lora_"
                updates = []
                for weights, selected, rank, scale in parts:
                    if name in selected:
                        if (weights.get_slice(prefix + "A").get_shape() != [rank, inp]
                                or weights.get_slice(prefix + "B").get_shape() != [out, rank]):
                            raise ValueError(f"adapter shape mismatch at {prefix}")
                        updates.append((weights, scale))
                plan.append((block, name, out, prefix, updates))

        finite = {}
        # A runtime error during the following writes invalidates this model instance.
        model._codecopsd_applied = True
        for block, name, out, prefix, updates in plan:
            if name == "attention.linear_qkv":
                block.attention._set_qkv_q_grouped(False)
            layer = block.get_submodule(name)
            w = layer.weight[:out]
            fused = w.float()
            for weights, scale in updates:
                a, b = (weights.get_tensor(prefix + side).to(w.device, torch.float32) for side in "AB")
                fused.addmm_(b, a, alpha=scale)
                del a, b
            w.copy_(fused)
            del fused
            layer.clear_quant_cache()
            finite.setdefault(w.device, []).append(torch.isfinite(w).all())
        if not all(torch.stack(checks).all().item() for checks in finite.values()):
            raise ValueError("non-finite weights after applying the adapter")
        model._codecopsd_merged = bool(path)
        model._dmd_loaded = bool(dmd2)


def after_load(result, reader, model, tier, checkpoint_key):
    if tier.expert_fmt != "gptq_int4":
        raise ValueError("this adapter expects the MAGI-2 GPTQ INT4 base")
    merge(model, os.getenv("CODECOPSD_MAGI2_LORA"), os.getenv("CODECOPSD_MAGI2_DMD2"))
    run = Path(os.environ["CODECOPSD_MAGI2_RUN"])
    (run / f"merged_{os.getpid()}").touch()


def filter_rows(rows, conditions, run):
    """Select each visual token and its original position together. Keep audio rows intact."""
    import numpy as np
    import torch

    rows = list(rows)
    n = len(conditions.get("ref_audios", ()))
    for kind in ("image", "video"):
        values = conditions.get(f"ref_{kind}s", ())
        masks = sorted(run.glob(f"{kind}_*.npy"))
        if len(masks) != len(values):
            raise ValueError(f"{kind} reference count does not match the prepared masks")
        for value, path in zip(values, masks):
            tag, tokens, positions = rows[n]
            keep = np.load(path, allow_pickle=False)
            if (keep.dtype != np.bool_ or keep.shape != tuple(value.shape[1:]) or not keep.any()
                    or keep.size != len(tokens) or keep.size != len(positions)):
                raise ValueError(f"invalid reference mask or shape for {path.name}")
            idx = torch.as_tensor(np.flatnonzero(keep), device=tokens.device)
            rows[n] = tag, tokens.index_select(0, idx), positions.index_select(0, idx)
            n += 1
    if n != len(rows):
        raise ValueError("unexpected reference layout")
    return rows


def wait_for_masks(run, timeout=300):
    start = time.monotonic()
    while not (run / "masks.ready").is_file():
        if (run / "masks.failed").exists():
            raise RuntimeError("CPU codec failed before publishing the masks")
        if time.monotonic() - start >= timeout:
            raise TimeoutError("CPU codec did not finish before the first DiT pass")
        time.sleep(0.01)
    return time.monotonic() - start


def after_rows(result, conditions, text_len, seconds):
    import torch.distributed as dist

    run = Path(os.environ["CODECOPSD_MAGI2_RUN"])
    if not (run / f"merged_{os.getpid()}").is_file():
        raise RuntimeError("MAGI-2 LoRA was not loaded on this worker")
    if os.getenv("CODECOPSD_MAGI2_LORA"):
        wait = wait_for_masks(run)
        if dist.get_rank() == 0 or wait > 0.01:
            print(f"[codec] rank={dist.get_rank()} wait before DiT={wait:.4f} s", flush=True)
        result = filter_rows(result, conditions, run)
    (run / f"v01_applied_{dist.get_rank()}").touch()
    return result
