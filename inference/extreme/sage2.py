"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

SageAttention2 (`sageattention.sageattn`: INT8 Q / K, FP8 P / V) for the self-attention of the transformer blocks on
the extreme path (`--sage2`, command line and the extreme page; on by default, `--sage2 off` keeps the attention kernel
of `codecopsd.attention`). It is not exact (the video changes a little, frames checked by eye), and `sageattention` is
an optional package that has to be built for the GPU (docs/consumer_gpus.md).

While a transformer block runs, diffusers' MiniMax-H3 attention call (`dispatch_attention_fn`) goes to `sageattn` when
it has no mask and is not causal (the blocks' self-attention); every other attention (the token refiner, the VAE)
keeps the backend `codecopsd.attention.set_attention` chose. `use_sage2` first runs one small test call against
PyTorch SDPA; when the package is missing, has no kernel for this GPU or the test is off, nothing is changed and the
blocks keep that backend. The line it prints says which one runs.
"""

import torch
import torch.nn.functional as F

_IN_BLOCK = [False]  # True while a hooked transformer block runs (the model runs in one thread)
_SAGE = [None]  # `sageattn` once checked on this GPU
CALLS = {"sage2": 0}  # block attention calls that went to SageAttention2 (a request can read the difference)


def check():
    """(`sageattn`, note) when SageAttention2 loads and its test call on the first GPU is within 0.05 of SDPA, else
    (None, why)."""
    if not torch.cuda.is_available():
        return None, "no CUDA GPU"
    try:
        from sageattention import sageattn
    except Exception as e:  # not installed, or built for another torch / CUDA
        return None, f"sageattention not importable ({type(e).__name__}: {e})"
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
        out = sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        error = (out.float() - ref.float()).abs().max().item()
    except Exception as e:  # no kernel for this GPU
        return None, f"its test call failed on {torch.cuda.get_device_name()} ({type(e).__name__}: {e})"
    if not error < 0.05:
        return None, f"its test call is off by {error:.3g}"
    return sageattn, f"test call within {error:.1e} of SDPA"


def _patch_dispatch():
    """Route diffusers' MiniMax-H3 attention call to SageAttention2 inside a hooked block (once per process)."""
    import diffusers.models.transformers.transformer_minimax_h3 as h3

    if getattr(h3, "_codecopsd_sage2", False):
        return
    original = h3.dispatch_attention_fn

    def dispatch(query, key, value, attn_mask=None, is_causal=False, **kwargs):
        if _IN_BLOCK[0] and _SAGE[0] is not None and attn_mask is None and not is_causal:
            CALLS["sage2"] += 1
            return _SAGE[0](query, key, value, tensor_layout="NHD", is_causal=False)  # (batch, tokens, heads, dim)
        return original(query, key, value, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

    h3.dispatch_attention_fn = dispatch
    h3._codecopsd_sage2 = True


def _enter(module, args):
    _IN_BLOCK[0] = True


def _leave(module, args, output):
    _IN_BLOCK[0] = False


def _leave_call(module, args):
    _IN_BLOCK[0] = False


def use_sage2(transformer, backend, prefix=""):
    """SageAttention2 for the self-attention of `transformer`'s blocks (those with an `attn`: HyperFlow H3 Flash has
    one block without), after `check`; `backend` is the attention backend of everything else (`set_attention`).
    Prints one line saying which attention the blocks run and returns True when it is SageAttention2."""
    _SAGE[0], why = check()
    if _SAGE[0] is None:
        print(f"{prefix}SageAttention2: off, {why}; the transformer blocks attend with {backend}", flush=True)
        return False
    _patch_dispatch()
    blocks = [b for b in transformer.transformer_blocks if hasattr(b, "attn")]
    if not getattr(transformer, "_codecopsd_sage2", False):
        transformer.register_forward_pre_hook(_leave_call)  # a call stopped inside a block (out of memory) resets
        for block in blocks:
            block.register_forward_pre_hook(_enter)
            block.register_forward_hook(_leave)
        transformer._codecopsd_sage2 = True
    print(f"{prefix}SageAttention2: on for the self-attention of {len(blocks)} transformer blocks ({why}); the "
          f"token refiner keeps {backend}", flush=True)
    return True
