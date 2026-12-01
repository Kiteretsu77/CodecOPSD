"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

How many transformer blocks a request streams, on the pinned GPU memory plans of the full INT8 DiT (`--dit pih3` and
`--dit pika`, dits.py; plans: plans.py). Instead of a fixed count per plan, each request
streams the fewest of the 50 blocks with which its denoising fits the plan's GPU memory, from its token count, decided
just before the denoising (`MiniMaxH3CodecOPSDPipeline.before_denoise`). A request that does not fit even with every
block streamed is refused there with a clear message (`RequestTooLarge`), not left to run out of memory mid-run.
Streaming is exact, so the count changes the time only: about 0.04 % more per streamed block (measured on an RTX PRO
6000: all 50 blocks streamed, 2.1 % more time per step; 26, 1.1 %).

GPU memory model of the denoising, PyTorch's allocated bytes (GiB = 2**30 bytes):

    peak(T, n) = core + sum(blocks[:50 - n]) + in_flight(n) + CONSTANT_GIB + ACTIVATION_GIB_PER_1K * T / 1000

* core: the transformer's tensors outside its blocks (token refiner 1.44 GiB, text projection, heads, time table);
  blocks[i]: every tensor of block i (INT8 codes 0.359 GiB, scales, norms, AdaLN, the pi-H3 or Pika LoRA, the CodecOPSD
  LoRA when loaded), each rounded up to 512 bytes as the CUDA allocator does. Both are read from the loaded model
  (`footprint`), so a Teacher run without the CodecOPSD LoRA (command line) counts 1.2 GiB less.
* in_flight(n): the streamed blocks on the GPU at once, the one that runs and the next one, prefetched
  (offload.py `LayerStream`): the largest two neighbours among the last n blocks; none with n = 0. So streaming
  1 or 2 blocks saves nothing, and n blocks save about n - 2.
* T: the rows of the packed sequence (text, the silent audio rows, the video and the kept reference rows), the number
  the denoising stage prints. The activations peak in the feed-forward layer: its input projection's output and the
  output of the step-distillation LoRA beside it (2 x 28,672 bf16 values per row), the residual stream and the normed
  input (2 x 5,376), plus the packed inputs of the call: about 180 KB per row. Attention is flash-style (cuDNN, SDPA,
  SageAttention2): linear in T, and measured the same with or without SageAttention2.
* CONSTANT_GIB: the rest (packed layout, rotary tables, sampler state, kernel workspaces).

Calibrated (least squares on A and C) on 162 measured denoising peaks, 12,849 to 51,392 tokens, 0 to 50 blocks
streamed: RTX 5090 32 GB plan (pi-H3, the app's pipeline, SageAttention2 off and on) and RTX PRO 6000 capped to 12, 16,
24 and 32 GB (pi-H3, Pika H3 Flex unmerged and merged; command line). Measured minus predicted: -0.07 to +0.05 GiB,
rms 0.02 GiB (fitted on one GPU, the other's points are within 0.08 GiB). Beyond 51,392 tokens: with every model resident (RTX PRO 6000, 108 requests up to 134,186
tokens) the peak stays linear in T, slope 0.170 GiB per 1,000 tokens, 107 of them within 0.23 GiB of a line (the
other, qinglong Ours, is 2.0 GiB above it there and on the line on the RTX 5090 32 GB plan: a peak outside the
denoising when every model is resident).

Added to the fit where it does not hold (`extra_gib`): the fused Triton kernels (`FUSED_GIB_PER_1K`, `FUSED_FIRST_GIB`)
and the int32 (or float32) accumulator of the INT8 GEMMs on cuBLAS, the kernel of the RTX 30 and RTX 40 series
(`accumulator_extra_gib`). Both models get both.

The allocator's limit: `--gpu-memory` below the card caps PyTorch at the budget minus 1.5 GiB
(`hardware.cap_gpu_memory`); a card used whole gives it its memory minus `CONTEXT_GIB`. A request streams the fewest
blocks with peak + extras + `MARGIN_GIB` within that limit. Only the denoising is modelled, the one stage the count
changes; the others peaked at most 6.8 GiB (text encoder) and 5.5 GiB (Sol decode) on the 12 to 24 GB plans (480p,
124 frames).
"""

import torch

GIB = 2**30
# Activations per 1,000 tokens (GiB) and the constant rest of the model above (GiB), fitted as the docstring says.
ACTIVATION_GIB_PER_1K = 0.1690
CONSTANT_GIB = 0.030
# Room kept free between the predicted peak (extras included) and the allocator's limit, for the fit error, the
# allocator's fragmentation near its limit and peaks of a GPU the model was not fitted on. Measured: the fit's largest
# miss is +0.05 GiB; on the RTX 5090 (limit 30.55 GiB) a 30.11 GiB peak ran and a request predicted at 30.31 GiB
# stopped out of memory (0.24 GiB short of the limit); on an RTX 3090 with the fused kernels Ours peaked 0.29 GiB above
# the prediction with its accumulator and fused extras (lipstick_recast, 21,836 tokens, all 50 blocks streamed); on an
# RTX 4090 the requests that ran peaked within 0.1 GiB of the 22.5 GiB limit with 0.75 GiB planned free. 1.5 GiB is
# three times the largest shortfall seen (0.5 GiB); streaming more blocks for it costs time only, except where every
# block already streams (12 and 16 GB plans), where it refuses a request a little sooner.
MARGIN_GIB = 1.5
# GPU memory outside PyTorch's allocator (CUDA context, kernels) on a card used whole: the largest the allocator reached
# on the RTX 5090 (31.36 GiB) was 30.55 GiB (0.81 GiB outside); the demo assumes 1.0 GiB (inference/demo/stats.py).
CONTEXT_GIB = 1.0
CAP_CONTEXT_GIB = 1.5  # with `--gpu-memory`, the allocator gets the budget minus this (`hardware.cap_gpu_memory`)


# The INT8 GEMMs on cuBLAS (`torch._int_mm`, the kernel of the RTX 30 and RTX 40 series, models/flash.py
# `int8_gemm_choice`; also bf16 products with a float32 accumulator on compute capability 10.3) write an accumulator of
# up to 2**28 values (1.0 GiB, models/int8.py `matmul_cublas`, in row chunks) next to the bf16 output, which
# the Triton kernel of the fit (RTX 5090, RTX PRO 6000) does not: "Tried to allocate 1022.00 MiB" in every such out of
# memory error. Measured above `predict` on an A40 (compute capability 8.6, fused kernels off): the Teacher of
# lineart_hair (19,125 tokens) 1.04 GiB under the 12, 16 and 24 GB plans (out of memory on all three, as no extra was
# added for the Teacher), Ours 0.59 to 1.02 GiB (12,849 to 29,504 tokens, 10 to 50 blocks streamed); on an RTX 4090
# Ours 0.3 to 1.0 GiB (garden_fetch, 20,824 tokens, out of memory on the 24 GB plan); on an RTX 3090 with the fused
# kernels, Ours 0.94 GiB with 26 blocks streamed and 2.10 GiB with all 50 (21,836 tokens; 0.71 GiB of it the fused
# kernels'). Above about 40,000 tokens the peak moves elsewhere and the excess drops to 0.0 to 0.04 GiB. The 2.10 GiB
# was read 14 GiB below the limit, where streamed blocks already dropped still count until the GPU has run them
# (`record_stream`); near its limit the allocator waits for them and reuses their memory (the A40 runs with 43 to 50
# blocks streamed, 0.7 to 2.5 GiB below the limit: 0.73 to 1.04 GiB). Both models get `ACCUMULATOR_GIB` more on these
# GEMMs, whatever the count streamed; `MARGIN_GIB` holds the rest.
ACCUMULATOR_GIB = 1.1
# Fused Triton kernels (models/fused_block.py, `--fused on`, the default): their denoising peak is higher than eager
# PyTorch's by about 0.022 GiB per 1,000 tokens, plus about 0.23 GiB at the first fused call (measured on an RTX PRO
# 6000 and an A40; without it the Teacher of masked_carnival_trio, 79,174 tokens, ran out of memory on the 32 GB plan).
FUSED_GIB_PER_1K = 0.022
FUSED_FIRST_GIB = 0.23


def fused_extra_gib(tokens):
    """GiB added to the prediction with the fused kernels on, for `tokens` rows."""
    return FUSED_GIB_PER_1K * tokens / 1000 + FUSED_FIRST_GIB


def accumulator_extra_gib(streamed):
    """GiB added to the prediction when the INT8 GEMMs keep a cuBLAS accumulator (the same for any `streamed`)."""
    return ACCUMULATOR_GIB


def accumulator_gemm(device=None):
    """Whether the INT8 GEMMs on `device` (default: the current GPU) write a full accumulator in row chunks: cuBLAS
    (`torch._int_mm`, int32) or bf16 products (float32), `models.int8.resolve_int8_gemm`."""
    from .models.int8 import resolve_int8_gemm

    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    return resolve_int8_gemm(device) in ("cublas", "bf16")


def extra_gib(tokens, streamed, accumulator=False, fused=False):
    """GiB added to `predict` for `tokens` rows and `streamed` blocks: the cuBLAS accumulator (`accumulator`) and the
    fused kernels (`fused`), for Ours and the Teacher alike."""
    return ((accumulator_extra_gib(streamed) if accumulator else 0.0)
            + (fused_extra_gib(tokens) if fused else 0.0))


class RequestTooLarge(torch.OutOfMemoryError):
    """A request whose denoising does not fit the GPU memory plan even with every block streamed, refused before it
    starts (a `torch.OutOfMemoryError`, so callers that handle running out of memory handle it too)."""


def failure_text(error, stage=None, budget_gb=None, auto=True):
    """One sentence for a request stopped by `error`, a `torch.OutOfMemoryError`, for the page and the command line:
    a `RequestTooLarge` refusal says its own reason; a CUDA out-of-memory error names the stage it stopped in
    (`stage`: `ExtremeRef2VAPipeline.failed_stage`) and what makes that stage smaller. `budget_gb`: the plan's GB;
    `auto`: the blocks are streamed per request (else a fixed count, which can be raised)."""
    if isinstance(error, RequestTooLarge):
        return str(error)
    within = f" within the {budget_gb:g} GB budget" if budget_gb else ""
    stage = stage or ""
    if stage.startswith("text encoder"):
        return (f"out of GPU memory in the text encoder (VLM){within}: it reads every reference picture and video "
                "frame at once. Use fewer or shorter references, or a GPU with more memory.")
    if stage.startswith("references"):
        return f"out of GPU memory while encoding the references{within}. Use fewer or shorter references."
    if stage.startswith("denoise"):
        if not auto:
            return (f"out of GPU memory in the denoising{within}. Stream more transformer blocks "
                    "(--stream-blocks all), or use fewer or shorter references, fewer frames or a smaller output.")
        return (f"out of GPU memory in the denoising{within}, above its planned peak. Use fewer or shorter "
                "references, fewer frames or a smaller output, or a GPU with more memory.")
    if "decode" in stage:
        return f"out of GPU memory in the {stage}{within}. Use fewer frames or a smaller output."
    if stage.startswith("frames"):
        return f"out of GPU memory while copying the frames to the CPU{within}. Use fewer frames or a smaller output."
    return (f"out of GPU memory{within}. Use fewer or shorter references, fewer frames or a smaller output, or a GPU "
            "with more memory.")


def allocator_limit_gib(total_gib, gpu_memory=None):
    """The GiB PyTorch's allocator can use: with `gpu_memory` below the card's `total_gib`, the cap
    `hardware.cap_gpu_memory` sets (gpu_memory - 1.5); else the card minus `CONTEXT_GIB`."""
    if gpu_memory and gpu_memory < total_gib:
        return gpu_memory - CAP_CONTEXT_GIB
    return total_gib - CONTEXT_GIB


def in_flight(blocks, streamed):
    """Bytes of the streamed blocks on the GPU at once with the last `streamed` of `blocks` (bytes per block) streamed:
    the block that runs and the next one (the largest such pair), the last block alone, none when nothing streams."""
    tail = blocks[len(blocks) - streamed:] if streamed else []
    if len(tail) <= 1:
        return sum(tail)
    return max(a + b for a, b in zip(tail, tail[1:]))


def predict(tokens, streamed, core, blocks):
    """Predicted peak allocated bytes of the denoising: `tokens` rows, the last `streamed` blocks streamed; `core` and
    `blocks` (bytes) as `footprint` reads them."""
    resident = sum(blocks[: len(blocks) - streamed])
    return (core + resident + in_flight(blocks, streamed)
            + (CONSTANT_GIB + ACTIVATION_GIB_PER_1K * tokens / 1000) * GIB)


def choose(tokens, core, blocks, limit_gib, margin_gib=MARGIN_GIB, extra=None):
    """(streamed, predicted bytes): the fewest streamed blocks with the predicted peak + `margin_gib` within
    `limit_gib`, and that peak; (None, the peak with every block streamed) when none fits. `extra(streamed)`: GiB
    added to the prediction (`extra_gib`)."""
    room = (limit_gib - margin_gib) * GIB
    more = (lambda n: extra(n) * GIB) if extra else (lambda n: 0)
    for streamed in range(len(blocks) + 1):
        peak = predict(tokens, streamed, core, blocks) + more(streamed)
        if peak <= room:
            return streamed, peak
    return None, predict(tokens, len(blocks), core, blocks) + more(len(blocks))


def footprint(pipe):
    """(core, blocks): the GPU bytes of the transformer without its blocks, and of each block, of a pipeline placed
    with `enable_pinned_offload(stream_blocks="auto")` (every block in its `block_stream`)."""
    stream = pipe.block_stream
    return stream.swap.gpu_bytes(), stream.layer_bytes()


class AutoStream:
    """`pipe.before_denoise`: sets how many blocks the request streams (`choose`), prints one line, keeps the decision
    in `pipe.stream_decision`, or raises `RequestTooLarge`."""

    def __init__(self, limit_gib, plan="", prefix="", margin_gib=MARGIN_GIB):
        self.limit_gib, self.plan, self.prefix, self.margin_gib = limit_gib, plan, prefix, margin_gib

    def __call__(self, pipe, tokens):
        core, blocks = footprint(pipe)
        accumulator = accumulator_gemm()
        fused = bool(getattr(getattr(pipe, "transformer", None), "fused_kernels", None))
        extra = None
        if accumulator or fused:
            extra = lambda n: extra_gib(tokens, n, accumulator, fused)  # noqa: E731
        streamed, peak = choose(tokens, core, blocks, self.limit_gib, self.margin_gib, extra)
        resident_peak = (predict(tokens, 0, core, blocks) + (extra(0) * GIB if extra else 0)) / GIB
        plan = f"the {self.plan} plan's" if self.plan else "the"
        counted = streamed if streamed is not None else len(blocks)
        pipe.stream_decision = dict(tokens=tokens, streamed=streamed, blocks=len(blocks), predicted_gib=peak / GIB,
                                    resident_gib=resident_peak, limit_gib=self.limit_gib, margin_gib=self.margin_gib,
                                    extra_gib=extra(counted) if extra else 0.0)
        if streamed is None:
            message = (f"this request does not fit {plan} GPU memory: {tokens:,} tokens per step need about "
                       f"{peak / GIB:.1f} GiB with all {len(blocks)} transformer blocks streamed, and the allocator "
                       f"has {self.limit_gib:.1f} GiB ({self.margin_gib:g} GiB of it kept free). Use fewer or "
                       "shorter references, fewer frames or a smaller output, or a GPU with more memory.")
            print(f"{self.prefix}refused: {message}", flush=True)
            raise RequestTooLarge(message)
        pipe.set_streamed_blocks(streamed)
        print(f"{self.prefix}transformer blocks streamed: {streamed} of {len(blocks)} for {tokens:,} tokens "
              f"(predicted peak {peak / GIB:.1f} GiB, {resident_peak:.1f} with every block resident; allocator "
              f"{self.limit_gib:.1f} GiB, {self.margin_gib:g} kept free"
              + (f"; {fused_extra_gib(tokens):.2f} GiB added for the fused kernels" if fused else "")
              + (f"; {accumulator_extra_gib(streamed):.2f} GiB added for the cuBLAS INT8 accumulator"
                 if accumulator else "")
              + ")", flush=True)


def attach(pipe, limit_gib, plan="", prefix=""):
    """Decide the streamed blocks of `pipe` (placed with `stream_blocks="auto"`) per request within `limit_gib`."""
    pipe.before_denoise = AutoStream(limit_gib, plan, prefix)
    return pipe
