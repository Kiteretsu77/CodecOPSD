"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

Generate one video with MiniMax-H3 Ref2VA + the CodecOPSD LoRA on the extreme path: a 12 to 48 GB GPU (inference/
extreme/). The codec pruning and the LoRA are those of the standard path (`generate.py minimax_h3_ref2va`); the
transformer, its sampler, the VAE parts, the attention kernel and the GPU memory plans are this path's own.

    python inference/generate.py minimax_h3_ref2va_extreme --prompt-file prompt.txt --reference person.png \\
        --reference motion.mp4 --out out.mp4

`generate.py` fills in --model and --lora from models/ (give them to use other files). References are plain RGB
pictures (.png / .jpg / .webp) and videos, in the order the prompt numbers them (`<Picture 1>`, ..., `<Video 1>`, ...).

The transformer and its sampler (`--dit`, inference/extreme/dits.py):
    pih3   (default) the full MiniMax-H3 Ref2VA DiT from Comfy-Org's pruned INT8 ConvRot file with pi-H3's 4-step adapter
    pika   the same DiT with Pika H3 Flex, 6 steps (`--pika merged`: Pika merged into INT8 codes built once)
    flash  HyperFlow H3 Flash, its own compressed transformer and sampler, 4 steps (`--steps 6` or 8)

`--gpu-memory 24` plans for (and caps the process to) a 24 GB card (inference/extreme/plans.py); on the pinned plans
the full DiT streams as many blocks as each request needs (`--stream-blocks auto`, inference/extreme/auto_stream.py).
TAEH3 encodes the references and the Sol-H3-VAE decoder decodes; SageAttention2 runs the blocks' self-attention when
its package is installed (`--sage2`), fused Triton kernels their small operations (`--fused`). `--stats` prints where
the seconds went.

`--mode` sets the defaults of the token flags below (any flag given explicitly wins), as on the standard path:
    baseline   the Teacher: this transformer without the LoRA, every reference token (the FP8 VLM, as the extreme page)
    compress   (default) drop 70 % of the video reference tokens, pictures by the codec threshold, VLM drop
    extreme    compress + drop 90 % of the video reference tokens, the text encoder reads exactly the transformer's tokens
"""

import argparse
import time

import torch
from diffusers.utils import export_to_video

from codecopsd.attention import BACKENDS, set_attention
from codecopsd.pipelines.minimax_h3_ref2va import load_reference, map_references, stage_times

from ..extreme import dits, plans
from ..load import add_lora_scope_argument, vlm_source
from ..utils import drop_line, save_masks, track_drop
from .minimax_h3_ref2va import codec_overrides

MODES = {
    "baseline": dict(text_encoder="fp8", video_drop="0.7", vlm_drop="auto"),
    "compress": dict(text_encoder="fp8", video_drop="0.7", vlm_drop="auto"),
    "extreme": dict(text_encoder="fp8", video_drop="0.9", vlm_drop="dit"),
}


def memory_line(pipe, seconds):
    """The run's time and its GPU memory peak in GiB (the pipeline's `codecopsd.stats.Clock` keeps the maxima)."""
    clock = getattr(pipe, "clock", None)
    reserved = clock.peak_gib(reserved=True) if clock else torch.cuda.max_memory_reserved() / 2**30
    allocated = clock.peak_gib() if clock else torch.cuda.max_memory_allocated() / 2**30
    return (f"generation {seconds:.1f} s (model loading excluded), peak GPU memory {reserved:.1f} GiB reserved, "
            f"{allocated:.1f} GiB allocated")


def main(argv=None):
    """Run one request with the flags `argv` (default: the command line)."""
    p = argparse.ArgumentParser(prog="generate.py minimax_h3_ref2va_extreme", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(MODES), default="compress",
                   help="baseline (the Teacher) / compress (default) / extreme; sets the defaults below")
    p.add_argument("--model", required=True, help="the released MiniMax-H3 folder (its VAE, text encoder and processor)")
    p.add_argument("--lora", default=None, help="CodecOPSD student LoRA (.safetensors), or a Hub repo id + --lora-weight-name")
    p.add_argument("--lora-weight-name", default=None)
    add_lora_scope_argument(p)
    prompt = p.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file")
    p.add_argument("--reference", action="append", required=True, help="picture or video, in prompt order (repeatable)")
    p.add_argument("--frames", type=int, default=124, help="frames at 24 fps, rounded up to 17n + 5")
    p.add_argument("--height", type=int, default=480, help="multiple of 32 (default 480 x 832, as the extreme page)")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--dit", choices=list(dits.DITS), default=dits.DEFAULT_DIT,
                   help=f"the transformer and its sampler (default {dits.DEFAULT_DIT}): pih3 = the full MiniMax-H3 "
                        "Ref2VA DiT from Comfy-Org's pruned INT8 ConvRot file with pi-H3's 4-step adapter; pika = the "
                        "same DiT with Pika H3 Flex, 6 steps; flash = HyperFlow H3 Flash (--steps)")
    p.add_argument("--steps", type=int, choices=list(dits.FLASH_STEPS), default=None,
                   help=f"--dit flash: its calls, {dits.DEFAULT_FLASH_STEPS} (default), 6 or 8 (pih3 and pika run "
                        "their own 4 and 6)")
    p.add_argument("--pika", choices=list(dits.PIKA_MODES), default="unmerged",
                   help="--dit pika: Pika H3 Flex as a bf16 LoRA beside the INT8 layers (unmerged, default; "
                        "downloaded files only) or merged into INT8 codes built once by "
                        "python -m inference.extreme.build_pika_merged (10 to 12 %% less time per step)")
    p.add_argument("--pika-merged", default=None,
                   help=f"--pika merged: the merged INT8 file (default: models/{dits.MERGED_FILE})")
    p.add_argument("--comfy-dit", default=None,
                   help="--dit pih3 or pika: Comfy-Org's minimax_h3_ref2va_pruned_int8_convrot.safetensors "
                        "(default: models/MiniMax-H3-Comfy-Org/diffusion_models/)")
    p.add_argument("--flash-weights", default=None,
                   help="--dit flash: the ref2va_int8_convrot/ folder of VideoRebirthAI/hyperflow-h3-flash (default: "
                        "next to --model)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dense", action="store_true", help="give the student every reference token (no codec pruning)")
    p.add_argument("--video-drop", default="0.7",
                   help="video references: a share = at least that share of their tokens dropped (default 0.7): priority "
                        "drop, or the threshold decision when it drops more (codec_pruning.yaml priority_drop.select); "
                        "'threshold' = the codec pruning threshold decision alone")
    p.add_argument("--video-drop-select", choices=["max", "exact"], default=None,
                   help="with a --video-drop share: max (default, codec_pruning.yaml) = the threshold decision when it drops "
                        "more; exact = priority drop of exactly that share")
    p.add_argument("--video-thresholds", type=float, nargs=2, metavar=("MOTION_PX", "RESIDUAL"), default=None,
                   help="codec pruning thresholds of the reference videos (default: codec_pruning.yaml kinds.video)")
    p.add_argument("--picture-thresholds", type=float, nargs=2, metavar=("MOTION_PX", "RESIDUAL"), default=None,
                   help="codec pruning thresholds of the reference pictures (default: codec_pruning.yaml kinds.image)")
    p.add_argument("--vlm-scale", type=float, default=None,
                   help="with --vlm-drop auto / on: the picture threshold scale of the text encoder mask (default 0.25)")
    p.add_argument("--vlm-drop", choices=["auto", "on", "off", "dit"], default="auto",
                   help="the student's text encoder reads only the kept vision tokens (auto: as the LoRA was trained; dit: "
                        "exactly the transformer's tokens)")
    p.add_argument("--gpu-memory", type=float, default=None,
                   help="GB: the GPU memory to plan for (default: the GPU's own): the 12 / 16 / 24 / 32 / 48 GB plan "
                        "(docs/consumer_gpus.md); below the GPU's size the process is also capped to it (the CUDA "
                        "context included), to check that a run fits a smaller card")
    p.add_argument("--offload", choices=["auto", "pinned", "none"], default="auto",
                   help="auto (default): the plan's (every model resident from a 64 GB budget, else pinned); pinned: "
                        "one model on the GPU at a time from page-locked CPU memory; none: every model on the GPU")
    p.add_argument("--stream-blocks", default="auto",
                   help="on a pinned plan: how many transformer blocks stream from CPU memory; auto (default): with "
                        "--dit pih3 / pika, the fewest with which the request's tokens fit, set per request (a request "
                        "that cannot fit is refused before its denoising), with --dit flash the plan's count; plan: "
                        "the plan's fixed count; all, or a number")
    p.add_argument("--text-encoder", choices=["bf16", "fp8", "fp8-storage"], default="fp8",
                   help="text encoder linears: fp8 (default): FP8 weights and FP8 products (bf16 products on GPUs without "
                        "FP8 tensor cores); fp8-storage: FP8 weights, bf16 products; bf16: as released")
    p.add_argument("--vlm-fp8", default=None,
                   help="with an FP8 --text-encoder: the FP8 VLM folder to read (default: the downloaded copy in "
                        "models/, else one saved by python -m inference.vlm_fp8); none: convert the bf16 release at "
                        "load (needs its 66 GB in CPU memory)")
    p.add_argument("--pin-vlm", choices=["auto", "yes", "no"], default="auto",
                   help="with an FP8 VLM folder on a pinned plan: page-lock it (yes) or read it from the page cache at "
                        "each request (no: about 26 GB less locked CPU memory, a slower text encoder step); auto: yes "
                        "with 64 GB of CPU memory available")
    p.add_argument("--vae-encoder", choices=["taeh3", "released"], default="taeh3",
                   help="what encodes the references: taeh3 (default; the VAE encode stage about 50x faster) or the "
                        "released VAE encoder")
    p.add_argument("--vae-decoder", choices=["sol", "released"], default="sol",
                   help="what decodes the video: sol (default; NVIDIA's Sol-H3-VAE decoder, with --vae-encoder taeh3) or "
                        "the released VAE decoder")
    p.add_argument("--attention", choices=list(BACKENDS), default="auto",
                   help="the transformer's attention kernel outside SageAttention2 (the token refiner; the blocks too "
                        "with --sage2 off); all exact")
    p.add_argument("--sage2", choices=["on", "off"], default="on",
                   help="SageAttention2 for the self-attention of the transformer blocks (on, default: faster, not "
                        "exact; needs the sageattention package, else the --attention kernel runs and the run says "
                        "so; inference/extreme/sage2.py)")
    p.add_argument("--fused", choices=["on", "off"], default="on",
                   help="--dit pih3 or pika: fused Triton kernels for the small operations of every transformer block "
                        "(on, default: bit-identical to eager PyTorch, each kernel checked on the GPU before use; "
                        "inference/extreme/models/fused_block.py); off: eager PyTorch")
    p.add_argument("--audio", choices=["off", "on"], default="off",
                   help="on: also generate the soundtrack (32 kHz stereo, muxed into --out as AAC); off: silent audio "
                        "rows (default). V1.5 supports joint audio and video generation")
    p.add_argument("--save-masks", default=None,
                   help="save the codec pruning masks (bool, True = token kept, one array per reference) to this .npz")
    p.add_argument("--stats", action="store_true", help="print where the seconds went, stage by stage")
    p.add_argument("--out", default="out.mp4")
    p.set_defaults(**MODES[p.parse_known_args(argv)[0].mode])
    args = p.parse_args(argv)
    if args.mode == "baseline":
        args.lora = None  # the Teacher: every reference token
    if args.steps is not None and args.dit != "flash":
        raise SystemExit(f"--steps is for --dit flash; --dit {args.dit} runs its own {dits.STEPS[args.dit]} calls")
    steps = (args.steps or dits.DEFAULT_FLASH_STEPS) if args.dit == "flash" else None

    vlm = vlm_source(args.text_encoder, args.vlm_fp8)  # the FP8 VLM already converted when there is one (load.py)
    run = plans.setup(args.model, args.gpu_memory, args.offload, vlm=vlm, pin_vlm=args.pin_vlm, dit=args.dit,
                      stream_blocks=args.stream_blocks)
    references = map_references(load_reference, args.reference)  # one thread per reference
    pipe = dits.build_pipeline(args.dit, args.model, args.lora, args.lora_weight_name, args.text_encoder, vlm["path"],
                               args.pika, args.pika_merged, args.comfy_dit, args.flash_weights, args.vae_encoder,
                               args.vae_decoder, fused=args.fused == "on", lora_scope=args.lora_scope)
    plans.place(pipe, run)
    args.attention = set_attention(pipe, args.attention)
    sage = False
    if args.sage2 == "on":
        from ..extreme.sage2 import use_sage2
        sage = use_sage2(pipe.transformer, args.attention)
    counts = track_drop(pipe)
    audio = args.audio == "on"
    start = time.perf_counter()
    try:
        out = pipe(
            args.prompt if args.prompt is not None else open(args.prompt_file).read(), references,
            height=args.height, width=args.width, num_frames=args.frames, num_inference_steps=steps,
            prune=False if args.dense else None,
            video_drop=None if args.video_drop == "threshold" else float(args.video_drop),
            vlm_drop=(args.vlm_scale if args.vlm_scale and args.vlm_drop in ("auto", "on") else
                      {"auto": None, "on": True, "off": False, "dit": "dit"}[args.vlm_drop]),
            prune_overrides=codec_overrides(args),
            generator=torch.Generator().manual_seed(args.seed),  # CPU noise: the same video on every GPU type
            **({"audio": True} if audio else {}),
        )
        video = out.frames[0]
    except torch.OutOfMemoryError as e:  # a refusal before the denoising, or out of memory in a stage
        from ..extreme.auto_stream import failure_text
        raise SystemExit(failure_text(e, getattr(pipe, "failed_stage", None), run["budget"],
                                      auto=run["offload"] != "pinned" or run["stream_blocks"] == "auto")) from None
    seconds = time.perf_counter() - start
    export_to_video(video, args.out, fps=24)
    if audio:  # the frames as written, then the soundtrack muxed in (AAC)
        from ..extreme.pipeline import add_audio_track
        add_audio_track(args.out, out.audio, out.sampling_rate)
    print(f"saved {args.out}: {video.shape[0]} frames, height x width {video.shape[1]} x {video.shape[2]}"
          + (f", {out.audio.shape[0]}-channel {out.sampling_rate} Hz soundtrack" if audio else ""))
    if args.save_masks and counts.get("masks"):
        save_masks(args.save_masks, counts["masks"])
    print(f"mode {args.mode}: {dits.label(args.dit, steps)} (--dit {args.dit}), {drop_line(counts)}")
    if sage:
        from ..extreme.sage2 import CALLS
        print(f"SageAttention2: {CALLS['sage2']} block attention calls")
    print(stage_times(getattr(pipe, "timings", None)))  # codec pruning runs on the CPU while the VAE encodes
    if args.stats and getattr(pipe, "clock", None) is not None:
        print(pipe.clock.table(seconds))
    print(memory_line(pipe, seconds))
    if run["offload"] == "pinned":
        from codecopsd.offload import LOCKED_BYTES
        copied, mapped = LOCKED_BYTES["copied"] / 2**30, LOCKED_BYTES["mapped"] / 2**30
        print(f"page-locked CPU memory {copied + mapped:.1f} GiB: {copied:.1f} GiB copied, {mapped:.1f} GiB of file "
              "pages locked in place")


if __name__ == "__main__":
    main()
