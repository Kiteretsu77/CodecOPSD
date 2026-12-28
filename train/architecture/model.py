"""Assemble the frozen Ref2VA models and build aligned student and teacher inputs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_AUDIO_CHANNELS,
    audio_latent_num_frames,
    video_latent_num_frames,
)

from codecopsd import MiniMaxH3CodecOPSDPipeline, MiniMaxH3CodecOPSDTransformer3DModel

from ..config import video_drop_floor
from .denoise import install_teachers
from .vae import encode_audio_references
from .vlm import load_nvfp4_text_encoder


def load_transformer(args, sampler):
    """Install the frozen teacher adapters before student initialization and sharding."""
    model = MiniMaxH3CodecOPSDTransformer3DModel.from_pretrained(
        args.model, subfolder="transformer_ref", torch_dtype=torch.bfloat16
    )
    model.requires_grad_(False)
    teacher_switch, adapter_info = install_teachers(
        model, sampler, anyflow_path=args.anyflow, pika_path=args.pika
    )
    return model, teacher_switch, adapter_info


def load_encoders(args, codec, device):
    """Keep reference encoders separate from the sharded transformer and optimizer."""
    vlm = load_nvfp4_text_encoder(args.vlm_file, args.model / "text_encoder", device=device)
    pipe = MiniMaxH3CodecOPSDPipeline.from_minimax_h3(args.model, load_transformer=False, text_encoder=vlm)
    pipe.vae.requires_grad_(False).eval()
    pipe.vae.encoder.to(device)
    pipe.vae.quant_conv.to(device)
    audio_vae = audio_rate = None
    if codec.get("audio_reference", False):
        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model, subfolder="audio_vae").eval()
        audio_vae.requires_grad_(False)
        audio_vae.set_attention_backend("native")
        audio_rate = audio_vae.config.sampling_rate
    return pipe, audio_vae, audio_rate


def submit_masks(pool, references, pixels, raw, policy, *, vlm_picture_scale=None):
    """Scale only picture thresholds. Video VLM tokens follow the final DiT mask."""
    from codecopsd.codec_pruning import MINIMAX_H3, submit_prune

    floor = video_drop_floor(raw["height"], raw["width"], policy)
    futures = []
    for ref, rgb in zip(references, pixels, strict=True):
        x = rgb.permute(0, 3, 1, 2)
        if ref.kind == "image":
            scale = True if vlm_picture_scale is None else vlm_picture_scale
            futures.append(submit_prune(pool, x[0], "image", MINIMAX_H3, None, vlm=scale))
        elif ref.kind == "video":
            futures.append(
                submit_prune(
                    pool,
                    x,
                    "video",
                    MINIMAX_H3,
                    floor,
                    vlm=True,
                    overrides={"video": {"select": policy["select"]}},
                )
            )
        else:
            raise ValueError(f"Unsupported reference type {ref.kind}")
    return floor, futures


def mask_stats(kinds, masks, floor):
    """Record the pre-packing mask fractions separately for every source."""
    result = []
    for kind, mask in zip(kinds, masks, strict=True):
        total = mask.keep.numel()
        result.append(
            dict(
                kind=kind,
                tokens=total,
                floor=floor if kind == "video" else None,
                dit_drop=1 - int(mask.keep.sum()) / total,
                vlm_mask_drop=1 - int(mask.vlm_keep.sum()) / total,
            )
        )
    return result


@torch.no_grad()
def encode_conditions(pipe, raw, loaded, device, policy, *, vlm_picture_scale=None, audio_vae=None):
    """Share a full VAE encode and build two views of the same references."""
    frames, height, width = raw["frames"], raw["height"], raw["width"]
    visual_inputs = [r for r in loaded if r.kind != "audio"]
    if not visual_inputs:
        raise ValueError("Ref2VA needs at least one visual reference")
    visual = pipe.normalize_references(visual_inputs, frames, height, width)
    audio_latents = encode_audio_references(audio_vae, [r for r in loaded if r.kind == "audio"], device)
    visual_iter = iter(visual)
    refs = [r if r.kind == "audio" else next(visual_iter) for r in loaded]
    kinds = [r.kind for r in refs]
    pixels = [
        torch.from_numpy(
            np.array(r.image, copy=True)[None] if r.kind == "image" else np.ascontiguousarray(r.frames)
        )
        for r in visual
    ]
    with ThreadPoolExecutor(min(3, len(visual))) as pool:
        floor, jobs = submit_masks(pool, visual, pixels, raw, policy, vlm_picture_scale=vlm_picture_scale)
        latents = pipe.encode_references([p.to(device) for p in pixels], device)
        masks = [job.result() for job in jobs]

    student_text, tags, text_keep = pipe.encode_prompt(raw["prompt"], refs, device, [m.vlm_keep for m in masks])
    teacher_text = pipe.encode_prompt(raw["prompt"], refs, device)[0]
    keep = torch.cat([m.keep.flatten() for m in masks])
    shape = (1, 24, video_latent_num_frames(frames, 17, 5), height // 16, width // 16)
    common = (tags, kinds, latents, shape, frames)
    dense = pipe.layout(*common, audio_latents=audio_latents)
    student = pipe.layout(*common, keep, text_keep, audio_latents=audio_latents)
    count = MINIMAX_H3_AUDIO_CHANNELS * audio_latent_num_frames(frames)
    if dense["num_audio"] != count or student["num_audio"] != count:
        raise ValueError("Inconsistent target audio duration")
    return dict(
        id=raw["id"],
        frames=frames,
        height=height,
        width=width,
        latents=latents,
        shape=shape,
        text=teacher_text,
        student_text=student_text,
        dense=dense,
        student=student,
        keep=keep.to(device),
        pruning=mask_stats([r.kind for r in visual], masks, floor),
        audio_reference=torch.cat(audio_latents) if audio_latents else None,
    )
