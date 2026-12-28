"""Use the frozen audio VAE for WAV inputs and the standard H3 VAEs for validation."""

import json
import os
import subprocess
import time

import imageio_ffmpeg as ff
import numpy as np
import torch


def encode_audio_references(vae, references, device):
    if not references:
        return []
    if vae is None:
        raise ValueError("Audio reference inputs require the frozen audio VAE")
    rows = []
    try:
        vae.to(device)
        mean = torch.tensor(vae.config.latents_mean, device=device)
        std = torch.tensor(vae.config.latents_std, device=device)
        for ref in references:
            if ref.sample_rate != vae.config.sampling_rate:
                raise ValueError("Audio reference sample rate must match the audio VAE")
            posterior = vae.encode(ref.audio.to(device)[:, None], return_dict=False)[0]
            features = posterior.mode().float().transpose(1, 2)
            rows.append(((features - mean) / std).flatten(0, 1))
    finally:
        vae.to("cpu")
    return rows


def decode(pipe, model, rows, audio, shape, device):
    from diffusers import AutoencoderKLMiniMaxH3Audio

    from codecopsd.pipelines.minimax_h3_ref2va.pipeline_minimax_h3_ref2va import (
        PIXEL_MEAN,
        PIXEL_STD,
    )

    _, c, f, h, w = shape
    video = rows.reshape(1, f, h // 2, w // 2, c, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(shape)
    vae = pipe.vae

    def norm(x):
        return torch.as_tensor(x, device=device).view(1, -1, 1, 1, 1)

    try:
        vae.to(device)
        rgb = vae.decode(video * norm(vae.config.latents_std) + norm(vae.config.latents_mean), return_dict=False)[
            0
        ].float()
        pixels = rgb * norm(PIXEL_STD) + norm(PIXEL_MEAN)
        frames = pipe.video_processor.postprocess_video(pixels.clamp(0, 1), output_type="np")[0]
        del rgb, pixels
    finally:
        vae.decoder.to("cpu")
        if getattr(vae, "post_quant_conv", None) is not None:
            vae.post_quant_conv.to("cpu")
    av = AutoencoderKLMiniMaxH3Audio.from_pretrained(model, subfolder="audio_vae").eval()
    av.set_attention_backend("native")
    av.to(device)
    z = audio.reshape(2, -1, audio.shape[-1]).permute(0, 2, 1)
    mean = torch.tensor(av.config.latents_mean, device=device).view(1, -1, 1)
    std = torch.tensor(av.config.latents_std, device=device).view(1, -1, 1)
    wave = av.decode(z * std + mean, return_dict=False)[0].float()[:, 0].cpu().numpy()
    return frames, wave, av.config.sampling_rate


def mux_av(path, a, sr, n):
    dst = path.with_suffix(".aac.mp4")
    samples = round(n * sr / 24)
    pcm = np.zeros((samples, 2), dtype="<f4")
    count = min(a.shape[1], samples)
    if abs(a.shape[1] - samples) >= sr * 0.2:
        raise ValueError("Decoded audio duration does not match the video")
    pcm[:count] = np.clip(a[:, :count].T, -1, 1)
    subprocess.run(
        [
            ff.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(path),
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst),
        ],
        input=pcm.tobytes(),
        check=True,
    )
    found, _ = ff.count_frames_and_secs(str(dst))
    if found != n:
        raise ValueError((found, n))
    os.replace(dst, path)


def save_preview(out, completed, rank, probe, pipe, model, device, rows, audio, *, teacher, steps):
    folder = out / "previews"
    folder.mkdir(exist_ok=True)
    stem = folder / f"step{completed:06d}-r{rank}-{time.time_ns()}"
    metrics = dict(step=completed, rank=rank, id=probe["id"], seed=479113 + rank, teacher=teacher, steps=steps)
    try:
        from diffusers.utils import export_to_video

        with torch.random.fork_rng(devices=[device]):
            rgb, wave, sr = decode(pipe, model, rows, audio, probe["shape"], device)
        if rgb.shape != (probe["frames"], probe["height"], probe["width"], 3):
            raise ValueError(f"Unexpected video shape {rgb.shape}")
        if not np.isfinite(rgb).all() or not np.isfinite(wave).all():
            raise ValueError("Nonfinite decoded video or audio")
        metrics.update(
            rgb_std=float(rgb.std()),
            frame_diff=float(np.abs(np.diff(rgb, axis=0)).mean()),
            audio_rms=float(np.sqrt(np.mean(wave**2))),
            sample_rate=sr,
            frames=len(rgb),
        )
        tmp = stem.with_suffix(".tmp.mp4")
        export_to_video(rgb, str(tmp), fps=24)
        mux_av(tmp, wave, sr, len(rgb))
        os.replace(tmp, stem.with_suffix(".mp4"))
    except Exception as error:
        metrics["decode_error"] = repr(error)
        torch.save(dict(shape=probe["shape"], video=rows.cpu(), audio=audio.cpu()), stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(metrics))
    print("Preview", metrics, flush=True)
