"""Our own copy of the MiniMax H3 helpers the encode node needs, so it imports no private (underscore) names of ComfyUI.

Copied from ComfyUI v0.47.0 (release tag v0.47.0, comfyui_version.py "0.47.0"; no git metadata in the copy we read)
comfy_extras/nodes_minimax_h3.py: FPS, AUDIO_LATENT_FPS, align_frame_count, video_latent_t, temporal_shape,
_av_latent, _empty_av_latent, _encode_ref_audio; comfy/audio.py: resample (its default Hann window only; ComfyUI
v0.37.0 used torchaudio.functional.resample here). ComfyUI is GPL-3.0
(https://github.com/comfyanonymous/ComfyUI/blob/master/LICENSE).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor

FPS = 24
AUDIO_LATENT_FPS = 40


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    """(frame count on the 17k+5 grid, video latent length, audio latent length) of `length` frames at 24 fps."""
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def av_latent(width, height, latent_t, audio_t, batch_size=1):
    video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([batch_size, 32, 2, audio_t], device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def empty_av_latent(width, height, length, batch_size=1):
    """(empty joint video + audio latent, frame count) as Empty MiniMax H3 AV Latent makes it."""
    frame_count, latent_t, audio_t = temporal_shape(length)
    return av_latent(width, height, latent_t, audio_t, batch_size), frame_count


def resample(waveform, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99):
    """Bandlimited sinc resampling (Hann window) along the last dimension, on the input device."""
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_freq == new_freq:
        return waveform
    if int(orig_freq) != orig_freq or int(new_freq) != new_freq:
        raise ValueError("Sample rates must be integers")
    if not waveform.is_floating_point():
        raise TypeError("Audio waveforms must be floating point")
    divisor = math.gcd(int(orig_freq), int(new_freq))
    orig_freq = int(orig_freq) // divisor
    new_freq = int(new_freq) // divisor
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, dtype=waveform.dtype, device=waveform.device)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=waveform.dtype, device=waveform.device)[:, None, None] / new_freq + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernel = torch.where(t == 0, 1.0, t.sin() / t)
    kernel *= window * (base_freq / orig_freq)
    shape = waveform.shape
    length = shape[-1]
    waveform = waveform.reshape(-1, length)
    waveform = F.pad(waveform, (width, width + orig_freq))
    output = F.conv1d(waveform[:, None], kernel, stride=orig_freq)
    output = output.transpose(1, 2).reshape(waveform.shape[0], -1)
    # TorchAudio's float32 rounding of the output length
    target_length = math.ceil(np.float32(new_freq * length / orig_freq))
    output = output[..., :target_length]
    return output.reshape(*shape[:-1], output.shape[-1])


def encode_ref_audio(audio_vae, audio):
    """(audio latent [1, 32, 2, T], T) of a reference AUDIO through the stock audio VAE."""
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
    if sr != vae_sr:
        waveform = resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return z, z.shape[-1]
