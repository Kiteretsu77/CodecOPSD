"""Read ordered visual and audio references for the data loader."""

import re
import subprocess
from pathlib import Path


def is_audio(path):
    return Path(path).suffix.lower() == ".wav"


def check_audio_binding(references, prompt, location):
    audio_count = sum(is_audio(path) for path in references)
    markers = re.findall(r"<Audio ([^>]*)>", prompt)
    if audio_count > 3 or audio_count == len(references):
        raise ValueError(f"{location}: audio conditioning requires a visual reference and at most three WAV references")
    if set(markers) != {str(i) for i in range(1, audio_count + 1)}:
        raise ValueError(f"{location}: prompt and WAV audio reference indices disagree")


def load_references(paths, frames, audio_sample_rate=None):
    from codecopsd.pipelines.minimax_h3_ref2va import load_reference

    return [
        load_audio(path, frames, audio_sample_rate) if is_audio(path) else load_reference(path, frames)
        for path in paths
    ]


def load_audio(path, frames, sample_rate):
    import imageio_ffmpeg
    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_FPS
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference

    if sample_rate is None:
        raise ValueError("A WAV reference requires the audio conditioning recipe")
    pcm = subprocess.check_output(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-t", str(frames / MINIMAX_H3_FPS), "-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "-"],
        timeout=30,
    )
    waveform = torch.from_numpy(np.frombuffer(pcm, dtype="<f4").reshape(-1, 2).T.copy())
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f"Empty or nonfinite audio reference: {path}")
    return MiniMaxH3AudioReference(audio=waveform, sample_rate=sample_rate)
