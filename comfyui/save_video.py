"""Fast MP4 writer for the Save Video (fast) node: the same file as ComfyUI's Save Video, in a fraction of the time.

ComfyUI's Save Video (v0.47.0, VideoFromComponents.save_to) converts each frame to 8-bit RGB on the CPU, converts it
to YUV 4:2:0 with swscale, and encodes it with libx264 at its default (medium) preset. Here the whole clip goes to YUV
4:2:0 in one pass on the GPU (the CPU when there is none) and crosses to the host once; NVIDIA's hardware encoder
(h264_nvenc of ComfyUI's PyAV) encodes it when the GPU has one, otherwise libx264 at a faster preset. Everything else
follows Save Video: MP4 with faststart, the workflow metadata, BT.709 limited range tags, AAC audio at the source
sample rate. No ComfyUI import here.
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, wait
from fractions import Fraction

import av
import torch

# chosen against Save Video (libx264 CRF 18, medium preset) on our outputs: both meet or beat it in PSNR and SSIM to the
# source frames on every tested case and GPU (NVENC of Ampere, Ada, Blackwell); the files are larger
NVENC = ("h264_nvenc", {"preset": "p4", "tune": "hq", "rc": "vbr", "cq": "15", "profile": "high"})
X264 = ("libx264", {"preset": "faster", "crf": "15"})
ENCODERS = ["auto", "nvenc", "x264"]
CHUNK_BYTES = 256 << 20  # float frames converted per GPU pass
KR, KB = 0.2126, 0.0722  # BT.709 luma weights
_NVENC_PROBLEM = []  # why NVENC failed to open in this process (it is then skipped)


class EncoderUnavailable(RuntimeError):
    pass


def _planes(x, device):
    """Frames [n, H, W, 3] -> float32 [3, n, H, W] on `device`. ComfyUI's VAE decode returns a channel-planar view, so
    each channel is one contiguous block and is copied as it is; other layouts are copied whole and permuted there."""
    if x.device.type == "cpu" and device.type != "cpu" and not x.is_contiguous() \
            and all(x[..., c].is_contiguous() for c in range(3)):
        out = torch.empty((3,) + tuple(x.shape[:3]), dtype=x.dtype, device=device)
        for c in range(3):
            out[c].copy_(x[..., c])
        return out.float()
    return x.to(device).permute(3, 0, 1, 2).float().contiguous()


def yuv420(images, device):
    """ComfyUI IMAGE frames [T, H, W, 3] in [0, 1] -> uint8 numpy [T, H * 3 // 2, W] (per frame the Y, U and V planes of
    yuv420p, BT.709 limited range, chroma from the 2x2 mean), computed on `device` with one copy back."""
    t, h, w = images.shape[:3]
    n_y, n_c = h * w, h * w // 4
    out = torch.empty((t, n_y + 2 * n_c), dtype=torch.uint8, device=device)
    step = max(1, CHUNK_BYTES // (n_y * 12))
    for s in range(0, t, step):
        rgb = _planes(images[s:s + step], device).clamp_(0, 1)
        n = rgb.shape[1]
        out[s:s + n, :n_y] = (rgb[0] * KR + rgb[1] * (1 - KR - KB) + rgb[2] * KB).mul_(219).add_(16).round_().view(n, -1)
        r, g, b = rgb.view(3, n, h // 2, 2, w // 2, 2).mean((3, 5))
        y = r * KR + g * (1 - KR - KB) + b * KB
        out[s:s + n, n_y:n_y + n_c] = (b - y).mul_(224 / (2 - 2 * KB)).add_(128).round_().view(n, -1)
        out[s:s + n, n_y + n_c:] = (r - y).mul_(224 / (2 - 2 * KR)).add_(128).round_().view(n, -1)
    return out.cpu().numpy().reshape(t, h * 3 // 2, w)


def _bt709(ctx):
    """Save Video's sRGB tags (H.273 code points): BT.709 primaries and matrix, sRGB transfer, limited range."""
    ctx.color_primaries, ctx.color_trc, ctx.colorspace, ctx.color_range = 1, 13, 1, 1


def _convert(images, device):
    """(yuv420p frames, where they were converted, seconds); the GPU falls back to the CPU when it is out of memory."""
    t0 = time.perf_counter()
    try:
        return yuv420(images, device), device.type, time.perf_counter() - t0
    except torch.cuda.OutOfMemoryError:
        return yuv420(images, torch.device("cpu")), "cpu (GPU out of memory)", time.perf_counter() - t0


def _audio_packets(stream, waveform, layout, sr):
    frame = av.AudioFrame.from_ndarray(waveform.float().cpu().contiguous().numpy(), format="fltp", layout=layout)
    frame.sample_rate, frame.pts = sr, 0
    return stream.encode(frame) + stream.encode(None)


def _write(path, frames, size, rate, audio, metadata, codec, options, pool):
    """One MP4 as Save Video writes it (stream order, metadata, tags, audio) from the yuv420p frames of the `frames`
    job (`size`: frames, height, width). The encoders open while the frames convert, and the audio encodes on `pool`
    while the video encodes."""
    with av.open(path, mode="w", format="mp4", options={"movflags": "use_metadata_tags+faststart"}) as out:
        for key, value in (metadata or {}).items():
            out.metadata[key] = json.dumps(value)
        stream = out.add_stream(codec, rate=rate, options=dict(options))
        stream.height, stream.width = size[1:]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.bit_rate = 0  # quality-based rate control only (cq / crf)
        _bt709(stream.codec_context)
        a_stream = None
        if audio:
            sr = int(audio["sample_rate"])
            waveform = audio["waveform"][0, :, :math.ceil((sr / rate) * size[0])]
            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(waveform.shape[0], "stereo")
            a_stream = out.add_stream("aac", rate=sr, layout=layout)
        try:
            out.start_encoding()  # opens the encoders (NVENC: about 0.1 s) and writes the header
        except Exception as e:
            raise EncoderUnavailable(f"{codec}: {type(e).__name__}: {e}") from e
        sound = pool.submit(_audio_packets, a_stream, waveform, layout, sr) if a_stream is not None else None
        try:
            for frame in frames.result()[0]:
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="yuv420p")))
            out.mux(stream.encode(None))
        finally:
            if sound is not None:
                wait([sound])  # the audio encoder must be idle before the container closes
        if sound is not None:
            out.mux(sound.result())


def fast_path_problem(parts, bit_depth, color_space, chroma_subsampling):
    """Why these video components need ComfyUI's own writer, or None when this one writes them."""
    images = parts.images
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3:
        return "frames are not RGB IMAGE frames"
    if getattr(parts, "alpha", None) is not None:
        return "alpha channel"
    if bit_depth != 8 or color_space != "sRGB" or chroma_subsampling not in (None, "420"):
        return f"{bit_depth}-bit {color_space} {chroma_subsampling or ''}".strip()
    if images.shape[1] % 2 or images.shape[2] % 2 or images.shape[0] == 0:
        return f"size {images.shape[2]}x{images.shape[1]}x{images.shape[0]}"
    return None


def save(parts, path, metadata=None, encoder="auto", device=None):
    """Write video components (ComfyUI VideoComponents: images, audio, frame_rate) to `path` as MP4. `device`: where
    the YUV conversion runs (default: the first CUDA GPU, else the CPU). Returns a record of what ran and the times."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rate = Fraction(round(parts.frame_rate * 1000), 1000)
    nvenc = encoder != "x264" and device.type == "cuda" and not torch.version.hip
    note = f"NVENC unavailable ({_NVENC_PROBLEM[0]}), libx264 used" if nvenc and _NVENC_PROBLEM else None
    nvenc = nvenc and not _NVENC_PROBLEM
    with ThreadPoolExecutor(2, thread_name_prefix="fast_save") as pool:
        frames = pool.submit(_convert, parts.images, device)
        for codec, options in [NVENC, X264] if nvenc else [X264]:
            if codec == NVENC[0] and device.index is not None:
                options = {**options, "gpu": str(device.index)}
            try:
                _write(path, frames, tuple(parts.images.shape[:3]), rate, parts.audio, metadata, codec, options, pool)
                break
            except EncoderUnavailable as e:  # no NVENC on this GPU / driver / PyAV build: libx264 writes the file
                if codec != NVENC[0]:
                    raise
                _NVENC_PROBLEM.append(str(e))
                note = f"NVENC unavailable ({_NVENC_PROBLEM[0]}), libx264 used"
        yuv, convert_on, t_convert = frames.result()
    return {"encoder": codec, "options": options, "convert_on": convert_on, "convert_s": round(t_convert, 4),
            "save_s": round(time.perf_counter() - t0, 4), "frames": int(yuv.shape[0]), "note": note}
