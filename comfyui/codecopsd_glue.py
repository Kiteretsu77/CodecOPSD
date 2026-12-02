"""CodecOPSD glue without any ComfyUI import: reference sizing, codec pruning submission, VLM token masks.

Everything here follows the CodecOPSD code (src/codecopsd and inference/demo of the CodecOPSD repo) so the masks match
the CodecOPSD app on the same reference pixels:

- sizing: `MiniMaxH3CodecOPSDPipeline.normalize_references` (pictures keep their own short edge inside 1024-2048,
  videos go on the canvas of their output's tier, PIL LANCZOS, sides multiples of 32);
- default drop: `inference/demo/settings.py` `video_drop_default` (area-linear, 66 % at 480p to 70 % at 768p);
- codec pruning: `codecopsd.codec_pruning.submit_prune` itself, from the copy in codecopsd_lib/ (unchanged files of
  src/codecopsd);
- VLM masks: `pipelines/minimax_h3_ref2va/vlm_drop.py`, adapted to ComfyUI's vision blocks.

CODECOPSD_SRC (optional, for development): the src folder of a CodecOPSD checkout whose codec pruning and settings are
used instead of codecopsd_lib/. It is imported without running the package's __init__ (which needs diffusers): a bare
`codecopsd` package object points at that folder.
"""

import importlib.util
import json
import math
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CODECOPSD_SRC = os.environ.get("CODECOPSD_SRC")  # optional override, see above; unset = codecopsd_lib/
STAGE_LOG = os.environ.get("CODECOPSD_STAGE_LOG")  # JSON lines of stage times (tests); unset = print only


def _codecopsd(src):
    """Make `codecopsd.<module>` importable from the source tree `src` without executing codecopsd/__init__.py."""
    if "codecopsd" not in sys.modules:
        root = Path(src) / "codecopsd"
        if not root.is_dir():
            raise ImportError(f"CodecOPSD source not found at {root} (CODECOPSD_SRC={src}); unset CODECOPSD_SRC to "
                              "use the copy in codecopsd_lib/")
        pkg = types.ModuleType("codecopsd")
        pkg.__path__ = [str(root)]
        pkg.__package__ = "codecopsd"
        sys.modules["codecopsd"] = pkg


if CODECOPSD_SRC:
    _codecopsd(CODECOPSD_SRC)
    from codecopsd.codec_pruning import codec as gazer  # noqa: E402
    from codecopsd.configs import load as load_config  # noqa: E402
    CODE_SOURCE = f"{Path(CODECOPSD_SRC) / 'codecopsd'} (CODECOPSD_SRC)"
else:
    from .codecopsd_lib.codec_pruning import codec as gazer  # noqa: E402  (the repo's own codec pruning, copied)
    from .codecopsd_lib.configs import load as load_config  # noqa: E402
    CODE_SOURCE = "codecopsd_lib/ (bundled)"

HAS_WHEEL = sys.platform.startswith("linux") or sys.platform == "win32"  # the codec reader has wheels for these
READER_MISSING = "the codec reader of codec pruning (package codecopsd-codec) is not installed"
NO_WHEEL = "codec pruning needs the codec reader, built for Linux and Windows only; macOS is not supported yet"


def reader_problem():
    """None when codec pruning can run on this machine, else why not (logged at start, raised at Run)."""
    if not HAS_WHEEL:
        return NO_WHEEL
    if importlib.util.find_spec("codecopsd_codec") is None:
        req = Path(__file__).resolve().parent / "requirements.txt"
        return f"{READER_MISSING}: run `{sys.executable} -m pip install -r {req}`"
    return None


REF2VA = load_config("minimax_h3_ref2va")
PICTURE_SHORT_EDGE = REF2VA["references"]["picture_short_edge"]  # [1024, 2048]
VIDEO_TIERS = sorted(tuple(t) for t in REF2VA["references"]["video_tiers"])
CANVAS_MULTIPLE = REF2VA["canvas"]["multiple"]
FPS = REF2VA["fps"]
VLM_FPS = REF2VA["vlm_video_fps"]
GAZE_KINDS = REF2VA["references"]["prune_kinds"]

# inference/demo/settings.py (copied: that module imports gradio)
VIDEO_DROP, VIDEO_DROP_LOW = 0.70, 0.66
DROP_AREA_LOW, DROP_AREA_HIGH, DROP_AREA_MIN = 480 * 832, 768 * 1344, 320 * 576


def video_drop_default(height, width):
    """Default priority drop of the reference videos: linear in the output area, 66 % at 480 x 832, 70 % at
    768 x 1344, the area clamped to [320 x 576, 768 x 1344]."""
    t = (min(max(height * width, DROP_AREA_MIN), DROP_AREA_HIGH) - DROP_AREA_LOW) / (DROP_AREA_HIGH - DROP_AREA_LOW)
    return VIDEO_DROP_LOW * (1 - t) + VIDEO_DROP * t


def resolve_canvas_size(aspect_width, aspect_height, multiple, short_edge, max_pixels):
    """(height, width) of the canvas of an aspect ratio (diffusers MiniMax-H3 `resolve_canvas_size`, 0.43.0)."""
    ratio = aspect_width / aspect_height
    if not 0.25 <= ratio <= 4.0:
        raise ValueError(f"MiniMax-H3 supports aspect ratios from 1:4 to 4:1, got {aspect_width}:{aspect_height}")
    if ratio >= 1.0:
        width, height = short_edge * ratio, float(short_edge)
    else:
        width, height = float(short_edge), short_edge / ratio
    area = width * height
    if area > max_pixels:
        scale = (max_pixels / area) ** 0.5
        width, height = width * scale, height * scale
    return max(multiple, round(height / multiple) * multiple), max(multiple, round(width / multiple) * multiple)


def video_tier(height, width):
    """(short edge, area cap) of the canvas a reference video is read on for an output of height x width."""
    return next((t for t in VIDEO_TIERS if t[0] >= min(height, width)), VIDEO_TIERS[-1])


def picture_size(width, height):
    """(width, height) a picture is resized to: its own short edge kept inside 1024-2048, multiples of 32."""
    low, high = PICTURE_SHORT_EDGE
    scale = min(max(min(width, height), low), high) / min(width, height)
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


# Reference sizing modes (the node's picture_size / video_size; the names say what they do, not a resolution):
#   "Adjusted (CodecOPSD)": the default, as the CodecOPSD LoRA was trained (pictures at their own short edge kept
#                inside 1024-2048; videos on the canvas of the output's size tier);
#   "Official setting":  as ComfyUI's own MiniMax H3 Reference to Video node (pictures scaled down to the output's pixel area,
#                its default "match"; videos on a 768-short-edge canvas, area cap 768 x 1344, never scaled up);
#   "Exact input size":  the reference's own size (rounded to multiples of 32).
SIZE_MODES = ["Adjusted (CodecOPSD)", "Official setting", "Exact input size"]  # any other value = the default
LEGACY_SIZE_MODES = {"Official": SIZE_MODES[1], "Original": SIZE_MODES[2]}  # names of earlier workflows
OFFICIAL_SHORT_EDGE, OFFICIAL_MAX_PIXELS = 768, 768 * 1344  # comfy_extras/nodes_minimax_h3.py BASE_SHORT_EDGE / MAX_PIXELS


def _round(x, multiple=32):
    return max(multiple, round(x / multiple) * multiple)


def picture_target(width, height, mode, out_width, out_height):
    """(width, height) a reference picture of width x height is resized to in `mode` (SIZE_MODES)."""
    if LEGACY_SIZE_MODES.get(mode, mode) == SIZE_MODES[1]:  # ComfyUI's "match": aspect kept, scaled down only, to the output's pixel area
        s = min(1.0, math.sqrt((out_width * out_height) / (width * height)))
        return _round(width * s), _round(height * s)
    if LEGACY_SIZE_MODES.get(mode, mode) == SIZE_MODES[2]:
        return _round(width), _round(height)
    return picture_size(width, height)


def video_target(width, height, mode, out_height, out_width):
    """(width, height) the frames of a reference video of width x height are resized to in `mode` (SIZE_MODES)."""
    if LEGACY_SIZE_MODES.get(mode, mode) == SIZE_MODES[1]:  # ComfyUI's adapt_canvas, never larger than the source
        h, w = resolve_canvas_size(width, height, CANVAS_MULTIPLE, OFFICIAL_SHORT_EDGE, OFFICIAL_MAX_PIXELS)
        if width * height < w * h:
            return _round(width, CANVAS_MULTIPLE), _round(height, CANVAS_MULTIPLE)
        return w, h
    if LEGACY_SIZE_MODES.get(mode, mode) == SIZE_MODES[2]:
        return _round(width, CANVAS_MULTIPLE), _round(height, CANVAS_MULTIPLE)
    h, w = resolve_canvas_size(width, height, CANVAS_MULTIPLE, *video_tier(out_height, out_width))
    return w, h


def to_uint8(image):
    """ComfyUI IMAGE float [..., H, W, C] in [0, 1] -> uint8 numpy (rounded: exact for 8-bit sources)."""
    x = image[..., :3].float().clamp(0, 1).mul(255.0).round().to(torch.uint8)
    return x.cpu().numpy()


def _map(fn, items):
    """`[fn(x) for x in items]` on threads (PIL releases the interpreter lock), at most half the CPU cores, as the
    CodecOPSD app's `map_references`."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(len(items), max(1, cores // 2))
    if workers < 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(workers, thread_name_prefix="codecopsd_resize") as pool:
        return list(pool.map(fn, items))


def prepare_references(pictures, videos, num_frames, height, width, picture_mode=SIZE_MODES[0],
                       video_mode=SIZE_MODES[0]):
    """Pictures (uint8 [H, W, 3] each) and videos (uint8 [T, H, W, 3] each, 24 fps) -> resized uint8 arrays in the
    same order (pictures first, then videos). Default ("Adjusted (CodecOPSD)") as the CodecOPSD app sizes them:
    a picture at its own short edge inside 1024-2048; a video cut to `num_frames`, put on the canvas of its aspect at
    the tier of the height x width output, then cut to the longest 17n + 5 frames. Other modes: SIZE_MODES.
    LANCZOS (PIL)."""
    jobs, plan = [], []
    for p in pictures:
        size = picture_target(p.shape[1], p.shape[0], picture_mode, width, height)
        plan.append(("image", p, size))
    for v in videos:
        v = v[:num_frames]
        if len(v) < 22:
            raise ValueError(f"a reference video needs at least 22 frames at 24 fps, got {len(v)}")
        w, h = video_target(v.shape[2], v.shape[1], video_mode, height, width)
        v = v[: (len(v) - 5) // 17 * 17 + 5]
        plan.append(("video", v, (w, h)))
    for kind, x, size in plan:
        if kind == "image":
            if (x.shape[1], x.shape[0]) != size:
                jobs.append((x, size))
        elif (x.shape[2], x.shape[1]) != size:
            jobs += [(f, size) for f in x]

    def resize(job):
        x, size = job
        return np.array(Image.fromarray(x).resize(size, Image.Resampling.LANCZOS))

    resized = iter(_map(resize, jobs))
    out = []
    for kind, x, size in plan:
        if kind == "image":
            out.append(("image", x if (x.shape[1], x.shape[0]) == size else next(resized)))
        else:
            same = (x.shape[2], x.shape[1]) == size
            out.append(("video", x if same else np.stack([next(resized) for _ in range(len(x))])))
    return out


def submit_gazes(pool, refs, video_drop, vlm, overrides=None):
    """Futures of `PruneMasks` per reference (kind, uint8 array), started from the CPU bytes, as the CodecOPSD app does."""
    futures = []
    for kind, x in refs:
        t = torch.from_numpy(np.ascontiguousarray(x))
        cond = t.permute(2, 0, 1) if kind == "image" else t.permute(0, 3, 1, 2)
        futures.append(gazer.submit_prune(pool, cond, GAZE_KINDS[kind], gazer.MINIMAX_H3,
                                         video_drop if kind == "video" else None, vlm=vlm, overrides=overrides))
    return futures


def to_fps(frames, fps):
    """Frames at `fps` brought to 24 fps the app's way (`video_frames`: each frame held until the slot of the next one)."""
    if fps == float(FPS):
        return frames
    scale = FPS / fps
    slots = np.floor(np.arange(frames.shape[0]) * scale + 0.5).astype(np.int64)
    return np.repeat(frames, np.diff(slots, append=math.floor(frames.shape[0] * scale + 0.5)), axis=0)


def load_video(path, max_frames=None):
    """uint8 frames [T, H, W, 3] at 24 fps of a video file, decoded as the CodecOPSD app decodes its references
    (FFmpeg rgb24 through imageio-ffmpeg, the bytes of imageio's FFMPEG plugin) and brought to 24 fps the app's way
    (`video_frames`: each frame held until the slot of the next one). `max_frames`: frames at 24 fps to keep."""
    import imageio_ffmpeg
    # imageio-ffmpeg's default preexec_fn (os.setpgrp) forces a full fork(); from a ComfyUI process holding tens of
    # GB that took ~5 s per video. Its documented switch keeps the same ffmpeg command (same bytes) without it.
    os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
    t0 = time.perf_counter()
    gen = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(gen)
    w, h = meta["size"]
    fps = float(meta["fps"])
    limit = None if max_frames is None else math.ceil(max_frames * fps / FPS) + 2
    frames = []
    for b in gen:
        if limit is not None and len(frames) >= limit:
            break
        frames.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
    gen.close()
    frames = to_fps(np.stack(frames), fps)
    log_stage({"stage": "load_video", "s": round(time.perf_counter() - t0, 3), "frames": int(frames.shape[0])})
    return frames[:max_frames] if max_frames else frames, fps


# VLM drop (pipelines/minimax_h3_ref2va/vlm_drop.py, adapted to ComfyUI's per-block vision embeds)

def sampled_frames(num_frames, fps, sample_fps):
    step, at, out = fps / sample_fps, 0.0, []
    while round(at) < num_frames:
        if not out or round(at) > out[-1]:
            out.append(round(at))
        at += step
    return out


def _or_resize(keep, height, width):
    def spans(n_out, n_in):
        return [(i * n_in // n_out, max(-(-(i + 1) * n_in // n_out), i * n_in // n_out + 1)) for i in range(n_out)]
    rows = torch.stack([keep[lo:hi].any(0) for lo, hi in spans(height, keep.shape[0])])
    return torch.stack([rows[:, lo:hi].any(1) for lo, hi in spans(width, keep.shape[1])], 1)


def vision_block_keeps(refs, vlm_keeps, block_grids, merge=2, pairs=2):
    """bool keep over every vision token of ComfyUI's presentation, in order. `refs`: (kind, frames) per reference
    in presentation order; `vlm_keeps`: bool [T', h, w] per reference (H3 token grid); `block_grids`: (grid_h,
    grid_w) in 16-px patches of every vision block in order (a picture: one block; a video: one block per pair of
    frames sampled at 2 fps)."""
    grids = iter(block_grids)
    out = []
    for (kind, frames), keep in zip(refs, vlm_keeps, strict=True):
        keep = keep.bool().cpu()
        if kind == "image":
            gh, gw = next(grids)
            out.append(_or_resize(keep[0], gh // merge, gw // merge).reshape(-1))
            continue
        num_frames = len(frames)
        starts = gazer.frame_groups(num_frames, gazer.MINIMAX_H3)
        token_frame = [sum(s <= f for s in starts) - 1 for f in range(num_frames)]
        picked = sampled_frames(num_frames, FPS, VLM_FPS)
        for b in range(-(-len(picked) // pairs)):
            gh, gw = next(grids)
            first = 0 if b == 0 else picked[b * pairs - 1] + 1
            last = picked[min((b + 1) * pairs, len(picked)) - 1]
            frames_b = sorted({token_frame[f] for f in range(first, last + 1)})
            out.append(_or_resize(keep[frames_b].any(0), gh // merge, gw // merge).reshape(-1))
    if next(grids, None) is not None:
        raise ValueError("more vision blocks than references")
    return torch.cat(out)


def log_stage(record):
    """One line of stage times: printed, and appended to CODECOPSD_STAGE_LOG when set."""
    record = {"time": time.time(), **record}
    print("[CodecOPSD] " + json.dumps(record), flush=True)
    if STAGE_LOG:
        try:
            with open(STAGE_LOG, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass


def kept_share(masks):
    n = sum(int(m.numel()) for m in masks)
    return sum(int(m.sum()) for m in masks), n

