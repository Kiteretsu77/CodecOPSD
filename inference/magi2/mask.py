"""Build MAGI-2 reference masks in a bounded CPU pool in the isolated codec environment."""

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from codecopsd_magi2_core.codec_pruning import codec


def mask(rgb, kind, video_drop):
    frames, height, width, _ = rgb.shape
    cfg = codec.settings(kind)
    motion, residual = codec._signals(rgb, cfg, (4, None), token_px=16)
    keep = torch.from_numpy(codec._threshold(motion, residual, cfg, height, width))
    if kind == "video" and keep.float().mean() > 1.0 - video_drop:
        keep = codec._priority_drop(torch.from_numpy(motion), torch.from_numpy(residual), video_drop)
    if tuple(keep.shape) != ((frames - 1) // 4 + 1, height // 16, width // 16):
        raise ValueError("codec and MAGI-2 grids differ")
    if not keep.any():
        keep.view(-1)[0] = True
    return keep.numpy()


def save_mask(dest, rgb, kind, video_drop):
    np.save(dest, mask(torch.from_numpy(rgb), kind, video_drop), allow_pickle=False)


if __name__ == "__main__":
    folder, fraction, *kinds = sys.argv[1:]
    # x264 also has its own threads. Never queue all decoded clips at once.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for index, kind in enumerate(kinds):
            if len(jobs) == 2:
                jobs.pop(0).result()
            frames, height, width = struct.unpack("!3I", sys.stdin.buffer.read(12))
            rgb = np.empty((frames, height, width, 3), dtype=np.uint8)
            if sys.stdin.buffer.readinto(rgb) != rgb.nbytes:
                raise EOFError("incomplete MAGI-2 reference pixels")
            dest = Path(folder) / f"{kind}_{index:03d}.npy"
            jobs.append(pool.submit(save_mask, dest, rgb, kind, float(fraction)))
            del rgb
        for job in jobs:
            job.result()
