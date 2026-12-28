"""Compiled SOL block regions and CUDA kernels, imported on the first supported video decode."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pack(X, C, S, Q, K, V, EPS: tl.constexpr, HEADS: tl.constexpr):
    # Four heads per program. Only channels 0 through 47 rotate in split-half pairs.
    row = tl.program_id(0)
    head = tl.program_id(1) * 4 + tl.arange(0, 4)[:, None]
    j = tl.arange(0, 64)[None, :]
    src = (row * HEADS + head) * 192
    dst = (row * HEADS + head) * 64 + j
    phase = row * 24 + j % 24
    c = tl.load(C + phase)
    s = tl.load(S + phase)
    other = tl.where(j < 24, j + 24, j - 24)
    for i in tl.static_range(2):
        x = tl.load(X + src + 64*i + j).to(tl.float32)
        y = tl.load(X + src + 64*i + other).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + EPS)[:, None]
        a, b = x * inv, y * inv
        z = tl.where(j < 48, a*c + tl.where(j < 24, -b, b)*s, a)
        if i == 0:
            tl.store(Q + dst, z)
        else:
            tl.store(K + dst, z)
    tl.store(V + dst, tl.load(X + src + 128 + j))


@triton.jit
def _color(Y, OUT, H, W, TOTAL):
    # Each program emits a single 16 by 16 patch in RGB frame order.
    n = tl.program_id(0)
    patch = n % (H * W)
    frame = n // (H * W * 3)
    channel = (n // (H * W)) % 3
    pixel = tl.arange(0, 256)
    # The first three frames of every five-latent block are padding.
    src = (((frame + 3) // 4 * H * W + patch) * 3 + channel) * 1024
    v = tl.load(Y + src + ((frame + 3) % 4)*256 + pixel).to(tl.float32)
    mean = tl.where(channel == 0, 0.485, tl.where(channel == 1, 0.456, 0.406))
    std = tl.where(channel == 0, 0.229, tl.where(channel == 1, 0.224, 0.225))
    y = patch // W * 16 + pixel // 16
    x = patch % W * 16 + pixel % 16
    tl.store(OUT + ((channel * TOTAL + frame) * (H * 16) + y) * (W * 16) + x, v * std + mean)


def _project(x, norm, w, bias):
    return F.linear(F.rms_norm(x, (2048,), norm, 1e-5).to(w.dtype), w, bias)


def _tail(x, attn, ow, ob, scale1, norm, w1, b1, w2, b2, scale2):
    h = x + F.linear(attn, ow, ob).float() * scale1
    g, v = _project(h, norm, w1, b1).chunk(2, -1)
    return h + F.linear(F.silu(g)*v, w2, b2).float() * scale2


# Compile tensor operations only. No model, CUDA graph or clip-sized buffer is cached.
project = torch.compile(_project, fullgraph=True, dynamic=True)
tail = torch.compile(_tail, fullgraph=True, dynamic=True)


def pack(t, cos, sin, q, k, v):
    try:
        _pack[(t.shape[0], 8)](t, cos, sin, q, k, v, 1e-5, 32, num_warps=2)
    except triton.TritonError as exc:
        raise RuntimeError("Could not run the SOL QKV kernel") from exc


def write_rgb(y, output, start, length, height, width):
    # The destination is a temporal slice of a contiguous NCTHW video.
    try:
        _color[(length * height * width * 3,)](
            y, output[0, :, start:], height, width, output.shape[2], num_warps=2)
    except triton.TritonError as exc:
        raise RuntimeError("Could not run the SOL RGB kernel") from exc
