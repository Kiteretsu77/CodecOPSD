"""Our own copy of ComfyUI's reference encode for MiniMax H3: the H3 video VAE encoder and the TAEH3 encoder.

Copied from ComfyUI v0.47.0 (release tag v0.47.0, comfyui_version.py "0.47.0"; the copy we read has no git metadata,
so no commit hash) and reduced to the encode path of the two VAEs the Ref2VA graph uses:
  comfy/sd.py                  VAE.encode (crop, layout, memory estimate, load, batch loop, output device and dtype)
                               and the memory estimates of the H3 video VAE and TAEH3 branches of VAE.__init__
  comfy/ldm/minimax/vae.py     MiniMaxH3VideoVAE.encode / encode_temporal / tiled_encode / split_tiles / blend /
                               _normalize_pixels / _encode_moments, EncoderFCN3D, ResnetBlock3D, ResnetShortcut3D,
                               Downsample3D, CausalConv3d, TemporalIsolatedGroupNorm, the comfy_kitchen fused helpers
  comfy/taesd/taehv.py         TAEHV.encode (MiniMax H3 path), apply_model_with_memblocks (encode), MemBlock, TPool
ComfyUI is GPL-3.0 (https://github.com/comfyanonymous/ComfyUI/blob/master/LICENSE).

Weights are not ours: the code runs on the loaded modules of the stock VAE object (Load VAE): its Conv3d / Conv2d /
GroupNorm layers (they cast their weights to the compute device and dtype on use) and its latent statistics. Any other
VAE falls back to the stock `vae.encode` (logged once).
"""

import logging
import math

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.ops

try:  # ComfyUI's kernel package (a ComfyUI requirement); the stock VAE runs its fused kernels when present
    import comfy.quant_ops as _quant_ops
except ImportError:  # pragma: no cover
    _quant_ops = None

_FALLBACK_LOGGED = set()


def kind(vae):
    """"h3" (MiniMax H3 video VAE), "taeh3" (tiny H3 VAE) or None (any other VAE: stock encode)."""
    fsm = getattr(vae, "first_stage_model", None)
    name = type(fsm).__name__
    if name == "MiniMaxH3VideoVAE" and hasattr(fsm, "encoder") and hasattr(fsm, "quant_conv"):
        return "h3"
    if name == "TAEHV" and getattr(fsm, "latent_channels", None) == 24 and hasattr(fsm, "encoder"):
        return "taeh3"
    return None


def encode(vae, pixel_samples):
    """`vae.encode(pixel_samples)` for the H3 video VAE and TAEH3 ([T, H, W, 3] in [0, 1] -> latent [1, 24, t, h, w])."""
    k = kind(vae)
    if k is None:
        name = type(getattr(vae, "first_stage_model", None)).__name__
        if name not in _FALLBACK_LOGGED:
            _FALLBACK_LOGGED.add(name)
            logging.info(f"CodecOPSD: VAE {name} is not the MiniMax H3 video VAE or TAEH3, using ComfyUI's own encode")
        return vae.encode(pixel_samples)
    vae.throw_exception_if_invalid()
    original = pixel_samples
    pixel_samples = _crop_pixels(vae, pixel_samples)
    pixel_samples = pixel_samples.movedim(-1, 1)
    if pixel_samples.ndim < 5:  # latent_dim 3, a video VAE: [T, C, H, W] -> [1, C, T, H, W]
        pixel_samples = pixel_samples.movedim(1, 0).unsqueeze(0)
    fsm = vae.first_stage_model
    out_dtype = mm.intermediate_dtype()
    try:
        with mm.cuda_device_context(vae.device):
            memory_used = _memory_used_encode(k, fsm, pixel_samples.shape, vae.vae_dtype)
            mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
            free_memory = vae.patcher.get_free_memory(vae.device)
            batch_number = max(1, int(free_memory / max(1, memory_used)))
            samples = None
            for x in range(0, pixel_samples.shape[0], batch_number):
                chunk = pixel_samples[x:x + batch_number]
                if k == "h3":  # process_input: [0, 1] -> [-1, 1]; chunked io: clips move to the GPU as they encode
                    out = h3_encode(fsm, (chunk * 2.0 - 1.0).to(vae.vae_dtype), device=vae.device)
                else:  # TAEH3 takes [0, 1]
                    out = taeh3_encode(fsm, chunk.to(vae.vae_dtype).to(vae.device))
                out = out.to(vae.output_device).to(dtype=out_dtype)
                if samples is None:
                    samples = torch.empty((pixel_samples.shape[0],) + tuple(out.shape[1:]), device=vae.output_device,
                                          dtype=out_dtype)
                samples[x:x + batch_number] = out
    except Exception as e:
        mm.raise_non_oom(e)
        # out of memory: ComfyUI's own encode (it retries tiled)
        logging.warning("CodecOPSD: out of memory in the reference VAE encode, retrying with ComfyUI's own encode")
        samples = None
        mm.soft_empty_cache()
        return vae.encode(original)
    return samples


def _crop_pixels(vae, pixels):
    # VAE.vae_encode_crop_pixels (crop_input on for both VAEs, 16x spatial ratio, 3 channels)
    if vae.crop_input:
        ratio = 16
        dims = pixels.shape[1:-1]
        for d in range(len(dims)):
            x = (dims[d] // ratio) * ratio
            x_offset = (dims[d] % ratio) // 2
            if x != dims[d]:
                pixels = pixels.narrow(d + 1, x_offset, x)
    if pixels.shape[-1] > 3:
        pixels = pixels[..., :3]
    return pixels


def _memory_used_encode(k, fsm, shape, dtype):
    size = mm.dtype_size(dtype)
    if k == "taeh3":
        return 400 * ((shape[-3] + 16) // 17) * shape[-2] * shape[-1] * size
    frames, height, width = shape[2], shape[3], shape[4]
    fixed = 110_000_000 if frames == 1 else 1_300_000_000
    elements_per_pixel = 7 if frames == 1 else 9.5
    frames = min(frames, fsm.clip_length)  # only one clip of the input video is ever resident on the GPU
    return (elements_per_pixel * frames * height * width + fixed) * size * 1.03


# ----------------------------------------------------------------------------------------------------------------
# MiniMax H3 video VAE encoder (comfy/ldm/minimax/vae.py)


def h3_encode(fsm, x, device=None):
    """MiniMaxH3VideoVAE.encode: [B, 3, T, H, W] in [-1, 1] -> normalized latents [B, 24, T_lat, H/16, W/16]."""
    if x.ndim == 4:
        x = x.unsqueeze(2)
    if device is None:
        device = x.device
    if x.shape[2] == 1:
        moments = _adaptive_encode(fsm, _normalize_pixels(fsm, x.to(device)))[:, :, -1:, :, :]
    else:
        moments = _encode_temporal(fsm, x, device)
    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(mean)
    return (mean - latents_mean) / latents_std


def _normalize_pixels(fsm, x):
    return x.add(1.0).mul_(0.5).sub_(fsm.pixel_mean.to(x)).div_(fsm.pixel_std.to(x))


def _encode_temporal(fsm, x, device):
    # x may live on the CPU, clips of clip_length frames move to the device as they encode
    z_list = []
    n = fsm.clip_length
    for i in range(math.ceil(x.shape[2] / n)):
        clip_x = x[:, :, i * n:(i + 1) * n, :, :].to(device)
        if clip_x.shape[2] < n:
            pad_frames = clip_x[:, :, -1:].repeat(1, 1, n - clip_x.shape[2], 1, 1)
            clip_x = torch.cat([clip_x, pad_frames], dim=2)
        z_list.append(_adaptive_encode(fsm, _normalize_pixels(fsm, clip_x)))
    z = torch.cat(z_list, dim=2)
    if fsm.token_drop > 0:
        z = z[:, :, :-fsm.token_drop]
    return z


def _adaptive_encode(fsm, x):
    if fsm.tiling:
        return _tiled_encode(fsm, x)
    return _encode_moments(fsm, x)


def _encode_moments(fsm, x):
    return fsm.quant_conv(_encoder(fsm.encoder, x))


def _split_tiles(fsm, input_len):
    tile_size = fsm.tile_size
    if tile_size >= input_len:
        return [0], [input_len], []
    n = math.ceil(input_len / tile_size)
    while True:
        overlaps = [fsm.tile_overlap_min] * (n - 1)
        remaining = tile_size * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    for i in range(remaining // fsm.vae_ratio):
        overlaps[i % (n - 1)] += fsm.vae_ratio
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n, overlaps


def _blend(a, b, blend_extent, dim):
    blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
    positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
    weight_a = 1 - positions / blend_extent
    weight_b = positions / blend_extent
    shape = [1] * a.ndim
    shape[dim] = blend_extent
    weight_a = weight_a.view(shape)
    weight_b = weight_b.view(shape)
    slice_a = [slice(None)] * a.ndim
    slice_a[dim] = slice(-blend_extent, None)
    slice_b = [slice(None)] * b.ndim
    slice_b[dim] = slice(0, blend_extent)
    blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
    if blend_extent < b.shape[dim]:
        rest = [slice(None)] * b.ndim
        rest[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(rest)]], dim=dim)
    return blended


def _tiled_encode(fsm, x):
    height, width = x.shape[-2], x.shape[-1]
    y_idx, y_len, y_overlap = _split_tiles(fsm, height)
    x_idx, x_len, x_overlap = _split_tiles(fsm, width)
    rows = []
    for i_pos, i_len in zip(y_idx, y_len):
        rows.append([_encode_moments(fsm, x[..., i_pos:i_pos + i_len, j_pos:j_pos + j_len])
                     for j_pos, j_len in zip(x_idx, x_len)])
    latent_y_overlap = [o // fsm.vae_ratio for o in y_overlap]
    latent_x_overlap = [o // fsm.vae_ratio for o in x_overlap]
    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(rows[i - 1][j], tile, latent_y_overlap[i - 1], dim=-2)
            if j > 0:
                tile = _blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., :-latent_y_overlap[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, :-latent_x_overlap[j]]
            result_row.append(tile)
        result_rows.append(torch.cat(result_row, dim=-1))
    return torch.cat(result_rows, dim=-2)


def _encoder(enc, x):
    # EncoderFCN3D.forward
    h = _causal_conv(enc.conv_in, x)
    for level in enc.down:
        for block in level.block:
            h = _resnet(block, h)
        if hasattr(level, "downsample"):
            ds = level.downsample
            h = _causal_conv(ds.conv, h, spatial_pad=(0, 1, 0, 1)) if ds.space_stride == 2 else _causal_conv(ds.conv, h)
    return _causal_conv(enc.conv_out, h, pre_norm=enc.norm_out)


def _resnet(block, x):
    if not hasattr(block, "conv1"):  # ResnetShortcut3D (LightVAE Lite encoders): the shortcut only
        sc = block.nin_shortcut
        return _causal_conv(sc, x) if hasattr(sc, "causal_padding") else sc(x)
    h = _causal_conv(block.conv1, x, pre_norm=block.norm1)
    if block.in_channels != block.out_channels:
        x = _causal_conv(block.nin_shortcut, x)
    return _causal_conv(block.conv2, h, pre_norm=block.norm2, residual=x)


def _leaf(m):
    """The forward of the stock layer class under a ComfyUI subclass (ops.Conv3d under CausalConv3d, ops.GroupNorm
    under TemporalIsolatedGroupNorm): the cast-aware convolution / norm itself."""
    return super(type(m), m).forward


def _group_norm(norm, x):
    # TemporalIsolatedGroupNorm.forward: statistics per frame (time merged into batch)
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w)
        x = _leaf(norm)(x)
        return x.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
    return _leaf(norm)(x)


def _ck():
    return getattr(_quant_ops, "ck", None) if _quant_ops is not None else None


def _kitchen_ndhwc(x):
    # NDHWC when the kitchen pad kernel can feed it and the conv consumes it natively (cuDNN; not MIOpen)
    ck = _ck()
    return (ck is not None and hasattr(ck, "group_norm_silu_pad3d") and torch.version.hip is None
            and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16))


def _fused_norm_pad(x, norm, spatial_pad, front):
    # per-frame GroupNorm + SiLU + padding in one kitchen pass, NDHWC out
    if not _kitchen_ndhwc(x) or x.shape[1] % 8:
        return None
    ck = _ck()
    if norm is None:
        return ck.group_norm_silu_pad3d(x, None, None, 1, 0.0, (*spatial_pad, front), silu=False)
    weight, bias, offload_stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
    try:
        return ck.group_norm_silu_pad3d(x, weight, bias, norm.num_groups, norm.eps, (*spatial_pad, front), silu=True)
    finally:
        comfy.ops.uncast_bias_weight(norm, weight, bias, offload_stream)


def _fp16_accum_wanted(x):
    # comfy.ops._fp16_linear_wanted: the user opted into fp16 accumulation and the activation is fp16 on CUDA
    return (getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            and x.dtype == torch.float16 and x.is_cuda)


def _fp16_accum_conv(conv, x, weight, bias, residual):
    ck = _ck()
    if not hasattr(ck, "fp16_conv3d") or not _fp16_accum_wanted(x):
        return None
    return ck.fp16_conv3d(x, weight, bias, residual, conv.stride)


def _causal_conv(conv, x, pre_norm=None, spatial_pad=None, residual=None):
    # CausalConv3d.forward: reflect spatial padding, causal (zeros, front-only) temporal padding; pre_norm,
    # spatial_pad and residual fold into the kitchen pad pass and conv epilogue
    pad_t, pad_h, pad_w = conv.causal_padding
    if spatial_pad is None:
        spatial_pad = (pad_w, pad_w, pad_h, pad_h)
    front = 0 if x.shape[2] == 1 else pad_t * 2

    ndhwc = _kitchen_ndhwc(x)
    if ndhwc and conv.weight.is_cuda and not conv.weight.is_contiguous(memory_format=torch.channels_last_3d):
        conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last_3d)

    if pre_norm is not None or front or any(spatial_pad):  # the 1x1 shortcut has nothing to fold
        fused = _fused_norm_pad(x, pre_norm, spatial_pad, front)
        if fused is not None:
            x = fused
        else:
            if pre_norm is not None:
                x = F.silu(_group_norm(pre_norm, x), inplace=True)
            if any(spatial_pad):
                x = F.pad(x, (*spatial_pad, 0, 0), mode="reflect")
            if front:
                x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")

    if x.shape[2] == 1 and pad_t:
        # single frame: the causal front padding is all zeros, so the temporal taps are truncated instead
        out = _leaf(conv)(x, autopad="causal_zero")
    elif ndhwc:
        weight, bias, offload_stream = comfy.ops.cast_bias_weight(conv, x, offloadable=True)
        try:
            weight_cl = weight.contiguous(memory_format=torch.channels_last_3d)
            out = _fp16_accum_conv(conv, x, weight_cl, bias, residual)
            if out is not None:
                return out
            out = F.conv3d(x, weight_cl, bias, conv.stride)
        finally:
            comfy.ops.uncast_bias_weight(conv, weight, bias, offload_stream)
    else:
        out = _leaf(conv)(x)
    if residual is not None:
        out += residual
    return out


# ----------------------------------------------------------------------------------------------------------------
# TAEH3 encoder (comfy/taesd/taehv.py)


def taeh3_encode(fsm, x):
    """TAEHV.encode, MiniMax H3 path: [B, 3, T, H, W] in [0, 1] -> latents [B, 24, t, h, w]."""
    x = x.movedim(2, 1)  # [B, C, T, H, W] -> [B, T, C, H, W]
    single_frame = x.shape[1] == 1
    batch = x.shape[0]
    x = torch.cat([x, x[:, -1:].expand(-1, -x.shape[1] % 17, -1, -1, -1)], dim=1)
    x = F.pad(x.reshape(batch, -1, 17, *x.shape[2:]), (0, 0, 0, 0, 0, 0, 3, 0))
    if fsm.parallel:
        x = _memblocks(fsm.encoder, x.flatten(0, 1), True, fsm.patch_size)
        x = x.reshape(batch, -1, *x.shape[2:])
    else:
        x = torch.cat([_memblocks(fsm.encoder, chunk, False, fsm.patch_size) for chunk in x.unbind(1)], dim=1)
    x = x[:, :1] if single_frame else x[:, :-3]
    return getattr(fsm, "process_out", lambda v: v)(x.movedim(2, 1))


def _memblock(b, x, past):
    # MemBlock.forward: act(conv(cat(x, past)) + skip(x))
    return b.act(b.conv(torch.cat([x, past], 1)) + b.skip(x))


def _tpool(b, x):
    _nt, c, h, w = x.shape
    return b.conv(x.reshape(-1, b.stride * c, h, w))


def _memblocks(model, x, parallel, patch_size):
    """apply_model_with_memblocks, encode direction (no progress bar)."""
    kinds = [type(b).__name__ for b in model]
    B, T, C, H, W = x.shape
    if parallel:
        x = x.reshape(B * T, C, H, W)
        if patch_size > 1:
            x = F.pixel_unshuffle(x, patch_size)
        for b, kb in zip(model, kinds):
            if kb == "MemBlock":
                BT, C, H, W = x.shape
                T = BT // B
                _x = x.reshape(B, T, C, H, W)
                mem = F.pad(_x, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :T].reshape(x.shape)
                x = _memblock(b, x, mem)
            elif kb == "TPool":
                x = _tpool(b, x)
            else:
                x = b(x)
        return x.view(B, x.shape[0] // B, *x.shape[1:])
    out = []
    work_queue = [(xt.squeeze(1), 0) for xt in x.chunk(T, dim=1)][::-1]  # a stack: pop() takes the front item
    mem = [None] * len(model)
    while work_queue:
        xt, i = work_queue.pop()
        if i == 0 and patch_size > 1:
            xt = F.pixel_unshuffle(xt, patch_size)
        if i == len(model):
            out.append(xt)
            del xt
            continue
        b, kb = model[i], kinds[i]
        if kb == "MemBlock":
            if mem[i] is None:
                xt_new = _memblock(b, xt, xt * 0)
            else:
                xt_new = _memblock(b, xt, mem[i])
            mem[i] = xt.detach().clone()
            del xt
            work_queue.append((xt_new, i + 1))
        elif kb == "TPool":
            if mem[i] is None:
                mem[i] = []
            mem[i].append(xt.detach().clone())
            if len(mem[i]) == b.stride:
                B, C, H, W = xt.shape
                xt = _tpool(b, torch.cat(mem[i], 1).view(B * b.stride, C, H, W))
                mem[i] = []
                work_queue.append((xt, i + 1))
        else:
            work_queue.append((b(xt), i + 1))
    return torch.stack(out, 1)
