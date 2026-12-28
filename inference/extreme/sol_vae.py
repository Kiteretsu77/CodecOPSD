"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The extreme path's video decoder: NVIDIA's Sol-H3-VAE decoder instead of the released MiniMax-H3 VAE decoder
(dits.py `vae_parts`; `--vae-decoder released` brings the released one back). The standard path never
imports this file.

Sol-H3-VAE (NVIDIA, huggingface.co/Efficient-Large-Model/Sol-H3-VAE; weights under the MiniMax-H3 community license)
is the released 36-block H3 ViT decoder cut to 24 blocks and distilled to decode a whole clip in one pass with local
attention. Read here from Comfy-Org's fp16 copy (`SOL_REPO`, `SOL_FILE`, pinned `SOL_REVISION`; the same decoder cast
to fp16), downloaded on first use into models/Sol-H3-VAE/ (`weights`); a base-model file like the release's own. The
decoder below uses PyTorch SDPA and fp16 linears, with optional CUDA kernels in sol_kernels.py for RGB output.
The eager implementation was checked against NVIDIA's reference engine (mean |diff| 0.22 / 255 on one clip):
  * every latent voxel is one token; 16 x 16-token spatial windows over 5-latent temporal windows; odd layers shift the
    windows by half a spatial window and by 2 latents in time (clipped at the borders, not cyclic);
  * each native 5-latent block (one 17-frame encoder clip) has 5 global rows (4 learned register tokens + 1 zero
    token); they attend to their whole block, and every window sees the global rows of the blocks it touches;
  * rope ids are window-local, global rows have id 0 (no rotation);
  * the first latent of every block keeps the last of its 4 frames (3 frames trimmed per block).
Numerics: residual stream, norms, q / k norms and rope in fp32; linears and attention (PyTorch SDPA) in fp16.

With TAEH3 encoding the references (taeh3.py `use_taeh3_encoder`) the released VAE is not loaded at all:
`SolVAE` takes its place in the pipeline (the release's VAE config, TAEH3 as the encoder, this decoder). Its weights
are views of a read-only file mapping (`codecopsd.offload.map_safetensors`: no copy at load), which the pinned plans
page-lock in place.

1,618M parameters (3.2 GB fp16; the released VAE: 2,424M in the decoder); up to 6 GiB of decode activations at
768p x 124 frames (no tiles, they grow with the frames); about 3x faster than the released decoder, not bit-identical
to it.
"""

import logging
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

SOL_REPO = "Comfy-Org/MiniMax-H3"
SOL_FILE = "vae/minimax_h3_sol_vae_fp16.safetensors"  # 3.6 GB (also holds the H3 encoder, not read)
SOL_REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
ROW_CHUNK = 16384  # rows per chunk of the norm / linear / FFN passes (bounds the FFN intermediate)


def weights(download=True):
    """models/Sol-H3-VAE/vae/minimax_h3_sol_vae_fp16.safetensors (3.6 GB), downloaded from the Hub at the pinned
    revision on first use; with `download` False only a file already there."""
    from codecopsd.download import model_dir

    folder = model_dir("Sol-H3-VAE")
    path = folder / SOL_FILE
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"no Sol-H3-VAE decoder at {path}: run without --no-download, or with "
                                    "--vae-decoder released")
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(SOL_REPO, SOL_FILE, revision=SOL_REVISION, local_dir=folder)
    return str(path)


class SolBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, ffn_mult=4, eps=1e-5):
        super().__init__()
        self.heads, self.dim_head, self.eps = heads, dim_head, eps
        self.norm1 = nn.Parameter(torch.ones(dim))
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.Parameter(torch.ones(dim))
        self.w1 = nn.Linear(dim, 2 * ffn_mult * dim)
        self.w2 = nn.Linear(ffn_mult * dim, dim)
        self.scale2 = nn.Parameter(torch.zeros(dim))


class SolH3Decoder(nn.Module):
    """De-normalized latents [1, 24, T, h, w] -> raw output [1, 3, F, 16h, 16w] (ImageNet-normalized pixels, float32), F
    as the released decoder gives (17 frames per 5 latents, plus 5 for the first 2)."""

    def __init__(self, in_channels=24, out_channels=3, patch_size=16, patch_size_t=4, num_layers=24, heads=32,
                 dim_head=64, num_register_tokens=4, ffn_mult=4, rope_theta=100.0, rope_dim_ratio=0.75, eps=1e-5,
                 window=16, block=5, time_shift=2, frames_to_trim=3):
        super().__init__()
        dim = heads * dim_head
        self.dim, self.heads, self.dim_head, self.eps = dim, heads, dim_head, eps
        self.patch_size, self.patch_size_t, self.out_channels = patch_size, patch_size_t, out_channels
        self.window, self.block, self.time_shift, self.frames_to_trim = window, block, time_shift, frames_to_trim
        self.num_global = num_register_tokens + 1
        self.rope_theta = rope_theta
        self.post_quant_conv = nn.Linear(in_channels, in_channels)  # the checkpoint's 1x1x1 Conv3d
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.zeros(num_register_tokens, dim))
        self.blocks = nn.ModuleList([SolBlock(dim, heads, dim_head, ffn_mult, eps) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, eps=eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)
        rot = int(dim_head * rope_dim_ratio)  # 48 rotated channels per head: 3 axes x 8 frequencies x 2
        self.rot_half = rot // 2
        self.register_buffer("inv_freq", self._inv_freq(), persistent=False)
        self._geo = {}

    def _inv_freq(self):
        return 1.0 / self.rope_theta ** torch.arange(0, 1, 6 / (2 * self.rot_half), dtype=torch.float32)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_file(cls, path, dtype=torch.float16):
        """The decoder of a Sol-H3-VAE checkpoint, its linears in `dtype` (the checkpoint's own: fp16), built on the
        meta device and filled with the file's tensors as views of a read-only file mapping (no copy, no float32 init;
        never written); norms, residual scales and the rope frequencies in fp32 (small)."""
        from codecopsd.offload import map_safetensors

        with torch.device("meta"):
            dec = cls()
        own = {}
        for k, v in map_safetensors(path).items():  # views of one read-only mapping (the H3 encoder's are not read)
            if k.startswith("post_quant_conv."):
                own[k] = v.flatten(1) if k.endswith("weight") else v
            elif k == "decoder.register_tokens":
                own["register_tokens"] = v[0]
            elif k.startswith("decoder."):
                own[k[len("decoder."):].replace(".attn.to_qkv", ".to_qkv").replace(".attn.to_out", ".to_out")
                    .replace(".ff.w1", ".w1").replace(".ff.w2", ".w2").replace(".norm1.weight", ".norm1")
                    .replace(".norm2.weight", ".norm2")] = v
        dec.load_state_dict(own, strict=True, assign=True)
        for name, p in list(dec.named_parameters()):
            parent, _, leaf = name.rpartition(".")
            keep32 = leaf in ("norm1", "norm2", "scale1", "scale2") or name.startswith("norm_out.")
            want = torch.float32 if keep32 else dtype
            if p.dtype != want:
                setattr(dec.get_submodule(parent) if parent else dec, leaf,
                        nn.Parameter(p.detach().to(want), requires_grad=False))
        dec.inv_freq = dec._inv_freq()  # the buffer was made on the meta device
        return dec.eval().requires_grad_(False)

    # ------------------------------------------------------------------ geometry
    def _spans(self, n, shift, size):  # [lo, hi) windows along one axis, shifted by `shift`, clipped to [0, n)
        out = []
        for i in range(-(-(n + shift) // size)):
            lo, hi = max(i * size - shift, 0), min((i + 1) * size - shift, n)
            if hi > lo:
                out.append((lo, hi))
        return out

    def geometry(self, T, H, W, device):
        """Index tables of one clip shape (rope angles, window rows, global rows), kept for the last two shapes."""
        key = (T, H, W, str(device))
        if key in self._geo:
            return self._geo[key]
        if len(self._geo) >= 2:
            self._geo.pop(next(iter(self._geo)))
        tb, ws, S, HW = self.block, self.window, self.num_global, H * W
        N = T * HW
        nb = -(-T // tb)
        tok = torch.arange(N).view(T, H, W)
        glob = N + torch.arange(nb * S).view(nb, S)  # global rows after the token rows
        geo = {"N": N, "nb": nb, "rows": N + nb * S, "parity": []}
        inv_freq = self.inv_freq.float().cpu()
        for s, st in ((0, 0), (ws // 2, self.time_shift)):
            # window-local rope ids in [-1, 1]; global rows keep 0 (cos 1, sin 0)
            axes = [((torch.arange(n) + o) % m + 0.5) / m * 2 - 1 for n, o, m in ((T, st, tb), (H, s, ws), (W, s, ws))]
            ids = torch.zeros(N + nb * S, 3)
            ids[:N] = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            ang = (2 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).flatten(1)  # [rows, 24]
            groups = {}  # (len q, len k) -> list of (q rows, k rows): windows batched by shape over the whole clip
            for t_lo, t_hi in self._spans(T, st, tb):
                blocks = sorted({t_lo // tb, (t_hi - 1) // tb})
                gk = glob[blocks].reshape(-1)
                for y_lo, y_hi in self._spans(H, s, ws):
                    for x_lo, x_hi in self._spans(W, s, ws):
                        qi = tok[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                        groups.setdefault((len(qi), len(qi) + len(gk)), []).append((qi, torch.cat([qi, gk])))
            win = [(torch.stack([q for q, _ in g]).to(device), torch.stack([k for _, k in g]).to(device))
                   for g in groups.values()]
            geo["parity"].append({"cos": ang.cos()[:, None, :].to(device), "sin": ang.sin()[:, None, :].to(device),
                                  "windows": win})
        gl = {}  # global rows attend to their whole block (tokens + its own global rows)
        for b in range(nb):
            t_lo, t_hi = b * tb, min(b * tb + tb, T)
            k = torch.cat([tok[t_lo:t_hi].reshape(-1), glob[b]])
            gl.setdefault(len(k), []).append((glob[b], k))
        geo["global"] = [(torch.stack([q for q, _ in g]).to(device), torch.stack([k for _, k in g]).to(device))
                         for g in gl.values()]
        self._geo[key] = geo
        return geo

    # ------------------------------------------------------------------ math
    def _attend(self, q, k, v):  # [n, L, heads, dh] -> [n, Lq, heads * dh]
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return torch.nan_to_num(o.transpose(1, 2).flatten(2))

    def _qk(self, t, cos, sin):  # per-head RMSNorm (no weight) + split-half rope of the first 48 channels, fp32
        t = t.float()
        t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + self.eps)
        h = self.rot_half
        a, b = t[..., :h], t[..., h:2 * h]
        return torch.cat([a * cos - b * sin, a * sin + b * cos, t[..., 2 * h:]], -1)

    def _rms(self, x, w):
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)

    @torch.no_grad()
    def forward(self, z, *, rgb=False):
        # Keep the ordinary raw-pixel contract and all existing module/offload hooks.
        if not rgb:
            return self._decode(z)
        if (z.is_cuda and z.shape[0] == 1 and z.shape[2] > 1 and self.dim == 2048
                and self.heads == 32 and self.dim_head == 64 and self.rot_half == 24
                and self.patch_size == 16 and self.patch_size_t == 4 and self.out_channels == 3
                and self.frames_to_trim == 3 and self.eps == 1e-5
                and self.x_embedder.weight.dtype == torch.float16
                and torch.version.hip is None and hasattr(torch, "compile")
                and not getattr(self, "_fast_disabled", False) and os.getenv("CODECOPSD_SOL_FAST", "1") != "0"):
            try:
                from . import sol_kernels
                with torch.cuda.device(z.device):
                    return self._decode(z, sol_kernels)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, RuntimeError, AttributeError, OSError, TypeError) as exc:
                self._fast_disabled = True
                logging.warning("SOL fast path unavailable, using eager decode: %s", exc)
        raw = self._decode(z)
        return (raw * raw.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
                + raw.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1))

    def _decode(self, z, fast=None):
        if z.shape[0] != 1:
            return torch.cat([self(z[i:i + 1]) for i in range(z.shape[0])])
        still = z.shape[2] == 1
        if still:  # a lone latent: decode a block of copies and keep its first frame
            z = z.repeat(1, 1, self.block, 1, 1)
        _, C, T, H, W = z.shape
        dt = self.x_embedder.weight.dtype
        dev = z.device
        heads, dh, D = self.heads, self.dim_head, self.dim
        geo = self.geometry(T, H, W, dev)
        N, R = geo["N"], geo["rows"]
        zt = z[0].permute(1, 2, 3, 0).reshape(-1, C).to(dt)
        x = torch.empty(R, D, dtype=torch.float32, device=dev)
        x[:N] = self.x_embedder(self.post_quant_conv(zt)).float()
        x[N:] = torch.cat([self.register_tokens.float(), x.new_zeros(1, D)]).repeat(geo["nb"], 1)
        q = torch.empty(R, heads, dh, dtype=dt, device=dev)
        k, v = torch.empty_like(q), torch.empty_like(q)
        attn = torch.empty(R, D, dtype=dt, device=dev)
        for li, blk in enumerate(self.blocks):
            par = geo["parity"][li % 2]
            for c in range(0, R, ROW_CHUNK):
                sl = slice(c, c + ROW_CHUNK)
                cos, sin = par["cos"][sl], par["sin"][sl]
                if fast is not None:
                    qkv = fast.project(x[sl], blk.norm1, blk.to_qkv.weight, blk.to_qkv.bias)
                    fast.pack(qkv, cos, sin, q[sl], k[sl], v[sl])
                else:
                    qkv = blk.to_qkv(self._rms(x[sl], blk.norm1).to(dt)).view(-1, heads, 3, dh)
                    q[sl] = self._qk(qkv[:, :, 0], cos, sin).to(dt)
                    k[sl] = self._qk(qkv[:, :, 1], cos, sin).to(dt)
                    v[sl] = qkv[:, :, 2]
                del qkv
            for qi, ki in par["windows"] + geo["global"]:
                attn[qi.reshape(-1)] = self._attend(q[qi], k[ki], v[ki]).reshape(-1, D)
            for c in range(0, R, ROW_CHUNK):
                sl = slice(c, c + ROW_CHUNK)
                if fast is not None:
                    x[sl] = fast.tail(x[sl], attn[sl], blk.to_out.weight, blk.to_out.bias, blk.scale1,
                                      blk.norm2, blk.w1.weight, blk.w1.bias, blk.w2.weight, blk.w2.bias, blk.scale2)
                    continue
                xc = x[sl]
                xc += blk.to_out(attn[sl]).float() * blk.scale1
                gate, val = blk.w1(self._rms(xc, blk.norm2).to(dt)).chunk(2, -1)
                xc += blk.w2(F.silu(gate) * val).float() * blk.scale2
                del gate, val
        del q, k, v, attn
        p, pt, tb = self.patch_size, self.patch_size_t, self.block
        outs = []
        if fast is not None:
            frames = T * pt - self.frames_to_trim * geo["nb"]
            output = x.new_empty(1, self.out_channels, frames, H * p, W * p)
        for b in range(geo["nb"]):
            t_lo, t_hi = b * tb, min(b * tb + tb, T)
            h = self.norm_out(x[t_lo * H * W:t_hi * H * W]).to(dt)
            if fast is not None:
                fast.write_rgb(self.proj_out(h), output, b * (tb * pt - self.frames_to_trim),
                               (t_hi - t_lo) * pt - self.frames_to_trim, H, W)
                continue
            y = self.proj_out(h).float().view(1, t_hi - t_lo, H, W, self.out_channels, pt, p, p)
            y = y.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, self.out_channels, (t_hi - t_lo) * pt, H * p, W * p)
            outs.append(y[:, :, self.frames_to_trim:])
        del x
        if fast is not None:
            return output
        out = torch.cat(outs, 2)
        return out[:, :, :1] if still else out


class SolVAE(nn.Module):
    """In the place of the released VAE (`AutoencoderKLMiniMaxH3`) in the extreme path's pipeline, without its weights:
    the release's VAE config (latent mean / std), the Sol decoder as `decoder` (`decode` takes and returns what the
    released VAE's does) and, once TAEH3 is set up (`taeh3.use_taeh3_encoder`), TAEH3 as `encoder` / `encode`. One
    decoder call per clip (no tiles), which the page's progress bar counts (`pipelines.count_work`). `quant_conv` and
    `post_quant_conv` hold no weights (the decoder has its own), so the pinned offload moves this VAE in the same two
    parts as the released one: the encoder for the references, the decoder for the decode."""

    spatial_compression_ratio = 16

    def __init__(self, config, path):
        from diffusers.configuration_utils import FrozenDict

        super().__init__()
        t = time.perf_counter()
        self.config = FrozenDict(config)
        self.decoder = SolH3Decoder.from_file(path)
        self.encoder = nn.Identity()  # TAEH3's encoder replaces it (`taeh3.use_taeh3_encoder`)
        self.quant_conv, self.post_quant_conv = nn.Identity(), nn.Identity()
        self.load_s = time.perf_counter() - t

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return self.decoder.x_embedder.weight.dtype

    def encode(self, x, return_dict=True):
        raise RuntimeError("the Sol VAE stand-in encodes with TAEH3 only (`taeh3.use_taeh3_encoder`)")

    def decode_rgb(self, z):
        """Return float32 NCTHW pixels before clipping."""
        # Go through decode so the app can count expected calls before its module hook fires.
        return self.decode(z, return_dict=False, rgb=True)[0]

    def decode(self, z, return_dict=True, *, rgb=False):
        from diffusers.models.autoencoders.vae import DecoderOutput

        video = self.decoder(z, rgb=True) if rgb else self.decoder(z)
        return DecoderOutput(sample=video) if return_dict else (video,)


def released_vae_stand_in(path):
    """A stand-in for `AutoencoderKLMiniMaxH3` while the extreme path builds its pipeline: its `from_pretrained` gives
    a `SolVAE` (the release's config, the Sol decoder from `path`) instead of reading the released VAE's weights."""

    class Released:
        @staticmethod
        def from_pretrained(folder, subfolder="vae", **kwargs):
            from diffusers import AutoencoderKLMiniMaxH3

            return SolVAE(AutoencoderKLMiniMaxH3.load_config(folder, subfolder=subfolder), path)

    return Released
