"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

Hand-written fused Triton kernels for the small per-block operations of the MiniMax-H3 blocks of the INT8 DiT (the
extreme path: Comfy-Org's pruned INT8 ConvRot file, `int8_dit`). Eager PyTorch runs every small
operation of a block (RMSNorm, AdaLN modulation, q/k RMSNorm, RoPE, gates, residuals, LoRA additions, SwiGLU) as its
own kernel over the whole packed sequence, several of them in float32; at 20K to 50K tokens these memory passes take
about 40 % of a block on an A40. The kernels here do the same arithmetic in one pass each, compiled by Triton on first
use (JIT, as the INT8 kernels of `int8.py`); nothing is compiled ahead of time and torch.compile is not
used.

Every kernel reproduces the eager result bit for bit: the same float32 operations in the same order, every
intermediate rounded to bf16 where eager PyTorch stores a bf16 tensor, and the sums of the RMSNorms in the order of
PyTorch's reduction kernel (`aten::mean`, torch 2.8; see `_tree32`). Products and sums use `mul_rn` / `add_rn` /
`div_rn`, so the compiler cannot contract them into an FMA or an approximate division that eager PyTorch does not do.
`selftest` checks every kernel against eager PyTorch on the GPU in use before it is switched on.

Switch: `enable(transformer, names)`, names from the environment variable CODECOPSD_FUSED (comma list or "all";
default: off):

    qk_rope    q/k RMSNorm over head_dim + RoPE (`_apply_rotary_emb`), one kernel per tensor
    norm_mod   RMSNorm (norm1 / norm2) + AdaLN modulation `x * (1 + scale[i]) + shift[i]`, one kernel
    post       after each INT8 linear of the block: the INT8 rescale (cuBLAS path), the pi-H3 / Pika LoRA addition
               (all rows), the CodecOPSD LoRA addition (reference rows), then `residual + gate[i] * out` (to_out, fc2)
               or SwiGLU `value * silu(gate)` (fc1), one kernel. The LoRA down products stay cuBLAS GEMMs; their up
               products (scale 1) are made inside the kernel (a bf16 dot with float32 accumulation, bit-identical to
               cuBLAS's), so the [tokens, out] LoRA outputs are never written (CODECOPSD_FUSED_LORA=0: written)
    qkv        to_q / to_k / to_v from one quantized input, each INT8 product's rescale and LoRA additions inside the
               q / k RMSNorm + RoPE kernel (q, k) or the post kernel (v); with the cuBLAS INT8 GEMM (RTX 30 / 40,
               A40) this removes the rescale pass, elsewhere it equals qk_rope
"""

import functools
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

FUSED = ("qk_rope", "norm_mod", "post", "qkv")
IN_KERNEL_LORA = os.environ.get("CODECOPSD_FUSED_LORA", "1") != "0"  # post: LoRA up products inside the kernel
# post_kernel tile (rows, columns, warps) per (mode, int32 input); measured on the A40 (fc1 SwiGLU 2.2x faster at
# (32, 64, 4) than at (32, 128, 4) with the int32 input); the tile does not change the result
POST_TILE = {(1, True): (32, 64, 4), (1, False): (64, 64, 4)}
POST_DEFAULT_TILE = (32, 128, 4)


def requested(names=None):
    """The fused kernels named by `names` (list or comma string; None: CODECOPSD_FUSED); "all" = every one."""
    names = os.environ.get("CODECOPSD_FUSED", "") if names is None else names
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    if "all" in names:
        return list(FUSED)
    bad = [n for n in names if n not in FUSED]
    if bad:
        raise ValueError(f"unknown fused kernels {bad}; known: {FUSED}")
    return [n for n in FUSED if n in names]


@functools.cache
def _kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _tree32(acc):
        # [BM, 32] -> [BM]: the warp reduction of PyTorch's reduce kernel (shfl_down with offsets 1, 2, 4, 8, 16), i.e.
        # a balanced tree over the 32 lanes in their natural order. Each level adds exactly two values.
        BM: tl.constexpr = acc.shape[0]
        acc = tl.sum(tl.reshape(acc, (BM, 16, 2)), axis=2)
        acc = tl.sum(tl.reshape(acc, (BM, 8, 2)), axis=2)
        acc = tl.sum(tl.reshape(acc, (BM, 4, 2)), axis=2)
        acc = tl.sum(tl.reshape(acc, (BM, 2, 2)), axis=2)
        return tl.sum(acc, axis=1)

    @triton.jit
    def _bf(x):
        # round to bf16 (round to nearest even, as a bf16 tensor store) and back to float32
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _qk_load(x_ptr, sa_ptr, sb_ptr, lp_ptr, lr_ptr, rows, cols, rmask, row0, ref_start,
                 HEADS: tl.constexpr, ACC: tl.constexpr, HAS_LP: tl.constexpr, HAS_LR: tl.constexpr):  # fmt: skip
        # Channels `cols` of head-rows `rows` (local row = local token * HEADS + head) of a q / k projection as eager
        # leaves it: the bf16 tensor, or the int32 accumulator rescaled ((acc * sa) * sb rounded to bf16) + the
        # all-rows LoRA + the reference-rows LoRA (each sum rounded to bf16). Float32 values.
        N: tl.constexpr = HEADS * 128
        off = rows.to(tl.int64)[:, None] * 128 + cols[None, :]
        if ACC:
            tok = row0 + rows // HEADS
            col = (rows % HEADS)[:, None] * 128 + cols[None, :]
            acc = tl.load(x_ptr + off, mask=rmask[:, None], other=0)
            sa = tl.load(sa_ptr + tok, mask=rmask, other=0.0)
            sb = tl.load(sb_ptr + col)
            v = _bf(acc.to(tl.float32) * sa[:, None] * sb)
            if HAS_LP:
                lp = tl.load(lp_ptr + tok.to(tl.int64)[:, None] * N + col, mask=rmask[:, None], other=0.0)
                v = _bf(libdevice.add_rn(v, lp.to(tl.float32)))
            if HAS_LR:
                ref = rmask & (tok >= ref_start)
                lr = tl.load(lr_ptr + (tok - ref_start).to(tl.int64)[:, None] * N + col, mask=ref[:, None], other=0.0)
                v = tl.where(ref[:, None], _bf(libdevice.add_rn(v, lr.to(tl.float32))), v)
        else:
            v = tl.load(x_ptr + off, mask=rmask[:, None], other=0.0).to(tl.float32)
        return v

    @triton.jit
    def qk_rope_kernel(x_ptr, sa_ptr, sb_ptr, lp_ptr, lr_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, R, row0, ref_start, eps,
                       HEADS: tl.constexpr, ROT: tl.constexpr, BM: tl.constexpr, ACC: tl.constexpr,
                       HAS_LP: tl.constexpr, HAS_LR: tl.constexpr):  # fmt: skip
        # One row = one head of one token (128 channels). RMSNorm as `torch.rms_norm` (bf16 in, float32 inside):
        # sum of squares in the order of aten::mean over 128 contiguous values (32 lanes, lane l adds l, l+32, l+64,
        # l+96 in turn, then the warp tree), times 1/128, + eps (float32), rsqrt, (x * rstd) * weight in float32,
        # rounded once to bf16 (torch 2.8). RoPE on the first ROT channels as `_apply_rotary_emb`: cos / sin rounded
        # to bf16, both products rounded to bf16, their sum rounded to bf16; the other channels pass. The input is
        # the projection (`_qk_load`) of tokens row0 + local token; rows of out are global.
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        rmask = rows < R
        lane = tl.arange(0, 32)
        acc = tl.zeros((BM, 32), dtype=tl.float32)
        for i in tl.static_range(4):
            v = _qk_load(x_ptr, sa_ptr, sb_ptr, lp_ptr, lr_ptr, rows, i * 32 + lane, rmask, row0, ref_start, HEADS,
                         ACC, HAS_LP, HAS_LR)
            acc = libdevice.add_rn(acc, libdevice.mul_rn(v, v))
        total = _tree32(acc)
        rstd = libdevice.rsqrt(libdevice.add_rn(libdevice.mul_rn(total, 1.0 / 128.0), eps))
        c = tl.arange(0, 128)
        HALF: tl.constexpr = ROT // 2
        partner = tl.where(c < HALF, c + HALF, tl.where(c < ROT, c - HALF, c))
        x = _qk_load(x_ptr, sa_ptr, sb_ptr, lp_ptr, lr_ptr, rows, c, rmask, row0, ref_start, HEADS, ACC, HAS_LP, HAS_LR)
        xp = _qk_load(x_ptr, sa_ptr, sb_ptr, lp_ptr, lr_ptr, rows, partner, rmask, row0, ref_start, HEADS, ACC, HAS_LP,
                      HAS_LR)
        w = tl.load(w_ptr + c).to(tl.float32)
        wp = tl.load(w_ptr + partner).to(tl.float32)
        y = _bf(libdevice.mul_rn(libdevice.mul_rn(x, rstd[:, None]), w[None, :]))
        yp = _bf(libdevice.mul_rn(libdevice.mul_rn(xp, rstd[:, None]), wp[None, :]))
        rot = tl.where(c < HALF, -yp, yp)
        token = (row0 + rows // HEADS).to(tl.int64)
        cmask = rmask[:, None] & (c < ROT)[None, :]
        cs = _bf(tl.load(cos_ptr + token[:, None] * ROT + c[None, :], mask=cmask, other=0.0))
        sn = _bf(tl.load(sin_ptr + token[:, None] * ROT + c[None, :], mask=cmask, other=0.0))
        a = _bf(libdevice.mul_rn(y, cs))
        b = _bf(libdevice.mul_rn(rot, sn))
        out = tl.where((c < ROT)[None, :], libdevice.add_rn(a, b), y).to(tl.bfloat16)
        orow = (row0 * HEADS + rows).to(tl.int64)
        tl.store(out_ptr + orow[:, None] * 128 + c[None, :], out, mask=rmask[:, None])

    @triton.jit
    def norm_mod_kernel(h_ptr, w_ptr, sc_ptr, sh_ptr, idx_ptr, out_ptr, M, eps, factor, stride_tab,
                        K: tl.constexpr, BM: tl.constexpr):  # fmt: skip
        # RMSNorm over K channels as `torch.rms_norm` (sum of squares in aten::mean's vectorized order: lane l of 32
        # reads the 4-vectors l, l+32, l+64, ... into 4 accumulators, accumulators combined in order, then the warp
        # tree; times `factor` = 1/K in float32), (x * rstd) * weight rounded to bf16; then the AdaLN modulation as
        # eager: (1 + scale[i]) rounded, times, rounded, + shift[i], rounded. Writes the bf16 result.
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        rmask = rows < M
        base = rows.to(tl.int64) * K
        c = tl.arange(0, 128)
        acc = tl.zeros((BM, 32, 4), dtype=tl.float32)
        for it in range(0, K // 128):
            v = tl.load(h_ptr + base[:, None] + (it * 128 + c)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            acc = libdevice.add_rn(acc, tl.reshape(libdevice.mul_rn(v, v), (BM, 32, 4)))
        ev, od = tl.split(tl.reshape(acc, (BM, 32, 2, 2)))  # ev: vector elements 0 and 2, od: 1 and 3
        e0, e2 = tl.split(ev)
        e1, e3 = tl.split(od)
        total = _tree32(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(e0, e1), e2), e3))
        rstd = libdevice.rsqrt(libdevice.add_rn(libdevice.mul_rn(total, factor), eps))
        tab = tl.load(idx_ptr + rows, mask=rmask, other=0).to(tl.int64) * stride_tab
        for it in range(0, K // 128):
            col = it * 128 + c
            v = tl.load(h_ptr + base[:, None] + col[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + col).to(tl.float32)
            n = _bf(libdevice.mul_rn(libdevice.mul_rn(v, rstd[:, None]), w[None, :]))
            sc = tl.load(sc_ptr + tab[:, None] + col[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + tab[:, None] + col[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            m = _bf(libdevice.mul_rn(n, _bf(libdevice.add_rn(sc, 1.0))))
            out = libdevice.add_rn(m, sh).to(tl.bfloat16)
            tl.store(out_ptr + base[:, None] + col[None, :], out, mask=rmask[:, None])

    @triton.jit
    def _lora_add(y, l_ptr, u_ptr, lrow, rvalid, col, cvalid, stride_l, MODE: tl.constexpr, R: tl.constexpr):
        # y + LoRA term (rounded to bf16) on the rows `rvalid`. MODE 1: the term is read from a materialized [rows, N]
        # bf16 tensor; MODE 2: it is made here as eager's last F.linear makes it, t [rows, R] times up [N, R]^T in a
        # bf16 dot with float32 accumulation, rounded to bf16 (bit-identical to cuBLAS: checked by `selftest`).
        if MODE == 1:
            l = tl.load(l_ptr + lrow.to(tl.int64)[:, None] * stride_l + col[None, :],
                        mask=rvalid[:, None] & cvalid[None, :], other=0.0).to(tl.float32)
        else:
            rk = tl.arange(0, R)
            t = tl.load(l_ptr + lrow.to(tl.int64)[:, None] * R + rk[None, :], mask=rvalid[:, None], other=0.0)
            u = tl.load(u_ptr + col.to(tl.int64)[:, None] * R + rk[None, :], mask=cvalid[:, None], other=0.0)
            l = _bf(tl.dot(t, tl.trans(u)))
        return tl.where(rvalid[:, None], _bf(libdevice.add_rn(y, l)), y)

    @triton.jit
    def _post_value(y_ptr, sa_ptr, sb_ptr, lp_ptr, up_ptr, lr_ptr, ur_ptr, rm, grow, col, cvalid, mask, ref_start,
                    stride_y, stride_lp, stride_lr, ACC: tl.constexpr, LP: tl.constexpr, LR: tl.constexpr,
                    RP: tl.constexpr, RR: tl.constexpr):  # fmt: skip
        # The linear's output at (rows, col) as eager leaves it: the INT8 product rescaled ((acc * sa) * sb, rounded
        # to bf16, the rescale of int8.py) or read as bf16, + the all-rows LoRA (rounded), + the
        # reference-rows LoRA on rows >= ref_start (rounded).
        if ACC:
            acc = tl.load(y_ptr + rm.to(tl.int64)[:, None] * stride_y + col[None, :], mask=mask, other=0)
            sa = tl.load(sa_ptr + grow, mask=grow >= 0, other=0.0)
            sb = tl.load(sb_ptr + col, mask=cvalid, other=0.0)
            y = _bf(acc.to(tl.float32) * sa[:, None] * sb[None, :])
        else:
            y = tl.load(y_ptr + rm.to(tl.int64)[:, None] * stride_y + col[None, :], mask=mask, other=0.0).to(tl.float32)
        if LP != 0:
            y = _lora_add(y, lp_ptr, up_ptr, grow, grow >= 0, col, cvalid, stride_lp, LP, RP)
        if LR != 0:
            y = _lora_add(y, lr_ptr, ur_ptr, grow - ref_start, grow >= ref_start, col, cvalid, stride_lr, LR, RR)
        return y

    @triton.jit
    def post_kernel(y_ptr, sa_ptr, sb_ptr, lp_ptr, up_ptr, lr_ptr, ur_ptr, res_ptr, g_ptr, idx_ptr, out_ptr,
                    M, N_OUT, row0, ref_start, stride_y, stride_lp, stride_lr, stride_g,
                    MODE: tl.constexpr, ACC: tl.constexpr, LP: tl.constexpr, LR: tl.constexpr, RP: tl.constexpr,
                    RR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):  # fmt: skip
        # MODE 0: residual + gate[i] * y (each product and sum rounded to bf16, as eager), out [rows, N_OUT].
        # MODE 1: SwiGLU of y = [value | gate] (N = 2 N_OUT): value * silu(gate); silu = g / (1 + exp(-g)) in float32
        # (expf, IEEE division, as aten::silu), rounded to bf16, the product rounded to bf16.
        # MODE 2: y itself (the projection with its LoRA terms).
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        cvalid = rn < N_OUT
        mask = (rm < M)[:, None] & cvalid[None, :]
        grow = tl.where(rm < M, row0 + rm, -1)
        orow = grow.to(tl.int64)[:, None] * N_OUT + rn[None, :]
        y = _post_value(y_ptr, sa_ptr, sb_ptr, lp_ptr, up_ptr, lr_ptr, ur_ptr, rm, grow, rn, cvalid, mask, ref_start,
                        stride_y, stride_lp, stride_lr, ACC, LP, LR, RP, RR)
        if MODE == 0:
            tab = tl.load(idx_ptr + grow, mask=rm < M, other=0).to(tl.int64) * stride_g
            g = tl.load(g_ptr + tab[:, None] + rn[None, :], mask=mask, other=0.0).to(tl.float32)
            r = tl.load(res_ptr + orow, mask=mask, other=0.0).to(tl.float32)
            out = libdevice.add_rn(r, _bf(libdevice.mul_rn(g, y)))
        elif MODE == 2:
            out = y
        else:
            gt = _post_value(y_ptr, sa_ptr, sb_ptr, lp_ptr, up_ptr, lr_ptr, ur_ptr, rm, grow, rn + N_OUT, cvalid, mask,
                             ref_start, stride_y, stride_lp, stride_lr, ACC, LP, LR, RP, RR)
            s = _bf(libdevice.div_rn(gt, libdevice.add_rn(1.0, libdevice.exp(-gt))))
            out = libdevice.mul_rn(y, s)
        tl.store(out_ptr + orow, out.to(tl.bfloat16), mask=mask)

    def qk_rope(x, weight, cos, sin, eps, heads, out=None, row0=0, sa=None, sb=None, lp=None, lr=None, ref_start=0):
        """`_apply_rotary_emb(rms_norm(x.unflatten(-1, (-1, 128)), weight), cos, sin)` of a [1, S, heads * 128] bf16
        projection; returns [1, S, heads, 128] (contiguous, as eager). With an int32 accumulator chunk `x` [rows, N]
        of tokens row0 : row0 + rows (and `sa`, `sb`, LoRA terms `lp` [S, N] / `lr` [S - ref_start, N]), the projection
        is made inside the kernel and written into `out`."""
        acc = x.dtype == torch.int32
        if acc:
            T, D = x.shape
        else:
            B, T, D = x.shape
            if B != 1 or x.dtype != torch.bfloat16:
                raise ValueError(f"qk_rope: {tuple(x.shape)} {x.dtype}")
        if D != heads * 128:
            raise ValueError(f"qk_rope: width {D}, heads {heads}")
        x = x.contiguous()
        if out is None:
            out = torch.empty(1, T, heads, 128, device=x.device, dtype=torch.bfloat16)
        R = T * heads
        dummy = out
        qk_rope_kernel[(triton.cdiv(R, 32),)](
            x, sa if acc else dummy, sb if acc else dummy, dummy if lp is None else lp, dummy if lr is None else lr,
            weight.contiguous(), cos.contiguous(), sin.contiguous(), out, R, row0, ref_start, float(eps), HEADS=heads,
            ROT=cos.shape[-1], BM=32, ACC=acc, HAS_LP=acc and lp is not None, HAS_LR=acc and lr is not None,
            num_warps=4,
        )  # fmt: skip
        return out

    def norm_mod(h, weight, eps, scale, shift, idx):
        """`rms_norm(h, weight) * (1 + scale.index_select(0, idx)) + shift.index_select(0, idx)` of a [1, S, K] bf16
        tensor (scale / shift: [rows, K] bf16 views with one row stride)."""
        B, S, K = h.shape
        if B != 1 or K % 128 or K // 128 > 63 or scale.stride() != shift.stride() or scale.stride(1) != 1:
            raise ValueError(f"norm_mod: {tuple(h.shape)}, tables {scale.stride()} {shift.stride()}")
        h = h.contiguous()
        out = torch.empty_like(h)
        factor = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(K), dtype=torch.float32))
        norm_mod_kernel[(triton.cdiv(S, 4),)](h, weight.contiguous(), scale, shift, idx.contiguous(), out, S,
                                              float(eps), factor, scale.stride(0), K=K, BM=4, num_warps=4)
        return out

    def _term(term, dummy):
        # (pointer, up pointer, stride, mode, rank) of a LoRA term: None, a materialized [rows, N] tensor, or
        # (t [rows, r], up [N, r]) for the dot inside the kernel
        if term is None:
            return dummy, dummy, 0, 0, 16
        if isinstance(term, tuple):
            t, up = term
            return t, up, t.stride(0), 2, t.shape[-1]
        return term, dummy, term.stride(0), 1, 16

    def post(y, sa, sb, lp, lr, ref_start, out, row0, mode, residual=None, gate=None, idx=None):
        """One launch of `post_kernel` on rows row0 : row0 + len(y) of `out`. `y`: int32 accumulator (with `sa`, `sb`)
        or bf16 product; `lp`: all-rows LoRA term of rows 0 : S, `lr`: reference-rows LoRA term of rows ref_start : S
        (None, a materialized bf16 tensor, or (t, up) made in the kernel: `_lora_add`)."""
        M, N = y.shape
        n_out = N // 2 if mode == 1 else N  # mode 0: gate + residual, 1: SwiGLU, 2: the projection itself
        acc = y.dtype == torch.int32
        dummy = out
        lp_ptr, up_ptr, stride_lp, lp_mode, rp = _term(lp, dummy)
        lr_ptr, ur_ptr, stride_lr, lr_mode, rr = _term(lr, dummy)
        bm, bn, warps = POST_TILE.get((mode, acc), POST_DEFAULT_TILE)
        grid = (triton.cdiv(M, bm), triton.cdiv(n_out, bn))
        post_kernel[grid](
            y, sa if acc else dummy, sb if acc else dummy, lp_ptr, up_ptr, lr_ptr, ur_ptr,
            dummy if residual is None else residual, dummy if gate is None else gate, dummy if idx is None else idx,
            out, M, n_out, row0, ref_start, y.stride(0), stride_lp, stride_lr, 0 if gate is None else gate.stride(0),
            MODE=mode, ACC=acc, LP=lp_mode, LR=lr_mode, RP=rp, RR=rr, BM=bm, BN=bn, num_warps=warps,
        )  # fmt: skip

    return SimpleNamespace(qk_rope=qk_rope, norm_mod=norm_mod, post=post)


# ---------------------------------------------------------------------------------------------------------------------
# the fused block


def _unwrap(module):
    """(Int8RotLinear, all-rows LoRA or None, reference-rows LoRA or None) of a projection of an INT8 block."""
    from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear
    from .int8 import Int8RotLinear
    from codecopsd.models.transformers.transformer_minimax_h3 import ReferenceRowLoRALinear

    ref = pi = None
    if isinstance(module, ReferenceRowLoRALinear):
        ref, module = module, module.base
    if isinstance(module, AllRowsLoRALinear):
        pi, module = module, module.base
    if not isinstance(module, Int8RotLinear):
        raise TypeError(f"post: {type(module).__name__} is not an INT8 linear")
    return module, pi, ref


def _lora_term(lora, x, n_out, in_kernel):
    """The LoRA term of `lora` (an all-rows or reference-rows wrapper) on rows `x` [1, rows, in] as eager computes it,
    `up(down(x))` times the scale when that is not 1: materialized [rows, n_out], or with `in_kernel` (scale 1, rank a
    multiple of 16) the pair (down(x) [rows, r], up [n_out, r]) whose product the post kernel makes itself."""
    t = F.linear(x, lora.down.to(x.dtype))
    up = lora.up.to(x.dtype)
    if in_kernel and IN_KERNEL_LORA and lora.scale == 1.0 and t.shape[-1] % 16 == 0 and t.shape[-1] <= 256:
        return t.reshape(-1, t.shape[-1]), up.contiguous()
    term = F.linear(t, up)
    if lora.scale != 1.0:
        term.mul_(lora.scale)
    return term.reshape(-1, n_out)


def _lora_terms(pi, ref, x, n_out, in_kernel=False):
    """The LoRA terms of a projection on `x` [1, S, in] (`_lora_term`): (all-rows or None, reference-rows of rows
    start : S or None, start)."""
    lp = lr = None
    start = 0
    if pi is not None:
        lp = _lora_term(pi, x, n_out, in_kernel)
    if ref is not None:
        first, end = ref.rows.start, ref.rows.end
        if first is not None and first < x.shape[1]:
            if end is not None and end != x.shape[1]:
                raise ValueError("fused kernels: the reference rows must run to the last row")
            lr, start = _lora_term(ref, x[:, first:end], n_out, in_kernel), first
    return lp, lr, start


def _quantized(base, x):
    """(int8 codes, per-row scales) of `x` for `base` (the INT8 layer's own rotation + quantization and input cache)."""
    from . import int8 as i8

    x2 = x.reshape(-1, base.in_features).to(torch.bfloat16).contiguous()
    if x2.shape[0] < i8._MIN_KERNEL_ROWS or x.shape[0] != 1:
        raise ValueError("fused kernels: need one sample of at least 17 rows")
    return base._quantize(x, x2, i8._kernels())


def _cublas(device):
    """True when the INT8 linears multiply with cuBLAS (`torch._int_mm`, an int32 accumulator) on `device`."""
    from . import int8 as i8

    return i8.resolve_int8_gemm(device) == "cublas"


def _products(base, xq, sx):
    """The INT8 product of `base` on (xq, sx) in row chunks: (int32 accumulator or bf16 product, first row). cuBLAS
    (`torch._int_mm`) gives the accumulator in the row chunks of `int8.matmul_cublas`; every other
    GEMM choice gives the rescaled bf16 product of the whole input (the layer's own kernel)."""
    from . import int8 as i8

    kernels = i8._kernels()
    M, N = xq.shape[0], base.out_features
    if i8.resolve_int8_gemm(xq.device) == "cublas" and base.in_features % 8 == 0 and N % 8 == 0:
        chunk = max(128, ((1 << 28) // N) // 128 * 128)
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            if e - s < i8._MIN_KERNEL_ROWS:
                yield kernels.int8_matmul(xq[s:e], base.qweight, sx[s:e], base.wscale), s
            else:
                yield torch._int_mm(xq[s:e], base.qweight.t()), s
    else:
        yield kernels.int8_matmul(xq, base.qweight, sx, base.wscale), 0


def linear_post(module, x, mode, residual=None, gate=None, idx=None):
    """`module(x)` (an INT8 linear, optionally wrapped by an all-rows and a reference-rows LoRA) followed by
    `residual + gate.index_select(0, idx) * out` (mode 0), SwiGLU (mode 1) or nothing (mode 2), bit for bit as eager,
    with the rescale, the LoRA additions and the gate / SwiGLU in `post_kernel`. The LoRA products are the eager
    ones."""
    base, pi, ref = _unwrap(module)
    k = _kernels()
    shape = x.shape
    xq, sx = _quantized(base, x)
    lp, lr, start = _lora_terms(pi, ref, x, base.out_features, in_kernel=True)
    M, N = xq.shape[0], base.out_features
    out = torch.empty(M, N // 2 if mode == 1 else N, device=x.device, dtype=torch.bfloat16)
    res = None if residual is None else residual.reshape(M, N).contiguous()
    for y, s in _products(base, xq, sx):
        k.post(y, sx, base.wscale, lp, lr, start, out, s, mode, res, gate, idx)
    return out.reshape(*shape[:-1], out.shape[-1])


def qkv_rope(attn, x, rotary_emb):
    """(query, key, value) [1, S, heads, 128] of the attention `attn` on `x`, bit for bit as eager (`to_q` / `to_k` /
    `to_v`, then q / k RMSNorm and RoPE): one quantization of `x`, then per projection the INT8 product with the
    rescale, the LoRA additions, the RMSNorm and RoPE in `qk_rope_kernel` (q, k) or the rescale and LoRA additions in
    `post_kernel` (v)."""
    from .int8 import Int8RotLinear

    k = _kernels()
    cos, sin = rotary_emb
    outs = []
    xq = sx = None
    for module, norm in ((attn.to_q, attn.norm_q), (attn.to_k, attn.norm_k), (attn.to_v, None)):
        base, pi, ref = _unwrap(module)
        if xq is None:
            xq, sx = _quantized(base, x)
        lp, lr, start = _lora_terms(pi, ref, x, base.out_features)
        heads = base.out_features // attn.head_dim
        out = torch.empty(1, x.shape[1], heads, attn.head_dim, device=x.device, dtype=torch.bfloat16)
        for y, s in _products(base, xq, sx):
            if norm is None:
                k.post(y, sx, base.wscale, lp, lr, start, out.view(-1, base.out_features), s, 2)
            elif y.dtype == torch.int32:
                k.qk_rope(y, norm.weight, cos, sin, norm.eps, heads, out, s, sx, base.wscale, lp, lr, start)
            else:  # the bf16 product of the whole input: LoRA terms added as eager, then the kernel
                if lp is not None:
                    y.add_(lp)
                if lr is not None:
                    y[start:] += lr
                k.qk_rope(y[None], norm.weight, cos, sin, norm.eps, heads, out)
        outs.append(out)
    Int8RotLinear._last_input.clear()  # as after to_v (it keeps no input)
    return tuple(outs)


def _rope_qk(attn, query, key, rotary_emb, fused):
    from diffusers.models.transformers import transformer_minimax_h3 as dm

    if fused:
        k = _kernels()
        heads = query.shape[-1] // attn.head_dim
        cos, sin = rotary_emb
        return (k.qk_rope(query, attn.norm_q.weight, cos, sin, attn.norm_q.eps, heads),
                k.qk_rope(key, attn.norm_k.weight, cos, sin, attn.norm_k.eps, heads))
    query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
    key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
    if rotary_emb is not None:
        query = dm._apply_rotary_emb(query, *rotary_emb)
        key = dm._apply_rotary_emb(key, *rotary_emb)
    return query, key


def _norm_mod(norm, h, scale, shift, idx, fused):
    if fused:
        return _kernels().norm_mod(h, norm.weight, norm.eps, scale, shift, idx)
    n = norm(h)
    return n * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)


class _Rows:
    start = None
    end = None


@torch.no_grad()
def selftest(device, names=FUSED):
    """{name: bool}: each fused kernel bit-identical to eager PyTorch on random inputs on `device` (the shapes of
    MiniMax-H3: hidden 5376, 56 heads of 128, an INT8 linear with an all-rows and a reference-rows LoRA, both post
    modes, with and without the reference rows). The kernels reproduce the arithmetic of this PyTorch version's eager
    kernels (torch 2.8); a kernel that does not match here is not used."""
    from diffusers.models.transformers import transformer_minimax_h3 as dm

    from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear
    from .int8 import Int8RotLinear
    from codecopsd.models.transformers.transformer_minimax_h3 import ReferenceRowLoRALinear

    g = torch.Generator(device=device).manual_seed(1234)
    bf = torch.bfloat16
    rnd = lambda *shape, s=1.0: (torch.randn(*shape, generator=g, device=device) * s).to(bf)  # noqa: E731
    k = _kernels()
    S, K, ok = 320, 5376, {}
    idx = torch.randint(0, 9, (S,), generator=g, device=device)
    table = rnd(9, 6 * K, s=0.2)
    sc, sh, gt = table[:, :K], table[:, K:2 * K], table[:, 2 * K:3 * K]
    if "qk_rope" in names:
        q = rnd(1, S, 56 * 128, s=3.0)
        norm = torch.nn.RMSNorm(128, eps=1e-5, device=device, dtype=bf)
        norm.weight.copy_(1 + rnd(128, s=0.3).float())
        cos, sin = torch.rand(S, 96, generator=g, device=device) * 2 - 1, torch.rand(S, 96, generator=g, device=device)
        ref = dm._apply_rotary_emb(norm(q.unflatten(-1, (-1, 128))), cos, sin)
        ok["qk_rope"] = torch.equal(k.qk_rope(q, norm.weight, cos, sin, norm.eps, 56), ref)
    if "norm_mod" in names:
        h = rnd(1, S, K, s=2.0)
        norm = torch.nn.RMSNorm(K, eps=1e-5, device=device, dtype=bf)
        norm.weight.copy_(1 + rnd(K, s=0.3).float())
        ref = norm(h) * (1.0 + sc.index_select(0, idx)) + sh.index_select(0, idx)
        ok["norm_mod"] = torch.equal(k.norm_mod(h, norm.weight, norm.eps, sc, sh, idx), ref)
    if "qkv" in names:
        good = True
        rows = _Rows()
        layers = []
        for _ in range(3):
            base = Int8RotLinear(512, 56 * 128, 256).to(device)
            base.qweight.copy_(torch.randint(-127, 128, base.qweight.shape, generator=g, device=device).to(torch.int8))
            base.wscale.copy_(torch.rand(base.out_features, generator=g, device=device) * 1e-3)
            layers.append(ReferenceRowLoRALinear(base, rnd(8, 512, s=0.05), rnd(56 * 128, 8, s=0.05), 1.0, rows))
        layers[0].base.keep_input = layers[1].base.keep_input = True
        norms = [torch.nn.RMSNorm(128, eps=1e-5, device=device, dtype=bf) for _ in range(2)]
        for n in norms:
            n.weight.copy_(1 + rnd(128, s=0.3).float())
        attn = SimpleNamespace(to_q=layers[0], to_k=layers[1], to_v=layers[2], norm_q=norms[0], norm_k=norms[1],
                               head_dim=128)
        x = rnd(1, S, 512, s=2.0)
        cos, sin = torch.rand(S, 96, generator=g, device=device) * 2 - 1, torch.rand(S, 96, generator=g, device=device)
        for start in (S - 50, None):
            rows.start = start
            q, kk, v = (m(x).unflatten(-1, (-1, 128)) for m in layers)
            ref = (dm._apply_rotary_emb(norms[0](q), cos, sin), dm._apply_rotary_emb(norms[1](kk), cos, sin), v)
            got = qkv_rope(attn, x, (cos, sin))
            good = good and all(torch.equal(a, b) for a, b in zip(got, ref))
        ok["qkv"] = good
    if "post" in names:
        good = True
        for n_in, n_out, mode in ((512, K, 0), (512, 2 * 1024, 1)):
            base = Int8RotLinear(n_in, n_out, 256).to(device)
            base.qweight.copy_(torch.randint(-127, 128, (n_out, n_in), generator=g, device=device).to(torch.int8))
            base.wscale.copy_(torch.rand(n_out, generator=g, device=device) * 1e-3)
            rows = _Rows()
            # the ranks of pi-H3 (64) and of the CodecOPSD LoRA (128): both LoRA products made in the kernel
            layer = ReferenceRowLoRALinear(AllRowsLoRALinear(base, rnd(64, n_in, s=0.05), rnd(n_out, 64, s=0.05), 1.0),
                                           rnd(128, n_in, s=0.05), rnd(n_out, 128, s=0.05), 1.0, rows)
            x = rnd(1, S, n_in)
            res = rnd(1, S, n_out)
            for start in (S - 50, None):
                rows.start = start
                y = layer(x)
                if mode == 0:
                    ref = res + gt[:, :n_out].index_select(0, idx) * y
                    got = linear_post(layer, x, 0, res, gt[:, :n_out], idx)
                else:
                    v, gate = y.chunk(2, dim=-1)
                    ref = v * torch.nn.functional.silu(gate)
                    got = linear_post(layer, x, 1)
                good = good and torch.equal(got, ref)
        ok["post"] = good
    return ok


_PASSED = {}


def passing(names, device):
    """The kernels of `names` that pass `selftest` on `device` (each tested once per device and process; prints one
    line per test)."""
    key = (device.type, device.index)
    done = _PASSED.setdefault(key, {})
    todo = [n for n in names if n not in done]
    if todo:
        result = selftest(device, todo)
        done.update(result)
        bad = [n for n, v in result.items() if not v]
        good = [n for n, v in result.items() if v]
        print(f"fused kernels: {', '.join(good) or 'none'} on ({torch.cuda.get_device_name(device)}, self-test "
              f"bit-identical to eager)" + (f"; {', '.join(bad)} off (self-test differs from eager)" if bad else ""),
              flush=True)
    return tuple(n for n in names if done.get(n))


def fused_block_forward(self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None):
    """`MiniMaxH3TransformerBlock.forward` with the fused kernels in `self.fused_kernels` (same result bit for bit)."""
    from diffusers.models.transformers import transformer_minimax_h3 as dm

    on = passing(self.fused_kernels, hidden_states.device) if hidden_states.is_cuda else ()
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)
    residual = hidden_states
    x = _norm_mod(self.norm1, hidden_states, scale_msa, shift_msa, adaln_indices, "norm_mod" in on)
    attn = self.attn
    if "qkv" in on and _cublas(x.device):
        query, key, value = qkv_rope(attn, x, rotary_emb)
    else:  # with another INT8 GEMM the products are bf16 already: qkv is qk_rope
        query, key, value = attn.to_q(x), attn.to_k(x), attn.to_v(x)
        query, key = _rope_qk(attn, query, key, rotary_emb, "qk_rope" in on or "qkv" in on)
        value = value.unflatten(-1, (-1, attn.head_dim))
    o = dm.dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                                 backend=attn.processor._attention_backend,
                                 parallel_config=attn.processor._parallel_config)
    o = o.flatten(2, 3).type_as(query)
    if "post" in on:
        hidden_states = linear_post(attn.to_out[0], o, 0, residual, gate_msa, adaln_indices)
    else:
        o = attn.to_out[1](attn.to_out[0](o))
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * o
    residual = hidden_states
    x = _norm_mod(self.norm2, hidden_states, scale_mlp, shift_mlp, adaln_indices, "norm_mod" in on)
    ff = self.ff
    if "post" in on:
        x = ff.net[1](linear_post(ff.net[0].proj, x, 1))
        return linear_post(ff.net[2], x, 0, residual, gate_mlp, adaln_indices)
    ff_output = ff(x)
    return residual + gate_mlp.index_select(0, adaln_indices) * ff_output


def enable(transformer, names=None):
    """Run every block of `transformer` (a MiniMax-H3 transformer with INT8 linears) with the fused kernels `names`
    (`requested`; None: CODECOPSD_FUSED). Returns the names switched on (empty: nothing changed)."""
    import types

    names = requested(names)
    if not names:
        return names
    for block in transformer.transformer_blocks:
        if block.attn.head_dim != 128 or block.attn.fused_projections:
            raise ValueError("fused kernels need head_dim 128 and unfused q / k / v")
        block.fused_kernels = tuple(names)
        block.forward = types.MethodType(fused_block_forward, block)
    transformer.fused_kernels = names
    return names


def disable(transformer):
    """Back to the released block forward."""
    for block in transformer.transformer_blocks:
        if "forward" in block.__dict__:
            del block.forward
    transformer.fused_kernels = []
