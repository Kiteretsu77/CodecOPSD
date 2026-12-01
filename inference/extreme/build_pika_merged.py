"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

Build, once, the INT8 codes of the full MiniMax-H3 Ref2VA DiT with Pika H3 Flex merged in, which the extreme path reads
with `--dit pika --pika merged` (dits.py). Run from the repository root:

    python -m inference.extreme.build_pika_merged
        # -> models/minimax_h3_ref2va_int8_convrot_pika_flex_merged.safetensors (19.3 GB)
    python -m inference.extreme.build_pika_merged --verify models/minimax_h3_ref2va_int8_convrot_pika_flex_merged.safetensors
        # rebuilds blocks 0, 24 and 49 and compares them with that file (nothing written)

It reads the released bf16 transformer (models/MiniMax-H3-Ref2VA/transformer_ref/, 62 GB, not part of the extreme
path's downloads: `python -m codecopsd.download minimax_h3_ref2va` fetches it), Pika H3 Flex's adapter and, for a layout
check, Comfy-Org's pruned INT8 file. For each of the 300 INT8 linears of the 50 blocks (diffusers names, fc1 in
diffusers' [value; gate] order):

    W  = released bf16 weight in float32 + B A (Pika's rank-128 LoRA, float32, scale 1)
    Wr = W R, R the block-diagonal 256 x 256 regular Hadamard (`models.int8.regular_hadamard`)
    wscale = absmax of each row of Wr / 127 (float32), qweight = round(Wr / wscale) clamped to +-127 (int8)

so the weight is rounded once. This is the rule of the Comfy-Org file: without Pika it gives that file's codes and
scales (checked on blocks 0, 24 and 49, printed). Merging Pika into the downloaded INT8 codes instead (dequantize, add,
quantize again) rounds twice and doubles the error. The token refiner's bf16 layers get Pika merged at load
(models.int8_dit.merge_pika_dense). GPU float32 with TF32 off (about 20 s on an RTX PRO 6000 plus reading
the 62 GB); `--device cpu` works, slower. The file is built here and never downloaded or uploaded.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from codecopsd import download

from . import dits
from .models.int8 import regular_hadamard
from .models.int8_dit import INT8_LINEARS, comfy_codes

FORMAT = "codecopsd-int8-convrot-pika-merged-v1"
LAYOUT_BLOCKS = (0, 24, 49)


def quantize(w, h):
    """float32 [out, in] -> (int8 codes of w R, float32 per-row scales), the Comfy-Org rule."""
    wr = (w.reshape(w.shape[0], -1, h.shape[0]) @ h).reshape(w.shape)
    scale = wr.abs().amax(1).clamp_min(1e-12) / 127.0
    return torch.round(wr / scale[:, None]).clamp_(-127, 127).to(torch.int8), scale.float()


def compare(q, s, ref_q, ref_s):
    """Share of equal codes, largest code difference, largest relative scale difference."""
    return dict(codes_equal=float((q == ref_q).float().mean()), codes_max_diff=int((q.int() - ref_q.int()).abs().max()),
                scale_max_rel=float(((s - ref_s.float()).abs() / ref_s.float()).max()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(dits.merged_file()), help="the merged file to write")
    p.add_argument("--released", default=str(download.model_dir("MiniMax-H3-Ref2VA") / "transformer_ref"),
                   help="the released bf16 transformer folder")
    p.add_argument("--pika", default=str(dits.pika_file()), help="Pika H3 Flex's ref2va/adapter.safetensors")
    p.add_argument("--comfy", default=str(dits.comfy_file()), help="Comfy-Org's pruned INT8 file (layout check)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verify", default=None, help="a merged file: rebuild --blocks and compare, write nothing")
    p.add_argument("--blocks", default=",".join(map(str, LAYOUT_BLOCKS)), help="with --verify: the blocks to rebuild")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev, t0 = args.device, time.time()
    index = json.loads((Path(args.released) / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    shards = {}

    def released(key):
        if index[key] not in shards:
            shards[index[key]] = safe_open(str(Path(args.released) / index[key]), "pt", device=dev)
        return shards[index[key]].get_tensor(key)

    pika = safe_open(args.pika, "pt", device=dev)
    comfy = safe_open(args.comfy, "pt", device=dev)
    h = regular_hadamard(256).to(dev)
    blocks = [int(b) for b in args.blocks.split(",")] if args.verify else range(50)
    check = safe_open(args.verify, "pt", device=dev) if args.verify else None
    state, layout, verified = {}, [], []
    for i in blocks:
        for name in INT8_LINEARS:
            module = f"transformer_blocks.{i}.{name}"
            w = released(module + ".weight").float()
            if i in LAYOUT_BLOCKS:  # the rule without Pika vs the Comfy-Org codes
                q0, s0 = quantize(w, h)
                layout.append(dict(layer=module, **compare(q0, s0, *comfy_codes(comfy.get_tensor, i, name))))
                del q0, s0
            a = pika.get_tensor(f"{module}.lora_A.default.weight").float()
            b = pika.get_tensor(f"{module}.lora_B.default.weight").float()
            w += b @ a
            q, s = quantize(w, h)
            if check is not None:
                verified.append(dict(layer=module, **compare(q, s, check.get_tensor(module + ".qweight"),
                                                             check.get_tensor(module + ".wscale"))))
            else:
                state[module + ".qweight"], state[module + ".wscale"] = q.cpu(), s.cpu()
            del w, a, b, q, s
        if i % 10 == 0:
            print(f"block {i} done, {time.time() - t0:.0f} s", flush=True)
    equal = [c["codes_equal"] for c in layout]
    print(f"layout check (no Pika vs the Comfy-Org codes, blocks {LAYOUT_BLOCKS}): codes equal min {min(equal):.7f}, "
          f"largest code difference {max(c['codes_max_diff'] for c in layout)}, largest scale difference "
          f"{max(c['scale_max_rel'] for c in layout):.2e}", flush=True)
    if check is not None:
        ok = all(c["codes_equal"] == 1.0 and c["scale_max_rel"] == 0.0 for c in verified)
        print(f"verify {args.verify}: {len(verified)} layers of blocks {list(blocks)}, codes equal min "
              f"{min(c['codes_equal'] for c in verified):.7f}, largest scale difference "
              f"{max(c['scale_max_rel'] for c in verified):.2e}: {'identical' if ok else 'DIFFERENT'}", flush=True)
        return 0 if ok else 1
    repos = download.REPOS
    meta = dict(format=FORMAT, layers=str(len(state) // 2),
                rule="W_bf16 + B A (float32) -> W R (256 regular Hadamard) -> per-row absmax / 127 float32 scale, "
                     "round half to even, clamp 127",
                released="{}@{} transformer_ref".format(*repos["MiniMax-H3-Ref2VA"][:2]),
                pika="{}@{} ref2va/adapter.safetensors".format(*repos["Pika-H3-Flex"][:2]),
                layout="{}@{} {}".format(*repos[dits.COMFY_FOLDER][:2], dits.COMFY_FILE))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    part = args.out + ".part"
    save_file(state, part, metadata=meta)
    os.replace(part, args.out)
    print(f"wrote {args.out}: {os.path.getsize(args.out) / 2**30:.2f} GiB, {len(state) // 2} layers, "
          f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
