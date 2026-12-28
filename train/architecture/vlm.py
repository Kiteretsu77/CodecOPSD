"""Load the Comfy-Org MiniMax-H3 NVFP4 text encoder in the Transformers Qwen3-VL model.

H3 reads hidden_states[50]. Load the first 50 decoder layers, the INT8 row-scaled
token embedding, the BF16 vision tower and the norms. The original H3 text
encoder supplies the final norm. The language model head is unused.

Each decoder projection stores two E2M1 values per byte, one E4M3 scale per 16
inputs and one FP32 scale per tensor. Undo the cuBLAS scale tiling once at load.
Apply the AWQ input scale where present and dequantize one weight at a time
for BF16 matrix multiplication. This implementation combines scales in FP32
before rounding to BF16, so it can round differently from ComfyUI.
"""

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def from_blocked(blocked, num_rows, num_cols):
    """The block scales from the cuBLAS tiled ("swizzled") layout back to [num_rows, num_cols] (comfy_kitchen
    `float_utils.from_blocked`, the same steps)."""
    n_row_blocks, n_col_blocks = -(-num_rows // 128), -(-num_cols // 4)
    x = blocked.view(torch.uint8).reshape(-1, 32, 16)
    x = x.reshape(-1, 32, 4, 4).transpose(1, 2)
    x = x.reshape(n_row_blocks, n_col_blocks, 4, 32, 4).reshape(n_row_blocks, n_col_blocks, 128, 4)
    x = x.permute(0, 2, 1, 3).reshape(n_row_blocks * 128, n_col_blocks * 4)
    return x[:num_rows, :num_cols].contiguous().view(torch.float8_e4m3fn)


def dequantize_torch(packed, block_scale, tensor_scale, dtype=torch.bfloat16):
    """Decode packed high-nibble-first weights using untiled block scales and a tensor scale."""
    lut = E2M1.to(packed.device)
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(packed.shape[0], -1).long()
    values = lut[codes].view(packed.shape[0], -1, 16)
    scale = block_scale.float() * tensor_scale.float()
    return (values * scale[..., None]).reshape(packed.shape[0], -1).to(dtype)


if triton is not None:

    @triton.jit
    def _dequant_kernel(q_ptr, s_ptr, out_ptr, tensor_scale, n_packed, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)  # packed byte index in the row
        mask = offs < n_packed
        b = tl.load(q_ptr + row * n_packed + offs, mask=mask, other=0).to(tl.int32)
        # E4M3 block scale (one per 16 elements = 8 packed bytes), decoded by hand: positive, never NaN here
        s = tl.load(s_ptr + row * (n_packed // 8) + offs // 8, mask=mask, other=0).to(tl.int32)
        s_exp = (s >> 3) & 0xF
        s_man = (s & 0x7).to(tl.float32)
        s_pow = ((s_exp + 120) << 23).to(tl.float32, bitcast=True)  # 2^(exp - 7), exact (built from the bits)
        s_val = tl.where(s_exp == 0, s_man * 0.001953125, s_pow * (1.0 + s_man * 0.125))  # subnormal: mant x 2^-9
        scale = s_val * tensor_scale
        hi = (b >> 4) & 0xF
        lo = b & 0xF
        # E2M1: sign bit 3, exponent bits 2-1 (bias 1), mantissa bit 0
        hi_e = (hi >> 1) & 0x3
        lo_e = (lo >> 1) & 0x3
        hi_m = (hi & 1).to(tl.float32)
        lo_m = (lo & 1).to(tl.float32)
        hi_v = tl.where(
            hi_e == 0, 0.5 * hi_m, ((hi_e + 126) << 23).to(tl.float32, bitcast=True) * (1.0 + 0.5 * hi_m)
        )
        lo_v = tl.where(
            lo_e == 0, 0.5 * lo_m, ((lo_e + 126) << 23).to(tl.float32, bitcast=True) * (1.0 + 0.5 * lo_m)
        )
        hi_v = tl.where((hi & 8) != 0, -hi_v, hi_v) * scale
        lo_v = tl.where((lo & 8) != 0, -lo_v, lo_v) * scale
        base = out_ptr + row * (2 * n_packed) + 2 * offs
        tl.store(base, hi_v.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(base + 1, lo_v.to(out_ptr.dtype.element_ty), mask=mask)


def dequantize(packed, block_scale, tensor_scale, dtype=torch.bfloat16):
    """`dequantize_torch` with one Triton kernel on CUDA (the torch ops make 8-byte codes for every weight)."""
    if triton is None or not packed.is_cuda:
        return dequantize_torch(packed, block_scale, tensor_scale, dtype)
    rows, n_packed = packed.shape
    out = torch.empty(rows, 2 * n_packed, device=packed.device, dtype=dtype)
    BLOCK = 1024
    _dequant_kernel[(rows, triton.cdiv(n_packed, BLOCK))](
        packed, block_scale.view(torch.uint8), out, float(tensor_scale), n_packed, BLOCK=BLOCK, num_warps=4
    )
    return out


class Nvfp4Linear(nn.Module):
    """Apply the optional AWQ input scale and multiply by the dequantized NVFP4 matrix."""

    def __init__(self, packed, block_scale, tensor_scale, pre_quant_scale=None):
        super().__init__()
        self.in_features, self.out_features = packed.shape[1] * 2, packed.shape[0]
        self.register_buffer("packed", packed)
        self.register_buffer("block_scale", block_scale)
        self.register_buffer("tensor_scale", tensor_scale.reshape(()).float())
        self.register_buffer("pre_quant_scale", pre_quant_scale)
        self._scale = float(tensor_scale)  # a Python float for the kernel (no GPU sync per call)

    def weight_bf16(self, dtype=torch.bfloat16):
        if self.packed.is_cuda and triton is not None:
            rows, n_packed = self.packed.shape
            out = torch.empty(rows, 2 * n_packed, device=self.packed.device, dtype=dtype)
            _dequant_kernel[(rows, triton.cdiv(n_packed, 1024))](
                self.packed,
                self.block_scale.view(torch.uint8),
                out,
                self._scale,
                n_packed,
                BLOCK=1024,
                num_warps=4,
            )
            return out
        return dequantize_torch(self.packed, self.block_scale, self.tensor_scale, dtype)

    def forward(self, x):
        if self.pre_quant_scale is not None:
            x = x * self.pre_quant_scale.to(x.dtype)
        return F.linear(x, self.weight_bf16(x.dtype))


class Int8Embedding(nn.Module):
    """`nn.Embedding` with an INT8 table and one float32 scale per row."""

    def __init__(self, weight, scale, dtype=torch.bfloat16):
        super().__init__()
        self.num_embeddings, self.embedding_dim = weight.shape
        self.register_buffer("weight_int8", weight)
        self.register_buffer("scale", scale.reshape(-1, 1).float())
        self.dtype = dtype

    def forward(self, ids):
        rows = F.embedding(ids, self.weight_int8).float() * F.embedding(ids, self.scale)
        return rows.to(self.dtype)


PROJ = re.compile(
    r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\."
)


def load_nvfp4_text_encoder(nvfp4_file, release_text_encoder, dtype=torch.bfloat16, device="cpu", max_layers=None):
    """Load the NVFP4 VLM with the H3 text encoder configuration and final norm. Limit layers for CPU tests."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText

    release = Path(release_text_encoder)
    f = safe_open(str(nvfp4_file), framework="pt", device="cpu")
    keys = set(f.keys())
    layers = sorted({int(m.group(1)) for k in keys for m in [re.match(r"model\.layers\.(\d+)\.", k)] if m})
    if layers != list(range(len(layers))):
        raise ValueError(f"{nvfp4_file}: decoder layers {layers[:3]}...{layers[-3:]} are not 0..n-1")
    if max_layers:
        layers = layers[:max_layers]
        keys = {
            k for k in keys if not (m := re.match(r"model\.layers\.(\d+)\.", k)) or int(m.group(1)) < max_layers
        }
    # A normal FP8 inference install can omit the full H3 text encoder.
    compact = Path(nvfp4_file).with_suffix("")
    config = AutoConfig.from_pretrained(release if (release / "config.json").is_file() else compact)
    config.text_config.num_hidden_layers = len(layers)  # 50: hidden_states[50] is the output of the last one
    if getattr(config.text_config, "layer_types", None):
        config.text_config.layer_types = config.text_config.layer_types[: len(layers)]
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(config, dtype=dtype)
    model.lm_head = nn.Identity()
    text = model.model.language_model

    def take(key):
        return f.get_tensor(key)

    used = set()
    # 1. NVFP4 linears
    quant = {}
    for key in keys:
        m = PROJ.match(key)
        if m:
            quant.setdefault((int(m.group(1)), m.group(2), m.group(3)), set()).add(key.rsplit(".", 1)[1])
    for (i, sub, proj), leaves in sorted(quant.items()):
        prefix = f"model.layers.{i}.{sub}.{proj}"
        conf = json.loads(bytes(take(f"{prefix}.comfy_quant").tolist()).decode())
        if conf.get("format") != "nvfp4" or not conf.get("full_precision_matrix_mult"):
            raise ValueError(f"{prefix}: unexpected comfy_quant {conf}")
        packed = take(f"{prefix}.weight")
        out_features, in_features = packed.shape[0], packed.shape[1] * 2
        block = from_blocked(
            take(f"{prefix}.weight_scale").view(torch.float8_e4m3fn), out_features, in_features // 16
        )
        pre = take(f"{prefix}.pre_quant_scale").to(dtype) if "pre_quant_scale" in leaves else None
        layer = Nvfp4Linear(packed, block, take(f"{prefix}.weight_scale_2"), pre)
        parent = getattr(text.layers[i], sub)
        old = getattr(parent, proj)
        if (old.in_features, old.out_features) != (in_features, out_features) or old.bias is not None:
            raise ValueError(f"{prefix}: {in_features}x{out_features} does not match the model's {old}")
        setattr(parent, proj, layer)
        used |= {f"{prefix}.{leaf}" for leaf in leaves}
    # 2. INT8 token embedding
    conf = json.loads(bytes(take("model.embed_tokens.comfy_quant").tolist()).decode())
    if conf.get("format") != "int8_tensorwise" or conf.get("convrot") or (conf.get("params") or {}).get("convrot"):
        raise ValueError(f"embed_tokens: unexpected comfy_quant {conf}")
    text.embed_tokens = Int8Embedding(
        take("model.embed_tokens.weight"), take("model.embed_tokens.weight_scale"), dtype
    )
    used |= {"model.embed_tokens.weight", "model.embed_tokens.weight_scale", "model.embed_tokens.comfy_quant"}
    # 3. everything else as stored (bf16): the norms of the layers, the vision tower
    for key in sorted(keys - used):
        if key.startswith("model.layers."):
            target = "model.language_model." + key[len("model.") :]
        elif key.startswith("visual."):
            target = "model." + key
        else:
            raise ValueError(f"{nvfp4_file}: unexpected tensor {key}")
        path, _, leaf = target.rpartition(".")
        module = model.get_submodule(path)
        tensor = take(key)
        old = module._parameters.get(leaf)
        if old is None or tuple(old.shape) != tuple(tensor.shape):
            raise ValueError(f"{key} -> {target}: {tuple(tensor.shape)} does not match the model")
        module._parameters[leaf] = nn.Parameter(tensor.to(old.dtype), requires_grad=False)
    # 4. the final norm from the release
    norm_key = "model.language_model.norm.weight"
    norm_file = compact / "norm.safetensors"
    if not norm_file.is_file():
        index = json.loads((release / "model.safetensors.index.json").read_text())["weight_map"]
        norm_file = release / index[norm_key]
    with safe_open(str(norm_file), framework="pt", device="cpu") as r:
        text.norm.weight = nn.Parameter(r.get_tensor(norm_key).to(dtype), requires_grad=False)
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise ValueError(f"{nvfp4_file}: no weights for {left[:5]} ({len(left)} tensors)")
    model.requires_grad_(False)
    return model.to(device).eval()
