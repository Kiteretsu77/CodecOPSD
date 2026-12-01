"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The full MiniMax-H3 Ref2VA transformer (DiT, all 50 blocks) read from Comfy-Org's pruned INT8 ConvRot single file
(`Comfy-Org/MiniMax-H3`, `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`, 19.5 GB) and run by
diffusers' MiniMax-H3 block code, with the CodecOPSD condition LoRA on the reference rows. Our own reading of that file
(its tensor names, shapes and `comfy_quant` entries); no ComfyUI code is used.

What the file holds, as this module places it:

* The 300 W8A8 linears of the 50 blocks (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`): int8 codes of the
  weight times a block-diagonal 256 x 256 regular Hadamard (`comfy_quant`: convrot, group 256) and one float32 scale per
  output row. That is the storage of HyperFlow's `Int8RotLinear` (`int8.py`: qweight = round(W R /
  wscale), the same Hadamard, activations rotated and quantized per token at run time), so the codes and scales are
  used as they are. The fused qkv rows are split into to_q / to_k / to_v (stacked [q; k; v]) and the two halves of fc1
  are swapped ([gate; value] in the file, [value; gate] in diffusers' SwiGLU); each scale follows its row, so both
  are exact.
* The pruned AdaLN: no timestep MLP. `adaln_t_table` [1025, 8] (float32) holds 8 coordinates of the timestep
  embedding at t = 0, 1/1024, ..., 1, read by linear interpolation on t; every AdaLN projection is [out, 8] (+ bias),
  float16 in the file, run in float32. The six block modulations are then rounded to bf16 (the stream's dtype), the
  two of the output norm stay float32.
* The token refiner, the text projection and the norms in bf16; the patch projections and output heads in float32.

Pika H3 Flex (`Pika-Labs/Pika-H3-Flex`, ref2va/adapter.safetensors: a rank-128 LoRA on every row of every block's six
projections and of the token refiner's two blocks, scale 1) in one of two ways:

* "unmerged" (default): a bf16 LoRA beside each layer it targets (`samplers.AllRowsLoRALinear`, as the bf16 path runs
  it); the INT8 codes stay Comfy-Org's. Only downloaded files are read.
* "merged": INT8 codes with Pika already in them, built once by `inference/extreme/build_pika_merged.py` from the released
  bf16 DiT + Pika (W + B A in float32, rotated, rounded once, the Comfy-Org rule); the token refiner's bf16 layers get
  W + B A here (float32 sum, rounded once to bf16). Merging Pika into the downloaded INT8 codes (dequantize, add,
  quantize again) rounds twice and doubles the error, so it is not offered.

pi-H3 (`Lakonik/pi-H3`, `pi_h3_4step_adapter`, 4 steps; `apply_pih3`) instead of Pika: pi-H3 was trained on the pruned
FL2VA transformer (`multimodalart/MiniMax-H3-Pruned`), so its adapter is moved onto this Ref2VA model as its difference
to that model:

* the rank-64 LoRA on `attn.to_out.0`, `ff.net.0.proj` and `ff.net.2` of every block (scale 1) runs unmerged in bf16
  beside the INT8 layer (`samplers.AllRowsLoRALinear`, as Pika unmerged), so the INT8 codes stay Comfy-Org's;
* AdaLN: the Comfy-Org file has its own pruned coordinates (`adaln_t_table`) and projections, which are not the pruned
  FL2VA ones pi-H3 was trained in (the two tables differ by up to 0.014). So pi-H3's difference (adapter minus pruned
  FL2VA) is applied in the FL2VA coordinates c_fl2va(t) (its own table, the same interpolation on t) and added in
  float32 to the Comfy-Org modulation before the one rounding to bf16; the same for the output norm's shift and scale;
* the output norm's weight, `proj_out` and `audio_proj_out` get (adapter minus pruned FL2VA) added.

Everything is read to CPU memory; the GPU memory plans (inference/extreme/plans.py) place it like any transformer.
"""

import json
import struct

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from codecopsd.models.transformers.transformer_minimax_h3 import MiniMaxH3CodecOPSDTransformer3DModel
from codecopsd.offload import map_safetensors

from .flash import int8_gemm_choice
from .int8 import Int8RotLinear, set_kernel_options

GROUP = 256  # the Hadamard group of every INT8 layer in the file (checked at load)
# diffusers names of the six INT8 projections of a block and where their codes are in the Comfy-Org file
INT8_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
NORMS = (("norm1", "norm1"), ("norm2", "norm2"), ("attn.norm_q", "attn.q_norm"), ("attn.norm_k", "attn.k_norm"))


class PrunedTimeProj(nn.Module):
    """Stands in for `time_proj`: hands the timesteps (in [0, 1]) to `PrunedTimeEmbedder` as they are."""

    def forward(self, timestep):
        return timestep.float()


def lerp_table(table, t):
    """The pruned coordinates of the timesteps `t` (float32 [n, 8]): the row of `table` (rows at t = i / (rows - 1)),
    linearly interpolated, t clamped to [0, 1]."""
    n = table.shape[0] - 1
    pos = t.float().flatten().clamp(0.0, 1.0) * n
    low = pos.floor().long().clamp(max=n - 1)
    return torch.lerp(table[low], table[low + 1], (pos - low).unsqueeze(-1))


class PrunedTimeEmbedder(nn.Module):
    """The 8 pruned coordinates of t (`lerp_table` on the file's `adaln_t_table`), float32."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table.float().clone())  # a copy: a view would keep the whole file mapped

    def forward(self, t):
        return lerp_table(self.table, t)


class PrunedAdaLNModulation(nn.Module):
    """A block's AdaLN projection on the 8 pruned coordinates, in float32; the six modulations rounded to `dtype`."""

    def __init__(self, weight, bias, hidden_size, dtype=torch.bfloat16):
        super().__init__()
        self.hidden_size, self.dtype = hidden_size, dtype
        self.weight = nn.Parameter(weight.float(), requires_grad=False)
        self.bias = nn.Parameter(bias.float(), requires_grad=False)

    def forward(self, c):
        out = F.linear(c.float(), self.weight, self.bias).to(self.dtype)
        return out.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class PrunedAdaLNOut(nn.Module):
    """`norm_out` with the pruned projection: shift and scale in float32, applied to the normed rows."""

    def __init__(self, norm, weight, bias):
        super().__init__()
        self.norm = norm
        self.weight = nn.Parameter(weight.float(), requires_grad=False)
        self.bias = nn.Parameter(bias.float(), requires_grad=False)

    def forward(self, hidden_states, c, timestep_indices):
        shift, scale = F.linear(c.float(), self.weight, self.bias).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


def int8_layer(qweight, wscale):
    """An `Int8RotLinear` holding `qweight` (int8 [out, in]) and `wscale` (one float32 per row) as they are."""
    layer = Int8RotLinear(qweight.shape[1], qweight.shape[0], GROUP)
    layer.qweight = nn.Parameter(qweight.contiguous(), requires_grad=False)
    layer.wscale = nn.Parameter(wscale.reshape(-1).float().contiguous(), requires_grad=False)
    return layer


def comfy_codes(get, block, name):
    """(codes, scales) of the diffusers projection `name` of block `block` in the Comfy-Org file (`get`: its tensors by
    key): qkv split in three, fc1's halves swapped to [value; gate]."""
    s = f"blocks.{block}"
    if name in ("attn.to_q", "attn.to_k", "attn.to_v"):
        i = ("attn.to_q", "attn.to_k", "attn.to_v").index(name)
        return (get(f"{s}.attn.qkv_proj.weight").chunk(3, 0)[i],
                get(f"{s}.attn.qkv_proj.weight_scale").reshape(-1).chunk(3, 0)[i])
    if name == "ff.net.0.proj":
        (qg, qv), (sg, sv) = get(f"{s}.mlp.fc1.weight").chunk(2, 0), get(f"{s}.mlp.fc1.weight_scale").reshape(-1).chunk(2, 0)
        return torch.cat([qv, qg], 0), torch.cat([sv, sg], 0)
    source = {"attn.to_out.0": "attn.out_proj", "ff.net.2": "mlp.fc2"}[name]
    return get(f"{s}.{source}.weight"), get(f"{s}.{source}.weight_scale").reshape(-1)


def check_comfy_quant(get, block):
    """The four INT8 tensors of a block in the Comfy-Org file are convrot with the group 256 this module assumes."""
    for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
        meta = json.loads(bytes(get(f"blocks.{block}.{name}.comfy_quant").tolist()).decode())
        if not meta.get("convrot") or meta.get("convrot_groupsize") != GROUP:
            raise ValueError(f"blocks.{block}.{name}: unexpected quantization {meta}")


def read_mapped(path):
    """(tensors, metadata) of a .safetensors file: every tensor a view of one read-only shared mapping of it
    (`codecopsd.offload.map_safetensors`), and the header's `__metadata__`. safetensors' own reader maps the file
    private and writable, which strict overcommit (vm.overcommit_memory=2) charges whole (19.5 GB for the Comfy-Org
    file) on top of the page-locked copy a pinned plan makes, so a node short of commit headroom stops the load; the
    read-only mapping takes no commit charge, and the pinned plans page-lock its pages where they are (`offload.pin`).
    The tensors are only read (a write would fault)."""
    with open(path, "rb") as f:
        meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).get("__metadata__") or {}
    return map_safetensors(path), meta


def _set(parent, child, module):
    if child.isdigit():
        parent[int(child)] = module
    else:
        setattr(parent, child, module)


def _pika_state(path):
    from safetensors.torch import load_file

    state = load_file(path)
    return state, sorted({k.split(".lora_")[0] for k in state})


@torch.no_grad()
def wrap_pika(model, path):
    """Pika H3 Flex unmerged: a bf16 LoRA on every row beside each layer it targets. Returns the number of layers."""
    from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear

    state, names = _pika_state(path)
    for name in names:
        parent, child = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        base = module[int(child)] if child.isdigit() else getattr(module, child)
        down = state[f"{name}.lora_A.default.weight"].to(torch.bfloat16)
        up = state[f"{name}.lora_B.default.weight"].to(torch.bfloat16)
        _set(module, child, AllRowsLoRALinear(base, down, up, 1.0))  # alpha / rank = 128 / 128
    return len(names)


@torch.no_grad()
def merge_pika_dense(model, path):
    """Pika H3 Flex merged into the bf16 layers it targets (the token refiner): W + B A summed in float32 and rounded
    once to the layer's dtype. The INT8 layers are skipped (their merged codes come from the merged file). Returns the
    number of layers merged."""
    state, names = _pika_state(path)
    count = 0
    for name in names:
        layer = model.get_submodule(name)
        if isinstance(layer, Int8RotLinear):
            continue
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name}: {type(layer).__name__}")
        w = layer.weight.float()
        w.addmm_(state[f"{name}.lora_B.default.weight"].float(), state[f"{name}.lora_A.default.weight"].float())
        layer.weight.data = w.to(layer.weight.dtype)  # a new tensor: the weight may view the read-only file mapping
        count += 1
    return count


class MiniMaxH3Int8CodecOPSDTransformer3DModel(MiniMaxH3CodecOPSDTransformer3DModel):
    r"""The full MiniMax-H3 Ref2VA transformer from Comfy-Org's pruned INT8 ConvRot file (module docstring), with the
    CodecOPSD condition LoRA on the reference rows. The LoRA runs in bf16 beside the INT8 layers."""

    def lora_dtype(self):
        return torch.bfloat16

    def table_adaln(self):  # the pruned AdaLN is 8 wide: nothing to table
        return None

    def stream_adaln(self):
        return None

    @classmethod
    @torch.no_grad()
    def from_comfy_int8(cls, config, path, pika=None, pika_mode="unmerged", merged=None):
        """The transformer in CPU memory. `config`: the released `transformer_ref` config (dict); `path`: the Comfy-Org
        file; `pika`: Pika H3 Flex's ref2va/adapter.safetensors (None: the base weights alone); `pika_mode`: "unmerged"
        or "merged", which reads the 300 INT8 linears from `merged` (`inference/extreme/build_pika_merged.py`) instead of
        the Comfy-Org file. The INT8 GEMM kernel follows `int8_gemm_choice`, as for HyperFlow H3 Flash."""
        if pika_mode not in ("unmerged", "merged"):
            raise ValueError(f"pika_mode must be 'unmerged' or 'merged', got {pika_mode!r}")
        if pika_mode == "merged" and not (pika and merged):
            raise ValueError("pika_mode='merged' needs the Pika adapter and the merged INT8 file")
        with torch.device("meta"):
            model = cls.from_config(config)
        tensors, _ = read_mapped(path)  # views of a read-only mapping: no commit charge (`read_mapped`)
        keys = set(tensors)
        get = tensors.__getitem__
        codes = None
        if pika_mode == "merged":
            m = safe_open(merged, framework="pt", device="cpu")
            codes = lambda name: (m.get_tensor(name + ".qweight"), m.get_tensor(name + ".wscale"))  # noqa: E731
        bf16 = torch.bfloat16
        state = {}

        def dense(dst, src, dtype=bf16, swap_halves=False, split=None):
            w = get(src + ".weight")
            if swap_halves:  # [gate; value] -> [value; gate]
                gate, value = w.chunk(2, 0)
                w = torch.cat([value, gate], 0)
            if split:
                for name, part in zip(split, w.chunk(len(split), 0)):
                    state[f"{dst}.{name}.weight"] = part.to(dtype).contiguous()
                return
            state[dst + ".weight"] = w.to(dtype)
            if src + ".bias" in keys:
                state[dst + ".bias"] = get(src + ".bias").to(dtype)

        dense("proj_in", "video_patch_proj", torch.float32)
        dense("audio_proj_in", "audio_patch_proj", torch.float32)
        dense("context_embedder", "condition_proj")
        dense("proj_out", "final_layer.video_out", torch.float32)
        dense("audio_proj_out", "final_layer.audio_out", torch.float32)
        state["token_refiner.final_norm.weight"] = get("token_refiner.final_norm.weight").to(bf16)
        for i in range(config["num_refiner_layers"]):
            s, d = f"token_refiner.blocks.{i}", f"token_refiner.refiner_blocks.{i}"
            dense(f"{d}.attn", f"{s}.attn.qkv_proj", split=("to_q", "to_k", "to_v"))
            dense(f"{d}.attn.to_out.0", f"{s}.attn.out_proj")
            dense(f"{d}.ff.net.0.proj", f"{s}.mlp.fc1", swap_halves=True)
            dense(f"{d}.ff.net.2", f"{s}.mlp.fc2")
            for a, b in NORMS:
                state[f"{d}.{a}.weight"] = get(f"{s}.{b}.weight").to(bf16)
        for i in range(config["num_layers"]):
            for a, b in NORMS:
                state[f"transformer_blocks.{i}.{a}.weight"] = get(f"blocks.{i}.{b}.weight").to(bf16)
        model.load_state_dict(state, strict=False, assign=True)  # the dense tensors in place of the meta ones
        del state

        hidden = config["hidden_size"]
        for i, block in enumerate(model.transformer_blocks):
            check_comfy_quant(get, i)
            for name in INT8_LINEARS:
                full = f"transformer_blocks.{i}.{name}"
                q, scale = codes(full) if codes else comfy_codes(get, i, name)
                if tuple(q.shape) != tuple(block.get_submodule(name).weight.shape):
                    raise ValueError(f"{full}: codes {tuple(q.shape)}, the model {tuple(block.get_submodule(name).weight.shape)}")
                parent, child = name.rsplit(".", 1)
                _set(block.get_submodule(parent), child, int8_layer(q, scale))
            # to_q and to_k leave their quantized input for the next projection, which reads the same tensor
            block.attn.to_q.keep_input = block.attn.to_k.keep_input = True
            block.adaln_proj = PrunedAdaLNModulation(get(f"blocks.{i}.adaln_proj.linear.weight"),
                                                     get(f"blocks.{i}.adaln_proj.linear.bias"), hidden)
        model.norm_out = PrunedAdaLNOut(model.norm_out.norm, get("final_layer.adaln_proj.linear.weight"),
                                        get("final_layer.adaln_proj.linear.bias"))
        model.norm_out.norm.weight = nn.Parameter(get("final_layer.norm.weight").to(bf16), requires_grad=False)
        model.time_proj = PrunedTimeProj()
        model.time_embedder = PrunedTimeEmbedder(get("adaln_t_table"))
        # copies, not views of the file: a view keeps its base, and so the whole 19.5 GB file mapping, alive after
        # the plans move the weights to page-locked memory or to the GPU
        model.rope.inv_freq = get("rope.inv_freq").float().clone()
        left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
        if left:
            raise RuntimeError(f"not in {path}: {left[:8]} ({len(left)} tensors)")
        model.int8_report = dict(file=str(path), pika=pika_mode if pika else None, merged=str(merged) if codes else None)
        if pika and pika_mode == "unmerged":
            model.int8_report["pika_layers"] = wrap_pika(model, pika)
        elif pika:
            model.int8_report["pika_layers"] = 300 + merge_pika_dense(model, pika)
        choice = int8_gemm_choice(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
        if choice is not None:
            set_kernel_options(int8_gemm=choice)
        return model.eval().requires_grad_(False)


# pi-H3's plain 4-step adapter (module docstring): the layers its LoRA targets in every block, and the pruned FL2VA
# tensors its adapter is a difference to (`multimodalart/MiniMax-H3-Pruned`, read in part by `codecopsd.download.ensure_tensors`)
PIH3_LORA = ("attn.to_out.0", "ff.net.0.proj", "ff.net.2")
PIH3_HEADS = ("norm_out.linear.weight", "norm_out.linear.bias", "norm_out.norm.weight", "proj_out.weight",
              "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias")


def pih3_adapter_keys(num_layers):
    """Every tensor of pi-H3's plain adapter for a transformer of `num_layers` blocks (`apply_pih3` uses each once)."""
    keys = [f"transformer_blocks.{i}.{name}.lora_{ab}.weight" for i in range(num_layers) for name in PIH3_LORA
            for ab in "AB"]
    return keys + [f"transformer_blocks.{i}.adaln_proj.linear.weight" for i in range(num_layers)] + list(PIH3_HEADS)


def pih3_base_keys(num_layers):
    """The pruned FL2VA tensors `apply_pih3` subtracts from the adapter's, plus that model's time table."""
    return ([f"transformer_blocks.{i}.adaln_proj.linear.weight" for i in range(num_layers)]
            + ["time_embedder.table", "norm_out.linear.weight", "norm_out.folded_bias", "norm_out.norm.weight",
               "proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias"])


def check_pih3_keys(keys, num_layers):
    """ValueError unless the adapter holds exactly the tensors `apply_pih3` uses (a DWD adapter, the 2-step one with
    other trained layers or a full fine-tune would leave some unused)."""
    want, have = set(pih3_adapter_keys(num_layers)), set(keys)
    if have != want:
        raise ValueError(f"not pi-H3's plain adapter for {num_layers} blocks: {len(have - want)} tensors not used "
                         f"{sorted(have - want)[:4]}, {len(want - have)} missing {sorted(want - have)[:4]}")


class PiH3Timestep:
    """The transformer's current `timestep` input (a forward pre-hook), read by every pi-H3 AdaLN module."""

    value = None

    def remember(self, module, args, kwargs):
        self.value = kwargs["timestep"]


class PiH3AdaLNModulation(nn.Module):
    """`PrunedAdaLNModulation` plus pi-H3's difference: W c_comfy(t) + b + dW c_fl2va(t) (+ db), summed in float32,
    rounded once to `dtype`, six chunks."""

    def __init__(self, inner, delta_w, delta_b, table, clock):
        super().__init__()
        self.hidden_size, self.dtype, self.clock = inner.hidden_size, inner.dtype, clock
        self.weight, self.bias = inner.weight, inner.bias
        self.register_buffer("delta_w", delta_w.float().contiguous())
        self.register_buffer("delta_b", None if delta_b is None else delta_b.float().contiguous())
        # a copy per block: a tensor shared by blocks would move with one streamed block and leave the others behind
        self.register_buffer("fl2va_table", table.float().clone())

    def forward(self, c):
        out = F.linear(c.float(), self.weight, self.bias)
        fl2va = lerp_table(self.fl2va_table, self.clock.value.to(out.device))
        out = (out + F.linear(fl2va, self.delta_w, self.delta_b)).to(self.dtype)
        return out.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class PiH3AdaLNOut(nn.Module):
    """`PrunedAdaLNOut` plus pi-H3's difference on (shift, scale), float32."""

    def __init__(self, inner, delta_w, delta_b, table, clock):
        super().__init__()
        self.norm, self.weight, self.bias, self.clock = inner.norm, inner.weight, inner.bias, clock
        self.register_buffer("delta_w", delta_w.float().contiguous())
        self.register_buffer("delta_b", delta_b.float().contiguous())
        self.register_buffer("fl2va_table", table.float().clone())

    def forward(self, hidden_states, c, timestep_indices):
        proj = F.linear(c.float(), self.weight, self.bias)
        fl2va = lerp_table(self.fl2va_table, self.clock.value.to(proj.device))
        shift, scale = (proj + F.linear(fl2va, self.delta_w, self.delta_b)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


@torch.no_grad()
def apply_pih3(model, adapter_path, base_path):
    """pi-H3's plain adapter (`adapter_path`) on `model` (Comfy-Org INT8 without Pika, before the CodecOPSD LoRA,
    which then wraps the LoRA layers as it wraps Pika's); `base_path`: a safetensors file with the pruned FL2VA
    tensors `pih3_base_keys` names (more are ignored). Every adapter tensor is used once (`check_pih3_keys`). Returns
    a report dict."""
    from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear

    adapter = load_file(adapter_path)
    num_layers = len(model.transformer_blocks)
    check_pih3_keys(adapter, num_layers)
    with safe_open(base_path, framework="pt", device="cpu") as f:
        base = {k: f.get_tensor(k) for k in pih3_base_keys(num_layers)}
    if not isinstance(model.norm_out, PrunedAdaLNOut):
        raise TypeError(f"pi-H3 needs the pruned AdaLN of the Comfy-Org file, not {type(model.norm_out).__name__}")
    table = base["time_embedder.table"].float()
    clock = PiH3Timestep()
    model.register_forward_pre_hook(clock.remember, with_kwargs=True)
    for i, block in enumerate(model.transformer_blocks):
        for name in PIH3_LORA:
            prefix = f"transformer_blocks.{i}.{name}"
            down, up = adapter[f"{prefix}.lora_A.weight"], adapter[f"{prefix}.lora_B.weight"]
            parent, child = name.rsplit(".", 1)
            module = block.get_submodule(parent)
            layer = module[int(child)] if child.isdigit() else getattr(module, child)
            if down.shape[1] != layer.in_features or up.shape[0] != layer.out_features:
                raise ValueError(f"{prefix}: LoRA {tuple(up.shape)} x {tuple(down.shape)}, the layer "
                                 f"{layer.out_features} x {layer.in_features}")
            _set(module, child, AllRowsLoRALinear(layer, down.to(torch.bfloat16), up.to(torch.bfloat16), 1.0))
        if not isinstance(block.adaln_proj, PrunedAdaLNModulation):
            raise TypeError(f"block {i}: {type(block.adaln_proj).__name__}")
        key = f"transformer_blocks.{i}.adaln_proj.linear.weight"
        block.adaln_proj = PiH3AdaLNModulation(block.adaln_proj, adapter[key].float() - base[key].float(), None,
                                               table, clock)
    dw = adapter["norm_out.linear.weight"].float() - base["norm_out.linear.weight"].float()
    db = adapter["norm_out.linear.bias"].float() - base["norm_out.folded_bias"].float()
    model.norm_out = PiH3AdaLNOut(model.norm_out, dw, db, table, clock)
    weight = model.norm_out.norm.weight  # new tensors below: the heads may view the read-only file mapping
    weight.data = (weight.float() + adapter["norm_out.norm.weight"].float()
                   - base["norm_out.norm.weight"].float()).to(weight.dtype)
    for head in ("proj_out", "audio_proj_out"):
        for p in ("weight", "bias"):
            t = getattr(getattr(model, head), p)
            t.data = (t.float() + adapter[f"{head}.{p}"].float() - base[f"{head}.{p}"].float()).to(t.dtype)
    return dict(adapter=str(adapter_path), lora_layers=len(PIH3_LORA) * num_layers, adapter_keys=len(adapter),
                table_max_abs_diff=round(float((table - model.time_embedder.table).abs().max()), 4))
