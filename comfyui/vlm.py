"""Our own copy of ComfyUI's MiniMax H3 VLM encode (Qwen3-VL-32B truncated to 50 layers), with the CodecOPSD VLM drop
and the compute precision built in.

Copied from ComfyUI v0.47.0 (release tag v0.47.0, comfyui_version.py "0.47.0"; the copy we read has no git metadata,
so no commit hash) and reduced to the path the MiniMax H3 Ref2VA encode takes:
  comfy/sd.py                          CLIP.encode_from_tokens_scheduled / encode_from_tokens (no hook schedule)
  comfy/sd1_clip.py                    SD1ClipModel.encode_token_weights, ClipTokenWeightEncoder.encode_token_weights,
                                       SDClipModel.forward / process_tokens, gen_empty_tokens
  comfy/text_encoders/minimax.py       MiniMaxH3ClipModel.encode_token_weights, MiniMaxQwen3VL.preprocess_embed /
                                       forward, process_video_block, token_tags_from_embeds_info
  comfy/text_encoders/qwen3vl.py       Qwen3VL.preprocess_embed / build_image_inputs / forward, Qwen3VLDeepstackMerger
  comfy/text_encoders/qwen35.py        Qwen35VisionModel forward (patch embed, position embedding interpolation,
                                       rotary positions, blocks, attention, MLP, patch merger)
  comfy/text_encoders/llama.py         Llama2_.forward (encode path), TransformerBlock, Attention, MLP,
                                       precompute_freqs_cis, rope_matrix, apply_rope
  comfy/text_encoders/qwen_vl.py       smart_resize, process_qwen2vl_images, qwen2vl_patchify,
                                       qwen2vl_mrope_position_ids
ComfyUI is GPL-3.0 (https://github.com/comfyanonymous/ComfyUI/blob/master/LICENSE).

Weights are not ours: the code runs on the loaded submodules of the stock CLIP object that ComfyUI's Load CLIP node
returns (its Linear / LayerNorm / Conv3d / Embedding / RMSNorm layers, which cast or dequantize their weights, e.g.
NVFP4, on use) and tokenizes with `clip.tokenize`. Everything between those layers is this file.

Built in (no patching of ComfyUI at run time):
- VLM drop: with `keep_fn`, the language model reads the text tokens and only the vision tokens `keep_fn(grids)` keeps
  (bool over every vision token, in order); kept rows keep their position ids, deepstack features and token tags.
  `state` then holds text_rows (bool over every row of the full presentation), vision_kept and vision_total.
- Precision: "bf16" runs the vision tower and the language model in bfloat16 (inputs cast to bfloat16, the layers then
  cast their weights to bfloat16; outputs cast back to float32, so everything after them is unchanged), as MiniMax's
  own pipeline runs Qwen3-VL. "fp32" is ComfyUI's default for text encoders (float32 activations).
"""

import math
import numbers
from contextlib import nullcontext

import torch
import torch.nn.functional as F

import comfy.model_management
from comfy.ldm.modules.attention import optimized_attention_for_device

try:  # the fused rope kernel ComfyUI v0.47.0 uses (a ComfyUI requirement); pure PyTorch below otherwise
    import comfy_kitchen
except ImportError:  # pragma: no cover
    comfy_kitchen = None

PRECISIONS = ("bf16", "fp32")
EXPECTED_MODEL = ("the MiniMax H3 VLM (Qwen3-VL-32B, 50 layers, e.g. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) "
                  "loaded by Load CLIP with type minimax")

# Qwen3VL_32BConfig (comfy/text_encoders/llama.py) and QWEN3VL_VISION["qwen3vl_32b"] (comfy/text_encoders/qwen3vl.py)
NUM_LAYERS = 50
HIDDEN = 5120
NUM_HEADS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROPE_THETA = 5000000.0
ROPE_DIMS = [24, 20, 20]
VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_DEPTH = 27
DEEPSTACK_INDEXES = [8, 16, 24]
VISION_PATCH = 16
VISION_TEMPORAL_PATCH = 2
VISION_MERGE = 2
VISION_IN_CHANNELS = 3
VISION_POSITIONS = 2304
QWEN_IMAGE_MEAN = [0.5, 0.5, 0.5]
QWEN_IMAGE_STD = [0.5, 0.5, 0.5]


# ----------------------------------------------------------------------------------------------------------------
# entry point


def check_clip(clip):
    """(SD1ClipModel, SDClipModel, Qwen3-VL module) of the stock CLIP object, or a clear error for any other model."""
    sd1 = getattr(clip, "cond_stage_model", None)
    name = getattr(sd1, "clip", None)
    inner = getattr(sd1, name, None) if isinstance(name, str) else None
    qwen = getattr(inner, "transformer", None)
    llm = getattr(qwen, "model", None)
    vis = getattr(qwen, "visual", None)
    try:
        ok = (type(qwen).__name__ == "MiniMaxQwen3VL" and len(llm.layers) == NUM_LAYERS
              and llm.layers[0].self_attn.q_proj.out_features == NUM_HEADS * HEAD_DIM
              and llm.layers[0].self_attn.k_proj.out_features == NUM_KV_HEADS * HEAD_DIM
              and llm.embed_tokens.weight.shape[-1] == HIDDEN and len(vis.blocks) == VISION_DEPTH
              and vis.blocks[0].norm1.normalized_shape[0] == VISION_HIDDEN
              and len(vis.deepstack_merger_list) == len(DEEPSTACK_INDEXES))
    except (AttributeError, TypeError, IndexError):
        ok = False
    if not ok:
        found = type(qwen).__name__ if qwen is not None else type(sd1).__name__
        raise ValueError(f"MiniMax H3 Reference to Video with CodecOPSD needs {EXPECTED_MODEL}; the clip input is {found}.")
    return sd1, inner, qwen


def encode(clip, tokens, keep_fn=None, state=None, precision="bf16"):
    """Conditioning of `tokens` (from `clip.tokenize`) as `clip.encode_from_tokens_scheduled(tokens)` returns it:
    [[cond, {"pooled_output": None, "minimax_token_tags": tags, ...}]]."""
    if precision not in PRECISIONS:
        raise ValueError(f"vlm_precision must be one of {PRECISIONS}, got {precision!r}")
    state = {} if state is None else state
    sd1, inner, qwen = check_clip(clip)
    if getattr(clip.patcher, "forced_hooks", None) is not None and getattr(clip, "use_clip_schedule", False):
        raise ValueError("MiniMax H3 Reference to Video with CodecOPSD does not support scheduled CLIP hooks.")
    # CLIP.encode_from_tokens: reset_clip_options, then the CLIP's own layer choice (CLIP Set Last Layer)
    layer, layer_idx = inner.options_default[0], inner.options_default[1]
    if getattr(clip, "layer_idx", None) is not None:
        layer, layer_idx = _layer_option(inner, layer, layer_idx, clip.layer_idx)
    clip.load_model(tokens)
    device = clip.patcher.load_device
    ctx = getattr(comfy.model_management, "cuda_device_context", None)
    with ctx(device) if ctx is not None else nullcontext():
        cond, pooled, extra = _encode_token_weights(inner, qwen, tokens[sd1.clip_name], device, layer, layer_idx,
                                                    keep_fn, state, precision == "bf16")
    out = {"pooled_output": pooled}
    out.update(extra)
    hooks = getattr(clip, "apply_hooks_to_conds", None)
    if hooks:
        out["hooks"] = hooks
    return [[cond, out]]


def _layer_option(inner, layer, layer_idx, new_idx):
    # SDClipModel.set_clip_options({"layer": new_idx})
    if isinstance(layer, list) or layer == "all":
        return layer, layer_idx
    if isinstance(new_idx, list):
        return new_idx, layer_idx
    if new_idx is None or abs(new_idx) > inner.num_layers:
        return "last", layer_idx
    return "hidden", new_idx


# ----------------------------------------------------------------------------------------------------------------
# comfy/sd1_clip.py + comfy/text_encoders/minimax.py: token weights, process_tokens, forward


def _gen_empty_tokens(special_tokens, length):
    start_token = special_tokens.get("start", None)
    end_token = special_tokens.get("end", None)
    pad_token = special_tokens.get("pad")
    output = []
    if start_token is not None:
        output.append(start_token)
    if end_token is not None:
        output.append(end_token)
    output += [pad_token] * (length - len(output))
    return output


def _encode_token_weights(inner, qwen, token_weight_pairs, device, layer, layer_idx, keep_fn, state, bf16):
    to_encode = list()
    max_token_len = 0
    has_weights = False
    for x in token_weight_pairs:
        tokens = list(map(lambda a: a[0], x))
        max_token_len = max(len(tokens), max_token_len)
        has_weights = has_weights or not all(map(lambda a: a[1] == 1.0, x))
        to_encode.append(tokens)

    sections = len(to_encode)
    if has_weights or sections == 0:
        to_encode.append(_gen_empty_tokens(inner.special_tokens, max_token_len))

    out, pooled, extra, tags = _forward(inner, qwen, to_encode, device, layer, layer_idx, keep_fn, state, bf16)
    first_pooled = None if pooled is None else pooled[0:1].to(device=comfy.model_management.intermediate_device())

    output = []
    for k in range(0, sections):
        z = out[k:k + 1]
        if has_weights:
            z_empty = out[-1]
            for i in range(len(z)):
                for j in range(len(z[i])):
                    weight = token_weight_pairs[k][j][1]
                    if weight != 1.0:
                        z[i][j] = (z[i][j] - z_empty[j]) * weight + z_empty[j]
        output.append(z)

    inter = comfy.model_management.intermediate_device()
    cond = out[-1:].to(device=inter) if len(output) == 0 else torch.cat(output, dim=-2).to(device=inter)
    result = {}
    for k, v in extra.items():
        if k == "attention_mask":
            v = v[:sections].flatten().unsqueeze(dim=0).to(device=inter)
        result[k] = v
    result["minimax_token_tags"] = tags  # MiniMaxH3ClipModel.encode_token_weights
    return cond, first_pooled, result


def _forward(inner, qwen, tokens, device, layer, layer_idx, keep_fn, state, bf16):
    embeds, attention_mask, num_tokens, embeds_info = _process_tokens(inner, qwen, tokens, device, bf16)
    attention_mask_model = attention_mask if inner.enable_attention_masks else None
    if isinstance(layer, list):
        intermediate_output = layer
    elif layer == "all":
        intermediate_output = "all"
    else:
        intermediate_output = layer_idx

    outputs, tags = _qwen_forward(qwen, attention_mask_model, embeds, intermediate_output,
                                  inner.layer_norm_hidden_state, embeds_info, keep_fn, state, bf16)
    z = outputs[0].float() if layer == "last" else outputs[1].float()
    if inner.zero_out_masked:
        z *= attention_mask.unsqueeze(-1).float()
    extra = {"attention_mask": attention_mask} if inner.return_attention_masks else {}
    return z, None, extra, tags


def _process_tokens(inner, qwen, tokens, device, bf16):
    end_token = inner.special_tokens.get("end", None)
    pad_token = inner.special_tokens.get("pad", -1)
    cmp_token = pad_token if end_token is None else end_token
    embed_tokens = qwen.model.embed_tokens

    embeds_out = []
    attention_masks = []
    num_tokens = []
    embeds_info = []

    for x in tokens:
        attention_mask = []
        tokens_temp = []
        other_embeds = []
        eos = False
        index = 0
        left_pad = False
        for y in x:
            if isinstance(y, numbers.Integral):
                token = int(y)
                if index == 0 and token == pad_token:
                    left_pad = True
                if eos or (left_pad and token == pad_token):
                    attention_mask.append(0)
                else:
                    attention_mask.append(1)
                    left_pad = False
                tokens_temp += [token]
                if not eos and token == cmp_token and not left_pad:
                    if end_token is None:
                        attention_mask[-1] = 0
                    eos = True
            else:
                other_embeds.append((index, y))
            index += 1

        tokens_embed = torch.tensor([tokens_temp], device=device, dtype=torch.long)
        tokens_embed = embed_tokens(tokens_embed, out_dtype=torch.float32)
        index = 0
        pad_extra = 0
        embeds_info = []
        for o in other_embeds:
            emb = o[1]
            if torch.is_tensor(emb):
                emb = {"type": "embedding", "data": emb}
            extra = None
            emb_type = emb.get("type", None)
            if emb_type == "embedding":
                emb = emb.get("data", None)
            else:
                emb, extra = _preprocess_embed(qwen, emb, device, bf16)
            if emb is None:
                index += -1
                continue

            ind = index + o[0]
            emb = emb.view(1, -1, emb.shape[-1]).to(device=device, dtype=torch.float32)
            emb_shape = emb.shape[1]
            if emb.shape[-1] == tokens_embed.shape[-1]:
                tokens_embed = torch.cat([tokens_embed[:, :ind], emb, tokens_embed[:, ind:]], dim=1)
                attention_mask = attention_mask[:ind] + [1] * emb_shape + attention_mask[ind:]
                index += emb_shape - 1
                embeds_info.append({"type": emb_type, "index": ind, "size": emb_shape, "extra": extra})
            else:
                index += -1
                pad_extra += emb_shape

        if pad_extra > 0:
            pad = torch.tensor([[inner.special_tokens["pad"]] * pad_extra], device=device, dtype=torch.long)
            tokens_embed = torch.cat([tokens_embed, embed_tokens(pad, out_dtype=torch.float32)], dim=1)
            attention_mask = attention_mask + [0] * pad_extra

        embeds_out.append(tokens_embed)
        attention_masks.append(attention_mask)
        num_tokens.append(sum(attention_mask))

    return (torch.cat(embeds_out), torch.tensor(attention_masks, device=device, dtype=torch.long), num_tokens,
            embeds_info)


def _preprocess_embed(qwen, embed, device, bf16):
    # MiniMaxQwen3VL.preprocess_embed / Qwen3VL.preprocess_embed
    if embed["type"] != "image":
        return None, None
    if embed.get("minimax_video_block", False):
        flatten, grid = process_video_block(embed["data"])
    else:
        flatten, grid = process_qwen2vl_images(embed["data"], patch_size=16, image_mean=QWEN_IMAGE_MEAN,
                                               image_std=QWEN_IMAGE_STD)
    x = flatten.to(device, dtype=torch.float32)
    if bf16:
        x = x.to(torch.bfloat16)
    merged, deepstack = _vision_forward(qwen.visual, x, grid)
    if bf16:
        merged, deepstack = merged.float(), [d.float() for d in deepstack]
    return merged, {"grid": grid, "deepstack": deepstack}


def process_video_block(frames, patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=3136,
                        max_pixels=12845056):
    """[2, H, W, C] frame pair -> (flatten_patches, grid_thw) with grid_t=1 (comfy/text_encoders/minimax.py)."""
    t, height, width, _ = frames.shape
    imgs = frames.permute(0, 3, 1, 2)
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    imgs = F.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    mean = torch.tensor(QWEN_IMAGE_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, device=imgs.device).view(1, 3, 1, 1)
    imgs = (imgs - mean) / std
    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    patches = imgs.reshape(1, temporal_patch_size, 3, grid_h // merge_size, merge_size,
                           patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten = patches.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    grid_thw = torch.stack([torch.tensor([1, grid_h, grid_w], device=frames.device, dtype=torch.long)])
    return flatten, grid_thw


def token_tags_from_embeds_info(seq_len, embeds_info):
    # the whole vision block is tag 0 (video modality), including the flanking vision start / end tokens
    tags = torch.ones(seq_len, dtype=torch.long)
    for e in embeds_info:
        if e.get("type") == "image":
            tags[max(0, e["index"] - 1):e["index"] + e["size"] + 1] = 0
    return tags


# ----------------------------------------------------------------------------------------------------------------
# comfy/text_encoders/qwen_vl.py


def smart_resize(height, width, factor, min_pixels, max_pixels):
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def process_qwen2vl_images(images, min_pixels=3136, max_pixels=12845056, patch_size=14, temporal_patch_size=2,
                           merge_size=2, image_mean=None, image_std=None, interpolation="bilinear"):
    if image_mean is None:
        image_mean = [0.48145466, 0.4578275, 0.40821073]
    if image_std is None:
        image_std = [0.26862954, 0.26130258, 0.27577711]
    images = images[..., :3]
    batch_size, height, width, channels = images.shape
    images = images.permute(0, 3, 1, 2)
    img = images[0]
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    img_resized = F.interpolate(img.unsqueeze(0), size=(h_bar, w_bar), mode=interpolation,
                                align_corners=False).squeeze(0)
    normalized = img_resized.clone()
    for c in range(3):
        normalized[c] = (img_resized[c] - image_mean[c]) / image_std[c]
    return qwen2vl_patchify(normalized.unsqueeze(0).repeat(temporal_patch_size, 1, 1, 1), patch_size,
                            temporal_patch_size, merge_size)


def qwen2vl_patchify(pixel_values, patch_size, temporal_patch_size, merge_size):
    grid_t = pixel_values.shape[0] // temporal_patch_size
    channel = pixel_values.shape[1]
    grid_h = pixel_values.shape[2] // patch_size
    grid_w = pixel_values.shape[3] // patch_size
    patches = pixel_values.reshape(grid_t, temporal_patch_size, channel, grid_h // merge_size, merge_size,
                                   patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten_patches = patches.reshape(grid_t * grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
    return flatten_patches, torch.tensor([[grid_t, grid_h, grid_w]], device=pixel_values.device, dtype=torch.long)


def qwen2vl_mrope_position_ids(embeds_info, seq_len, device):
    # (3, seq_len) T/H/W MRoPE position ids: text runs sequentially, each image span gets its grid positions
    position_ids = None
    offset = 0
    for e in embeds_info:
        if e.get("type") in ("image", "video"):
            extra = e.get("extra", None)
            grid = extra["grid"] if isinstance(extra, dict) else extra
            start = e.get("index")
            if position_ids is None:
                position_ids = torch.zeros((3, seq_len), device=device)
                position_ids[:, :start] = torch.arange(0, start, device=device)
            end = e.get("size") + start
            len_max = int(grid.max()) // 2
            start_next = len_max + start
            position_ids[:, end:] = torch.arange(start_next + offset, start_next + (seq_len - end) + offset, device=device)
            position_ids[0, start:end] = start + offset
            max_d = int(grid[0][1]) // 2
            position_ids[1, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(1).repeat(
                1, math.ceil((end - start) / max_d)).flatten(0)[:end - start]
            max_d = int(grid[0][2]) // 2
            position_ids[2, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(0).repeat(
                math.ceil((end - start) / max_d), 1).flatten(0)[:end - start]
            offset += len_max - (end - start)
    return position_ids


# ----------------------------------------------------------------------------------------------------------------
# rope (comfy/text_encoders/llama.py)


def precompute_freqs_cis(head_dim, position_ids, theta, rope_scale=None, rope_dims=None, device=None,
                         interleaved_mrope=False):
    if not isinstance(theta, list):
        theta = [theta]
    out = []
    for index, t in enumerate(theta):
        theta_numerator = torch.arange(0, head_dim, 2, device=device).float()
        inv_freq = 1.0 / (t ** (theta_numerator / head_dim))
        if rope_scale is not None:
            if isinstance(rope_scale, list):
                inv_freq /= rope_scale[index]
            else:
                inv_freq /= rope_scale
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        if rope_dims is not None and position_ids.shape[0] > 1 and interleaved_mrope:
            # Qwen3-VL interleaved MRoPE: T-freqs by default, H/W replace every 3rd dim
            freqs_inter = freqs[0].clone()
            for axis_idx, offset in ((1, 1), (2, 2)):
                length = rope_dims[axis_idx] * 3
                idx = slice(offset, length, 3)
                freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
            emb = torch.cat((freqs_inter, freqs_inter), dim=-1)
            cos = emb.cos().unsqueeze(0)
            sin = emb.sin().unsqueeze(0)
        else:
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
            if rope_dims is not None and position_ids.shape[0] > 1:
                mrope_section = rope_dims * 2
                cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(0)
                sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(0)
            else:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
        sin_split = sin.shape[-1] // 2
        out.append((cos, sin[..., :sin_split], -sin[..., sin_split:]))
    return out[0] if len(out) == 1 else out


def rope_matrix(freqs_cis):
    if torch.is_tensor(freqs_cis):
        return freqs_cis
    cos, sin, neg_sin = freqs_cis
    half = sin.shape[-1]
    matrix = torch.stack((cos[..., :half], neg_sin, sin, cos[..., half:]), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def _rope_split_half_torch(xq, xk, matrix):
    # the same product as comfy_kitchen.apply_rope_split_half, in PyTorch (used only without comfy_kitchen)
    def rot(x):
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        o1 = matrix[..., 0, 0] * x1 + matrix[..., 0, 1] * x2
        o2 = matrix[..., 1, 0] * x1 + matrix[..., 1, 1] * x2
        return torch.cat((o1, o2), dim=-1).to(x.dtype)
    return rot(xq), rot(xk)


def apply_rope(xq, xk, freqs_cis):
    matrix = rope_matrix(freqs_cis)
    if matrix.ndim == 5:
        matrix = matrix.unsqueeze(0)
    q_ndim, k_ndim = xq.ndim, xk.ndim
    if q_ndim == 3:
        xq = xq.unsqueeze(0)
    if k_ndim == 3:
        xk = xk.unsqueeze(0)
    if comfy_kitchen is not None:
        xq, xk = comfy_kitchen.apply_rope_split_half(xq, xk, matrix)
    else:
        xq, xk = _rope_split_half_torch(xq, xk, matrix)
    if q_ndim == 3:
        xq = xq.squeeze(0)
    if k_ndim == 3:
        xk = xk.squeeze(0)
    return xq, xk


# ----------------------------------------------------------------------------------------------------------------
# vision tower (comfy/text_encoders/qwen35.py Qwen35VisionModel + qwen3vl.py DeepStack)


def _vision_rot_pos_emb(vis, grid_thw):
    merge_size = VISION_MERGE
    grid_thw_list = grid_thw.tolist()
    max_hw = max(max(h, w) for _, h, w in grid_thw_list)
    inv_freq = vis.rotary_pos_emb.inv_freq
    seq = torch.arange(max_hw, device=inv_freq.device, dtype=inv_freq.dtype)
    freq_table = torch.outer(seq, inv_freq)
    device = freq_table.device
    total_tokens = sum(int(t * h * w) for t, h, w in grid_thw_list)
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)
    offset = 0
    for num_frames, height, width in grid_thw_list:
        num_frames, height, width = int(num_frames), int(height), int(width)
        merged_h, merged_w = height // merge_size, width // merge_size
        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_row = torch.arange(merge_size, device=device)
        intra_col = torch.arange(merge_size, device=device)
        row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
        col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]
        row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        coords = torch.stack((row_idx, col_idx), dim=-1)
        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)
        num_tokens = coords.shape[0]
        pos_ids[offset:offset + num_tokens] = coords
        offset += num_tokens
    return freq_table[pos_ids].flatten(1)


def _vision_pos_embed(vis, grid_thw):
    grid_thw_list = grid_thw.tolist()
    grid_ts = [int(row[0]) for row in grid_thw_list]
    grid_hs = [int(row[1]) for row in grid_thw_list]
    grid_ws = [int(row[2]) for row in grid_thw_list]
    side = int(VISION_POSITIONS ** 0.5)
    device = vis.pos_embed.weight.device
    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]
    for t, h, w in grid_thw_list:
        h, w = int(h), int(w)
        h_idxs = torch.linspace(0, side - 1, h, device=device)
        w_idxs = torch.linspace(0, side - 1, w, device=device)
        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=side - 1)
        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor
        base_h = h_idxs_floor * side
        base_h_ceil = h_idxs_ceil * side
        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for j in range(4):
            idx_list[j].extend(indices[j].tolist())
            weight_list[j].extend(weights[j].tolist())
    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=vis.pos_embed.weight.dtype, device=device)
    pos_embeds = vis.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])
    merge_size = VISION_MERGE
    permuted = []
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
                     .permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
        permuted.append(pos_embed)
    return torch.cat(permuted)


def _vision_attention(attn, x, cu_seqlens, position_embeddings, optimized_attention):
    seq_length = x.shape[0]
    q, k, v = attn.qkv(x).reshape(seq_length, 3, VISION_HEADS, -1).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rope(q, k, position_embeddings)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    outs = []
    for qs, ks, vs in zip(torch.split(q, lengths, dim=0), torch.split(k, lengths, dim=0), torch.split(v, lengths, dim=0)):
        qs = qs.transpose(0, 1).unsqueeze(0)
        ks = ks.transpose(0, 1).unsqueeze(0)
        vs = vs.transpose(0, 1).unsqueeze(0)
        outs.append(optimized_attention(qs, ks, vs, VISION_HEADS, skip_reshape=True))
    out = torch.cat(outs, dim=1).reshape(seq_length, -1)
    return attn.proj(out)


def _vision_block(blk, x, cu_seqlens, position_embeddings, optimized_attention):
    x = x + _vision_attention(blk.attn, blk.norm1(x), cu_seqlens, position_embeddings, optimized_attention)
    return x + blk.mlp.linear_fc2(F.gelu(blk.mlp.linear_fc1(blk.norm2(x)), approximate="tanh"))


def _merge(merger, x, post_norm):
    # Qwen35VisionPatchMerger (norm before the 2x2 merge) / Qwen3VLDeepstackMerger (norm after it)
    merge_dim = VISION_HIDDEN * VISION_MERGE ** 2
    x = merger.norm(x.view(-1, merge_dim)) if post_norm else merger.norm(x).view(-1, merge_dim)
    return merger.linear_fc2(F.gelu(merger.linear_fc1(x)))


def _vision_forward(vis, x, grid_thw):
    pe = vis.patch_embed
    x = pe.proj(x.view(-1, VISION_IN_CHANNELS, VISION_TEMPORAL_PATCH, VISION_PATCH, VISION_PATCH)).view(-1, VISION_HIDDEN)
    x = x + _vision_pos_embed(vis, grid_thw).to(x.device)
    rotary_pos_emb = _vision_rot_pos_emb(vis, grid_thw).to(x.device)
    seq_len = x.shape[0]
    x = x.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    cos = emb.cos().unsqueeze(-2)
    sin = emb.sin().unsqueeze(-2)
    sin_half = sin.shape[-1] // 2
    position_embeddings = (cos, sin[..., :sin_half], -sin[..., sin_half:])
    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(dim=0, dtype=torch.int32)
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
    optimized_attention = optimized_attention_for_device(x.device, mask=False, small_input=True)
    deepstack = []
    for layer_num, blk in enumerate(vis.blocks):
        x = _vision_block(blk, x, cu_seqlens, position_embeddings, optimized_attention)
        if layer_num in DEEPSTACK_INDEXES:
            deepstack.append(_merge(vis.deepstack_merger_list[DEEPSTACK_INDEXES.index(layer_num)], x, True))
    return _merge(vis.merger, x, False), deepstack


# ----------------------------------------------------------------------------------------------------------------
# language model (MiniMaxQwen3VL.forward / Qwen3VL.forward / Llama2_.forward, encode path), with the VLM drop


def build_image_inputs(embeds, embeds_info):
    """(position_ids, visual_pos_masks, deepstack) of the prompt (Qwen3VL.build_image_inputs)."""
    images = sorted([e for e in embeds_info if e.get("type") == "image"], key=lambda e: e["index"])
    if len(images) == 0:
        return None, None, None
    device = embeds.device
    seq = embeds.shape[1]
    position_ids = qwen2vl_mrope_position_ids(embeds_info, seq, device)
    visual_pos_masks = torch.zeros((1, seq), dtype=torch.bool, device=device)
    deepstack = None
    for e in images:
        start = e["index"]
        end = e["size"] + start
        visual_pos_masks[0, start:end] = True
        ds = e["extra"]["deepstack"]
        if deepstack is None:
            deepstack = [d for d in ds]
        else:
            deepstack = [torch.cat([deepstack[i], ds[i]], dim=0) for i in range(len(ds))]
    return position_ids, visual_pos_masks, deepstack


def _qwen_forward(qwen, attention_mask, embeds, intermediate_output, final_layer_norm_intermediate, embeds_info,
                  keep_fn, state, bf16):
    """((hidden, intermediate), token tags) of the language model on `embeds`, with the VLM drop when `keep_fn`."""
    seq = embeds.shape[1]
    tags = token_tags_from_embeds_info(seq, embeds_info)
    position_ids, vis, deepstack = build_image_inputs(embeds, embeds_info)
    if keep_fn is not None:
        state["text_rows"] = None
    if keep_fn is not None and vis is not None:
        images = sorted([e for e in embeds_info if e.get("type") == "image"], key=lambda e: e["index"])
        grids = []
        for e in images:
            g = e["extra"]["grid"]
            g = g[0] if g.ndim == 2 else g
            grids.append((int(g[1]), int(g[2])))
        keep = keep_fn(grids).to(embeds.device)
        if int(vis.sum()) != keep.numel():
            raise ValueError(f"{keep.numel()} vision keeps for {int(vis.sum())} vision tokens")
        rows = torch.ones(seq, dtype=torch.bool, device=embeds.device)
        rows[vis[0]] = keep
        state["text_rows"] = rows.cpu()
        state["vision_kept"], state["vision_total"] = int(keep.sum()), int(keep.numel())
        tags = tags[rows.cpu()]
        if attention_mask is not None:
            attention_mask = attention_mask[:, rows]
        embeds, position_ids, vis = embeds[:, rows], position_ids[..., rows], vis[:, rows]
        deepstack = [d[keep] for d in deepstack]
    dtype = torch.float32
    if bf16:
        embeds, dtype = embeds.to(torch.bfloat16), torch.bfloat16
    out = _llm_forward(qwen.model, attention_mask, embeds, intermediate_output, final_layer_norm_intermediate, dtype,
                       position_ids, deepstack, vis)
    if bf16:
        out = tuple(o.float() if torch.is_tensor(o) and o.is_floating_point() else o for o in out)
    return out, tags


def _attention(attn, x, mask, freqs_cis, optimized_attention):
    batch_size, seq_length, _ = x.shape
    if hasattr(attn, "qkv_proj"):  # merged layout (not in the H3 VLM files we know, kept as ComfyUI has it)
        xq, xk, xv = attn.qkv_proj(x).split((NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM), dim=-1)
    else:
        xq = attn.q_proj(x)
        xk = attn.k_proj(x)
        xv = attn.v_proj(x)
    xq = xq.view(batch_size, seq_length, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    xk = xk.view(batch_size, seq_length, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    xv = xv.view(batch_size, seq_length, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    xq = attn.q_norm(xq)
    xk = attn.k_norm(xk)
    xq, xk = apply_rope(xq, xk, freqs_cis=freqs_cis)
    gqa = {"enable_gqa": True} if NUM_HEADS != NUM_KV_HEADS else {}
    output = optimized_attention(xq, xk, xv, NUM_HEADS, mask=mask, skip_reshape=True, **gqa)
    return attn.o_proj(output)


def _mlp(mlp, x):
    if hasattr(mlp, "gate_up_proj"):  # merged layout, see _attention
        gate, up = mlp.gate_up_proj(x).chunk(2, dim=-1)
        return mlp.down_proj(F.silu(gate) * up)
    return mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


def _block(layer, x, mask, freqs_cis, optimized_attention):
    output = x
    residual = x
    x = layer.input_layernorm(x)
    x = _attention(layer.self_attn, x, mask, freqs_cis, optimized_attention)
    x = residual + x
    residual = x
    x = layer.post_attention_layernorm(x)
    x = _mlp(layer.mlp, x)
    return torch.add(residual, x, out=output)


def _llm_forward(model, attention_mask, embeds, intermediate_output, final_layer_norm_intermediate, dtype,
                 position_ids, deepstack_embeds, visual_pos_masks):
    x = embeds
    seq_len = x.shape[1]
    if position_ids is None:
        position_ids = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
    freqs_cis = precompute_freqs_cis(HEAD_DIM, position_ids, ROPE_THETA, None, ROPE_DIMS, interleaved_mrope=True,
                                     device=x.device)

    mask = None
    if attention_mask is not None:
        mask = 1.0 - attention_mask.to(x.dtype).reshape((attention_mask.shape[0], 1, -1, attention_mask.shape[-1])).expand(
            attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
        mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(x.dtype).min / 4)
    if seq_len > 1:
        causal_mask = torch.empty(seq_len, seq_len, dtype=x.dtype, device=x.device).fill_(torch.finfo(x.dtype).min / 4).triu_(1)
        if mask is not None:
            mask += causal_mask
        else:
            mask = causal_mask
    optimized_attention = optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)

    intermediate = None
    all_intermediate = None
    only_layers = None
    if intermediate_output is not None:
        if isinstance(intermediate_output, list):
            all_intermediate = []
            only_layers = set(intermediate_output)
        elif intermediate_output == "all":
            all_intermediate = []
            intermediate_output = None
        elif intermediate_output < 0:
            intermediate_output = len(model.layers) + intermediate_output

    for i, layer in enumerate(model.layers):
        if all_intermediate is not None and (only_layers is None or i in only_layers):
            all_intermediate.append(x.unsqueeze(1).clone())
        x = _block(layer, x, mask, freqs_cis, optimized_attention)
        # DeepStack: per-layer visual features added at the vision positions of the first layers
        if deepstack_embeds is not None and i < len(deepstack_embeds):
            x[visual_pos_masks] = x[visual_pos_masks] + deepstack_embeds[i].to(x)
        if i == intermediate_output:
            intermediate = x.clone()

    norm = getattr(model, "norm", None)  # None for the H3 VLM (no final norm)
    if norm is not None:
        x = norm(x)
    if all_intermediate is not None:
        if only_layers is None or (len(model.layers) in only_layers):
            all_intermediate.append(x.unsqueeze(1).clone())
        intermediate = torch.cat(all_intermediate, dim=1)
    if intermediate is not None and final_layer_norm_intermediate and norm is not None:
        intermediate = norm(intermediate)
    return x, intermediate
