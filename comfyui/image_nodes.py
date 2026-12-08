"""The two CodecOPSD nodes for ComfyUI's native MiniMax-H3-Image (prompt + reference pictures -> image), the image
counterparts of the Ref2VA nodes in nodes.py (V3 schema, as comfy_extras/nodes_minimax_h3.py).

- "MiniMax H3 Image Conditioning with CodecOPSD" (node id CodecOPSDImageConditioning) replaces ComfyUI's
  "MiniMax H3 Image Conditioning" (MiniMaxH3ImageConditioning): the same inputs, outputs and reference sizing (the VAE
  copy of a picture at a short edge within 1024-2048, the VLM copy at a short edge of 1024, both by ComfyUI's lanczos
  resize), plus codec pruning of every picture's VAE copy on CPU threads while the VAE encodes, and the VLM drop: the
  VLM reads only the vision tokens codec pruning keeps for it (the picture thresholds x 0.25 OR the DiT's mask), as the
  CodecOPSD pipeline does (src/codecopsd/pipelines/minimax_h3_image). The VLM encode is our copy of ComfyUI's (vlm.py),
  in float32 by default as ComfyUI runs it. The keep masks ride inside the conditioning (each "minimax_refs" block).
  Its `vae` input takes the MiniMax-H3-Image VAE (ComfyUI's own encode, as the official node) or TAEH3, the tiny H3
  VAE (the Extra Acceleration workflow: our copy of ComfyUI's TAEH3 encode, vae_encode.py, as the Ref2VA node runs it;
  the image VAE's encoder is the H3 video VAE's encoder, so TAEH3 encodes for it too).
- "CodecOPSD Image LoRA" (node id CodecOPSDImageLoRA, MODEL -> MODEL) applies our H3-Image LoRA to the reference
  picture rows only and drops the tokens the masks drop (image_patch.py); sage_attention on (optional, off in our
  workflows) runs the DiT attention with SageAttention when it is installed.

codec_pruning off and no CodecOPSD Image LoRA runs the official node's input (float32 VLM).
"""

import time
from concurrent.futures import ThreadPoolExecutor

import torch

import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import folder_paths
import node_helpers
import nodes as comfy_nodes
from comfy_api.latest import io

from . import codecopsd_glue as glue
from . import image_patch
from . import patch
from . import vae_encode
from . import vlm
from .nodes import _load_lora

IMAGE = glue.load_config("minimax_h3_image")  # codecopsd_lib/configs/minimax_h3_image.yaml (src/codecopsd/configs)
PRUNE_KIND = IMAGE["references"]["prune_kind"]  # "image": one intra frame, codec_pruning.yaml kinds.image

# Copied from ComfyUI v0.47.0 comfy_extras/nodes_minimax_h3.py (CANVAS_MULTIPLE, IMAGE_SIZE, IMAGE_REF_SHORT_EDGE,
# IMAGE_REF_VAE_MAX_SHORT_EDGE, _resize, _size_short_edge, _resize_to, the picture order of _image_refs), so the
# pictures are sized exactly as the official node sizes them. These equal our config (minimax_h3_image.yaml:
# canvas.multiple 32, default_size 2048 x 2048, vae_short_edge [1024, 2048], vision_short_edge [1024, 1024]).
CANVAS_MULTIPLE = 32
IMAGE_SIZE = 2048
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048
PICTURE_LABEL = "Picture %d: "  # the label MiniMaxH3ImageConditioning tokenizes before each picture

PRUNING = ["default", "off"]
VLM_PRECISION = ["fp32", "bf16"]  # fp32 first: the official node's precision is the default here
DISPLAY_NAME = "MiniMax H3 Image Conditioning with CodecOPSD"


def _size_short_edge(width, height, low, high):
    """Aspect-preserving scale putting the short edge inside [low, high], rounded to the canvas grid."""
    scale = min(max(min(width, height), low), high) / min(width, height)
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def vae_size(width, height):
    return _size_short_edge(width, height, IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)


def vision_size(width, height):
    return _size_short_edge(width, height, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)


def _resize_to(image, size):
    """IMAGE [B, H, W, C] -> [B, size[1], size[0], 3] by ComfyUI's lanczos (an image already at its size is kept)."""
    if (image.shape[2], image.shape[1]) == size:
        return image[..., :3]
    samples = image[..., :3].movedim(-1, 1)
    return comfy.utils.common_upscale(samples, size[0], size[1], "lanczos", "disabled").movedim(1, -1)


def prepare_pictures(images):
    """The node's `images` (Autogrow dict) -> (pictures, VAE copies, VLM copies), image_1 first, as the official node:
    the first frame of each input, the VAE copy at a short edge within 1024-2048, the VLM copy at a short edge of
    1024 (IMAGE [1, H, W, 3] each)."""
    names = sorted(images or {}, key=lambda name: int(name.rsplit("_", 1)[-1]))
    pictures = [images[name][:1] for name in names if images[name] is not None]
    vae_copies = [_resize_to(p, vae_size(p.shape[2], p.shape[1])) for p in pictures]
    vision_copies = [_resize_to(p, vision_size(p.shape[2], p.shape[1])) for p in pictures]
    return pictures, vae_copies, vision_copies


def submit_prunes(pool, vae_copies, vlm_on):
    """Futures of codec pruning's `PruneMasks` per picture, from the uint8 bytes of its VAE copy (ComfyUI's lanczos
    output is the 8-bit PIL result / 255, so rounding gives back the exact bytes the CodecOPSD pipeline prunes), cut to
    whole 32 px tokens as the pipeline cuts them (a no-op here: the official sizing gives multiples of 32). `vlm_on`:
    also the VLM's mask (the picture thresholds x codec_pruning.yaml vlm_drop.picture_threshold_scale, OR the DiT's)."""
    futures = []
    for x in vae_copies:
        rgb = glue.to_uint8(x[0])
        rgb = rgb[: rgb.shape[0] // 32 * 32, : rgb.shape[1] // 32 * 32]
        cond = torch.from_numpy(rgb).permute(2, 0, 1)
        futures.append(glue.gazer.submit_prune(pool, cond, PRUNE_KIND, glue.gazer.MINIMAX_H3, None, vlm=vlm_on))
    return futures


def vlm_keep_fn(masks):
    """keep_fn of vlm.encode: bool over every vision token of the presentation (one vision block per picture, in
    order), each picture's VLM mask carried from the DiT's token grid to the VLM's merged grid (a vision token is kept
    when any DiT token it overlaps is kept; one to one when the grids agree), as the pipeline's vision_token_keep."""
    return lambda grids: glue.vision_block_keeps([("image", None)] * len(masks), [m.vlm_keep for m in masks], grids)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CodecOPSDImageConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CodecOPSDImageConditioning",
            display_name=DISPLAY_NAME,
            category="model/conditioning/minimax",
            description="ComfyUI's MiniMax H3 Image Conditioning with CodecOPSD codec pruning of the pictures (on the "
                        "CPU during the VAE encode) and the VLM drop. Same inputs and picture sizing as the official "
                        "node. Use with the CodecOPSD Image LoRA node on the model. codec_pruning off (and no "
                        "CodecOPSD Image LoRA) runs the official node's input.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="The MiniMax-H3-Image VAE, or TAEH3 (taeh3.safetensors, the Extra Acceleration workflow: a faster reference encode). With it the pictures are also anchored as reference latents (and codec pruning applies), without it they only condition the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=0, min=0, max=comfy_nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the width of image_1 after its reference scaling, or 2048 without images. The model is tuned for 2048x2048 pixels of area"),
                io.Int.Input("height", default=0, min=0, max=comfy_nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the height of image_1 after its reference scaling, or 2048 without images."),
                io.Combo.Input("codec_pruning", options=PRUNING, default="default",
                               tooltip="default: drop the tokens of each picture the codec finds redundant\n  (codec_pruning.yaml image thresholds, as our LoRA was trained)\noff: keep every token (the official input)"),
                io.Boolean.Input("vlm_drop", default=True,
                                 tooltip="The VLM reads only the kept vision tokens,\nas our LoRA was trained"),
                io.Combo.Input("vlm_precision", options=VLM_PRECISION, default=VLM_PRECISION[0], optional=True,
                               tooltip="fp32 (default): ComfyUI's default for text encoders (float32), as the official node\nbf16: the VLM computes in bfloat16, as MiniMax and our Space run it (faster)"),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("image", tooltip="Reference picture, <Picture n> in the prompt; image_1 is the picture to edit."), prefix="image_", min=0, max=100)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, codec_pruning="default", vlm_drop=True,
                vlm_precision=VLM_PRECISION[0], vae=None, images=None) -> io.NodeOutput:
        t0 = time.perf_counter()
        try:  # a clear error for any other text encoder, before any work
            vlm.check_clip(clip)
        except ValueError as e:
            raise ValueError(str(e).replace("MiniMax H3 Reference to Video with CodecOPSD", DISPLAY_NAME)) from None
        pictures, vae_copies, vision_copies = prepare_pictures(images)
        t_prep = time.perf_counter() - t0

        # the masks are on the DiT's token grid of the VAE copy: no VAE, no reference rows to prune
        prune = codec_pruning != "off" and len(pictures) > 0 and vae is not None
        problem = glue.reader_problem() if prune else None
        if problem:
            raise RuntimeError(f"CodecOPSD: {problem}.")
        vlm_on = bool(vlm_drop) and prune

        pool = ThreadPoolExecutor(max(1, min(8, len(pictures))), thread_name_prefix="codecopsd_gaze")
        tg = time.perf_counter()
        futures = submit_prunes(pool, vae_copies, vlm_on) if prune else []
        gaze_end = [0.0]
        for f in futures:
            f.add_done_callback(lambda _: gaze_end.__setitem__(0, max(gaze_end[0], time.perf_counter() - tg)))

        # VAE encode on the GPU while the CPU prunes: the official node's encode (unchanged) for the image VAE; TAEH3
        # (Extra Acceleration) through our copy of ComfyUI's TAEH3 encode, as the Ref2VA node runs it
        t1 = time.perf_counter()
        refs = []
        encoder = None if vae is None else "taeh3" if vae_encode.kind(vae) == "taeh3" else "vae"
        if vae is not None:
            for x in vae_copies:
                z = vae_encode.encode(vae, x) if encoder == "taeh3" else vae.encode(x)
                refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})
        _sync()
        t_vae = time.perf_counter() - t1

        t2 = time.perf_counter()
        masks = [f.result() for f in futures]
        pool.shutdown(wait=True)
        t_wait = time.perf_counter() - t2

        # VLM encode (our copy of ComfyUI's, vlm.py) with the VLM drop
        t3 = time.perf_counter()
        state = {}
        tokens = clip.tokenize(prompt, images=vision_copies, picture_label=PICTURE_LABEL)
        cond = vlm.encode(clip, tokens, vlm_keep_fn(masks) if vlm_on else None, state, vlm_precision)
        _sync()
        t_vlm = time.perf_counter() - t3

        text_rows = state.get("text_rows")
        if prune:
            for blk, m in zip(refs, masks, strict=True):
                rows = (blk["latent_h"] // 2) * (blk["latent_w"] // 2)
                if m.keep.numel() != rows:
                    raise ValueError(f"CodecOPSD: a keep mask of {m.keep.numel()} tokens for a picture of {rows} DiT tokens")
                blk["codecopsd"] = {"keep": m.keep.reshape(-1).clone(), "text_rows": text_rows}
        kept, total = glue.kept_share([m.keep for m in masks]) if prune else (0, 0)
        summary = {"pruning": codec_pruning if prune else "off", "vlm_drop": vlm_on, "kept": kept, "total": total}
        if refs:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs, "codecopsd": summary})
        if not (width and height):  # as the official node: image_1's VAE copy size, or 2048 x 2048
            size = vae_size(pictures[0].shape[2], pictures[0].shape[1]) if pictures else (IMAGE_SIZE, IMAGE_SIZE)
            width, height = width or size[0], height or size[1]
        latent = torch.zeros([1, 24, 1, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        glue.log_stage({
            "stage": "image_encode", "pruning": summary["pruning"], "vlm_drop": vlm_on, "vlm_precision": vlm_precision,
            "ref_encoder": encoder,
            "pictures": [f"{x.shape[1]}x{x.shape[2]}" for x in vae_copies],
            "vlm_pictures": [f"{x.shape[1]}x{x.shape[2]}" for x in vision_copies],
            "kept_per_picture": [int(m.keep.sum()) for m in masks],
            "vlm_kept_per_picture": [int(m.vlm_keep.sum()) for m in masks] if vlm_on else None,
            "prepare_s": round(t_prep, 4), "gaze_s": round(gaze_end[0], 4), "vae_s": round(t_vae, 4),
            "gaze_wait_s": round(t_wait, 4), "vlm_s": round(t_vlm, 4), "node_s": round(time.perf_counter() - t0, 4),
            "ref_tokens_kept": kept, "ref_tokens": total, "output": f"{height}x{width}",
            "text_rows": None if text_rows is None else int(text_rows.sum()),
            "text_rows_full": None if text_rows is None else int(text_rows.numel()),
            "vision_kept": state.get("vision_kept"), "vision_total": state.get("vision_total")})
        return io.NodeOutput(cond, {"samples": latent})


class CodecOPSDImageLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CodecOPSDImageLoRA",
            display_name="CodecOPSD Image LoRA",
            category="model/patch/minimax",
            description="Our CodecOPSD H3-Image LoRA on the reference picture rows only, plus the codec token drop of "
                        "the MiniMax H3 Image Conditioning with CodecOPSD node.",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras"),
                               default="codecopsd_minimax_h3_image.safetensors"),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01),
                io.Boolean.Input("sage_attention", default=False, optional=True,
                                 tooltip="on (optional): the DiT attention runs with SageAttention when "
                                         "the sageattention package is installed (RTX 30 series or newer), for this "
                                         "model only, without --use-sage-attention\noff (default): ComfyUI's own "
                                         "attention setting"),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name, strength=1.0, sage_attention=False) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        dm = model.model.diffusion_model
        if not hasattr(dm, "blocks") or type(dm).__name__ != "MiniMaxH3ImageModel":
            raise ValueError("CodecOPSD Image LoRA needs the MiniMax-H3-Image diffusion model")
        lora, patcher, meta = _load_lora(path, strength, len(dm.blocks))
        if meta.get("model", "image") != "image":
            raise ValueError(f"{lora_name} is a CodecOPSD {meta['model']} LoRA; this node takes the H3-Image one "
                             "(codecopsd_minimax_h3_image.safetensors)")
        m = model.clone()
        wrapper = image_patch.SageImageDropWrapper() if sage_attention else image_patch.ImageDropWrapper()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "codecopsd", wrapper)
        for i in range(len(dm.blocks)):
            m.set_model_patch_replace(patch.BlockPatch(lora, patcher, i), "dit", "double_block", i)
        glue.log_stage({"stage": "image_lora", "file": lora_name, "gazer": meta.get("gazer"),
                        "vlm_drop": meta.get("vlm_drop"), "blocks": len(lora.blocks),
                        "bf16_mib": round(lora.bytes() / 2**20, 1), "patcher": type(patcher).__name__,
                        "sage_attention": sage_attention})
        return io.NodeOutput(m)


IMAGE_NODES = [CodecOPSDImageConditioning, CodecOPSDImageLoRA]
