"""The two CodecOPSD nodes for ComfyUI's native MiniMax-H3 Ref2VA (V3 schema, as comfy_extras/nodes_minimax_h3.py).

- "MiniMax H3 Reference to Video with CodecOPSD" (node id CodecOPSDRef2VAEncode) replaces "MiniMax H3 Reference to
  Video": references sized by mode (Adjusted (CodecOPSD), the default, as the CodecOPSD app sizes them; Official;
  Original: codecopsd_glue.SIZE_MODES), codec pruning started on CPU threads first, the VAE encode on the GPU
  meanwhile, then the VLM encode with the VLM drop. The VAE encode (vae_encode.py) and the VLM encode (vlm.py) are our
  own copies of ComfyUI's, run on the modules the stock loaders return. The keep masks ride inside the conditioning
  (each "minimax_refs" block), so no extra link is needed. A reference video is ComfyUI's own Load Video output (VIDEO,
  decoded here the app's way) or any IMAGE frames.
- "CodecOPSD LoRA" (MODEL -> MODEL) applies our LoRA to the selected rows and drops the tokens the masks drop.
- "Save Video (fast)" (node id FastSaveVideoCodecOPSD) writes the same MP4 as ComfyUI's Save Video, faster
  (save_video.py: YUV conversion on the GPU, NVENC when the GPU has it, else libx264 at a faster preset).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import comfy.model_management
import comfy.patcher_extension
import folder_paths
import node_helpers
import nodes as comfy_nodes
from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, InputImpl, Types, io, ui

from . import codecopsd_glue as glue
from . import patch
from . import save_video
from . import vae_encode
from . import vlm
from .h3_helpers import FPS, empty_av_latent, encode_ref_audio

PRUNING = ["default", "priority", "threshold", "off"]
VLM_PRECISION = list(vlm.PRECISIONS)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


_FRAMES_CACHE = {}


def _video_frames(video, frame_count):
    """uint8 frames [T, H, W, 3] at 24 fps of one reference video input, at most `frame_count` of them (the encode keeps
    no more). A VIDEO backed by a file (ComfyUI's Load Video) is decoded as the CodecOPSD app decodes it, so the codec
    masks equal the app's; it is kept for the next run (a prompt edit does not decode again). IMAGE frames are used
    as they come (ComfyUI's own H.264 to float RGB decode moves a few percent of the video masks)."""
    if isinstance(video, torch.Tensor):
        return glue.to_uint8(video)
    source = video.get_stream_source() if hasattr(video, "get_stream_source") else None
    if not isinstance(source, str):  # in-memory video: its frames at its own rate, brought to 24 fps
        parts = video.get_components()
        return glue.to_fps(glue.to_uint8(parts.images), float(parts.frame_rate))[:frame_count]
    key = (os.path.realpath(source), os.path.getmtime(source), frame_count)
    if key not in _FRAMES_CACHE:
        if len(_FRAMES_CACHE) >= 3:
            _FRAMES_CACHE.pop(next(iter(_FRAMES_CACHE)))
        _FRAMES_CACHE[key] = glue.load_video(source, frame_count)[0]
    return _FRAMES_CACHE[key]


class CodecOPSDRef2VAEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CodecOPSDRef2VAEncode",
            display_name="MiniMax H3 Reference to Video with CodecOPSD",
            category="model/conditioning/minimax",
            description="ComfyUI's MiniMax H3 Reference to Video with CodecOPSD codec pruning: codec pruning on the "
                        "CPU during the VAE encode, VLM drop, and a choice of reference sizing. Use with the CodecOPSD "
                        "LoRA node on the model. codec_pruning off + both sizes Official (and no CodecOPSD LoRA) runs "
                        "the official node's input.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it references only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=864, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=480, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, snapped up to the 17k+5 grid"),
                io.Combo.Input("codec_pruning", options=PRUNING, default="default",
                               tooltip="default: drop 66 % of each video at 480p (70 % at 768p),\n  or more where the codec finds more redundancy\npriority: drop exactly the drop rate of each video\nthreshold: drop what the codec finds redundant\noff: keep every token (the official input)"),
                io.Int.Input("drop_rate", display_name="drop rate (%)", default=66, min=5, max=95, step=1,
                             tooltip="Percent of each video dropped (priority only)"),
                io.Boolean.Input("vlm_drop", default=True,
                                 tooltip="The VLM reads only the kept tokens,\nas our LoRA was trained"),
                io.Combo.Input("picture_size", options=glue.SIZE_MODES, default=glue.SIZE_MODES[0], optional=True,
                               tooltip="Adjusted (CodecOPSD): short edge kept within 1024-2048\nOfficial setting: as ComfyUI's node (the output's pixel area)\nExact input size: the picture's own size"),
                io.Combo.Input("video_size", options=glue.SIZE_MODES, default=glue.SIZE_MODES[0], optional=True,
                               tooltip="Adjusted (CodecOPSD): at the output size\nOfficial setting: as ComfyUI's node (768p)\nExact input size: the video's own size"),
                io.Combo.Input("vlm_precision", options=VLM_PRECISION, default=VLM_PRECISION[0], optional=True,
                               tooltip="bf16: the VLM computes in bfloat16, as MiniMax and our Space run it (about 4x faster)\nfp32: ComfyUI's default for text encoders (float32)"),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref_image", tooltip="Reference picture (kept at its own short edge within 1024-2048)"),
                    prefix="ref_image_", min=0, max=9)),
                io.Autogrow.Input("ref_videos", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.MultiType.Input("ref_video", [io.Video, io.Image],
                                             tooltip="Reference video: Load Video's VIDEO (decoded as the CodecOPSD app does, at 24 fps) or IMAGE frames at 24 fps"),
                    prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_video_audios", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Audio.Input("ref_video_audio", tooltip="Soundtrack of the same-numbered reference video"),
                    prefix="ref_video_audio_", min=0, max=3)),
                io.Autogrow.Input("ref_audios", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio"),
                    prefix="ref_audio_", min=0, max=3)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, codec_pruning="default", drop_rate=66, vlm_drop=True,
                picture_size=glue.SIZE_MODES[0], video_size=glue.SIZE_MODES[0], vlm_precision=VLM_PRECISION[0], vae=None, audio_vae=None, ref_images=None, ref_videos=None, ref_video_audios=None,
                ref_audios=None) -> io.NodeOutput:
        t0 = time.perf_counter()
        vlm.check_clip(clip)  # a clear error for any other text encoder, before any work
        latent, frame_count = empty_av_latent(width, height, length)
        pictures = [glue.to_uint8(img[0]) for img in (ref_images or {}).values() if img is not None]
        video_names = [n for n, v in (ref_videos or {}).items() if v is not None]
        videos = [_video_frames(ref_videos[n], frame_count) for n in video_names]
        refs = glue.prepare_references(pictures, videos, frame_count, height, width, picture_size, video_size)
        t_prep = time.perf_counter() - t0

        gaze = codec_pruning != "off" and len(refs) > 0
        problem = glue.reader_problem() if gaze else None
        if problem:
            raise RuntimeError(f"CodecOPSD: {problem}.")
        drop, overrides = None, None
        if codec_pruning == "default":
            drop = glue.video_drop_default(height, width)
        elif codec_pruning == "priority":
            drop, overrides = float(drop_rate) / 100.0, {"video": {"select": "exact"}}
        vlm_on = bool(vlm_drop) and gaze

        # at most 3 x264 encodes at a time: each one already runs many threads, and 6 at once ran out of memory on an
        # 8 GB Windows machine (the masks do not depend on how many run together)
        pool = ThreadPoolExecutor(max(1, min(3, len(refs))), thread_name_prefix="codecopsd_gaze")
        tg = time.perf_counter()
        futures = glue.submit_gazes(pool, refs, drop, vlm_on, overrides) if gaze else []
        gaze_end = [0.0]
        for f in futures:
            f.add_done_callback(lambda _: gaze_end.__setitem__(0, max(gaze_end[0], time.perf_counter() - tg)))

        # VAE encode on the GPU while the CPU gazes
        t1 = time.perf_counter()
        ref_items, ref_blocks, ref_index = [], [], []
        ref_video_audios = ref_video_audios or {}
        for i, (kind, x) in enumerate(refs):
            pixels = torch.from_numpy(x).float().div_(255.0)
            if kind == "image":
                pixels = pixels[None]
                ref_items.append({"type": "image", "data": pixels})
                if vae is not None:
                    z = vae_encode.encode(vae, pixels)
                    ref_blocks.append({"kind": "image", "latent_h": x.shape[0] // 16, "latent_w": x.shape[1] // 16,
                                       "latent": z})
                    ref_index.append(i)
                continue
            name = video_names[i - len(pictures)]
            soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            if soundtrack is not None:
                ref_items.append({"type": "audio"})
            sample_idx = list(range(0, pixels.shape[0], FPS // 2))
            ref_items.append({"type": "video", "data": pixels[sample_idx],
                              "timestamps": [j / 2.0 for j in range(len(sample_idx))]})
            if vae is None:
                continue
            z = vae_encode.encode(vae, pixels)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None and audio_vae is not None:
                audio_latent, ref_audio_t = encode_ref_audio(audio_vae, soundtrack)
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video", "latent_t": z.shape[2],
                               "latent_h": x.shape[1] // 16, "latent_w": x.shape[2] // 16,
                               "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})
            ref_index.append(i)
        _sync()
        t_vae = time.perf_counter() - t1

        t2 = time.perf_counter()
        gazes = [f.result() for f in futures]
        pool.shutdown(wait=True)
        t_wait = time.perf_counter() - t2

        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, ref_audio_t = encode_ref_audio(audio_vae, audio)
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        # VLM encode (our copy of ComfyUI's, vlm.py), with the VLM drop
        t3 = time.perf_counter()
        state = {}
        keep_fn = (lambda grids: glue.vision_block_keeps(refs, [g.vlm_keep for g in gazes], grids)) if vlm_on else None
        bf16 = vlm_precision != "fp32"
        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = vlm.encode(clip, tokens, keep_fn, state, "bf16" if bf16 else "fp32")
        _sync()
        t_vlm = time.perf_counter() - t3

        text_rows = state.get("text_rows")
        if gaze:
            for blk, i in zip(ref_blocks, ref_index):
                blk["codecopsd"] = {"keep": gazes[i].keep.reshape(-1).clone(), "text_rows": text_rows}
        kept, total = glue.kept_share([g.keep for g in gazes]) if gaze else (0, 0)
        summary = {"pruning": codec_pruning, "drop": drop, "vlm_drop": vlm_on, "kept": kept, "total": total}
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks, "codecopsd": summary})
        rec = {"stage": "encode", "pruning": codec_pruning, "drop": drop, "vlm_drop": vlm_on,
               "picture_size": picture_size, "video_size": video_size, "vlm_precision": "bf16" if bf16 else "fp32",
               "refs": [f"{k}:{'x'.join(map(str, x.shape))}" for k, x in refs],
               "prepare_s": round(t_prep, 4), "gaze_s": round(gaze_end[0], 4), "vae_s": round(t_vae, 4),
               "gaze_wait_s": round(t_wait, 4), "vlm_s": round(t_vlm, 4),
               "node_s": round(time.perf_counter() - t0, 4), "ref_tokens_kept": kept, "ref_tokens": total,
               "text_rows": None if text_rows is None else int(text_rows.sum()),
               "text_rows_full": None if text_rows is None else int(text_rows.numel()),
               "vision_kept": state.get("vision_kept"), "vision_total": state.get("vision_total")}
        glue.log_stage(rec)
        return io.NodeOutput(cond, latent)


_LORA_CACHE = {}


def _lora_metadata(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}


def _load_lora(path, strength, num_blocks):
    """(RefRowLoRA module, its ModelPatcher, file metadata), built once per file / strength (one entry kept: the
    fp32 file is read, converted to the bf16 layers and dropped)."""
    from safetensors.torch import load_file
    meta = _lora_metadata(path)
    alpha = float(meta.get("lora_alpha", 0)) or None
    if alpha is None:
        raise ValueError(f"{os.path.basename(path)}: no lora_alpha in its metadata (not a CodecOPSD LoRA)")
    key = (os.path.realpath(path), os.path.getmtime(path), alpha * float(strength), num_blocks)
    if key not in _LORA_CACHE:
        _LORA_CACHE.clear()
        _LORA_CACHE[key] = patch.RefRowLoRA.load(load_file(path), alpha * float(strength), num_blocks) + (meta,)
    return _LORA_CACHE[key]


class CodecOPSDLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CodecOPSDLoRA",
            display_name="CodecOPSD LoRA",
            category="model/patch/minimax",
            description="CodecOPSD H3 Ref2VA LoRA and the codec token drop of the "
                        "MiniMax H3 Reference to Video with CodecOPSD node. Place it after other LoRAs (e.g. "
                        "Pika-H3-Flex).",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras"),
                               default="codecopsd_minimax_h3_ref2va_v1.5.safetensors"),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01),
                io.Boolean.Input("sage_attention", default=False, optional=True,
                                 tooltip="on (the Extra Acceleration workflow): the DiT attention runs with SageAttention when "
                                         "the sageattention package is installed (RTX 30 series or newer), for this "
                                         "model only, without --use-sage-attention\noff (default): ComfyUI's own "
                                         "attention setting"),
                io.Combo.Input("lora_scope", options=["auto", "reference", "all"], default="auto", optional=True,
                               tooltip="auto reads the weights (V1.5: all tokens, V1.0: reference tokens only). "
                                       "Choose reference or all to override."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name, strength=1.0, sage_attention=False, lora_scope="auto") -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        dm = model.model.diffusion_model
        if not hasattr(dm, "blocks") or type(dm).__name__ != "MiniMaxH3Model":
            raise ValueError("CodecOPSD LoRA needs a MiniMax-H3 Ref2VA diffusion model")
        lora, patcher, meta = _load_lora(path, strength, len(dm.blocks))
        if lora_scope == "auto":
            lora_scope = "all" if meta.get("lora_rows") == "all" else "reference"
        if lora_scope not in ("reference", "all"):
            raise ValueError(f"Unknown CodecOPSD LoRA scope: {lora_scope!r}")
        m = model.clone()
        wrapper = patch.SageDropWrapper() if sage_attention else patch.DropWrapper()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "codecopsd", wrapper)
        for i in range(len(dm.blocks)):
            block = patch.BlockPatch(lora, patcher, i, all_rows=lora_scope == "all")
            m.set_model_patch_replace(block, "dit", "double_block", i)
        glue.log_stage({"stage": "lora", "file": lora_name, "lora_scope": lora_scope,
                        "gazer": meta.get("gazer"), "vlm_drop": meta.get("vlm_drop"),
                        "blocks": len(lora.blocks), "bf16_mib": round(lora.bytes() / 2**20, 1),
                        "patcher": type(patcher).__name__, "sage_attention": sage_attention})
        return io.NodeOutput(m)


class FastSaveVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FastSaveVideoCodecOPSD",
            display_name="Save Video (fast)",
            category="video",
            description="ComfyUI's Save Video as MP4 (H.264, AAC audio, the workflow in the metadata), faster: the "
                        "frames go to YUV on the GPU and NVIDIA's video encoder (NVENC) encodes them when the GPU has "
                        "one, otherwise libx264 at a faster preset. Other videos (HDR, 10-bit, alpha, already encoded) "
                        "are written by ComfyUI's own Save Video code.",
            inputs=[
                io.Video.Input("video", tooltip="The video to save."),
                io.String.Input("filename_prefix", default="video/ComfyUI",
                                tooltip="The prefix for the file to save, as in Save Video."),
                io.Combo.Input("encoder", options=save_video.ENCODERS, default="auto", optional=True,
                               tooltip="auto / nvenc: NVIDIA's video encoder when the GPU has one, else libx264\n"
                                       "x264: libx264 on the CPU"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[io.Video.Output("video", tooltip="The input video, unchanged.")],
        )

    @classmethod
    def execute(cls, video, filename_prefix, encoder="auto") -> io.NodeOutput:
        t0 = time.perf_counter()
        width, height = video.get_dimensions()
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height)
        metadata = None
        if not args.disable_metadata:  # as Save Video: the workflow and the prompt
            metadata = dict(cls.hidden.extra_pnginfo or {})
            if cls.hidden.prompt is not None:
                metadata["prompt"] = cls.hidden.prompt
            metadata = metadata or None
        file = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(folder, file)
        if isinstance(video, InputImpl.VideoFromComponents):
            parts = video.get_components()
            subsampling = video.get_chroma_subsampling() if hasattr(video, "get_chroma_subsampling") else None
            problem = save_video.fast_path_problem(parts, video.get_bit_depth(), video.get_color_space(), subsampling)
        else:
            problem = "not frames (an encoded video)"
        if problem:
            video.save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO, metadata=metadata)
            rec = {"encoder": "ComfyUI Save Video", "why": problem}
        else:
            device = comfy.model_management.get_torch_device()
            rec = save_video.save(parts, path, metadata, encoder,
                                  device if device.type == "cuda" else torch.device("cpu"))
        glue.log_stage({"stage": "save", "file": file, **rec, "node_s": round(time.perf_counter() - t0, 4)})
        return io.NodeOutput(video, ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)]))


class CodecOPSDExtension(ComfyExtension):
    async def get_node_list(self):
        from .image_nodes import IMAGE_NODES  # the MiniMax-H3-Image nodes (image_nodes.py)
        return [CodecOPSDRef2VAEncode, CodecOPSDLoRA, FastSaveVideo, *IMAGE_NODES]


async def comfy_entrypoint() -> CodecOPSDExtension:
    return CodecOPSDExtension()
