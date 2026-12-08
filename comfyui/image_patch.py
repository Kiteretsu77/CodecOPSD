"""CodecOPSD inside ComfyUI's MiniMax-H3-Image DiT (comfy/ldm/minimax/model.py MiniMaxH3ImageModel), per model instance,
without editing ComfyUI. The image counterpart of patch.py, which it reuses:

- the LoRA on the reference rows is patch.py's `RefRowLoRA` + `BlockPatch` as they are: the image DiT has the same 50
  blocks as the Ref2VA DiT (fused qkv_proj, fc1 stored [gate; value], fc2 through linear_input_act), and its packed
  sequence [text | reference pictures | target image] marks the picture rows as "ref_img" segments, the rows
  `BlockPatch` applies the LoRA to;
- `ImageDropWrapper` is patch.py's `DropWrapper` for the image model's call: the latent is one tensor
  [1, 24, 1, H/16, W/16] (no audio stream), and the layout has no audio and no keyframe rows. It swaps in the packed
  layout of the kept rows (the kept reference tokens and, with the VLM drop, the kept text rows, every kept row at its
  original rotary position; `patch.pruned_layout`) and narrows `_cond_video_rows` to the same rows for the duration of
  the call. The reference noise is drawn for every row first and then narrowed, so a kept row gets the same noise as
  in the unpruned run;
- `SageImageDropWrapper` is patch.py's `SageDropWrapper` for the image model (the optional sage_attention switch): the
  same wrapper, with the DiT attention sent to ComfyUI's SageAttention function during the call when the
  sageattention package works on this GPU. The Standard workflow keeps `ImageDropWrapper` as it is, so its results do
  not change.
"""

import time

import torch

from . import codecopsd_glue as glue
from . import patch


class ImageDropWrapper(patch.DropWrapper):
    """DIFFUSION_MODEL wrapper of MiniMaxH3ImageModel: pruned layout + narrowed reference rows; times each DiT call."""

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        model = executor.class_obj
        payload = minimax_payload or {}
        transformer_options["codecopsd_blocks"] = model.blocks
        # As in patch.DropWrapper: each block loads its own weights when it runs (no prefetch of the next block on a
        # side stream, which our block patch could read before it has landed when the weights do not all fit).
        transformer_options["prefetch_dynamic_vbars"] = False
        info = patch.codecopsd_info(payload)
        t0 = None
        if patch.TIMING:
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
        if info is None:
            out = executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
            self._time_image(t0, x, payload.get("layout"), None)
            return out
        # the latent grid the image model packs: height and width rounded up to the 2 x 2 patch (as model_base does)
        lat_t, lat_h, lat_w = x.shape[2], (x.shape[3] + 1) // 2 * 2, (x.shape[4] + 1) // 2 * 2
        # the pruned layout is cached on the conditioning's own CodecOPSD entry, per shape
        cache = next(r["codecopsd"] for r in payload["refs"] if r.get("codecopsd") is not None).setdefault("_layouts", {})
        key = (context.shape[1], lat_t, lat_h, lat_w)
        lay = cache.get(key)
        if lay is None:
            text_rows, keeps = info
            lay = patch.pruned_layout(context.shape[1], lat_t, lat_h, lat_w, 0, None, payload.get("refs"), text_rows,
                                      keeps)
            cache[key] = lay
        new_payload = dict(payload)
        new_payload["layout"] = lay
        cond_keep = lay.cond_keep.to(x.device)
        original = type(model)._cond_video_rows

        def cond_rows(p, device):
            rows = original(model, p, device)
            return None if rows is None else rows[cond_keep]

        model._cond_video_rows = cond_rows
        try:
            out = executor(x, timestep, context, transformer_options, minimax_payload=new_payload, **kwargs)
        finally:
            del model._cond_video_rows
        self._time_image(t0, x, lay, payload.get("layout"))
        return out

    @staticmethod
    def _time_image(t0, x, layout, full):
        if t0 is None:
            return
        torch.cuda.synchronize(x.device)
        glue.log_stage({"stage": "dit_call", "s": round(time.perf_counter() - t0, 4),
                        "tokens": None if layout is None else int(layout.seq_len),
                        "tokens_full": None if full is None else int(full.seq_len)})


class SageImageDropWrapper(ImageDropWrapper):
    """ImageDropWrapper with the optional sage_attention switch on (patch.SageDropWrapper for the image model): during
    the call, every DiT attention goes to ComfyUI's SageAttention function when it works on this GPU
    (`patch.sage_state`). With ComfyUI's Model Sparse Attention before our LoRA node, the sparse attention stays and
    SageAttention becomes its dense attention; any other attention override is kept as is."""

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        previous = transformer_options.get("optimized_attention_override")
        sage = (previous is None or patch._is_sparse_override(previous)) and patch.sage_state(x.device)[0]
        if sage:
            transformer_options["optimized_attention_override"] = (
                patch._sage_override if previous is None else patch._sparse_with_sage(previous))
        try:
            return super().__call__(executor, x, timestep, context, transformer_options,
                                    minimax_payload=minimax_payload, **kwargs)
        finally:
            if sage:
                if previous is None:
                    del transformer_options["optimized_attention_override"]
                else:
                    transformer_options["optimized_attention_override"] = previous
