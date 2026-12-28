"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

`ExtremeRef2VAPipeline`: the Ref2VA pipeline of the extreme path. It is the standard `MiniMaxH3CodecOPSDPipeline`
(codec pruning, the CodecOPSD LoRA, the VLM drop, the packed layout: all inherited unchanged) with the parts that only
this path has, kept here so that the standard pipeline stays as it is:

    from_release          the pipeline from the released MiniMax-H3 folder around a transformer of dits.py
                          (the full INT8 DiT or HyperFlow H3 Flash) and a VAE class (the released one, or Sol's)
    velocity              the standard call plus Flash's endpoint r and generated audio rows
    __call__              the standard request plus the samplers of samplers.py, generated audio and a hook before the
                          denoising (`before_denoise`: how many blocks a request streams, auto_stream.py); a request
                          that fails hands the GPU back (`recover`) and names its stage (`failed_stage`)
    enable_pinned_offload the pinned offload of offload.py, with the transformer's blocks streamed per request
                          (`stream_blocks="auto"`, `set_streamed_blocks`)
    audio_parts, decode_audio, add_audio_track    the soundtrack: the audio VAE of the release, the muxed file
"""

import os

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import align_num_frames, video_latent_num_frames
from diffusers.utils.torch_utils import randn_tensor
from transformers import AutoModelForImageTextToText, AutoProcessor

from codecopsd.models import text_encoder_to_fp8
from codecopsd.models.fp8_linear import load_fp8_text_encoder
from codecopsd.pipelines.minimax_h3_ref2va import MiniMaxH3CodecOPSDPipeline, MiniMaxH3CodecOPSDPipelineOutput
from codecopsd.pipelines.minimax_h3_ref2va.pipeline_minimax_h3_ref2va import (
    CONFIG, PIXEL_MEAN, PIXEL_STD, REFERENCE_T, _condition_lora_start, _resident,
)
from codecopsd.stats import Clock

from .offload import pinned_model_offload
from .samplers import SAMPLERS, audio_generator, audio_schedule, few_step


class _StageWatch:
    """The context of one stage (`ExtremeRef2VAPipeline._stage`): the standard one, plus the stage's name kept in
    `pipe.failed_stage` when an exception leaves it first (the innermost stage). Keeps no reference to the exception."""

    def __init__(self, pipe, name, inner):
        self.pipe, self.name, self.inner = pipe, name, inner

    def __enter__(self):
        return self.inner.__enter__()

    def __exit__(self, kind, value, tb):
        if kind is not None and self.pipe.failed_stage is None:
            self.pipe.failed_stage = self.name
        return self.inner.__exit__(kind, value, tb)


class ExtremeRef2VAPipeline(MiniMaxH3CodecOPSDPipeline):
    r"""MiniMax-H3 Ref2VA on the extreme path: a transformer of dits.py (the full MiniMax-H3 DiT from Comfy-Org's
    pruned INT8 file with pi-H3 or Pika H3 Flex, or HyperFlow H3 Flash) with the CodecOPSD condition LoRA, sampled by
    samplers.py. Without the LoRA it is the Teacher of that transformer (every reference token)."""

    block_stream = None  # with `enable_pinned_offload(stream_blocks="auto")`: the `LayerStream` of the blocks
    before_denoise = None  # a callable(pipe, tokens) run before the denoising (auto_stream.py), or None
    _audio = None  # (audio VAE, audio scheduler config) once loaded (`audio_parts`)

    @classmethod
    def from_release(cls, path, sampler, transformer=None, vae_class=None, text_encoder_fp8=None,
                     text_encoder_path=None, torch_dtype=torch.bfloat16):
        """The pipeline from the released MiniMax-H3 folder `path` (its processor, text encoder, VAE and scheduler;
        not its transformer) around `transformer` (None: set later with `register_modules`), sampled by `sampler`
        (samplers.py). `vae_class`: what reads the VAE folder (default the released VAE, bf16 decoder blocks as in
        the standard pipeline; the Sol-H3-VAE stand-in of sol_vae.py loads no released weights). The text encoder as
        in `MiniMaxH3CodecOPSDPipeline.from_minimax_h3`: `text_encoder_path` an FP8 VLM folder already converted, read
        with `text_encoder_fp8`, else the bf16 release (converted to FP8 with `text_encoder_fp8`)."""
        if sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
        processor = AutoProcessor.from_pretrained(path, subfolder="processor")
        converted = bool(text_encoder_fp8 and text_encoder_path)
        if converted:  # converted already: nothing to convert below
            text_encoder = load_fp8_text_encoder(text_encoder_path, text_encoder_fp8, torch_dtype)
        else:
            text_encoder = AutoModelForImageTextToText.from_pretrained(path, subfolder="text_encoder", dtype=torch_dtype)
        pipe = cls(
            scheduler=MiniMaxH3Scheduler.from_pretrained(path, subfolder="scheduler"),
            vae=(vae_class or AutoencoderKLMiniMaxH3).from_pretrained(path, subfolder="vae", torch_dtype=torch.bfloat16),
            text_encoder=text_encoder, tokenizer=processor.tokenizer, processor=processor, transformer=transformer,
        )
        if text_encoder_fp8 and not converted:  # "fp8": FP8 weights and FP8 products; "bf16": FP8 weights, bf16 products
            text_encoder_to_fp8(pipe.text_encoder, text_encoder_fp8)
        pipe.sampler = sampler
        pipe.minimax_h3_path = path  # the audio VAE and audio scheduler are read from it on the first audio request
        return pipe

    def audio_parts(self):
        """The audio VAE (float32, as released; 0.6 GB) and the audio scheduler's config (shift 3) of the MiniMax-H3
        folder, loaded on the first request with `audio=True` and kept in CPU memory between requests. They are not
        pipeline components, so the model offloads and `pipe.to()` never move them; a request moves the audio VAE to
        the GPU for its decode only."""
        if self._audio is None:
            from diffusers import AutoencoderKLMiniMaxH3Audio
            path = getattr(self, "minimax_h3_path", None)
            if path is None or not os.path.isdir(os.path.join(path, "audio_vae")):
                raise FileNotFoundError(f"audio=True needs the audio_vae/ and audio_scheduler/ folders of MiniMax-H3 "
                                        f"next to its vae/ (in {path})")
            vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(path, subfolder="audio_vae").eval()
            vae.set_attention_backend("native")  # the float32 audio VAE runs on SDPA, as HyperFlow H3 Flash sets it
            self._audio = (vae, dict(MiniMaxH3Scheduler.load_config(path, subfolder="audio_scheduler")))
        return self._audio

    def enable_pinned_offload(self, device="cuda", stream_text_encoder=True, stream_blocks=0, pin_text_encoder=True):
        """One model on the GPU at a time, the others in page-locked CPU memory (offload.py), as the standard
        `enable_pinned_offload`: the text encoder's decoder layers streamed in one by one while it runs
        (`stream_text_encoder`), `stream_blocks` (a number, or "all") of the transformer's last blocks streamed the
        same way at every step, the VAE moved in two parts (encoder, decoder). Exact. With `stream_blocks="auto"` every
        block can be streamed and none is until `set_streamed_blocks` sets how many (per request: `before_denoise`,
        auto_stream.py); the blocks that are not streamed move with the transformer. With `pin_text_encoder=False` a
        text encoder read as file views stays in the page cache, read at each request."""
        stream = {"text_encoder": self.text_encoder.model.language_model.layers} if stream_text_encoder else {}
        blocks = [b for b in self.transformer.transformer_blocks if any(True for _ in b.parameters())]
        auto = stream_blocks == "auto"
        count = len(blocks) if stream_blocks in ("all", "auto") else int(stream_blocks or 0)
        if count:
            stream["transformer"] = blocks[-count:]
        vae = self.vae
        self.moves = pinned_model_offload(
            {"text_encoder": self.text_encoder, "vae": vae, "transformer": self.transformer}, device,
            stream=stream or None, pageable=() if pin_text_encoder else ("text_encoder",),
            parts={"vae": [[vae.encoder, vae.quant_conv], [vae.post_quant_conv, vae.decoder]]},
            resident={"transformer": len(blocks)} if auto else None)
        self.block_stream = self.moves.streams.get("transformer") if auto else None

    def set_streamed_blocks(self, count):
        """With `enable_pinned_offload(stream_blocks="auto")`: stream the last `count` transformer blocks (0 to all),
        the others move with the transformer. Exact: any count gives the same output. Returns whether it changed."""
        if self.block_stream is None:
            raise RuntimeError('set_streamed_blocks needs enable_pinned_offload(stream_blocks="auto")')
        return self.block_stream.set_resident(len(self.block_stream.layers) - count)

    @staticmethod
    def velocity(transformer, rows, reference_rows, text, layout, t, lora=True, endpoint=None, audio_rows=None,
                 audio_t=None, audio_endpoint=None):
        """Data-ward velocity of the video rows at timestep `t` (t = 1 - sigma), as the standard pipeline's: the video
        and text rows at t, the references at 0.999, the silent audio rows clean (t = 1); `lora=False` runs the
        transformer without the CodecOPSD LoRA. `endpoint` (HyperFlow H3 Flash): the endpoint r of the step for the
        video and text rows; the references and the audio rows go nowhere (r = t). `audio_rows` (a generated
        soundtrack, `audio=True` of `__call__`): the audio rows [num_audio, 32] at their own timestep `audio_t` (and
        endpoint `audio_endpoint` with Flash) instead of silent and clean; the call then returns (video velocity,
        audio velocity)."""
        n, start, num_text, num_audio = len(rows), layout["start"], layout["num_text"], layout["num_audio"]
        sound = audio_rows is not None
        row_t = torch.full((len(layout["token_tags"]),), float(t), device=rows.device)
        row_t[num_text : num_text + num_audio] = float(audio_t) if sound else 1.0
        row_t[start:] = REFERENCE_T
        kwargs = {k: v for k, v in layout.items() if k not in ("start", "num_text", "num_audio")}
        if endpoint is None:
            timestep, timestep_indices = torch.unique(row_t, sorted=True, return_inverse=True)
        else:  # distinct (t, r) pairs, as Flash's build_row_time_pairs
            row_r = torch.full_like(row_t, float(endpoint))
            row_r[num_text : num_text + num_audio] = float(audio_endpoint) if sound else 1.0
            row_r[start:] = REFERENCE_T
            pairs, timestep_indices = torch.unique(torch.stack([row_t, row_r], 1), dim=0, sorted=True,
                                                   return_inverse=True)
            timestep, kwargs["endpoint_timestep"] = pairs[:, 0].contiguous(), pairs[:, 1].contiguous()
        model = getattr(transformer, "module", transformer)
        channels = model.config.audio_in_channels
        audio = audio_rows[None] if sound else torch.zeros(1, num_audio, channels, device=rows.device)
        out = transformer(
            hidden_states=torch.cat([rows, reference_rows])[None], audio_hidden_states=audio,
            encoder_hidden_states=text, timestep=timestep, timestep_indices=timestep_indices,
            reference_start=_condition_lora_start(model, start, lora), return_dict=False, **kwargs,
        )
        return (out[0][0, :n], out[1][0]) if sound else out[0][0, :n]

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        references: list,
        height: int | None = None,
        width: int | None = None,
        num_frames: int = CONFIG["default_num_frames"],
        num_inference_steps: int | None = None,
        prune: bool | None = None,
        video_drop: float | str | None = CONFIG["references"]["video_drop"],
        vlm_drop: bool | float | str | None = None,
        prune_overrides: dict | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "np",
        return_dict: bool = True,
        audio: bool = False,
    ):
        r"""Generate one video (with `audio`, a stereo 32 kHz soundtrack too), as the standard pipeline's `__call__`
        (the same arguments and the same steps: references, codec pruning, noise, packed layout, denoise, decode) with
        the sampler of this pipeline (samplers.py).

        Args:
            num_inference_steps: sampler "flash": 4, 6 (default) or 8 calls on HyperFlow's grids; "pih3" (4 calls) and
                "pika" (6 calls) run their own. No guidance.
            audio: also generate the soundtrack, as Pika H3 Flex, pi-H3 and HyperFlow H3 Flash do: the audio rows start
                from noise (drawn after the video noise, or with "pika" from a generator of their own,
                `samplers.audio_generator`, so the video noise of a seed stays the same) and step down the audio
                scheduler's schedule (shift 3) next to the video, in the same transformer calls (the rows are in every
                call anyway; off, they are silent and clean). The output then also holds `audio` (float32 [2, samples],
                or the audio rows for "latent") and `sampling_rate`. Audio is off by default. V1.5 was trained on both video and audio.

        The other arguments: `MiniMaxH3CodecOPSDPipeline.__call__`.

        A request that stops with an exception (out of GPU memory, `auto_stream.RequestTooLarge`, a stop from the page)
        hands the GPU back before the exception leaves (`recover`), so the next request runs as in a fresh process;
        `failed_stage` names the stage it stopped in (e.g. "text encoder (VLM)"), None when it stopped outside one.
        """
        self.failed_stage = None
        try:
            return self._generate(prompt, references, height, width, num_frames, num_inference_steps, prune,
                                  video_drop, vlm_drop, prune_overrides, generator, output_type, return_dict, audio)
        except BaseException:
            try:
                self.recover()
            except Exception:  # e.g. a broken CUDA context: the request's own exception is the one to see
                pass
            raise

    failed_stage = None  # the stage the last request stopped in (`_stage`), or None

    def _stage(self, name, note=""):
        """The standard stage timing (`MiniMaxH3CodecOPSDPipeline._stage`), also keeping in `failed_stage` the first
        stage an exception leaves."""
        return _StageWatch(self, name, super()._stage(name, note))

    def recover(self):
        """The state between requests after a request stopped by an exception: every model and every streamed layer
        back on its CPU copy (`offload.StreamLog.reset`: the streamed layer that ran and the one fetched ahead keep
        their GPU copies otherwise, and a model copied in part keeps that part), the input kept by the INT8 attention
        projections dropped, and PyTorch's cache emptied. The request's own tensors are freed when its caller drops
        the exception (the demo then empties the cache again). Returns the GPU bytes handed back."""
        import gc

        moves = getattr(self, "moves", None)
        freed = moves.reset() if hasattr(moves, "reset") else 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        from .models.int8 import Int8RotLinear
        Int8RotLinear._last_input.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return freed

    def _generate(self, prompt, references, height, width, num_frames, num_inference_steps, prune, video_drop,
                  vlm_drop, prune_overrides, generator, output_type, return_dict, audio):
        """The request of `__call__`."""
        lora = getattr(self, "condition_lora_metadata", {})
        prune = lora.get("gazer", "none") != "none" if prune is None else prune
        vlm_drop = lora.get("vlm_drop", "false") == "true" if vlm_drop is None else vlm_drop
        if height is None or width is None:
            height, width = CONFIG["default_size"]
        if height % 32 or width % 32:
            raise ValueError(f"height and width must be multiples of 32, got {height} x {width}")
        num_frames = align_num_frames(num_frames, 17, 5)
        device = self._execution_device
        # Where the seconds go (`codecopsd.stats`): `self.clock` after the call, one row per stage.
        self.clock = Clock(getattr(self, "moves", None))

        # 1. References (VAE latents, codec pruning masks) and the prompt (text encoder).
        enc = self.encode(prompt, references, num_frames, prune, video_drop, vlm_drop, prune_overrides=prune_overrides,
                          height=height, width=width)
        references, latents, text = enc["references"], enc["latents"], enc["text"]

        # 2. Noise (one draw per reference, all its rows, then the video) and the packed layout of the kept rows.
        with self._stage("noise and packed layout"):
            shape = (1, 24, video_latent_num_frames(num_frames, 17, 5), height // 16, width // 16)
            rows, reference_rows = self.pack(latents, shape, generator)
            keep = torch.cat([m.flatten() for m in enc["masks"]]).to(device) if prune else None
            if keep is not None:
                reference_rows = reference_rows[keep]
            layout = self.layout(enc["text_tags"], [r.kind for r in references], latents, shape, num_frames, keep,
                                 enc["text_keep"])
            sampler = self.sampler
            audio_rows = sound = None
            if audio:  # the soundtrack's noise, after the video's; its schedule (`samplers.audio_schedule`)
                audio_vae, audio_config = self.audio_parts()
                sound = audio_schedule(sampler, audio_config, device, num_inference_steps)
                # a sampler that re-noises every call (Pika H3 Flex) draws the soundtrack's noise from a generator of
                # its own (`audio_generator`), so the video rows get the very draws of the same request without audio
                sound.generator = audio_generator(generator) if sound.stochastic else generator
                audio_rows = randn_tensor((layout["num_audio"], audio_vae.config.latent_channels),
                                          generator=sound.generator, device=device, dtype=torch.float32)
        denoise = f"denoise ({len(layout['token_tags']):,} tokens per step)"
        if self.before_denoise is not None:  # e.g. how many blocks to stream for this many tokens (it may refuse)
            self.before_denoise(self, len(layout["token_tags"]))

        def step_audio(i, out):  # the video velocity of a call; the audio rows take their own step
            nonlocal audio_rows
            if audio_rows is None:
                return out
            velocity, audio_velocity = out
            audio_rows = sound.scheduler.step(audio_velocity.float(), sound.scheduler.timesteps[i], audio_rows,
                                              generator=sound.generator, return_dict=False)[0]
            return velocity

        def audio_kwargs(i):
            if audio_rows is None:
                return {}
            return dict(audio_rows=audio_rows, audio_t=sound.scheduler.timesteps[i],
                        audio_endpoint=sound.endpoints[i] if sound.endpoints is not None else None)

        # 3. Denoise, no guidance: the sampler of this pipeline (samplers.py).
        if num_inference_steps is not None and sampler != "flash":
            raise ValueError(f"the {sampler} sampler runs its own calls; num_inference_steps is for 'flash' (4, 6 or 8)")
        plan = few_step(sampler, self.scheduler.config, device, num_inference_steps)
        for i, t in enumerate(self.progress_bar(plan.scheduler.timesteps)):
            with self._stage(denoise):
                endpoint = plan.endpoints[i] if plan.endpoints is not None else None
                velocity = step_audio(i, self.velocity(self.transformer, rows, reference_rows, text, layout, t,
                                                       endpoint=endpoint, **audio_kwargs(i)))
                rows = plan.scheduler.step(velocity.float(), t, rows, generator=generator, return_dict=False)[0]

        _, c, f, h, w = shape
        video = rows.reshape(1, f, h // 2, w // 2, c, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(shape)
        if output_type != "latent":
            self.maybe_free_model_hooks()  # with model offload: the transformer leaves the GPU before the decode
            with self._stage("VAE decode"):
                mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
                std = torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
                decode_rgb = getattr(self.vae, "decode_rgb", None)
                if decode_rgb is not None:
                    video = decode_rgb(video * std + mean)
                else:
                    video = self.vae.decode(video * std + mean, return_dict=False)[0].float()
            with self._stage("frames to the CPU"):
                if decode_rgb is None:
                    video = video * torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1) + torch.tensor(
                        PIXEL_MEAN, device=device
                    ).view(1, -1, 1, 1, 1)
                video = self.video_processor.postprocess_video(video.clamp(0, 1), output_type=output_type)
        soundtrack = sampling_rate = None
        if audio_rows is not None:
            sampling_rate = self._audio[0].config.sampling_rate
            if output_type == "latent":
                soundtrack = audio_rows
            else:
                with self._stage("audio VAE decode"):
                    soundtrack = self.decode_audio(audio_rows, device)
        self.maybe_free_model_hooks()
        if not return_dict:
            return (video,) if soundtrack is None else (video, soundtrack)
        return MiniMaxH3CodecOPSDPipelineOutput(frames=video, audio=soundtrack, sampling_rate=sampling_rate)

    @torch.no_grad()
    def decode_audio(self, audio_rows, device):
        """The generated audio rows (channel-major [2 x N, 32], normalized) -> float32 stereo waveform [2, samples] on
        the CPU, as diffusers' MiniMax-H3 audio decode step: the mono audio VAE decodes the two channels as two batch
        items. The audio VAE is on the GPU for the decode only, unless the video VAE stays there (no offload)."""
        audio_vae = self.audio_parts()[0]
        audio_vae.to(device)
        try:
            latents = audio_rows.reshape(2, -1, audio_rows.shape[-1]).permute(0, 2, 1)
            mean = torch.tensor(audio_vae.config.latents_mean, device=device).view(1, -1, 1)
            std = torch.tensor(audio_vae.config.latents_std, device=device).view(1, -1, 1)
            wave = audio_vae.decode(latents * std + mean, return_dict=False)[0].float()  # [2, 1, samples]
            return wave[:, 0].cpu().numpy()
        finally:
            if not _resident(self.vae):
                audio_vae.to("cpu")


def add_audio_track(path, audio, sampling_rate, bitrate="192k"):
    """Put a soundtrack (float [channels, samples] in [-1, 1]) into the video file `path` (its video stream copied as
    it is, the audio as AAC, cut to the video's length)."""
    import subprocess
    import tempfile
    import wave

    import imageio_ffmpeg
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).round().astype("<i2")
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path))) as tmp:  # same file system
        wav, out = os.path.join(tmp, "audio.wav"), os.path.join(tmp, "video.mp4")
        with wave.open(wav, "wb") as w:
            w.setnchannels(pcm.shape[0])
            w.setsampwidth(2)
            w.setframerate(int(sampling_rate))
            w.writeframes(pcm.T.tobytes())
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(path), "-i", wav, "-map", "0:v:0",
                        "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate, "-shortest", "-movflags",
                        "+faststart", out], check=True)
        os.replace(out, path)
