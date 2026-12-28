"""Frozen teacher adapters and single-state video and audio distillation."""

import torch
from diffusers.utils.torch_utils import randn_tensor
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from codecopsd import MiniMaxH3CodecOPSDPipeline as Pipeline
from codecopsd.pipelines.minimax_h3_ref2va.pipeline_minimax_h3_ref2va import REFERENCE_T
from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear, few_step, load_pika_adapter

from .anyflow import SHIFTS, FlowGrid, apply_anyflow2, time_pairs
from ..config import ANYFLOW, PIKA, STEPS, active_teachers
from ..dataloader import file_sha256

PIKA_SHA = "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5"


class TeacherSwitch:
    """The same mode is used for rollout, both losses, and gradient recomputation."""

    def __init__(self, sampler):
        self.teachers = active_teachers(sampler)
        self.mode = self.teachers[0]

    def select(self, mode):
        if mode not in self.teachers:
            raise ValueError(f"Unavailable distillation teacher {mode!r}")
        self.mode = mode


class SwitchingLinear(nn.Module):
    """One base projection with two frozen, separately registered LoRAs."""

    def __init__(self, anyflow, pika_down, pika_up, switch):
        super().__init__()
        self.base, self.scale, self.switch = anyflow.base, anyflow.scale, switch
        self.anyflow_down, self.anyflow_up = anyflow.down, anyflow.up
        self.pika_down = nn.Parameter(pika_down.to(anyflow.down.dtype), requires_grad=False)
        self.pika_up = nn.Parameter(pika_up.to(anyflow.up.dtype), requires_grad=False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def down(self):
        return self.pika_down if self.switch.mode == PIKA else self.anyflow_down

    @property
    def up(self):
        return self.pika_up if self.switch.mode == PIKA else self.anyflow_up

    forward = AllRowsLoRALinear.forward


class SwitchingHead(nn.Module):
    """Use AnyFlow's interval projection or Pika's native output projection."""

    def __init__(self, base, curved, switch):
        super().__init__()
        self.base, self.curved, self.switch = base, curved, switch
        self.ctx = None

    def forward(self, x):
        if self.switch.mode == PIKA:
            return self.base(x)
        self.curved.ctx = self.ctx
        try:
            return self.curved(x)
        finally:
            self.curved.ctx = None


@torch.no_grad()
def install_teachers(model, sampler, *, anyflow_path=None, pika_path=None):
    """Install adapters before the trainable CodecOPSD LoRA and FSDP2 sharding."""
    switch = TeacherSwitch(sampler)
    if ANYFLOW in switch.teachers and anyflow_path is None:
        raise ValueError("Set models.anyflow to the AnyFlow four-step weights")
    if sampler == ANYFLOW:
        return switch, apply_anyflow2(model, anyflow_path)
    if pika_path is None or file_sha256(pika_path) != PIKA_SHA:
        raise ValueError("Expected the pinned Pika H3 Flex Ref2VA adapter")
    if sampler == PIKA:
        count = load_pika_adapter(model, pika_path)
        if count != 312:
            raise ValueError(f"Expected 312 Pika projections, got {count}")
        return switch, dict(pika_file=str(pika_path), pika_sha256=PIKA_SHA, lora_layers=count)
    heads = {name: getattr(model, name) for name in SHIFTS}
    metadata = apply_anyflow2(model, anyflow_path)
    targets = {name: layer for name, layer in model.named_modules() if isinstance(layer, AllRowsLoRALinear)}
    with safe_open(str(pika_path), framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != {f"{name}.lora_{side}.default.weight" for name in targets for side in "AB"}:
            raise ValueError("Pika and AnyFlow projection targets do not match")
        for name, layer in targets.items():
            down = tensors.get_tensor(f"{name}.lora_A.default.weight")
            up = tensors.get_tensor(f"{name}.lora_B.default.weight")
            if layer.scale != 1.0 or down.shape != (128, layer.base.in_features) or up.shape != (layer.base.out_features, 128):
                raise ValueError(f"Unexpected frozen adapter factors at {name}")
            model.set_submodule(name, SwitchingLinear(layer, down, up, switch))
    for name, base in heads.items():
        setattr(model, name, SwitchingHead(base, getattr(model, name), switch))
    return switch, dict(metadata, pika_file=str(pika_path), pika_sha256=PIKA_SHA)


def velocity(model, video, audio, refs, text, layout, times, endpoints, *, student, audio_reference=None):
    """Route the student LoRA across every packed row on the selected teacher's backbone."""
    start, nt, na = layout["start"], layout["num_text"], layout["num_audio"]
    nref = layout.get("num_audio_reference", 0)
    if (0 if audio_reference is None else len(audio_reference)) != nref:
        raise ValueError("Reference audio does not match the packed layout")
    if nref:
        audio = torch.cat((audio_reference, audio))
    row_t = torch.full((len(layout["token_tags"]),), float(times[0]), device=video.device)
    row_t[nt : nt + nref] = 1.0
    row_t[nt + nref : nt + nref + na] = times[1]
    row_t[start:] = REFERENCE_T
    timestep, endpoint, indices = time_pairs(row_t, nt, na, start, endpoints, REFERENCE_T, nref)
    heads = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    heads.proj_out.ctx = heads.audio_proj_out.ctx = (timestep, endpoint, indices)
    try:
        out = model(
            hidden_states=torch.cat([video, refs])[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=text,
            timestep=timestep,
            timestep_indices=indices,
            reference_start=0 if student else None,
            return_dict=False,
            **{k: v for k, v in layout.items() if k not in ("start", "num_text", "num_audio", "num_audio_reference")},
        )
    finally:
        heads.proj_out.ctx = heads.audio_proj_out.ctx = None
    return out[0][0, : len(video)], out[1][0, nref:]


@torch.no_grad()
def rollout(model, sample, k, generator, device, *, teacher):
    """Advance both modalities by k student intervals using the same initial noise."""
    video, refs = Pipeline.pack(sample["latents"], sample["shape"], generator)
    audio = randn_tensor(
        (sample["student"]["num_audio"], 32), generator=generator, device=device, dtype=torch.float32
    )
    kept = refs[sample["keep"]]
    count = STEPS[teacher]
    if not 0 <= k <= count:
        raise ValueError(f"Expected a {teacher} rollout length in [0, {count}]")
    shifts = (12.0, 3.0)
    stochastic = teacher == PIKA
    grids = tuple(few_step(PIKA, {"shift": s}, device).scheduler if stochastic else FlowGrid(s, device) for s in shifts)
    step_kwargs = {"generator": generator} if stochastic else {}
    for i in range(count):
        t = tuple(g.timesteps[i] for g in grids)
        end = t if stochastic else tuple(g.timesteps[i + 1] for g in grids)
        if i == k:
            return video, audio, refs, kept, t, end
        v, a = velocity(model, video, audio, kept, sample["student_text"], sample["student"], t, end,
                        student=True, audio_reference=sample.get("audio_reference"))
        video = grids[0].step(v.float(), t[0], video, return_dict=False, **step_kwargs)[0]
        audio = grids[1].step(a.float(), t[1], audio, return_dict=False, **step_kwargs)[0]
    return video, audio


def distillation_loss(model, sample, k, generator, device, audio_weight, *, teacher):
    """Match velocities at the same state and interval. Only the final student call has gradients."""
    if not 0 <= k < STEPS[teacher]:
        raise ValueError(f"Invalid {teacher} supervision interval {k}")
    video, audio, refs, kept, t, end = rollout(model, sample, k, generator, device, teacher=teacher)
    with torch.no_grad():
        target = velocity(model, video, audio, refs, sample["text"], sample["dense"], t, end,
                          student=False, audio_reference=sample.get("audio_reference"))
    student = velocity(model, video, audio, kept, sample["student_text"], sample["student"], t, end,
                       student=True, audio_reference=sample.get("audio_reference"))
    v, a = [F.mse_loss(p.float(), q.float()) for p, q in zip(student, target, strict=True)]
    return v + audio_weight * a, v.detach(), a.detach()
