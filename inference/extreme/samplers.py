"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The samplers of the extreme path (`--dit`, dits.py), each on its own transformer:

- "pih3": pi-H3 4-step (`Lakonik/pi-H3`, `pi_h3_4step_adapter`) on the full INT8 DiT (`--dit pih3`, the default; the
  adapter is applied by `models.int8_dit.apply_pih3`). 4 plain Euler calls from pure noise on pi-H3's FlowEuler grid
  (`pih3_sigmas`), shifted by 12, as LakonLab's pi-H3 pipeline samples it.
- "pika": Pika H3 Flex on the full INT8 DiT (`--dit pika`): the knots 1000 / 750 / 500 / 250 / 100 / 40 / 0 of the
  standard path (`codecopsd.pipelines.minimax_h3_ref2va.samplers`), 6 calls, the clean prediction re-noised after each.
- "flash": HyperFlow H3 Flash (`VideoRebirthAI/hyperflow-h3-flash`, folder `ref2va_int8_convrot/`; `--dit flash`): a
  compressed Ref2VA transformer of its own (block 9 removed, low-rank and W8A8 INT8 linears, 13.9B parameters, 16.3 GB)
  with a two-time (t, r) distillation. 4, 6 or 8 Euler calls on its raw sigmas shifted by 12; every row also receives
  the endpoint r of its step (generated rows r = 1 - next sigma, as Flash's `build_row_time_pairs`; references and the
  clean audio rows r = t). It replaces the transformer, not a LoRA; the CodecOPSD LoRA runs on the 49 blocks it keeps.

All keep the CodecOPSD layout and conditioning (silent clean audio rows, references at t = 0.999). With `audio=True`
(the extreme page's Audio switch, the command line's `--audio on`) the audio rows are generated instead, on the
sampler's grid shifted for audio (`audio_schedule`).
"""

from types import SimpleNamespace

import numpy as np
import torch
from diffusers import MiniMaxH3Scheduler

from codecopsd.pipelines.minimax_h3_ref2va.samplers import PIKA_KNOTS

SAMPLERS = ("pih3", "pika", "flash")
# pi-H3 4-step: FlowEuler from raw time 0.96 (`max_raw_t` of its 4-step adapter), the last step scaled by 0.6, video
# shift 12 (LakonLab's FlowEulerODEScheduler settings of the pi-H3 4-step pipeline)
PIH3 = dict(steps=4, max_raw_t=0.96, final_scale=0.6, shift=12.0)
# HyperFlow H3 Flash's raw sigma grids by call count (its schedule.py SIGMA_GRIDS): 6 (its default), 4 (speed), 8
# (quality); shifted by the scheduler's 12, Euler, no guidance
FLASH_GRIDS = {
    6: [1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0],
    4: [1.0, 0.681872, 0.205019, 0.036496, 0.0],
    8: [1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0],
}
AUDIO_SAMPLERS = ("pih3", "pika", "flash")  # every sampler of this path steps a generated soundtrack


def flash_sigmas(shift, steps=None):
    """HyperFlow H3 Flash's grid of `steps` calls (4, 6 or 8; default 6) shifted as its `shift_sigmas` does it (float32):
    shift s / (1 + (shift - 1) s)."""
    steps = 6 if steps is None else int(steps)
    if steps not in FLASH_GRIDS:
        raise ValueError(f"HyperFlow H3 Flash samples {sorted(FLASH_GRIDS)} steps, got {steps}")
    grid = torch.tensor(FLASH_GRIDS[steps], dtype=torch.float32)
    return shift * grid / (1.0 + (shift - 1.0) * grid)


def pih3_sigmas(steps=PIH3["steps"], shift=PIH3["shift"], top=PIH3["max_raw_t"], final=PIH3["final_scale"]):
    """pi-H3's FlowEuler grid: `steps` raw times evenly from `top` down to top * final / (steps - 1 + final) (float32),
    shifted s / (1 + (shift - 1) s), plus the final 0."""
    raw = torch.from_numpy(np.linspace(top, top * final / (steps - 1 + final), steps, dtype=np.float32))
    return torch.cat([shift * raw / (1 + (shift - 1) * raw), torch.zeros(1)])


def few_step(sampler, scheduler_config, device, steps=None):
    """The scheduler and, for Flash, the endpoint r of every call (else None) of the sampler. `steps`: Flash's 4, 6
    (default) or 8 calls."""
    if sampler == "pih3":  # plain Euler from pure noise on pi-H3's grid, taken as it is
        scheduler = MiniMaxH3Scheduler.from_config(scheduler_config, shift_provided_sigmas=False)
        scheduler.set_timesteps(sigmas=pih3_sigmas(), device=device)
        return SimpleNamespace(scheduler=scheduler, endpoints=None)
    if sampler == "pika":
        scheduler = MiniMaxH3Scheduler.from_config(scheduler_config, stochastic_sampling=True, shift_provided_sigmas=True)
        scheduler.set_timesteps(sigmas=[k / 1000 for k in PIKA_KNOTS], device=device)
        return SimpleNamespace(scheduler=scheduler, endpoints=None)
    if sampler == "flash":  # the shifted grid taken verbatim, as Flash's FlashSetTimestepsStep passes it
        sigmas = flash_sigmas(float(scheduler_config["shift"]), steps)
        scheduler = MiniMaxH3Scheduler.from_config(scheduler_config, shift_provided_sigmas=False)
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        return SimpleNamespace(scheduler=scheduler, endpoints=(1.0 - sigmas[1:]).tolist())
    raise ValueError(f"the extreme path's samplers are {SAMPLERS}, not {sampler!r}")


def audio_schedule(sampler, scheduler_config, device, num_inference_steps=None):
    """The schedule of a generated soundtrack's rows (`audio=True`), next to the video's in the same calls: the audio
    scheduler (`scheduler_config`, MiniMax-H3's audio_scheduler/, shift 3) on the sampler's own raw grid, the video's
    raw grid shifted by 3 instead of 12, with the sampler's own update. That is how Pika H3 Flex (its manifest:
    video_shift 12, audio_shift 3, "renoise"), pi-H3 (a second FlowEuler scheduler, shift 3, same max_raw_t and final
    step scale) and HyperFlow H3 Flash sample audio:

    - "pih3": pi-H3's FlowEuler grid (`pih3_sigmas`) shifted by 3, plain Euler;
    - "pika": the six knots 1000 / 750 / 500 / 250 / 100 / 40 / 0 shifted by 3, re-noised after every call with fresh
      noise, like the video rows (`stochastic`: the step draws from the generator the pipeline hands it);
    - "flash": its raw sigmas shifted by 3, Euler, every call with the endpoint r = 1 - next sigma (Flash's
      `build_row_time_pairs`).

    Each audio sigma is the video sigma of the same call mapped through the two shifts (unshift by 12, shift by 3), the
    closed form ComfyUI's MiniMax H3 model uses. Returns the scheduler, the endpoints (None but for "flash") and
    `stochastic`; any other sampler raises NotImplementedError."""
    if sampler not in AUDIO_SAMPLERS:
        raise NotImplementedError(f"audio=True runs with the samplers {AUDIO_SAMPLERS}, not {sampler!r}")
    if sampler == "pika":
        if num_inference_steps is not None:
            raise ValueError("Pika H3 Flex runs its own six calls; num_inference_steps is not used with it")
        scheduler = MiniMaxH3Scheduler.from_config(scheduler_config, stochastic_sampling=True, shift_provided_sigmas=True)
        scheduler.set_timesteps(sigmas=[k / 1000 for k in PIKA_KNOTS], device=device)
        return SimpleNamespace(scheduler=scheduler, endpoints=None, stochastic=True)
    shift = float(scheduler_config["shift"])
    sigmas = pih3_sigmas(shift=shift) if sampler == "pih3" else flash_sigmas(shift, num_inference_steps)
    scheduler = MiniMaxH3Scheduler.from_config(scheduler_config, shift_provided_sigmas=False)  # shifted here already
    scheduler.set_timesteps(sigmas=sigmas, device=device)
    endpoints = (1.0 - sigmas[1:]).tolist() if sampler == "flash" else None
    return SimpleNamespace(scheduler=scheduler, endpoints=endpoints, stochastic=False)


def audio_generator(generator):
    """The generator of a generated soundtrack's noise with a sampler that re-noises every call (Pika H3 Flex): a new one
    on the same device seeded with the request generator's seed + 1, so the request generator's draws (references,
    video, the video's fresh noise of every call) stay those of the same request without audio. None stays None.
    (Diffusers' Pika pipeline draws both from one generator, video first: the same distribution, other draws.)"""
    if generator is None:
        return None
    return torch.Generator(device=generator.device).manual_seed(generator.initial_seed() + 1)
