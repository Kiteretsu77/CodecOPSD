"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The GPU memory plans of the extreme path (12 to 48 GB GPUs) and its start: both entry points (the extreme page and its
command line) call `setup` before anything is loaded; `python -m inference.hardware` reads the plans too.

    GPU_PLANS, gpu_plan, memory_plan    the plans by the GPU's memory (docs/consumer_gpus.md)
    INT8_PLAN_STREAM, INT8_PLAN_TEXT    what differs for the full INT8 DiT (`--dit pih3` / `pika`, dits.py)
    PINNED_RAM_GB, INT8_PINNED_RAM_GB   the CPU memory the pinned plans keep
    PIN_VLM_RAM_GB, pin_room_gb         the CPU memory from which `--pin-vlm auto` page-locks an FP8 VLM folder,
                                        and that memory on this machine (file cache counted as free)
    cap_cpu_threads                     PyTorch's CPU threads capped to a container's CPU quota
    setup                               the CPU threads and the process capped, the plan picked and printed with the
                                        hardware report

On the pinned plans the full INT8 DiT streams as many of its blocks as each request needs (`--stream-blocks auto`,
auto_stream.py); HyperFlow H3 Flash streams the plan's fixed count.
"""

from pathlib import Path

from inference.hardware import GB, announce, cap_gpu_memory, detect, vlm_files_gb

# GPU memory plans, by the GPU's memory in GB: the first plan whose floor the GPU reaches. Every plan gives the same
# output; they differ only in what waits in CPU memory. Measured at 480p with HyperFlow H3 Flash (docs/consumer_gpus.md);
# the full INT8 DiT changes the 24 GB plan (`INT8_PLAN_STREAM`) and streams per request (auto_stream.py). The 48 GB plan
# places the models as the 32 GB one (a 48 GB card such as the A40 shows PyTorch 44.4 GiB).
GPU_PLANS = (
    (64, dict(name="64 GB+", offload="none", stream_blocks=0,
              text="every model resident")),
    (40, dict(name="48 GB", offload="pinned", stream_blocks=0,
              text="one model on the GPU at a time, the text encoder streamed layer by layer")),
    (30, dict(name="32 GB", offload="pinned", stream_blocks=0,
              text="one model on the GPU at a time, the text encoder streamed layer by layer")),
    (22, dict(name="24 GB", offload="pinned", stream_blocks=16,
              text="one model at a time, the text encoder and 16 of the transformer's 49 blocks streamed")),
    (14, dict(name="16 GB", offload="pinned", stream_blocks="all",
              text="one model at a time, the text encoder and every transformer block streamed")),
    (0, dict(name="12 GB", offload="pinned", stream_blocks="all",  # the 16 GB placement: 11.6 GB at 480p
             text="one model at a time, the text encoder and every transformer block streamed")),
)
# CPU memory a pinned plan (12 to 32 GB) keeps while it generates, in GB: the page-locked models, 47.3 GB (FP8 VLM
# 25.7, Flash 16.4, VAE 5.2), plus Python, PyTorch and CUDA. The same for every pinned plan (they change only what is
# on the GPU). The value is the peak of the 16 GB plan with the released VAE (docs/consumer_gpus.md); with the Sol
# decoder in its place (the default, dits.py) a run keeps 1.6 GB less, and the value stays the larger one.
PINNED_RAM_GB = 54.5
VLM_FP8_GB = 25.7  # of which the FP8 VLM; left in the page cache (`--pin-vlm no`) it is read again at each request
# CPU memory a pinned plan (12 to 48 GB) keeps with the full INT8 DiT (`--dit pih3` / `pika`), in GB. Measured (RTX PRO
# 6000, 32 GB plan, the VLM page-locked, 480p, 124 frames; resident during the request): 60.5 GB with Pika unmerged
# (page-locked 50.4: the FP8 VLM 25.5, this DiT 20.9 and the rest), 58.4 GB merged (page-locked 49.1); Flash 55.0 GB in
# the same setting (page-locked 44.7); pi-H3 58.9 GB (page-locked 49.7). The largest value is kept for both DiTs.
INT8_PINNED_RAM_GB = 60.5
# `GPU_PLANS` for the full INT8 DiT: the same plans, except that the 24 GB plan streams 26 of its 50 blocks (Flash: 16
# of 49) when `--stream-blocks plan` asks for the plan's count. Its blocks are 0.41 GB each and its activations larger:
# with 16 streamed, the Teacher of the record_shop example (48,563 tokens at 480p) ran out of memory in the 24 GB budget
# with Pika and with pi-H3, which Flash fits (measured on an RTX PRO 6000 capped to 24 GB). The streaming hides behind
# the compute: with all 50 blocks streamed (16 GB plan) a step of the lipstick example took 5.36 s, as with every block
# resident.
INT8_PLAN_STREAM = {"24 GB": 26}
INT8_PLAN_TEXT = {"24 GB": "one model at a time, the text encoder and 26 of the transformer's 50 blocks streamed",
                  "16 GB": "one model at a time, the text encoder and every transformer block streamed",
                  "12 GB": "one model at a time, the text encoder and every transformer block streamed"}
# `--pin-vlm auto` page-locks an FP8 VLM folder (read as file views, codecopsd.models.fp8_linear) only with this much
# CPU memory available (the plan plus room for a request's frames): page-locked memory cannot be reclaimed, so locking
# it on a machine short of memory stalls it. Below that the VLM stays in the page cache, read again at each request.
PIN_VLM_RAM_GB = 64


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def pin_room_gb(info):
    """CPU memory in GB that page-locking can still take, for `--pin-vlm auto`: `hardware.available_ram_gb`, except
    that inside a memory cgroup all of its file cache counts as free (`hardware` keeps the active part as in use). The
    model files an earlier run read stay there as active cache, and the kernel drops them when memory is needed.
    Measured on an RTX 5060 Ti machine (85.4 GB cgroup limit): after one start, a restart saw 30.4 GB in use, nearly
    all of it model files in the cache, so it left the VLM unlocked and read it again at every request (5 to 42 s of
    text encoder time instead of 1.3 to 1.8 s)."""
    rooms = []
    for line in (_read("/proc/self/cgroup") or "").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # cgroup v2
            root, files = Path("/sys/fs/cgroup"), ("memory.max", "memory.current", "inactive_file", "active_file")
        elif "memory" in controllers.split(","):  # cgroup v1
            root, files = Path("/sys/fs/cgroup/memory"), ("memory.limit_in_bytes", "memory.usage_in_bytes",
                                                          "total_inactive_file", "total_active_file")
        else:
            continue
        d = root / path.lstrip("/")
        while True:
            limit, usage = _read(d / files[0]), _read(d / files[1])
            if limit and limit.isdigit() and int(limit) < 2**60 and usage and usage.isdigit():
                stat = dict(s.split() for s in (_read(d / "memory.stat") or "").splitlines() if len(s.split()) == 2)
                cache = sum(int(stat.get(k, 0)) for k in files[2:])
                rooms.append((int(limit) - int(usage) + cache) / GB)
            if d == root or root not in d.parents:
                break
            d = d.parent
    machine = info["ram"]["available_gb"]
    values = [v for v in [machine] + rooms if v]
    return min(values) if values else None


def gpu_plan(gpu_gb):
    """The placement plan (`GPU_PLANS`) for a GPU of `gpu_gb` GB: the first whose floor it reaches."""
    return next(plan for floor, plan in GPU_PLANS if gpu_gb >= floor)


def memory_plan(total, gpu_memory=None):
    """(budget, plan): the GPU memory to plan for in whole GB (`gpu_memory`, at most the GPU's `total`) and the plan
    of that budget: dict(name, offload, stream_blocks, text)."""
    budget = round(min(total, gpu_memory or total))
    return budget, gpu_plan(budget)


STREAM_CHOICES = ("auto", "plan", "all")  # --stream-blocks, besides a number of blocks


def cap_cpu_threads(prefix=""):
    """PyTorch's CPU threads capped to the container's CPU quota (cgroup v2 `cpu.max`, v1 `cpu.cfs_quota_us`). A
    container can see every core of its host and still be allowed only a share of their time (a RunPod RTX 5090 pod:
    120 cores visible, a quota of 12.75 CPUs). PyTorch then starts one thread per visible core, the quota throttles them
    in every 100 ms period, and each parallel CPU operation waits for its throttled threads: on that pod a tensor
    conversion took about 100 ms instead of 1 ms, and the extreme page took 326 s to start (39 s on a Slurm node
    with 16 CPUs). Nothing changes without a quota below the visible cores (Slurm jobs, most desktops). Returns the
    thread count set, or None."""
    import os

    import torch

    quota = None
    try:
        limit, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        quota = None if limit == "max" else int(limit) / int(period)
    except (OSError, ValueError):
        try:
            limit = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            quota = limit / int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read()) if limit > 0 else None
        except (OSError, ValueError):
            quota = None
    threads = max(1, int(quota)) if quota else None
    if threads is None or threads >= torch.get_num_threads():
        return None
    torch.set_num_threads(threads)
    print(f"{prefix}CPU threads: {threads}, the container's CPU quota ({quota:g} CPUs of the "
          f"{len(os.sched_getaffinity(0))} it sees)", flush=True)
    return threads


def int8_gemm_line(prefix=""):
    """Print which INT8 GEMM kernel the INT8 layers run on this GPU (`models.flash.int8_gemm_choice`, used by
    HyperFlow H3 Flash and the full INT8 DiT alike), as one line."""
    import torch

    if not torch.cuda.is_available():
        return
    from .models.flash import int8_gemm_choice

    capability = torch.cuda.get_device_capability()
    choice = int8_gemm_choice(capability)
    if choice is not None:
        int8 = f"{choice} (set by CodecOPSD on compute capability {capability[0]}.{capability[1]})"
    else:
        from .models.int8 import resolve_int8_gemm
        int8 = f"{resolve_int8_gemm(torch.device('cuda', 0))} (HyperFlow H3 Flash's own choice)"
    print(f"{prefix}INT8 GEMMs: {int8}", flush=True)


def setup(model, gpu_memory=None, offload="auto", prefix="", vlm=None, pin_vlm="auto", dit="pih3",
          stream_blocks="auto"):
    """The start of an extreme run, the demo page and the command line alike: PyTorch's CPU threads capped to a
    container's CPU quota (`cap_cpu_threads`), the process capped to `gpu_memory` GB when that is below the first
    GPU's own (`hardware.cap_gpu_memory`, CUDA context included), the plan of that budget, and with `offload="auto"`
    its placement, printed as "<prefix>GPU memory plan ...". Then whether a pinned plan page-locks the VLM (`vlm`:
    `load.vlm_source`; an FP8 VLM folder is page-locked with `pin_vlm` "yes", left in the page cache with "no", and
    with "auto" page-locked only with `PIN_VLM_RAM_GB` of CPU memory available; a VLM converted at load is always
    page-locked), printed as one line (`load.vlm_notice`), the hardware report with its warnings
    (`hardware.announce`: the CPU memory of a pinned plan, the commit headroom for the bf16 VLM files of `model`, the
    MiniMax-H3 folder, when they are converted) and the INT8 GEMM kernel. `dit` (dits.py): "pih3" or "pika" (the full
    INT8 DiT: its own streamed blocks, plan lines and CPU memory) or "flash". `stream_blocks` (pinned placements):
    "auto" (default) streams as many of the full DiT's blocks as each request needs (auto_stream.py; Flash: the plan's
    count), "plan" the plan's fixed count, "all" or a number that count. Returns dict(total (the GPU's GiB), budget
    (whole GB), plan (None unless "auto"), offload, stream_blocks ("auto", "all" or a number), stream_limit (the
    allocator's GiB with "auto", else None), pin_vlm (bool))."""
    from inference.load import vlm_notice, vlm_source

    cap_cpu_threads(prefix)  # before any CPU work of the load (a container's CPU quota)
    total = cap_gpu_memory(gpu_memory)  # PyTorch's allocator gets the budget minus the context
    budget, plan = memory_plan(total, gpu_memory)
    fixed, chosen = 0, None
    int8 = dit != "flash"
    texts, streams, pinned_ram = ((INT8_PLAN_TEXT, INT8_PLAN_STREAM, INT8_PINNED_RAM_GB) if int8
                                  else ({}, {}, PINNED_RAM_GB))
    if offload == "auto":
        chosen, offload = plan, plan["offload"]
        fixed = streams.get(plan["name"], plan["stream_blocks"])
    auto = offload == "pinned" and int8 and stream_blocks in (None, "auto")
    limit = None
    if auto:  # per request (auto_stream.py)
        from .auto_stream import allocator_limit_gib
        limit = allocator_limit_gib(total, gpu_memory)
        stream_blocks = "auto"
    elif stream_blocks in (None, "auto", "plan"):
        stream_blocks = fixed
    elif stream_blocks != "all":
        stream_blocks = int(stream_blocks)
    if chosen is not None:
        text = texts.get(plan["name"], plan["text"])
        if auto:
            text = ("one model on the GPU at a time, the text encoder streamed layer by layer, and for each request "
                    f"the fewest transformer blocks with which its tokens fit (allocator {limit:.1f} GiB)")
        elif stream_blocks != fixed:
            text += f"; --stream-blocks {stream_blocks}"
        print(f"{prefix}GPU memory plan {plan['name']}: {text}", flush=True)
    vlm = vlm or vlm_source()
    mapped = vlm["kind"] in ("downloaded", "saved")  # file views: page-locked in place, or left in the page cache
    info = detect()
    available = pin_room_gb(info)
    pin = not mapped or pin_vlm == "yes" or (pin_vlm == "auto" and (available is None or available >= PIN_VLM_RAM_GB))
    rule = "--pin-vlm no" if pin_vlm == "no" else f"less than {PIN_VLM_RAM_GB} GB of CPU memory available"
    vlm_notice(vlm, offload, pin, prefix, rule)
    ram = pinned_ram - (0 if pin else VLM_FP8_GB)
    announce(ram_gb=ram if offload == "pinned" else None,
             commit_gb=vlm_files_gb(model) if vlm["kind"] in ("converted", "bf16") else None, info=info)
    int8_gemm_line(prefix)
    return dict(total=total, budget=budget, plan=chosen, offload=offload, stream_blocks=stream_blocks,
                stream_limit=limit, pin_vlm=pin)


def place(pipe, run, prefix=""):
    """Where the weights of the extreme pipeline `pipe` wait between uses, by the `run` of `setup`. "none": every
    model on the GPU; "pinned": one model on the GPU at a time from page-locked CPU memory, the text encoder streamed
    layer by layer (from the page cache instead when `run["pin_vlm"]` is False and it was read as file views) and
    `run["stream_blocks"]` of the transformer's blocks streamed too ("all", a number, or "auto": as many as each
    request needs within `run["stream_limit"]` GiB, auto_stream.py)."""
    if run["offload"] == "none":
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        pipe.text_encoder.to("cuda")
    elif run["offload"] == "pinned":
        pipe.enable_pinned_offload(stream_blocks=run["stream_blocks"], pin_text_encoder=run["pin_vlm"])
        if run["stream_blocks"] == "auto":
            from .auto_stream import attach
            attach(pipe, run["stream_limit"], prefix=prefix)
    else:
        raise ValueError(f"the extreme path places its models with offload 'none' or 'pinned', not {run['offload']!r}")
