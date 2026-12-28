"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

What the extreme page (`python app.py ref2va_extreme`) adds to the shared demo (inference/demo/). The shared modules
call these hooks only on that page (`state.EXTREME`, set by `configure`); the other pages never import this module.

    add_args, configure, ensure, setup      its options, names, downloads, GPU memory plan (demo/main.py)
    build_pipe, after_build, place          its pipeline (dits.py) and placement (demo/pipelines.py)
    request_kwargs, add_audio_track         a request's sampler steps and soundtrack (demo/requests.py)
    failure                                 what the page says for a run out of GPU memory (demo/requests.py)
    own_cache, cache_name, cache_names, left_off, shown_meta, label_key
                                            which stored example results it shows, with which times (demo/cache.py)
    summary_line, examples_note             the header line and the line under the examples (demo/ui.py)

V1.5 and custom adapters use separate example caches for each weight file and scope.
For V1.0 on reference tokens, the default pi-H3 page shows an example's own results when its folder holds Ours
and the Teacher (`--build-cache`, `dits.CACHE_FOLDERS`), else the videos of the online demo (the standard page's
stored results, RTX PRO 6000) with the times this path measured on a consumer GPU (example_times/<gpu>.json,
`--example-times`). `--dit flash` shows HyperFlow H3 Flash's own example list and stored results.
"""

import json
import statistics
from pathlib import Path

from . import dits, plans
from .pipeline import add_audio_track  # noqa: F401  (demo/requests.py writes the soundtrack with it)

TIMES = Path(__file__).resolve().parent / "example_times"  # <name>.json: one consumer GPU's example times each
DEFAULT_TIMES = "rtx5090"
BORROWED = "minimax_h3_ref2va"  # the stored results shown for an example without its own (the online demo's)
ARGS = None  # the page's options (`configure`)
_TIMES = {}  # the loaded example times table


def add_args(p):
    """The options of the extreme page."""
    p.add_argument("--dit", choices=list(dits.DITS), default=dits.DEFAULT_DIT,
                   help=f"the transformer and its sampler (default {dits.DEFAULT_DIT}): pih3 = the full MiniMax-H3 "
                        "Ref2VA DiT from Comfy-Org's pruned INT8 ConvRot file with pi-H3's 4-step adapter; pika = the "
                        "same DiT with Pika H3 Flex, 6 steps; flash = HyperFlow H3 Flash (--steps; inference/extreme/"
                        "dits.py)")
    p.add_argument("--steps", type=int, choices=list(dits.FLASH_STEPS), default=dits.DEFAULT_FLASH_STEPS,
                   help=f"--dit flash: HyperFlow H3 Flash's sampling steps, {dits.DEFAULT_FLASH_STEPS} (default), 6 or 8")
    p.add_argument("--pika", choices=list(dits.PIKA_MODES), default="unmerged",
                   help="--dit pika: Pika H3 Flex as a bf16 LoRA beside the INT8 layers (default) or merged into INT8 "
                        "codes built once by python -m inference.extreme.build_pika_merged")
    p.add_argument("--pika-merged", default=None,
                   help=f"--pika merged: the merged INT8 file (default: models/{dits.MERGED_FILE})")
    p.add_argument("--comfy-dit", default=None, help="--dit pih3 or pika: Comfy-Org's INT8 file (default: models/"
                   "MiniMax-H3-Comfy-Org/diffusion_models/, downloaded on first use)")
    p.add_argument("--flash-weights", default=str(dits.flash_weights()),
                   help="--dit flash: the ref2va_int8_convrot/ folder of VideoRebirthAI/hyperflow-h3-flash")
    p.add_argument("--gpu-memory", type=float, default=None,
                   help="the GPU memory in GB to plan for: 12, 16, 24, 32 or 48 (default: the first GPU's own). It "
                        "picks what waits in CPU memory (docs/consumer_gpus.md); below the GPU's size the process is "
                        "also capped to it, CUDA context included")
    p.add_argument("--stream-blocks", default="auto",
                   help="on a pinned plan: how many transformer blocks stream from CPU memory; auto (default): with "
                        "--dit pih3 / pika, the fewest with which each request's tokens fit (a request that cannot fit "
                        "is refused before its denoising), with --dit flash the plan's count; plan: the plan's fixed "
                        "count; all, or a number")
    p.add_argument("--vae-encoder", choices=["taeh3", "released"], default="taeh3",
                   help="what encodes the references: taeh3 (default; the VAE encode stage about 50x faster) or the "
                        "released VAE encoder")
    p.add_argument("--vae-decoder", choices=["sol", "released"], default="sol",
                   help="what decodes the video: sol (default; NVIDIA's Sol-H3-VAE decoder, with --vae-encoder taeh3) "
                        "or the released VAE decoder")
    p.add_argument("--sage2", choices=["on", "off"], default="on",
                   help="SageAttention2 for the self-attention of the transformer blocks (on, default: faster, not "
                        "exact; needs the sageattention package, else the page says so and keeps its attention kernel)")
    p.add_argument("--fused", choices=["on", "off"], default="on",
                   help="--dit pih3 or pika: fused Triton kernels for the small operations of every transformer block "
                        "(on, default: bit-identical to eager PyTorch); off: eager PyTorch")
    p.add_argument("--example-times", default=DEFAULT_TIMES,
                   help=f"the consumer GPU whose measured times the examples show (inference/extreme/example_times/"
                        f"<name>.json; default {DEFAULT_TIMES})")


def configure(args, page, state):
    """After the options are parsed: this module as the page's hooks (`state.EXTREME`), the names of the DiT and its
    sampler on the page, its heading and, with `--dit flash`, Flash's own example list. Returns the page."""
    import sys

    global ARGS
    ARGS = args
    name = page["model"]
    state.EXTREME = sys.modules[__name__]
    args.stream_blocks_asked = args.stream_blocks  # main.py resets args.stream_blocks before `setup` reads it
    state.STEPS["flash"] = args.steps  # the live progress bar's count before the first run
    state.SAMPLER[name] = dits.label(args.dit, args.steps)
    state.LABELS[name] = dits.PAGE_LABEL[args.dit]
    page = {**page, "heading": page.get("heading_by_dit", {}).get(args.dit, page["heading"])}
    if args.dit in page.get("examples_by_dit", {}):
        page["examples"] = page["examples_by_dit"][args.dit]
    return page


def ensure(args):
    """First launch: what `--dit` reads (dits.ensure) and the stored example results the page shows: the online demo's
    (`BORROWED`) for pi-H3 and Pika, HyperFlow H3 Flash's own for Flash."""
    from codecopsd.download import ensure_examples

    dits.ensure(args.dit, bf16_vlm=args.text_encoder == "bf16", lora=args.default_lora)
    if not args.legacy_gallery:
        return
    if args.dit == "flash":
        dits.fetch_results(dits.CACHE_FOLDERS["flash"])
    else:
        ensure_examples([BORROWED], results=True)


def setup(args, vlm):
    """The CPU threads, the memory cap, the plan, the VLM line and the hardware report (plans.setup); the run's
    placement is kept on `args`."""
    run = plans.setup(args.model, args.gpu_memory, args.offload, prefix="[app] ", vlm=vlm, dit=args.dit,
                      stream_blocks=args.stream_blocks_asked)
    args.gpu_memory, args.plan, args.run = run["budget"], run["plan"], run  # the budget the page states
    args.offload, args.stream_blocks, args.pin_vlm = run["offload"], run["stream_blocks"], run["pin_vlm"]
    args.stream_limit = run["stream_limit"]


def build_pipe(args, lora):
    """The page's pipeline (dits.build_pipeline) in CPU memory."""
    return dits.build_pipeline(args.dit, args.model, lora, text_encoder=args.text_encoder,
                               text_encoder_path=getattr(args, "vlm_fp8", None), pika_mode=args.pika,
                               merged=args.pika_merged, comfy=args.comfy_dit, flash=args.flash_weights,
                               vae_encoder=args.vae_encoder, vae_decoder=args.vae_decoder,
                               download_weights=not args.no_download, fused=args.fused == "on", prefix="[app] ",
                               lora_scope=args.lora_scope)


def after_build(pipe, backend):
    """SageAttention2 in the transformer blocks with `--sage2 on` (`backend`: the attention kernel of the rest)."""
    if ARGS.sage2 == "on":
        from .sage2 import use_sage2
        use_sage2(pipe.transformer, backend, prefix="[app] ")


def place(pipe):
    """The page's placement (plans.place with the run of `setup`)."""
    plans.place(pipe, ARGS.run, prefix="[app] ")


def request_kwargs(pipe):
    """Extra arguments of a request: HyperFlow H3 Flash's step count."""
    return {"num_inference_steps": ARGS.steps} if getattr(pipe, "sampler", None) == "flash" else {}


def failure(error, pipe):
    """What the page says for a run stopped by `error` (a `torch.OutOfMemoryError`; the pipeline has already handed
    the GPU back, pipeline.py `recover`): dict(too_large (a request refused before its denoising,
    `auto_stream.RequestTooLarge`), reason (one sentence, `auto_stream.failure_text`)). Keeps no reference to
    `error`."""
    from .auto_stream import RequestTooLarge, failure_text

    return dict(too_large=isinstance(error, RequestTooLarge),
                reason=failure_text(error, getattr(pipe, "failed_stage", None), ARGS.gpu_memory,
                                    auto=ARGS.offload != "pinned" or ARGS.stream_blocks == "auto"))


# ------------------------------------------------------------------------------------------- stored example results

def own_cache(name):
    """The folder under assets/examples/cache/ where this page stores its own example results (`--build-cache`): one
    per `--dit` (`dits.CACHE_FOLDERS`), so a click never shows another DiT's stored result."""
    folder = dits.CACHE_FOLDERS[ARGS.dit]
    key = getattr(ARGS, "video_cache", None)
    return f"{folder}_{key}" if key else folder


def _own_state(name, ex):
    """What the page's own folder holds for example `ex`: "done" (Ours and Teacher both stored), "oom" (a run out of
    GPU memory within the page's budget is stored), "partial" (one of them) or None (nothing)."""
    from inference.demo.state import CACHE

    try:
        meta = json.loads((CACHE / own_cache(name) / str(ex) / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    runs = [meta.get(w) or {} for w in ("student", "released")]
    if any(r.get("oom") for r in runs):
        return "oom"
    done = [r.get("denoise") is not None for r in runs]
    return "done" if all(done) else "partial" if any(done) else None


def borrows():
    """Whether this page shows the online demo's stored results for examples without their own (pi-H3 and Pika)."""
    return ARGS.dit != "flash" and ARGS.legacy_gallery


def cache_name(name, ex=None):
    """The folder under assets/examples/cache/ that the page reads example `ex`'s stored results from (`ex` None: its
    own folder): its own once it holds both Ours and the Teacher (or a run out of memory), else the online demo's
    (`BORROWED`). `--build-cache` reads and writes the own folder only."""
    own = own_cache(name)
    if not borrows() or ex is None or getattr(ARGS, "build_cache", False):
        return own
    return own if _own_state(name, ex) in ("done", "oom") else BORROWED


def cache_names(name):
    """Every folder under assets/examples/cache/ that the page may show stored results from."""
    return [own_cache(name)] + ([BORROWED] if borrows() else [])


def left_off(name, ex):
    """Whether example `ex` is left off the page: one whose own run went out of GPU memory within the page's budget
    (no workaround, no borrowed result in its place)."""
    return borrows() and _own_state(name, ex) == "oom"


def times_table():
    """The example times of `--example-times` (example_times/<name>.json): dict(gpu, setting, examples), or {}."""
    if "table" not in _TIMES:
        path = TIMES / f"{ARGS.example_times}.json"
        try:
            _TIMES["table"] = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            print(f"[app] example times {path}: not read ({type(e).__name__}); the examples show the stored times",
                  flush=True)
            _TIMES["table"] = {}
    return _TIMES["table"]


def shown_meta(name, ex, meta):
    """The stored results of example `ex` as the page shows them: an example shown from the online demo's folder
    keeps its videos and token counts but takes the times this path measured (`times_table`: whole request, denoise,
    GPU); its stage table is dropped, as it was measured with the online demo's model. Other results as they are."""
    table = times_table().get("examples", {}).get(str(ex))
    if not meta or not table or cache_name(name, ex) != BORROWED:
        return meta
    meta = dict(meta)
    for who in ("student", "released"):
        if who in meta and who in table and meta[who].get("denoise") is not None:
            entry = {k: v for k, v in meta[who].items() if k not in ("stats", "process")}
            meta[who] = {**entry, **table[who], "gpu": times_table()["gpu"]}
    meta["gpu"] = times_table()["gpu"]
    return meta


def label_key(name, ex, state):
    """The key of `state.SAMPLER` naming the model of example `ex`'s stored results on the page: the page's own model,
    or for a result shown from the online demo a line that names both (its video's model, this path's times)."""
    if cache_name(name, ex) != BORROWED:
        return name
    key = f"{name}:borrowed"
    if key not in state.SAMPLER:
        gpu = times_table().get("gpu", "")
        state.SAMPLER[key] = (f"video: {state.SAMPLER[BORROWED]} (the online demo, RTX PRO 6000)"
                              + (f"; times: {state.SAMPLER[name]} on an {short_gpu(gpu)}" if gpu else ""))
    return key


def short_gpu(name):
    """"RTX 5090" for "NVIDIA GeForce RTX 5090"."""
    for cut in ("NVIDIA ", "GeForce "):
        name = name.replace(cut, "")
    return name.strip()


# ------------------------------------------------------------------------------------------------- page text

def typical_seconds():
    """The median whole-request seconds of Ours over the table's examples at 480p with 124 frames and two or more
    references (`examples_of` of the video page), or None."""
    from inference.examples import examples_of, flag_values

    examples = times_table().get("examples", {})
    picked = []
    for folder, spec in examples_of(BORROWED, list(examples)):
        a = spec["args"]
        if (flag_values(a, "--height")[:1], flag_values(a, "--frames")[:1]) == (["480"], ["124"]) \
                and len(flag_values(a, "--reference")) >= 2:
            picked.append(examples[folder.name]["student"]["total"])
    return statistics.median(picked) if picked else None


def summary_line():
    """The extreme page's line under the summary (escaped HTML), as the online Space's: the typical whole request on
    the consumer GPU of the example times, the GPU's name in green."""
    import html

    seconds, gpu = typical_seconds(), times_table().get("gpu")
    if not (borrows() and seconds and gpu):
        return ""
    return (f'On an <span style="color: #16a34a; font-weight: 700">{html.escape(short_gpu(gpu))}</span>: '
            f"<b>~{seconds:.0f} s end to end</b> for a 5 s 480p video with <b>multiple references</b>.")


def examples_note():
    """One line under the examples: where their times and videos come from."""
    gpu = times_table().get("gpu")
    if not (borrows() and gpu):
        return ""
    return (f"Example times: measured on an {short_gpu(gpu)} with this page's settings. Example videos: the RTX PRO "
            "6000 runs of the online demo.")
