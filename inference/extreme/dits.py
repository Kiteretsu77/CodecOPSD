"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The transformers (DiTs) of the extreme path (`--dit`, command line and the extreme page), their downloads and the
pipeline around each:

    --dit pih3   (default) the full MiniMax-H3 Ref2VA transformer as Comfy-Org's pruned INT8 ConvRot file (all 50
                 blocks, 19.5 GB, `Comfy-Org/MiniMax-H3`) with pi-H3's 4-step adapter (`Lakonik/pi-H3`,
                 `pi_h3_4step_adapter`): a rank-64 LoRA and AdaLN differences, moved from the pruned FL2VA model it was
                 trained on onto this Ref2VA model (`models.int8_dit.apply_pih3`); 4 plain Euler steps
    --dit pika   the same INT8 DiT with Pika H3 Flex (6 steps, the clean prediction re-noised after each call),
                 unmerged or merged (`--pika`)
    --dit flash  HyperFlow H3 Flash (Video Rebirth's compressed MiniMax H3 transformer: 13.9B parameters, INT8 and low
                 rank, 16 GB, its own two-time sampler, 4, 6 or 8 steps)

Everything else is the same for the three: the CodecOPSD LoRA (always unmerged) and its drop, TAEH3 encodes the
references, the Sol-H3-VAE decoder decodes (`vae_parts`), the FP8 VLM, the GPU memory plans of plans.py; the Teacher is
the same DiT without the CodecOPSD LoRA.

Pika H3 Flex (`--pika`): "unmerged" (default) reads only downloaded files and runs Pika as a bf16 LoRA beside every
INT8 layer; "merged" reads INT8 codes with Pika in them, built once on this machine from the released bf16 DiT
(`python -m inference.extreme.build_pika_merged`; 10 to 12 % less time per step, measured on an RTX PRO 6000).

The models are downloaded on first use (`ensure`, `codecopsd.download`): for pi-H3 the Comfy-Org file, pi-H3's adapter
(503 MB) and the 58 tensors of the pruned FL2VA model its adapter is a difference to (80 MB, read in part from
`multimodalart/MiniMax-H3-Pruned` with HTTP range requests); for Pika the Comfy-Org file and Pika H3 Flex; for Flash
its folder. They are base models, not ours, so they are not counted; the CodecOPSD LoRA is counted at every load as on
every path.
"""

import zipfile
from pathlib import Path

from codecopsd import download
from codecopsd.download import EXTREME, model_dir

DITS = ("pih3", "pika", "flash")  # --dit
DEFAULT_DIT = "pih3"  # --dit default of the command line and the extreme page
INT8_DITS = ("pih3", "pika")  # the full INT8 DiT (models/int8_dit.py) with a step distillation
SAMPLER = {"pih3": "pih3", "pika": "pika", "flash": "flash"}  # their samplers (samplers.py)
STEPS = {"pih3": 4, "pika": 6}  # their transformer calls (pi-H3's FlowEuler grid; Pika's knots); Flash: --steps
FLASH_STEPS = (4, 6, 8)
DEFAULT_FLASH_STEPS = 4


def label(dit, steps=None):
    """The model line of the page and the command line: which DiT and sampler run."""
    if dit == "flash":
        return f"HyperFlow H3 Flash (a compressed MiniMax H3), {steps or DEFAULT_FLASH_STEPS} steps"
    return {"pih3": "MiniMax H3 Ref2VA (Comfy-Org pruned INT8) with pi-H3, 4 steps",
            "pika": "MiniMax H3 Ref2VA (Comfy-Org pruned INT8) with Pika H3 Flex, 6 steps"}[dit]


PAGE_LABEL = {"pih3": "video (full INT8 DiT + pi-H3)", "pika": "video (full INT8 DiT + Pika H3 Flex)",
              "flash": "video (HyperFlow H3 Flash)"}  # the page's loading line
# The folder under assets/examples/cache/ where the extreme page keeps its own stored example results for each DiT (the
# names of the earlier layout, kept so existing results stay in use)
CACHE_FOLDERS = {"pih3": "h3_flash_ref2va_pih3", "pika": "h3_flash_ref2va_full", "flash": "h3_flash_ref2va"}
PIKA_MODES = ("unmerged", "merged")
COMFY_FOLDER = "MiniMax-H3-Comfy-Org"  # models/<folder>: Comfy-Org/MiniMax-H3 (codecopsd.download.REPOS)
COMFY_FILE = "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
MERGED_FILE = "minimax_h3_ref2va_int8_convrot_pika_flex_merged.safetensors"  # models/<file>, built by us
PIH3_FOLDER = "pi-H3"  # models/<folder>: Lakonik/pi-H3, its plain 4-step adapter only (codecopsd.download.REPOS)
PIH3_ADAPTER = "pi_h3_4step_adapter/diffusion_pytorch_model.safetensors"
# The folders of models/ each DiT reads besides the MiniMax-H3 one (without its transformer), `codecopsd.download.REPOS`
FOLDERS = {"pih3": [COMFY_FOLDER, PIH3_FOLDER], "pika": [COMFY_FOLDER, "Pika-H3-Flex"], "flash": ["hyperflow-h3-flash"]}


def comfy_file():
    """models/MiniMax-H3-Comfy-Org/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors."""
    return model_dir(COMFY_FOLDER) / COMFY_FILE


def merged_file():
    """models/minimax_h3_ref2va_int8_convrot_pika_flex_merged.safetensors (build_pika_merged.py)."""
    return download.MODELS_DIR / MERGED_FILE


def pika_file():
    """Pika H3 Flex's ref2va/adapter.safetensors, next to the MiniMax-H3 folder in use."""
    return model_dir("Pika-H3-Flex") / "ref2va" / "adapter.safetensors"


def pih3_file():
    """models/pi-H3/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors."""
    return model_dir(PIH3_FOLDER) / PIH3_ADAPTER


def pih3_base_file():
    """models/pi-H3/pruned_fl2va_tensors.safetensors (`codecopsd.download.ensure_tensors`)."""
    return model_dir(PIH3_FOLDER) / download.TENSORS[PIH3_FOLDER][1]


def flash_weights():
    """The default HyperFlow H3 Flash folder: ref2va_int8_convrot/ of `VideoRebirthAI/hyperflow-h3-flash`, next to
    the MiniMax-H3 folder in use (`codecopsd.download.model_dir`)."""
    return model_dir("hyperflow-h3-flash") / "ref2va_int8_convrot"


def transformer_config(folder):
    """The released transformer config (`transformer_ref/config.json` of the MiniMax-H3 folder `folder`). The extreme
    path does not download the released transformer, so the config alone is fetched (pinned revision) when missing."""
    path = Path(folder) / "transformer_ref" / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        repo, revision, _ = download.REPOS["MiniMax-H3-Ref2VA"]
        print(f"[download] {repo}/transformer_ref/config.json -> {path}", flush=True)
        hf_hub_download(repo, "transformer_ref/config.json", revision=revision, local_dir=folder)
    from codecopsd.models import MiniMaxH3CodecOPSDTransformer3DModel

    return dict(MiniMaxH3CodecOPSDTransformer3DModel.load_config(folder, subfolder="transformer_ref"))


def ensure(dit=DEFAULT_DIT, examples=True, dry_run=False, bf16_vlm=False):
    """What `--dit` reads, as `codecopsd.download.ensure` does it for the other models: the FP8 VLM first, the
    MiniMax-H3 folder without its transformer (and without its bf16 VLM when the FP8 one is there), the folders of
    `FOLDERS[dit]` (with pi-H3's base tensors, `codecopsd.download.TENSORS`), the CodecOPSD LoRA and the example media.
    The merged Pika file is built here, never downloaded (build_pika_merged.py)."""
    fp8 = download.ensure_vlm_fp8(dry_run) is not None or download.vlm_fp8_source()[0] is not None
    skip = ["transformer_ref/*"] + (["text_encoder/*"] if fp8 and not bf16_vlm else [])
    download.ensure_folder("MiniMax-H3-Ref2VA", dry_run, skip)
    for folder in FOLDERS[dit]:
        download.ensure_folder(folder, dry_run)
        if folder in download.TENSORS:
            download.ensure_tensors(folder, dry_run)
    download.ensure_lora(EXTREME, dry_run)
    if examples:
        download.ensure_examples([EXTREME], False, dry_run)


def fetch_results(folder):
    """The stored example results of the extreme page's cache folder `folder` (assets/examples/cache/<folder>/, e.g.
    HyperFlow H3 Flash's) from the example archive of the extreme key (`codecopsd.download.archive_of`), unpacked when
    that folder has none or those of an older archive (its .release file). Returns True when they are in place; a
    failure is reported and the page goes on without them."""
    out = download.EXAMPLES / "cache" / folder
    tag = out / ".release"
    archive_name = download.EXAMPLE_ARCHIVES[EXTREME]
    if (tag.read_text().strip() == archive_name) if tag.is_file() else any(out.glob("*/meta.json")):
        return True
    repo, revision, file = download.archive_of(EXTREME)
    wanted = f"assets/examples/cache/{folder}/"
    try:
        from huggingface_hub import hf_hub_download

        print(f"[download] {repo}/{file} -> {out.relative_to(download.ROOT)}/", flush=True)
        archive = hf_hub_download(repo, file, revision=revision)
        root = download.ROOT.resolve()
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if m.filename.startswith(wanted) and not m.is_dir()]
            for m in members:  # only files under this cache folder, inside the repo
                if not (download.ROOT / m.filename).resolve().is_relative_to(root):
                    raise zipfile.BadZipFile(f"unexpected member {m.filename!r}")
            for m in members:
                z.extract(m, download.ROOT)
        out.mkdir(parents=True, exist_ok=True)
        tag.write_text(archive_name + "\n")
        return True
    except Exception as e:  # no network, no access, a broken archive
        print(f"[download] {file}: {e!r}", flush=True)
        return False


def check_files(dit, pika_mode="unmerged", merged=None, comfy=None, flash=None):
    """The files `dit` reads, or SystemExit naming the missing one and how to get it."""
    if dit == "flash":
        folder = Path(flash or flash_weights())
        if not folder.is_dir():
            raise SystemExit(f"no HyperFlow H3 Flash folder at {folder}: run without --no-download")
        return
    comfy = Path(comfy or comfy_file())
    if not comfy.is_file():
        raise SystemExit(f"no Comfy-Org INT8 file at {comfy}: run without --no-download (python -m codecopsd.download "
                         f"{EXTREME} fetches it)")
    if dit == "pih3":
        for path in (pih3_file(), pih3_base_file()):
            if not path.is_file():
                raise SystemExit(f"no {path}: run without --no-download (python -m codecopsd.download {EXTREME})")
        return
    if not pika_file().is_file():
        raise SystemExit(f"no Pika H3 Flex adapter at {pika_file()}: run without --no-download")
    if pika_mode == "merged" and not Path(merged or merged_file()).is_file():
        raise SystemExit(f"--pika merged: no merged INT8 file at {merged or merged_file()}; build it once with "
                         "python -m inference.extreme.build_pika_merged, or use --pika unmerged")


def vae_parts(vae_encoder="taeh3", vae_decoder="sol", download_weights=True):
    """(TAEH3 weights or None, the VAE class the pipeline reads its VAE folder with, None for the released one). TAEH3
    encodes the references (`vae_encoder` "taeh3", taeh3.py) and NVIDIA's Sol-H3-VAE decoder decodes (`vae_decoder`
    "sol", sol_vae.py); the released VAE is then not loaded at all (no 5.2 GB of it in page-locked CPU memory on the
    pinned plans). "released" brings the released VAE back for that part; the Sol decoder needs TAEH3 (it has no
    encoder of its own), so with the released encoder the released VAE also decodes. The weights are downloaded on
    first use unless `download_weights` is False."""
    from .taeh3 import taeh3_weights

    taeh3 = taeh3_weights(download_weights) if vae_encoder == "taeh3" else None
    vae_class = None
    if vae_decoder == "sol" and taeh3 is not None:
        from . import sol_vae
        vae_class = sol_vae.released_vae_stand_in(sol_vae.weights(download_weights))
    return taeh3, vae_class


def build_pipeline(dit, folder, lora=None, lora_weight_name=None, text_encoder="fp8", text_encoder_path=None,
                   pika_mode="unmerged", merged=None, comfy=None, flash=None, vae_encoder="taeh3", vae_decoder="sol",
                   download_weights=True, fused=True, prefix=""):
    """The extreme pipeline of `dit` (`pipeline.ExtremeRef2VAPipeline`) in CPU memory: the released MiniMax-H3 folder
    `folder` without its transformer; the VAE parts of `vae_parts`; the transformer: for "pih3" / "pika" the Comfy-Org
    INT8 DiT (`comfy`) with pi-H3's adapter, or with Pika H3 Flex `pika_mode` (`merged`: the merged file); for
    "flash" HyperFlow H3 Flash (`flash`: its folder); then the CodecOPSD LoRA `lora` when given (a .safetensors file,
    or a Hub repo id with `lora_weight_name`; counted at every load, `load_condition_lora`). `fused`: the INT8
    transformer's blocks run the fused Triton kernels (models/fused_block.py, every kernel checked bit-identical to
    eager PyTorch on the GPU before use; `--fused off`: eager PyTorch). `text_encoder`: a key of
    `inference.load.TEXT_ENCODERS`; `text_encoder_path`: an FP8 VLM folder. Prints one line naming the DiT and one
    naming the VAE parts."""
    from inference.load import TEXT_ENCODERS

    from .pipeline import ExtremeRef2VAPipeline

    if dit not in DITS:
        raise ValueError(f"dit must be one of {DITS}, got {dit!r}")
    check_files(dit, pika_mode, merged, comfy, flash)
    taeh3, vae_class = vae_parts(vae_encoder, vae_decoder, download_weights)
    fp8 = TEXT_ENCODERS[text_encoder]
    if dit == "flash":
        from .models.flash import H3FlashCodecOPSDTransformer3DModel

        transformer = H3FlashCodecOPSDTransformer3DModel.from_flash(str(flash or flash_weights()))
        pipe = ExtremeRef2VAPipeline.from_release(folder, "flash", transformer, vae_class, fp8, text_encoder_path)
        note = f"HyperFlow H3 Flash ({flash or flash_weights()})"
    else:
        from .models.int8_dit import MiniMaxH3Int8CodecOPSDTransformer3DModel, apply_pih3

        pipe = ExtremeRef2VAPipeline.from_release(folder, SAMPLER[dit], None, vae_class, fp8, text_encoder_path)
        comfy = str(comfy or comfy_file())
        config = transformer_config(folder)
        if dit == "pih3":
            transformer = MiniMaxH3Int8CodecOPSDTransformer3DModel.from_comfy_int8(config, comfy)
            transformer.int8_report["pih3"] = apply_pih3(transformer, str(pih3_file()), str(pih3_base_file()))
            what = "pi-H3's 4-step adapter (its LoRA in bf16 beside the INT8 layers, AdaLN in its own coordinates)"
        else:
            merged = str(merged or merged_file()) if pika_mode == "merged" else None
            transformer = MiniMaxH3Int8CodecOPSDTransformer3DModel.from_comfy_int8(
                config, comfy, pika=str(pika_file()), pika_mode=pika_mode, merged=merged)
            what = ("Pika H3 Flex unmerged (a bf16 LoRA beside each INT8 layer)" if pika_mode == "unmerged" else
                    f"Pika H3 Flex merged into the INT8 codes ({Path(merged).name}, built by us)")
        pipe.register_modules(transformer=transformer)
        from .models import fused_block

        kernels = fused_block.enable(transformer, "all" if fused else [])  # --fused (default on)
        if kernels:
            print(f"{prefix}fused Triton kernels for the small operations of every block: {', '.join(kernels)} "
                  "(--fused; each checked bit-identical to eager on the GPU before use)", flush=True)
        note = (f"the full MiniMax-H3 Ref2VA transformer, Comfy-Org's pruned INT8 ConvRot file ({Path(comfy).name}), "
                f"{what}, {STEPS[dit]} steps")
    print(f"{prefix}DiT (--dit {dit}): {note}", flush=True)
    if lora:
        pipe.load_condition_lora(lora, lora_weight_name)
    if taeh3 is not None:
        from .taeh3 import use_taeh3_encoder
        use_taeh3_encoder(pipe, taeh3)
    encoder = "TAEH3" if taeh3 is not None else "the released VAE encoder"
    decoder = (f"the Sol-H3-VAE decoder (loaded in {pipe.vae.load_s:.1f} s; the released VAE not loaded)"
               if vae_class is not None else "the released VAE decoder"
               + (" (the Sol decoder needs --vae-encoder taeh3)" if vae_decoder == "sol" and taeh3 is None else ""))
    print(f"{prefix}VAE: {encoder} encodes the references, {decoder} decodes", flush=True)
    return pipe
