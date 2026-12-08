# <img src="assets/readme/comfyui_logo.svg" height="36" alt="ComfyUI logo"> ComfyUI-CodecOPSD (MiniMax-H3-Image)

[⬅ Back to parent page](README.md)

<p align="center">
<a href="https://arxiv.org/abs/2611.31184"><img src="https://img.shields.io/badge/arXiv-2611.31184-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://kiteretsu77.github.io/CodecOPSD_website/"><img src="https://img.shields.io/badge/Project-Website-pink?logo=googlechrome&logoColor=white"></a>
<a href="https://github.com/Kiteretsu77/CodecOPSD#codec_pruning"><img src="https://img.shields.io/badge/Method-Codec%20Pruning-24292f?logo=github&logoColor=white"></a>
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Models&message=H3-Image&color=orange"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Space&message=H3-Image%20Demo&color=1f4e9c"></a>
</p>

**CodecOPSD** prunes redundant condition tokens with a video codec and trains a small LoRA on the kept tokens by
on-policy self-distillation. On MiniMax-H3-Image it drops $\color{#4493F8}{\boldsymbol{\mathsf{65}}}$ \% of the reference tokens on average
with almost unchanged quality: $\color{#1a7f37}{\boldsymbol{\mathsf{2x}}}$ faster denoising,
$\color{#CF222E}{\boldsymbol{\mathsf{1.9x}}}$ faster in total, and up to
$\color{#CF222E}{\boldsymbol{\mathsf{3.8x}}}$ faster denoising with more reference pictures.

This folder brings CodecOPSD to ComfyUI's native MiniMax-H3-Image (reference pictures to image), in two versions
([speed table](#speed-and-memory)):

- [Standard](#standard-version): CodecOPSD on ComfyUI's official template, for a clear illustration.
- [Extra Accelerated](#extra-accelerated-version) ($\color{#CF222E}{\boldsymbol{\mathsf{preferred}}}$): adds our
  acceleration findings (faster VLM and reference encode), 1.6x faster than Standard: 21 s end to end on RTX 5080.

⭐ **If you like CodecOPSD, please help ⭐⭐star⭐⭐ this repo. Thanks!** 🤗

## Updates

- **2026-12-08**: [Standard version](#standard-version): our two nodes on ComfyUI's official image edit template.
- **2026-12-08**: [Extra Acceleration](#extra-accelerated-version): bfloat16 VLM and TAEH3 reference encode.

## Two modules

CodecOPSD replaces only $\color{#4493F8}{\boldsymbol{\mathsf{two\ nodes}}}$ of ComfyUI's image edit graph; the rest
is ComfyUI's own.

1. $\color{#1a7f37}{\boldsymbol{\mathsf{MiniMax\ H3\ Image\ Conditioning\ with\ CodecOPSD}}}$: ComfyUI's
   image conditioning plus codec pruning on the reference pictures; the VLM reads only the kept tokens. The reference
   resolution stays ComfyUI's (short edge 1024 to 2048 for the DiT, 1024 for the VLM).
2. $\color{#1a7f37}{\boldsymbol{\mathsf{CodecOPSD\ Image\ LoRA}}}$: our LoRA acts only on the reference tokens,
   in the attention and feed-forward layers of the DiT; the noisy image tokens and the VLM tokens are left as they
   are. It adapts the model to the pruned token pattern.

<img src="assets/readme/workflow_detail_image.png" width="100%" alt="The CodecOPSD_desk_setup_edit_image_standard workflow in ComfyUI">

<details>
<summary>Files</summary>

| file | what it holds |
|---|---|
| `image_nodes.py` | the two nodes |
| `image_patch.py` | node 2: the LoRA on the reference rows, the token drop and the optional SageAttention |
| `codecopsd_glue.py` | node 1: codec pruning of the reference pictures |
| `vlm.py` | node 1: our copy of ComfyUI's MiniMax H3 VLM encode, with the VLM drop and bfloat16 compute built in |
| `vae_encode.py` | node 1: the reference encode (MiniMax-H3-Image VAE or TAEH3) |
| `patch.py` | node 2: the LoRA code shared with our video nodes |
| `codecopsd_lib/` | the CodecOPSD code the nodes need (codec pruning, configs), copied unchanged from `src/codecopsd/` |
| `web/codecopsd.js` | red title bars on the two nodes |
| `assets/` | `readme/`: the pictures of this README; `example_inputs/`: references and prompt of the example (`desk_setup_*`) |
| `example_workflows/` | the ready graphs and their thumbnails, where ComfyUI looks for a pack's Templates |
| `run.py`, `api_workflows/` | the command line and the graphs it fills (`image_standard.json`, `image_extra_acceleration.json`) |

</details>

## Built on

- Workflow: ComfyUI's official template [MiniMax-H3-Image: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json) with our two nodes; 6 steps, CFG 1, as
  shipped. Its prompt enhancer is switched off in our template.
- Encode node: our own copy of ComfyUI's MiniMax H3 Image Conditioning
  ([nodes_minimax_h3.py](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)), so later
  ComfyUI changes do not reach it.
- Models: ComfyUI's stock loaders; all models but our LoRA come from their authors ([Models](#models)).

## Requirements

| | |
|---|---|
| OS | Linux x86_64 (glibc 2.28 or newer); Windows x86_64 not tested yet for the image workflows; not macOS yet |
| ComfyUI | v0.47.0 tested (needs ComfyUI's native MiniMax-H3-Image support) |
| Python | 3.10 or newer (tested 3.12) |
| PyTorch | your ComfyUI's, no pin (tested 2.15) |
| GPU | NVIDIA RTX 30 / 40 / 50 series and RTX PRO, 16 GB or more; all 46 test cases ran on RTX 3090 24 GB, RTX 4000 Ada 20 GB, RTX 5080 16 GB and RTX PRO 6000 96 GB |
| CPU memory | tested with 48 GB (RTX 5080, RTX 4000 Ada) and 62 GB (RTX 3090) |
| Disk | 52 GB of models, 23 MB more for Extra Acceleration |

## Install

```bash
COMFYUI=/path/to/ComfyUI     # Please fill in: your ComfyUI folder, the one that holds main.py
git clone https://github.com/Kiteretsu77/CodecOPSD.git
cp -r CodecOPSD/comfyui "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD"
cd "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD" && python -m pip install -r requirements.txt
```

- Run pip with ComfyUI's Python.
- It installs our codec reader and `imageio-ffmpeg` 0.7.0 (pinned, part of codec pruning).
- Restart ComfyUI; the log shows `[CodecOPSD] codec pruning ready`.
- Do not `pip install` the CodecOPSD repo into ComfyUI (it pins its own PyTorch).

## Models

| file | size | ComfyUI folder | source |
|---|---|---|---|
| minimax_h3_image_pruned_int8_convrot.safetensors | 21.0 GB | models/diffusion_models | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors) |
| qwen3vl_32b_minimax_h3_int8_convrot.safetensors | 27.1 GB | models/text_encoders | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) |
| minimax_h3_image_vae_fp16.safetensors | 1.2 GB | models/vae | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/main/vae/minimax_h3_image_vae_fp16.safetensors) |
| codecopsd_minimax_h3_image.safetensors | 2.6 GB | models/loras | [HikariDawn/CodecOPSD-H3-Image](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image/blob/main/codecopsd_minimax_h3_image.safetensors) |

**For Extra Acceleration** ([below](#extra-accelerated-version)), one more file:

| file | size | ComfyUI folder | source | used for |
|---|---|---|---|---|
| taeh3.safetensors | 23 MB | models/vae_approx | [madebyollin/taehv](https://github.com/madebyollin/taehv/blob/main/safetensors/taeh3.safetensors) | reference encode |

Only if you switch the prompt enhancer on: qwen3.5_9b_w4a8_gptq.safetensors, 7.3 GB, models/text_encoders,
[Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors).

<details>
<summary>Download with the hf command line (installed by the pip line above)</summary>

```bash
cd "$COMFYUI/models"

# Standard Version
hf download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_image_vae_fp16.safetensors --local-dir .
hf download HikariDawn/CodecOPSD-H3-Image codecopsd_minimax_h3_image.safetensors --local-dir loras

# Extra Acceleration: the TAEH3 encoder
mkdir -p vae_approx
curl -L -o vae_approx/taeh3.safetensors https://github.com/madebyollin/taehv/raw/main/safetensors/taeh3.safetensors
```

</details>

<a name="speed-and-memory"></a>
## $\color{#E36209}{\boldsymbol{\mathsf{Speedup\ in\ Different\ Modes\ and\ GPUs}}}$

End-to-end seconds (one ComfyUI request, warm start: after the first round, models are already loaded).

| version | RTX&nbsp;3090<br>24&nbsp;GB | RTX&nbsp;4000&nbsp;Ada<br>20&nbsp;GB | RTX&nbsp;5080<br>16&nbsp;GB | RTX&nbsp;PRO&nbsp;6000<br>96&nbsp;GB | main purpose |
|---|---|---|---|---|---|
| ComfyUI template (Original) | 80.1 | 104.7 | 46.9 | 21.7 | <small>anchor&nbsp;baseline</small> |
| [Standard](#standard-version) +CodecOPSD | 52.6 | 61.1 | 32.5 | 13.3 | <small>minimal&nbsp;changes,<br>for&nbsp;a&nbsp;clear&nbsp;illustration</small> |
| [Extra Accelerated](#extra-accelerated-version) | 46.4 | 45.6 | 20.9 | 9.5 | $\small\color{#CF222E}{\textit{our recommended setting,}}$<br><small>the&nbsp;one&nbsp;we&nbsp;use&nbsp;most</small> |

**Test cases:** all times are averaged over
**[46 very different cases](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image)** of our Hugging Face Space
(1 to 8 reference pictures, mostly 2 or 3; outputs from 1152 x 2560 to 2720 x 1536, all about 2048 x 2048 in area).

**Example** (`desk_setup_edit`, the case of our templates, 6 pictures, 2496 x 1664, RTX PRO 6000): ComfyUI template
38.1 s, Standard 16.0 s (2.4x), Extra Accelerated 11.0 s (3.5x).

<a name="standard-version"></a>
## $\color{#4493F8}{\boldsymbol{\mathsf{Standard\ Version}}}$

The first version is the standard version, built on ComfyUI's
[MiniMax-H3-Image: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json)
template, the official image edit workflow, as shipped ($\color{#E36209}{\boldsymbol{\mathsf{6\ steps}}}$, CFG 1), with its prompt
enhancer switched off. On top of it, we make one change:

1. $\color{#CF222E}{\boldsymbol{\mathsf{+CodecOPSD}}}$**:** codec pruning compresses the references by dropping their
   redundant tokens, and our LoRA keeps the quality on the tokens that stay.

**ComfyUI page:** copy the example references into ComfyUI's input folder, refresh the page, then open Templates >
ComfyUI-CodecOPSD (under Extensions) > `CodecOPSD_desk_setup_edit_image_standard` and press Run.

```bash
cp "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD/assets/example_inputs/"desk_setup_* "$COMFYUI/input/"
```

**Command line** (with ComfyUI running):

```bash
cd "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD"
I=assets/example_inputs
python run.py --image --prompt $I/desk_setup_edit_prompt.txt --reference $I/desk_setup_1.jpg \
  --reference $I/desk_setup_2.jpg --reference $I/desk_setup_3.jpg --reference $I/desk_setup_4.jpg \
  --reference $I/desk_setup_5.jpg --reference $I/desk_setup_6.jpg --width 2496 --height 1664 --seed 43 \
  --out desk_setup_edit.png
```

- `<Picture 1>`, `<Picture 2>`, ... are the pictures in the order given (up to 100).
- Defaults: 2048 x 2048, 6 steps; `--url` if ComfyUI is not at `http://127.0.0.1:8188`.

<a name="extra-accelerated-version"></a>
## $\color{#4493F8}{\boldsymbol{\mathsf{Extra\ Accelerated\ Version}}}$

From running our [Hugging Face Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image), we found
optimizations that also work in ComfyUI: a free lunch on top of the standard version. Extra Acceleration runs about
1.6x faster end to end than the standard version on an RTX 5080 (32.5 s → 20.9 s) and 1.4x on an RTX PRO 6000
(13.3 s → 9.5 s) ([Speedup in Different Modes and GPUs](#speed-and-memory)). It keeps the standard version's
$\color{#E36209}{\boldsymbol{\mathsf{6\ steps}}}$ and our two nodes; two parts change:

1. **VLM precision:** bfloat16 instead of ComfyUI's float32, as MiniMax does, about 4x faster on the VLM (5.3 s →
   1.3 s on `desk_setup_edit`, RTX PRO 6000).
2. **Reference encode:** [TAEH3](https://github.com/madebyollin/taehv) instead of the MiniMax-H3-Image VAE's encoder
   (the same as the H3 video VAE's encoder), about 4x (RTX 3090) to 8x (RTX 5080) faster.

**SageAttention (optional):** switch `sage_attention` on in CodecOPSD Image LoRA (command line: `--sage-attention`),
with the `sageattention` package installed. Comfy-Org's DiT file already runs ComfyUI's INT8 attention, so the gain is
small: about 1 % faster per step on an RTX 5080 and an RTX PRO 6000, and 8 % slower on an RTX 3090.

Needs the TAEH3 file in [Models](#models). Same references, prompt and options as the
[standard version](#standard-version).

**ComfyUI page:** Templates > ComfyUI-CodecOPSD (under Extensions) > `CodecOPSD_desk_setup_edit_image_extra_acceleration`.

<details>
<summary><b>Command line:</b> just add one more argument, <code>--extra-acceleration</code>.</summary>

```bash
python run.py --image --extra-acceleration --prompt $I/desk_setup_edit_prompt.txt --reference $I/desk_setup_1.jpg \
  --reference $I/desk_setup_2.jpg --reference $I/desk_setup_3.jpg --reference $I/desk_setup_4.jpg \
  --reference $I/desk_setup_5.jpg --reference $I/desk_setup_6.jpg --width 2496 --height 1664 --seed 43 \
  --out desk_setup_edit_extra.png
```

</details>

## Your own graph

1. Swap ComfyUI's MiniMax H3 Image Conditioning for **MiniMax H3 Image Conditioning with CodecOPSD**.
2. Add **CodecOPSD Image LoRA** after the other LoRAs.

MiniMax H3 Image Conditioning, before and after (the last three options are new):

| option | before: ComfyUI's node | after: with CodecOPSD |
|---|---|---|
| `vae`, `prompt`, `width`, `height`, `image_1`, `image_2`, ... | yes | yes, the same (`vae` also takes TAEH3) |
| $\color{#4493F8}{\boldsymbol{\mathsf{codec\_pruning}}}$ (new) | | `default` (drops the tokens of each picture the codec finds redundant, as our LoRA was trained) / `off` |
| $\color{#4493F8}{\boldsymbol{\mathsf{vlm\_drop}}}$ (new) | | keep it on (as trained): the VLM reads only the kept tokens |
| $\color{#4493F8}{\boldsymbol{\mathsf{vlm\_precision}}}$ (new) | VLM in float32 | `fp32` (default, ComfyUI's float32) / `bf16` (as MiniMax runs it, Extra Acceleration) |

CodecOPSD Image LoRA: `lora_name`, `strength` (1.0) and `sage_attention` (optional, off by default).
