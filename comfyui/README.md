# <img src="assets/readme/comfyui_logo.svg" height="36" alt="ComfyUI logo"> ComfyUI-CodecOPSD

<p align="center">
<a href="https://arxiv.org/abs/2611.31184"><img src="https://img.shields.io/badge/arXiv-2611.31184-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://kiteretsu77.github.io/CodecOPSD_website/"><img src="https://img.shields.io/badge/Project-Website-pink?logo=googlechrome&logoColor=white"></a>
<a href="https://github.com/Kiteretsu77/CodecOPSD#codec_pruning"><img src="https://img.shields.io/badge/Method-Codec%20Pruning-24292f?logo=github&logoColor=white"></a>
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Models&message=H3-Ref2VA&color=orange"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Space&message=H3-Ref2VA%20Demo&color=1f4e9c"></a>
</p>

**CodecOPSD** prunes redundant condition tokens with a video codec and trains a small LoRA on the kept tokens by
on-policy self-distillation. It drops $\color{#4493F8}{\boldsymbol{\mathsf{70}}}$ \% of the condition tokens on average
with almost unchanged quality: $\color{#1a7f37}{\boldsymbol{\mathsf{1.9x}}}$ faster denoising,
$\color{#CF222E}{\boldsymbol{\mathsf{3x}}}$ faster in total with our reference resolution, and up to
$\color{#CF222E}{\boldsymbol{\mathsf{8x}}}$ faster denoising with more conditions.

This folder brings CodecOPSD to ComfyUI's native MiniMax-H3 Ref2VA (reference to video and audio). Feel free to build
on it and open issues; as the paper's code, this repo does not merge pull requests.

⭐ **If you like CodecOPSD, please help ⭐⭐star⭐⭐ this repo. Thanks!** 🤗

## Updates

- **2026-12-02**: Initial code: our [two nodes](#two-modules), with the reference resolution and the reference video
  frames read as in our training.
- **2026-12-02**: [Windows support](#install).
- **2026-12-03**: Faster VLM: our encode node runs the VLM in bfloat16 (as MiniMax does) instead of ComfyUI's float32.
- **2026-12-04**: [Extra Acceleration](#extra-accelerated-version): faster reference encode, DiT, attention and decode.
- **2026-12-05**: Extra Acceleration also runs ComfyUI's sparse attention ([Sol-Attn](https://arxiv.org/abs/2607.24027))
  in the DiT.

## Two modules

CodecOPSD replaces only $\color{#4493F8}{\boldsymbol{\mathsf{two\ nodes}}}$ of ComfyUI's Ref2VA graph; the rest is
ComfyUI's own.

1. $\color{#1a7f37}{\boldsymbol{\mathsf{MiniMax\ H3\ Reference\ to\ Video\ with\ CodecOPSD}}}$: ComfyUI's reference
   encode plus codec pruning; the VLM reads only the kept tokens.

   **Note:** it also $\color{#CF222E}{\boldsymbol{\mathsf{changes\ the\ reference\ resolution}}}$: **reference videos
   at the output size instead of ComfyUI's fixed 768p**, pictures at a short edge of 1024 to 2048.
   `Official setting` switches back ([sizing](#your-own-graph)).
2. $\color{#1a7f37}{\boldsymbol{\mathsf{CodecOPSD\ LoRA}}}$: our LoRA acts only on the reference (condition) tokens, in
   the attention and feed-forward layers of the DiT; the noisy video and audio tokens and the VLM tokens are left as
   they are. It adapts the model to the pruned token pattern.

<img src="assets/readme/workflow_detail.png" width="100%" alt="The CodecOPSD_anime_karate_flex6 workflow in ComfyUI">

<details>
<summary>Files</summary>

| file | what it holds |
|---|---|
| `nodes.py` | the two nodes |
| `codecopsd_glue.py` | node 1: reference decode, sizing and codec pruning |
| `vlm.py` | node 1: our copy of ComfyUI's MiniMax H3 VLM encode, with the VLM drop and bfloat16 compute built in |
| `vae_encode.py` | node 1: our copy of ComfyUI's reference VAE encode (H3 video VAE and TAEH3) |
| `h3_helpers.py` | node 1: helper functions copied from ComfyUI's MiniMax H3 node |
| `patch.py` | node 2: the LoRA on the reference rows and the token drop |
| `codecopsd_lib/` | the CodecOPSD code the nodes need (codec pruning, configs), copied unchanged from `src/codecopsd/` |
| `web/codecopsd.js` | red title bars on the two nodes |
| `assets/` | `readme/`: the pictures of this README; `example_inputs/`: references and prompt of the example; `example_outputs/`: our results |
| `example_workflows/` | the ready graphs and their thumbnails, where ComfyUI looks for a pack's Templates |
| `run.py`, `api_workflows/` | the command line and the graphs it fills |

</details>

## Built on

- Workflows: ComfyUI's template
  [Pika H3 Flex: Reference to Video](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_pika_h3_flex_ref2va.json)
  with our two nodes; 4-step sampler settings from
  [this RTX 5090 post](https://ai-muninn.com/en/blog/pika-h3-flex-rtx5090-whitebox-orbit).
- Encode node: our own copy of the reference encode of ComfyUI's MiniMax H3 Reference to Video
  ([nodes_minimax_h3.py](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)), so later
  ComfyUI changes do not reach it.
- Models: ComfyUI's stock loaders; all models but our LoRA come from their authors ([Models](#models)).

## Requirements

| | |
|---|---|
| OS | Linux x86_64 (glibc 2.28 or newer), Windows x86_64; not macOS yet |
| ComfyUI | v0.37.0 and v0.47.0 tested; [Extra Acceleration](#extra-accelerated-version) needs v0.44.0 or newer |
| Python | 3.10 or newer (tested 3.12) |
| PyTorch | your ComfyUI's, no pin (tested 2.11 and 2.15) |
| GPU | NVIDIA RTX 30 / 40 / 50 series, 12 to 32 GB |
| CPU memory | 32 GB (less may work, not fully tested) |
| Disk | 47 GB of models (51 GB with the 4-step LoRA), 4.2 GB more for Extra Acceleration |

## Install

```bash
COMFYUI=/path/to/ComfyUI     # Please fill in: your ComfyUI folder, the one that holds main.py
git clone https://github.com/Kiteretsu77/CodecOPSD.git
cp -r CodecOPSD/comfyui "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD"
cd "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD" && python -m pip install -r requirements.txt
```

- Run pip with ComfyUI's Python. Windows portable: run
  `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` in the copied folder.
- It installs our codec reader and `imageio-ffmpeg` 0.7.0 (pinned, part of codec pruning).
- Restart ComfyUI; the log shows `[CodecOPSD] codec pruning ready`.
- Do not `pip install` the CodecOPSD repo into ComfyUI (it pins its own PyTorch).

## Models

| file | size | ComfyUI folder | source |
|---|---|---|---|
| minimax_h3_ref2va_pruned_int8_convrot.safetensors | 21.0 GB | models/diffusion_models | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors | 15.7 GB | models/text_encoders | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| minimax_h3_video_vae_fp16.safetensors | 5.2 GB | models/vae | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors) |
| minimax_h3_audio_vae_fp32.safetensors | 0.6 GB | models/vae | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| pika_h3_flex_ref2va_comfy_bf16.safetensors (6 steps) | 2.0 GB | models/loras | [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/main/comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors) |
| codecopsd_minimax_h3_ref2va.safetensors | 2.6 GB | models/loras | [HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/blob/main/codecopsd_minimax_h3_ref2va.safetensors) |
| pika_h3_flex_turbo_4step_ref2va.safetensors (optional, 4 steps) | 3.9 GB | models/loras | [Pika-Labs/Pika-H3-Flex-Turbo-LoRA](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/blob/main/pika_h3_flex_turbo_4step_ref2va.safetensors) |

**For Extra Acceleration** ([below](#extra-accelerated-version)), three more files, 4.2 GB:

| file | size | ComfyUI folder | source | used for |
|---|---|---|---|---|
| taeh3.safetensors | 23 MB | models/vae_approx | [madebyollin/taehv](https://github.com/madebyollin/taehv/blob/main/safetensors/taeh3.safetensors) | reference encode |
| minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors | 0.6 GB | models/loras | [Kijai/MiniMax-H3_comfy](https://huggingface.co/Kijai/MiniMax-H3_comfy/blob/main/loras/pi-H3/minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors) | DiT, 4 steps |
| minimax_h3_sol_vae_fp16.safetensors | 3.6 GB | models/vae | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_sol_vae_fp16.safetensors) | decode |

<details>
<summary>Download with the hf command line (installed by the pip line above)</summary>

```bash
cd "$COMFYUI/models"
hf download Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors --local-dir .
hf download HikariDawn/CodecOPSD-H3-Ref2VA codecopsd_minimax_h3_ref2va.safetensors --local-dir loras
curl -L -o loras/pika_h3_flex_ref2va_comfy_bf16.safetensors \
  https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
# only for 4 steps
hf download Pika-Labs/Pika-H3-Flex-Turbo-LoRA pika_h3_flex_turbo_4step_ref2va.safetensors --local-dir loras
# only for Extra Acceleration
mkdir -p vae_approx && curl -L -o vae_approx/taeh3.safetensors \
  https://github.com/madebyollin/taehv/raw/main/safetensors/taeh3.safetensors
curl -L -o loras/minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors \
  https://huggingface.co/Kijai/MiniMax-H3_comfy/resolve/main/loras/pi-H3/minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors
hf download Comfy-Org/MiniMax-H3 vae/minimax_h3_sol_vae_fp16.safetensors --local-dir .
```

Windows portable ComfyUI: `hf` does not run there; download from the links in the tables, or in PowerShell with
`curl.exe -L -o <file> <link>`.

</details>

<a name="standard-version"></a>
## $\color{#4493F8}{\boldsymbol{\mathsf{Standard\ Version}}}$

The first version is the standard version, built on ComfyUI's
[Pika H3 Flex: Reference to Video](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_pika_h3_flex_ref2va.json)
template, already one of the fastest and most popular H3 Ref2VA workflows at the moment. On top of it, we make four
changes:

1. **Image conditions:** keep their own size, with the shorter side in 1024-2048. In our experience, images that
   follow the output resolution, as in ComfyUI, are too small to see clearly at 480p.
2. **Video conditions:** follow the output resolution (a 480p output gets 480p reference videos), which is enough for
   the conditioning and costs far fewer tokens, instead of ComfyUI's fixed 768p.
3. **VLM precision:** bfloat16 instead of ComfyUI's float32, as MiniMax does, about 5x faster.
4. $\color{#CF222E}{\boldsymbol{\mathsf{+CodecOPSD}}}$**:** codec pruning compresses the references by dropping their
   redundant tokens, and our LoRA keeps the quality on the tokens that stay.

**ComfyUI page:** copy the example references into ComfyUI's input folder, restart ComfyUI, then open Templates >
ComfyUI-CodecOPSD > `CodecOPSD_anime_karate_flex6` and press Run.

```bash
cp "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD/assets/example_inputs/"anime_karate_* "$COMFYUI/input/"
```

**Command line** (with ComfyUI running):

```bash
cd "$COMFYUI/custom_nodes/ComfyUI-CodecOPSD"
python run.py --prompt "The girl of <Picture 1> does the karate moves of <Video 1> in the training hall of <Picture 2>." \
  --reference assets/example_inputs/anime_karate_picture_1.jpg --reference assets/example_inputs/anime_karate_picture_2.jpg \
  --reference assets/example_inputs/anime_karate_video_1.mp4 --out anime_karate.mp4
```

- `<Picture 1>` / `<Video 1>` is the first picture / video given (up to 9 pictures and 3 videos). `--prompt` also
  takes a text file, e.g. the template's `assets/example_inputs/anime_karate_prompt.txt`. Our results:
  `assets/example_outputs/`.
- Defaults: 832 x 480, 124 frames (5.2 s), 6 steps. `--steps 4` uses the 4-step LoRA; `--url` if ComfyUI is not at
  `http://127.0.0.1:8188`.

<a name="extra-accelerated-version"></a>
## $\color{#4493F8}{\boldsymbol{\mathsf{Extra\ Accelerated\ Version}}}$

From running our [Hugging Face Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA), we found
optimizations that also work in ComfyUI: a free lunch on top of the standard version, with almost no change in quality.
On an RTX 3090, Extra Acceleration runs about 2.1x faster end to end than the standard version at 480p (127 s →
61 s) and 2.8x at 768p (352 s → 125 s). Our two nodes stay the same; four parts change:

1. **Reference encode:** [TAEH3](https://github.com/madebyollin/taehv), an encoder about 10x faster than the H3 video VAE's.
2. **DiT:** [pi-H3](https://huggingface.co/Lakonik/pi-H3) 4-step LoRA ([Kijai](https://huggingface.co/Kijai/MiniMax-H3_comfy)'s
   file). It is trained for FL2VA (first-last frame), but we find that it still works on general Ref2VA and performs
   better than the standard Pika 4-step: 34 vs 31 of our 36 HF Space cases succeed (follow all conditions, at most a
   small flaw).
3. **Attention:** ComfyUI's sparse attention ([Sol-Attn](https://arxiv.org/abs/2607.24027)), about 1.5x (480p) to 2.6x
   (768p) faster per DiT step than PyTorch attention.
4. **Decode:** [Sol-H3-VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_sol_vae_fp16.safetensors),
   a decoder about 3.5x faster than the H3 video VAE's.

Needs ComfyUI v0.44.0 or newer and the three extra files in [Models](#models).

**ComfyUI page:** Templates > ComfyUI-CodecOPSD > `CodecOPSD_anime_karate_extra_acceleration`.

**Command line:** add `--extra-acceleration`.

```bash
python run.py --extra-acceleration --prompt "The girl of <Picture 1> does the karate moves of <Video 1> in the training hall of <Picture 2>." \
  --reference assets/example_inputs/anime_karate_picture_1.jpg --reference assets/example_inputs/anime_karate_picture_2.jpg \
  --reference assets/example_inputs/anime_karate_video_1.mp4 --out anime_karate_extra.mp4
```

<a name="extreme-accelerated-version"></a>
## $\color{#4493F8}{\boldsymbol{\mathsf{Extreme\ Accelerated\ Version\ (Godspeed)}}}$

Faster than Extra Acceleration, at some cost in quality: meant for quick drafts. Coming soon.

## Your own graph

1. Swap ComfyUI's MiniMax H3 Reference to Video for **MiniMax H3 Reference to Video with CodecOPSD**.
2. Add **CodecOPSD LoRA** after the other LoRAs (and after ComfyUI's Model Sparse Attention, if you use it).

MiniMax H3 Reference to Video, before and after (the last six options are new):

| option | before: ComfyUI's node | after: with CodecOPSD |
|---|---|---|
| `prompt`, `width`, `height`, `length` | yes | yes, the same |
| `ref_image_size` | `match` / `max` (ComfyUI v0.47) | replaced by `picture_size` |
| $\color{#4493F8}{\boldsymbol{\mathsf{codec\_pruning}}}$ (new) | | `default` (drops 66 % of each video at 480p, 70 % at 768p, or more where the codec finds more redundancy) / `priority` (exactly the drop rate) / `threshold` (the codec's own decision) / `off` |
| $\color{#4493F8}{\boldsymbol{\mathsf{drop\ rate\ (\%)}}}$ (new) | | the percent of each video dropped with `priority` (66); greyed out in the other modes |
| $\color{#4493F8}{\boldsymbol{\mathsf{vlm\_drop}}}$ (new) | | keep it on (as trained): the VLM reads only the kept tokens; greyed out with `off` |
| $\color{#4493F8}{\boldsymbol{\mathsf{picture\_size}}}$ (new) | | `Adjusted (CodecOPSD)` (default) / `Official setting` / `Exact input size`, below |
| $\color{#4493F8}{\boldsymbol{\mathsf{video\_size}}}$ (new) | videos always at 768p | `Adjusted (CodecOPSD)` (default) / `Official setting` / `Exact input size`, below |
| $\color{#4493F8}{\boldsymbol{\mathsf{vlm\_precision}}}$ (new) | VLM in float32 | `bf16` (default, as MiniMax runs it) / `fp32` (ComfyUI's float32) |

| sizing | pictures | videos |
|---|---|---|
| Adjusted (CodecOPSD), default, as trained | short edge 1024 to 2048 | at the output's size |
| Official setting, as ComfyUI's node | the output's pixel area | 768p |
| Exact input size | own size | own size |

## Speed and memory

Our example `CodecOPSD_anime_karate_turbo4` (2 pictures + 1 video, 832 x 480, 124 frames, 4 steps) on one RTX 5090,
32 GB, with SageAttention, timed as a new request after the models are loaded:

| workflow | time | denoising | GPU memory, peak |
|---|---|---|---|
| ComfyUI standard workflow | 98.0 s | 68.0 s | 31.3 GiB |
| + CodecOPSD | 37.6 s (2.6x) | 15.6 s (4.4x) | 31.1 GiB |

ComfyUI standard workflow = the [template](#built-on) without our two nodes. Up to 36 demo cases per GPU (1 to 7
references, up to 15 s and 768p) ran with no failure or out-of-memory error.

<details>
<summary>Other GPUs: one 6.6 s video at 480p from one reference video, 6 steps, first run after ComfyUI starts</summary>

No memory flags, no SageAttention.

| GPU | workflow | time | GPU memory, peak | CPU memory, peak |
|---|---|---|---|---|
| RTX 5090, 32 GB | ComfyUI standard workflow | 317 s | 31.1 GiB | 48.3 GiB |
| | + CodecOPSD | 95 s (3.3x) | 31.1 GiB | 49.8 GiB |
| RTX 4090, 24 GB | ComfyUI standard workflow | 414 s | 23.3 GiB | 48.2 GiB |
| | + CodecOPSD | 124 s (3.3x) | 23.3 GiB | 49.9 GiB |
| RTX 5060 Ti, 16 GB | ComfyUI standard workflow | 1452 s | 15.3 GiB | 48.4 GiB |
| | + CodecOPSD | 349 s (4.2x) | 15.4 GiB | 49.7 GiB |
| RTX 4070, 12 GB | ComfyUI standard workflow | 1051 s | 11.3 GiB | 36.5 GiB |
| | + CodecOPSD | 266 s (4.0x) | 11.4 GiB | 36.3 GiB |

Peaks follow the machine: ComfyUI keeps as many weights on the GPU as fit and the rest in CPU memory; with less CPU
memory it reloads more often and runs slower.

</details>

Windows laptop: RTX 5070 Ti Laptop GPU (12 GB), 32 GB CPU memory, `CodecOPSD_anime_karate_flex6`, first run, no
SageAttention:

| workflow | time | denoising | GPU memory, peak |
|---|---|---|---|
| ComfyUI standard workflow | 796 s | 674 s | 11.2 GiB |
| + CodecOPSD | 234 s (3.4x) | 144 s (4.7x) | 11.2 GiB |

## Notes

- SageAttention (optional, faster): `python -m pip install sageattention`.
  [Extra Acceleration](#extra-accelerated-version) uses it by itself; for the standard version, start ComfyUI with
  `--use-sage-attention`.
- Other packs that patch the same H3 blocks or attention may conflict.
- One video per Run.
