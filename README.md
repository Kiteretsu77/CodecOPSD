<div align="center">
  <img width="100%" src="assets/readme/codecopsd_header.gif" alt="CodecOPSD">
</div>

<h1 align="center">On-Policy Codec Distillation<br>for Efficient All-in-One Video Generation</h1>

<p align="center">
<a href="https://kiteretsu77.github.io/BoyangWang/">Boyang Wang</a>,
<a href="https://kmatzen.com/">Kevin Blackburn-Matzen</a>,
<a href="https://research.adobe.com/person/oindrila-saha/">Oindrila Saha</a>,
<a href="https://mgadelha.me/">Matheus Gadelha</a><sup>&dagger;</sup>,
<a href="https://www.cs.virginia.edu/~zc3bp/">Zezhou Cheng</a><sup>&dagger;</sup>
</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.31184"><img src="https://img.shields.io/badge/arXiv-2611.31184-b31b1b?labelColor=f3f3f3&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9Ijg0IC0yIDgwIDExNS4xMiI%2BPHBhdGggZD0iTTEyNy45OCw1NS42MWwtMzIuNzQsMzguODVjLTEuMjksMS4zNy0yLjA4LDMuNzgtMS4zNiw1LjUuNzUsMS44LDIuNDYsMi45MSw0LjQsMi45MSwxLjA5LDAsMS45OS0uMzgsMy4xNi0xLjU2bDQwLjE5LTQyLjcxYzEuNi0xLjY5LDEuNjItNC4zMy4wNC02LjA0bC0xMy42OCwzLjA1WiIgZmlsbD0iI2FhMTQyZCIvPjxwYXRoIGQ9Ik0xMjcuOTgsNTUuNjFsMzEuMTktMzguMjdjMS40OS0xLjk5LDIuMi0zLjAzLDEuNDktNC43Mi0uNzQtMS43Ny0yLjU5LTMuMTYtNC40OC0zLjE2aDBjLTEuMDYsMC0xLjcyLjA5LTMuMDEsMS4xMWwtMzguNjMsNDEuNzZjLTEuNzIsMS44NC0xLjcxLDQuNy4wMiw2LjUzbDQ3Ljc5LDUxLjA3YzEuMDIsMS4wNSwyLjA1LDEuMTksMy4xNCwxLjE5LDEuOTMsMCwzLjE5LTEuMTQsNC4wMy0yLjgyLjcyLTEuNzMtLjA4LTMuNDQtMS40LTUuMjNsLTQwLjEyLTQ3LjQ2IiBmaWxsPSIjN2M3NDY5Ii8%2BPHBhdGggZD0iTTE0MS42Nyw1Mi41Nkw5NSwyLjEzUzkzLjI5LjA0LDkxLjQ4LDBzLTMuNiwxLjAyLTQuMzQsMi43OWMtLjcsMS42OS0uMiwyLjg4LDEuMzUsNS4xbDQwLjA5LDQ4LjQyIiBmaWxsPSIjYWExNDJkIi8%2BPC9zdmc%2B"></a>
<a href="https://kiteretsu77.github.io/CodecOPSD_website/"><img src="https://img.shields.io/badge/Project-Website-pink?logo=googlechrome&logoColor=white"></a>
<a href="https://x.com/BoyangWang7"><img src="https://img.shields.io/badge/Follow-%40BoyangWang7-black?logo=x&logoColor=white"></a>
<a href="https://github.com/Kiteretsu77/CodecOPSD"><img src="https://img.shields.io/github/stars/Kiteretsu77/CodecOPSD?style=social"></a>
</p>

<p align="center">
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA" title="All-time downloads on Hugging Face"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FHikariDawn%2FCodecOPSD-H3-Ref2VA%3Fexpand%255B%255D%3DdownloadsAllTime&amp;query=%24.downloadsAllTime&amp;label=HF%20Models&amp;prefix=H3-Ref2VA%20%C2%B7%20%E2%A4%93%20&amp;color=orange&amp;logo=huggingface&amp;logoColor=FFD21E&amp;cacheSeconds=21600" alt="H3-Ref2VA all-time downloads on Hugging Face"></a>
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Image" title="All-time downloads on Hugging Face"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FHikariDawn%2FCodecOPSD-H3-Image%3Fexpand%255B%255D%3DdownloadsAllTime&amp;query=%24.downloadsAllTime&amp;label=HF%20Models&amp;prefix=H3-Image%20%C2%B7%20%E2%A4%93%20&amp;color=orange&amp;logo=huggingface&amp;logoColor=FFD21E&amp;cacheSeconds=21600" alt="H3-Image all-time downloads on Hugging Face"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fspaces%2FHikariDawn%2FCodecOPSD-H3-Ref2VA&amp;query=%24.likes&amp;label=HF%20Space&amp;prefix=H3-Ref2VA%20%C2%B7%20%E2%99%A5%20&amp;color=1f4e9c&amp;logo=huggingface&amp;logoColor=FFD21E&amp;cacheSeconds=3600" alt="H3-Ref2VA Demo on Hugging Face Spaces"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fspaces%2FHikariDawn%2FCodecOPSD-H3-Image&amp;query=%24.likes&amp;label=HF%20Space&amp;prefix=H3-Image%20%C2%B7%20%E2%99%A5%20&amp;color=1f4e9c&amp;logo=huggingface&amp;logoColor=FFD21E&amp;cacheSeconds=3600" alt="H3-Image Demo on Hugging Face Spaces"></a>
</p>

<p align="center">
<a href="https://www.modelscope.cn/models/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/static/v1?label=ModelScope%20Models&message=H3-Ref2VA&color=624aff&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0iIzM2Q0VEMCIgZD0iTTAgNy45NjdoMi42Njd2Mi42NjdIMHpNOCAxMC42MzNoMi42NjdWMTMuM0g4eiIvPjxwYXRoIGZpbGw9IiM2MjRBRkYiIGQ9Ik0wIDEwLjYzM2gyLjY2N1YxMy4zSDB6TTIuNjY3IDEzLjNoMi42NjZ2Mi42NjdIOHYyLjY2NkgyLjY2N1YxMy4zek0yLjY2NyA1LjNIOHYyLjY2N0g1LjMzM3YyLjY2NkgyLjY2N1Y1LjN6TTEwLjY2NyAxMy4zaDIuNjY3djIuNjY3aC0yLjY2N3oiLz48cGF0aCBmaWxsPSIjMzZDRUQwIiBkPSJNMjQgNy45NjdoLTIuNjY3djIuNjY3SDI0ek0xNiAxMC42MzNoLTIuNjY3VjEzLjNIMTZ6Ii8%2BPHBhdGggZmlsbD0iIzYyNEFGRiIgZD0iTTI0IDEwLjYzM2gtMi42NjdWMTMuM0gyNHpNMjEuMzMzIDEzLjNoLTIuNjY2djIuNjY3SDE2djIuNjY2aDUuMzMzVjEzLjN6TTIxLjMzMyA1LjNIMTZ2Mi42NjdoMi42Njd2Mi42NjZoMi42NjZWNS4zeiIvPjwvc3ZnPg%3D%3D"></a>
<a href="https://www.modelscope.cn/models/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/static/v1?label=ModelScope%20Models&message=H3-Image&color=624aff&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0iIzM2Q0VEMCIgZD0iTTAgNy45NjdoMi42Njd2Mi42NjdIMHpNOCAxMC42MzNoMi42NjdWMTMuM0g4eiIvPjxwYXRoIGZpbGw9IiM2MjRBRkYiIGQ9Ik0wIDEwLjYzM2gyLjY2N1YxMy4zSDB6TTIuNjY3IDEzLjNoMi42NjZ2Mi42NjdIOHYyLjY2NkgyLjY2N1YxMy4zek0yLjY2NyA1LjNIOHYyLjY2N0g1LjMzM3YyLjY2NkgyLjY2N1Y1LjN6TTEwLjY2NyAxMy4zaDIuNjY3djIuNjY3aC0yLjY2N3oiLz48cGF0aCBmaWxsPSIjMzZDRUQwIiBkPSJNMjQgNy45NjdoLTIuNjY3djIuNjY3SDI0ek0xNiAxMC42MzNoLTIuNjY3VjEzLjNIMTZ6Ii8%2BPHBhdGggZmlsbD0iIzYyNEFGRiIgZD0iTTI0IDEwLjYzM2gtMi42NjdWMTMuM0gyNHpNMjEuMzMzIDEzLjNoLTIuNjY2djIuNjY3SDE2djIuNjY2aDUuMzMzVjEzLjN6TTIxLjMzMyA1LjNIMTZ2Mi42NjdoMi42Njd2Mi42NjZoMi42NjZWNS4zeiIvPjwvc3ZnPg%3D%3D"></a>
</p>

We introduce **CodecOPSD** for faster generation with [**MAGI-2**](#magi2-inference),
[**MiniMax-H3 Ref2VA**](#h3-ref2va-inference), and [**MiniMax-H3-Image**](#h3-image-inference).
We use H.264 motion and residuals to identify redundant reference tokens, then train a LoRA to match the full model
using fewer tokens.

On average, CodecOPSD drops $\color{#4493F8}{\boldsymbol{\mathsf{70}}}$ \% of the condition tokens on MiniMax-H3 Ref2VA with almost unchanged
quality and $\color{#1a7f37}{\boldsymbol{\mathsf{1.9x}}}$ faster denoising, and up to $\color{#CF222E}{\boldsymbol{\mathsf{8.4x}}}$ faster with more conditions (three reference
videos, higher-resolution references, more frames, and a higher drop rate).
MiniMax-H3 Ref2VA with CodecOPSD also runs on **consumer GPUs (12 to 32 GB)**: a 5 s 480p video in $\color{#4493F8}{\boldsymbol{\approx\mathsf{31\ s}}}$ end to end
on an $\color{#1a7f37}{\textsf{RTX 5090}}$ ([Consumer GPUs](#consumer_gpus)).

On MiniMax-H3-Image, it drops $\color{#4493F8}{\boldsymbol{\mathsf{65}}}$ \% of the reference tokens and makes denoising $\color{#1a7f37}{\boldsymbol{\mathsf{2x}}}$ faster. More cases are on
the <a href="https://kiteretsu77.github.io/CodecOPSD_website/" target="_blank" rel="noopener">project page</a>.

🎬 [Vis](#visualization) **|** 🔥 [News](#news) **|** [MAGI-2](#magi2) **|** [H3 V1.5](#ref2va-v15) **|** 🔧 [Install](#installation) **|** ⚡ [Quickstart](#quick_start) **|** <img src="comfyui/assets/readme/comfyui_logo.svg" height="18" alt=""> [ComfyUI](#comfyui) **|** 🚀 [Inference](#inference) **|** 🧩 [Codec Pruning](#codec_pruning) **|** 🏋️ [Training](#training) **|** 📬 [Contact](#contact)

⭐ **If you like CodecOPSD, please help ⭐⭐star⭐⭐ this repo. Thanks!** 🤗

## <a name="visualization"></a> Visualization 🎬

**Teacher** = the model and sampler listed for each example, with all reference tokens.<br>
**+ CodecOPSD** (student) = the same model with codec pruning and the CodecOPSD LoRA.<br>
Each pair uses the same prompt, references, seed, and sampling schedule. Speedups refer to denoising. Full request times are labeled separately.

### MiniMax-H3 Ref2VA (reference-to-video generation)

**Silver wolf in a dusk desert**: 2 pictures + 3 videos → 768p, 243 frames, Pika H3 Flex 6 steps, B200.<br>
<sub>Extreme setting: 90% of the three videos' tokens pruned, in the DiT and in the VLM.</sub>

<img src="assets/readme/vis/wolf/refs.jpg" width="100%">

| Teacher (all tokens)<br><sub>1013 s</sub> | **+ CodecOPSD**: **8.4x faster**<br><sub>121 s · tokens 232k → 24k (−90%) · VLM 47.7k → 11.0k (−77%)</sub> |
|:---:|:---:|
| <img src="assets/readme/vis/wolf/out_0.webp" width="100%"> | <img src="assets/readme/vis/wolf/out_1.webp" width="100%"> |

**Anime duel in two shots**: 3 pictures + 3 videos → 768p, 124 frames, Pika H3 Flex 6 steps, H200.<br>
<sub>Extreme setting: 90% of the two effect videos' tokens pruned, in the DiT and in the VLM.</sub>

<img src="assets/readme/vis/anime_duel/refs.jpg" width="100%">

| Teacher (all tokens)<br><sub>731 s</sub> | **+ CodecOPSD**: **6.8x faster**<br><sub>108 s · tokens 133k → 22k (−83%)</sub> |
|:---:|:---:|
| <img src="assets/readme/vis/anime_duel/out_0.webp" width="100%"> | <img src="assets/readme/vis/anime_duel/out_1.webp" width="100%"> |

<a name="gallery"></a>**H3 Ref2VA Gallery** (click to open it)

<a href="https://kiteretsu77.github.io/CodecOPSD_website/#gallery" target="_blank" rel="noopener"><img src="assets/readme/gallery/gallery_ref2va.webp" width="100%"></a>

<br>

### MiniMax-H3-Image (reference-to-image generation)

**6 references -> 1 desk scene**: 6 pictures -> image (distilled 6 steps), 1664 x 2496, 1x H200. Put the "laptop",
"lamp", "plant", "mug", and "headphones" onto the "desk" in the evening, in the same camera view, with a "CodecOPSD"
logo printed on the mug.

<img src="assets/readme/vis/desk/refs.jpg" width="80%">

| Teacher (all tokens)<br><sub>29.7 s</sub> | **+ CodecOPSD**: **3.1x faster**<br><sub>9.5 s · tokens 17.3k → 4.0k (−77%)</sub> |
|:---:|:---:|
| <img src="assets/readme/vis/desk/out_0.jpg" width="100%"> | <img src="assets/readme/vis/desk/out_1.jpg" width="100%"> |

**16 references -> 1 group photo**: 16 pictures -> image (distilled 6 steps), 2048 x 3072, 1x H200

<img src="assets/readme/vis/group16/refs.jpg" width="100%">

| Teacher (all tokens)<br><sub>302.9 s</sub> | **+ CodecOPSD**: **7.6x faster**<br><sub>39.6 s · tokens 98.6k → 17.1k (−83%)</sub> |
|:---:|:---:|
| <img src="assets/readme/vis/group16/out_0.jpg" width="100%"> | <img src="assets/readme/vis/group16/out_1.jpg" width="100%"> |

<a name="gallery_image"></a>**H3-Image Gallery** (click to open it)

<a href="https://kiteretsu77.github.io/CodecOPSD_website/#gallery-h3img" target="_blank" rel="noopener"><img src="assets/readme/gallery/gallery_image.jpg" width="100%"></a>

<br>

### MAGI-2 (reference-to-video generation)

<a name="magi2-duel"></a>**Duel under the stars** · 2 pictures + 3 videos → 896 × 512, 102 frames at 25 fps, 16 steps, 8 × H100.<br>
<sub>GPTQ INT4 · CodecOPSD v0.1 · Training step 2,000 · Two fighters, one motion clip, a camera move and a spark effect.</sub>

<img src="assets/readme/vis/magi2_duel/refs.jpg" width="100%" alt="Two character portraits and stills from the motion, camera and sparks references">

| Teacher (all tokens)<br><sub>84.79 s</sub> | **+ CodecOPSD** · **2.41× faster**<br><sub>35.24 s · tokens 70,912 → 18,972 (−73.2%)</sub> |
|:---:|:---:|
| <img src="assets/readme/vis/magi2_duel/out_0.webp" width="100%" alt="Teacher with all reference tokens"> | <img src="assets/readme/vis/magi2_duel/out_1.webp" width="100%" alt="The same duel with CodecOPSD"> |

<details>
<summary>Prompt, reference timing and measurements</summary>

| Input | Role | Size after preprocessing | Timing |
| :--- | :--- | :--- | :--- |
| `ref_1`, `ref_2` | White-robed and dark-robed fighters | 1024 × 1024 each | 2 images |
| `ref_3` | Choreography | 896 × 512 | 51 frames at 12.5 fps + 2 tail copies for the VAE |
| `ref_4` | Camera path | 896 × 512 | 51 frames at 12.5 fps + 2 tail copies for the VAE |
| `ref_5` | Sparks | 896 × 512 | 25 frames at 12.5 fps, ends at 2.00 s |

Both runs use SGLang with GPTQ INT4, seed 202, 16 Euler steps and guidance scale 1. We used no first-frame conditioning, reference audio, DMD2 or Cache-DiT.
The reference strip shows one still per video. The motion and camera clips each cover 4.08 s before VAE padding.
Both outputs contain 101 decoded frames and one repeated final frame (4.08 s at 25 fps).
The silent 616 × 352 WebP previews show all 102 frames at 33 ms per frame (3.37 s per loop, 1.21× playback), matching the H3 preview cadence.

> A single continuous cinematic shot under a starry night sky. The dark-robed fighter from ref_2 on the left faces the silver-haired fighter in white from ref_1 on the right. They match the two performers in ref_3 beat for beat. They trade fast punches and parries. Two golden spark effects use the look of ref_5. At the first parry, a burst of gold sparks sprays from their touching forearms and quickly fades. The dark-robed fighter kicks high and the white-robed fighter blocks, then lifts a knee. At three seconds the dark-robed fighter bends low and sweeps one leg backwards as the white-robed fighter jumps over it. During this sweep a second, larger crescent of golden sparks trails the sweeping boot, skims across the stone floor and scatters into fading embers. The white-robed fighter lands and they are still exchanging close-range strikes as the shot ends. Use just the camera path of ref_4, a gentle arc to the right around the midpoint of the two fighters in one continuous wide shot. The distant stars drift steadily to the right behind them. Keep both fighters in view throughout. Their feet kick up bright white dust on the dark stone ground.

| One warm request per model | Teacher | + CodecOPSD v0.1 |
| :--- | ---: | ---: |
| Denoising | 84.79 s | 35.24 s |
| Full request | 88.32 s | 38.61 s |

The evaluation used 8 × H100 (80 GB each) and precomputed masks. Request time excludes model loading, warmup and mask preparation.

</details>

[Download MAGI-2 weights](docs/magi2.md#weights) · [Inference](#magi2-inference) · [Model card](https://huggingface.co/HikariDawn/CodecOPSD-MAGI-2)

### 16 conditions, mixed together

<p align="center">
<img src="assets/readme/teaser_conditions_pie_wide_v2.jpg" width="100%">
</p>

### Method

Codec pruning drops the redundant condition tokens of every reference before the DiT, and the student LoRA is distilled
on its own rollouts from the teacher, which sees every condition token:

<p align="center">
<img src="assets/readme/pipeline.jpg" width="75%">
</p>

## <a name="news"></a> News 🔥

- **2026-11-22**: Code release: inference and training of CodecOPSD for MiniMax-H3 Ref2VA and MiniMax-H3-Image, one-line
  inference, and Gradio demos.
- **2026-11-23**: [Project page](https://kiteretsu77.github.io/CodecOPSD_website/) with the Ref2VA and image galleries.
- **2026-11-24**: H3-Ref2VA on Hugging Face: [model](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) and
  [Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA).
- **2026-11-27**: H3-Image on Hugging Face: [model](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image) and
  [Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image).
- **2026-11-30**: Fully optimized MiniMax-H3 Ref2VA for edge GPUs (12 to 32 GB): see [Consumer GPUs](#consumer_gpus).
- **2026-12-02**: CodecOPSD in ComfyUI on its native MiniMax-H3 Ref2VA, with example workflows: see [ComfyUI](#comfyui).
- **2026-12-03**: [Windows support](comfyui/README_H3_Ref2VA.md#install) for our ComfyUI nodes.
- **2026-12-08**: CodecOPSD in ComfyUI on its native MiniMax-H3-Image, with Standard and Extra Accelerated workflows: see
  [ComfyUI](comfyui/README_H3_Image.md).
- **2026-12-28** · The [H3 V1.5 weights for MiniMax-H3 Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA#weights) are available under the [MiniMax H3 Community License](#license). We trained the LoRA jointly on audio and video with Pika H3 Flex using a broader mix of anime, live-action footage, and gameplay.
- **2026-12-28** · We released the [H3 V1.5 training code for Ref2VA](train/README.md) under the [Apache License 2.0](LICENSE). The training dataset release date is TBD.
- **2027-01-01** · Added [MAGI-2 reference-to-video inference](#magi2-inference) with CodecOPSD.
- [ ] Extend to Qwen-Image 2.1
- [ ] Extend to FLUX 3 Image Klein

## <a name="magi2"></a> What's new in MAGI-2

1. **Reference-to-video generation.** `ref_1`, `ref_2` and so on follow the order of the `--reference` arguments.
   Describe each input’s role in the prompt. Reference images guide appearance without fixing the first frame.
2. **Visual reference pruning.** The VLM sees every reference. CodecOPSD reduces the image and video reference
   tokens in the DiT while preserving their positions. Text, audio, and target video tokens stay intact.
3. **CodecOPSD v0.1.** The current checkpoint is from training step 2,000. The rank-128 adapter updates attention, shared MLPs, video-specific MLP slices and
   split/merge projections across blocks 2–37. The router and GPTQ INT4 experts stay frozen.
   The [launcher](docs/magi2.md#adapter-scope) also reads the earlier rank-64 adapter.

## <a name="ref2va-v15"></a> What's new in H3 V1.5 (Ref2VA)

1. **LoRA on all tokens.** H3 V1.0 applies the LoRA only to retained reference tokens. H3 V1.5 applies it to text,
   audio, target video, and retained references. This lets you merge it into the base weights alongside other
   all-token LoRAs such as Pika H3 Flex. Rounding during a merge can change the generated video.
2. **Joint audio and video training.** We give equal weight to the audio and video losses. We also added
   a small set of training examples that pair [audio references](train/README.md) with visual inputs.
3. **Six-step Pika H3 Flex schedule.** We replaced the original 16-step schedule with six Pika H3 Flex steps.
   The optional [multi-teacher configuration](train/config/train_ref2va_multi_teacher.yaml) alternates between
   six-step Pika H3 Flex and four-step AnyFlow2 on successive training updates.
4. **Training data and code.** We rebuilt the training set with a broader mix of anime, live-action footage,
   and gameplay. The [training code](train/README.md) brings data loading, codec pruning, multi-GPU distillation,
   checkpointing, and LoRA export into one pipeline.
5. **License change.** H3 V1.0 used the [Adobe Research License](https://github.com/Kiteretsu77/CodecOPSD/blob/initial/LICENSE)
   for non-commercial research. We release our original H3 V1.5 code under the [Apache License 2.0](LICENSE).
   The LoRA weights remain under the [MiniMax H3 Community License](#license).

**Choosing weights.** Ref2VA defaults to H3 V1.5. Select the H3 V1.0 weights to use the reference-only LoRA.
Both versions work with [automatic scope selection](#lora-scope).

## <a name="installation"></a> Installation 🔧

**MAGI-2** uses a [separate installation](docs/magi2.md#setup) and [weight download](docs/magi2.md#weights).
The commands below install **MiniMax-H3**.

Use Linux x86_64, Python 3.12 and an NVIDIA GPU with at least 80 GB for standard H3 inference. On a
12 to 32 GB GPU with 64 GB of CPU memory, optimized for the RTX 3090, 4090 and 5090, video runs at 480p: see
[Consumer GPUs](#consumer_gpus).

```bash
git clone https://github.com/Kiteretsu77/CodecOPSD.git && cd CodecOPSD
conda create -n codecopsd python=3.12 -y && conda activate codecopsd
pip install -e ".[app]"                 # PyTorch 2.8, diffusers 0.43, transformers 5.14.1; [app] adds Gradio
```

- `transformers` 5.14.1 and `imageio-ffmpeg` 0.7.0 are pinned: the LoRAs were trained on that text encoder's vision
  features, and the x264 build is part of codec pruning.
- The H3 demos download their weights on first use. To download them in advance, run `python -m codecopsd.download`.
  Add `--dry-run` to list the files and their sizes.

## <a name="quick_start"></a> Quick Start ⚡

For MAGI-2, go to [setup and inference](#magi2-inference). The Gradio demos below use MiniMax-H3.

Our Hugging Face Space
[CodecOPSD-H3-Ref2VA](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA) generates a 5-second 480p video
from multiple reference pictures and videos in about 30 seconds end to end.

**Video:** MiniMax-H3 $\color{#4493F8}{\textsf{Ref2VA}}$ (reference-to-video generation) with
[Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), 6 steps

```bash
python app.py ref2va
```

**Image:** MiniMax-H3 $\color{#F0883E}{\textsf{Image}}$ (reference-to-image generation)

```bash
python app.py ref2image
```

<a name="consumer_gpus"></a> $\color{#4493F8}{\boldsymbol{\mathsf{Consumer\ GPUs}}}$**:** MiniMax-H3 Ref2VA, optimized for RTX 3090, 4090 and 5090

```bash
python app.py ref2va_extreme
```

Supports 12 to 32 GB GPUs: tested on the RTX 4070 (12 GB), RTX 5060 Ti (16 GB), RTX 3090 and 4090 (24 GB), and RTX 5090
(32 GB).

On an $\color{#1a7f37}{\textsf{RTX 5090}}$: $\color{#4493F8}{\textsf{≈ 31 s end to end}}$ for a 5 s 480p video with multiple
references, with nearly 2x faster denoising.

Every demo prints a public link when it starts: open it and click an example. The first launch downloads the models.

What the extreme app has ([docs/consumer_gpus.md](docs/consumer_gpus.md)):

- INT8 MiniMax-H3 Ref2VA ([Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)) with the 4-step
  [pi-H3](https://huggingface.co/Lakonik/pi-H3) adapter
- TAEH3 encoder and [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) decoder
- Automatic GPU memory plans with per-request block streaming
- Page-locked CPU offload
- [SageAttention2](https://github.com/thu-ml/SageAttention) (when installed), fused Triton kernels, INT8 and FP8 kernels
  per RTX generation
- Optional audio

<details>
<summary>Model weights and storage, demo options</summary>

| Demo | GPU | CPU memory | Disk |
|---|---|---|---|
| Video | 80 GB or more | 128 GB | 115 GB |
| Image | 80 GB or more | 128 GB | 104 GB |
| Consumer GPUs | 12 to 32 GB | 64 GB | 71 GB |

- Weights go to `models/` (a symlink to a larger disk works): the released models at pinned revisions, our LoRAs and
  examples from [CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) and
  [CodecOPSD-H3-Image](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image). All three demos share the FP8 VLM and
  take 212 GB together; `python -m codecopsd.download --dry-run` lists every file.
- `--no-share`: a local page only; `--no-download`: no downloads.
- "Where the time went" under each result lists the stages; outputs/app/stats.jsonl keeps one line per run.

</details>

## <a name="comfyui"></a> ComfyUI <img src="comfyui/assets/readme/comfyui_logo.svg" height="24" alt="ComfyUI logo">

CodecOPSD also runs in ComfyUI on its native MiniMax-H3 Ref2VA, as sample code for Linux and Windows. It changes only
$\color{#4493F8}{\boldsymbol{\mathsf{two\ nodes}}}$ of ComfyUI's graph; the rest is ComfyUI's own:

1. $\color{#1a7f37}{\boldsymbol{\mathsf{MiniMax\ H3\ Reference\ to\ Video\ with\ CodecOPSD}}}$: our reference encode,
   with codec pruning on the references.
2. $\color{#1a7f37}{\boldsymbol{\mathsf{CodecOPSD\ LoRA}}}$: applies the LoRA to the selected tokens after
   pruning redundant references.

<p align="center">
  <img src="comfyui/assets/readme/workflow_simple.png" width="75%" alt="The two CodecOPSD nodes in ComfyUI's Ref2VA graph">
</p>

- **Works on:** RTX 3080 Ti, RTX 4070 / 4070 SUPER / 4070 Ti / 4070 Ti SUPER, RTX 4080 / 4080 SUPER, RTX 4090,
  RTX 5060 Ti 16 GB, RTX 5070 / 5070 Ti, RTX 5080, RTX 5090 (12-32 GB GPU memory)
- **Min CPU memory requirement:** 32 GB

Instructions:

- MiniMax-H3 Ref2VA (video): [comfyui/README_H3_Ref2VA.md](comfyui/README_H3_Ref2VA.md)
- MiniMax-H3-Image: [comfyui/README_H3_Image.md](comfyui/README_H3_Image.md)

## <a name="inference"></a> Inference 🚀

### <a name="magi2-inference"></a> MAGI-2 (reference-to-video generation)

**Hardware.** We measured the [duel](#magi2-duel) on **8 × H100 GPUs (80 GB each)** with our evaluation runtime
and precomputed masks. The packaged launcher builds masks during inference and requires eight GPUs on one node.
End-to-end GPU validation of the packaged plugin is pending.

**Default output.** 896 × 512 at 25 fps, 16 Euler steps. With `--frames 121`, SGLang adds one copy of the last
decoded frame for a total of 122 frames (4.88 s). To match the [duel](#magi2-duel), use `--frames 101` for 102 output frames (4.08 s).

**Download weights.** Run the [isolated MAGI-2 setup](docs/magi2.md#setup) once. Use Bash from the repository root.

- **Full download (352.24 GB).** Choose a disk with at least 360 GB free for `MAGI2_ROOT`. This includes the GPTQ INT4 V1
  base, companion components and [CodecOPSD v0.1 LoRA](https://huggingface.co/HikariDawn/CodecOPSD-MAGI-2#weights).
- **LoRA only (1.77 GB).** If you have the [assembled base](docs/magi2.md#weights), set `MAGI2_MODEL` to its directory
  and append `--only lora` to the download command below.
- **Upgrading v0.1.** The filename is unchanged. Update your checkout, move the old adapter aside and use `--only lora`
  to [download the checkpoint from training step 2,000](docs/magi2.md#weights).

```bash
MAGI2_PYTHON="$PWD/inference/magi2/.venv/runtime/bin/python"
export MAGI2_ROOT="$PWD/models/magi2"
export MAGI2_MODEL="$MAGI2_ROOT/v1/MAGI-2-int4"
export MAGI2_LORA="$MAGI2_ROOT/adapters/codecopsd_magi2_v0.1.safetensors"
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT"
```

If interrupted, rerun the same command with the same directory and options. The downloader checks SHA-256 before
reusing files. See [download options and offline verification](docs/magi2.md#weights).

**Run inference.** This example uses two images and one video. Save the [example prompt](docs/magi2.md#references)
as `prompt.txt` and replace the three filenames below with your own. Use fresh output paths for each run.

```bash
# ref_1 supplies the subject, ref_2 the setting and ref_3 the camera movement.
args=(--model "$MAGI2_MODEL" --prompt-file prompt.txt
      --reference subject.jpg --reference scene.jpg --reference motion.mp4
      --width 896 --height 512 --frames 121 --fps 25 --steps 16 --seed 202)

"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode baseline --out outputs/teacher.mp4
"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode compress \
    --lora "$MAGI2_LORA" --out outputs/student.mp4
```

For a six-step comparison, use [DMD2 with and without the v0.1 adapter](docs/magi2.md#six-step-dmd2-and-codecopsd).
A generation `--dry-run` reads the prompt and prints the command. Use the [download verifier](docs/magi2.md#weights) to check weights.

### MiniMax-H3

<a name="h3-ref2va-inference"></a>

**Video:** MiniMax-H3 $\color{#4493F8}{\textsf{Ref2VA}}$ (reference-to-video generation)

```bash
# a bundled example -> outputs/
python inference/generate.py minimax_h3_ref2va --example dog_frisbee

# your own inputs: <Picture 1>, <Picture 2>, <Video 1> in the prompt are the references in order
python inference/generate.py minimax_h3_ref2va --prompt-file prompt.txt \
    --reference man.jpg --reference street.jpg --reference camera.mp4 --out out.mp4
```

On a 12 to 32 GB GPU: `python inference/generate.py minimax_h3_ref2va_extreme` ([Consumer GPUs](docs/consumer_gpus.md)).

<a name="lora-scope"></a>
**LoRA scope.** Standard inference, consumer GPU inference, and the local Gradio app accept `--lora-scope`.
You can omit it for both released adapters. To use H3 V1.0, pass
`--lora models/codecopsd_minimax_h3_ref2va.safetensors` with the [original weights](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA#weights)
in place. Changing the scope alone keeps the same weights.

| Scope | Where the Ref2VA LoRA applies |
| :--- | :--- |
| `auto` (default) | H3 V1.5 selects `all`. H3 V1.0 and adapters without `lora_rows` select `reference`. |
| `reference` (H3 V1.0) | Only the visual reference tokens kept after pruning. |
| `all` (H3 V1.5) | Text, audio, target video, and all retained reference tokens. |

Use `reference` or `all` to override the metadata for a controlled comparison. This leaves pruning and the sampler
unchanged. In Python, pass `lora_scope` to `load_condition_lora`. In ComfyUI, use `lora_scope` on the CodecOPSD LoRA node.

<details>
<summary>Python, settings, bundled examples</summary>

```python
import torch
from diffusers.utils import export_to_video
from codecopsd import MiniMaxH3CodecOPSDPipeline
from codecopsd.pipelines.minimax_h3_ref2va import load_reference

pipe = MiniMaxH3CodecOPSDPipeline.from_minimax_h3(
    "models/MiniMax-H3-Ref2VA", text_encoder_fp8="fp8",
    text_encoder_path="models/MiniMax-H3-ModelOpt-Mixed9-Dynamic-FP8/Ref2VA/text_encoder")
pipe.load_condition_lora("HikariDawn/CodecOPSD-H3-Ref2VA", weight_name="codecopsd_minimax_h3_ref2va_v1.5.safetensors")
pipe.enable_model_cpu_offload()

video = pipe(
    prompt="The golden retriever from <Picture 1> chases and catches a flying red frisbee on the park lawn of "
           "<Picture 2>, running like the dog in <Video 1>. The camera tracks the dog.",
    references=[load_reference(f) for f in ["dog.jpg", "park.jpg", "dog_running.mp4"]],
    generator=torch.Generator().manual_seed(42),
).frames[0]
export_to_video(video, "output.mp4", fps=24)
```

| Setting | Flag | Standard CLI default |
|---|---|---|
| Output size, height x width | `--height`, `--width` | 480 x 832 (480p); 768 x 1344 = 768p |
| Frames, 24 fps, 17n + 5 | `--frames` | 124 (5.2 s), up to 243 |
| Seed | `--seed` | 42 |
| [LoRA scope](#lora-scope) | `--lora-scope` | `auto` (also `reference` and `all`) |
| Sampler | `--sampler` | `pika`: Pika H3 Flex, 6 calls (`base`: 50 schedule points, 49 calls) |
| Video references | `--video-drop` | `0.7`: drop at least 70% by default. Use `--video-drop-select exact` for a fixed share. |
| Codec thresholds, videos | `--video-thresholds MOTION_PX RESIDUAL` | 5.0 1.0 |
| Codec thresholds, pictures | `--picture-thresholds MOTION_PX RESIDUAL` | 4.0 1.5 |
| Text encoder pruning | `--vlm-drop`, `--vlm-scale` | pictures: the thresholds x 0.25; videos: the transformer's tokens |
| Text encoder weights | `--text-encoder` | `fp8` |
| Attention | `--attention` | `auto`: cuDNN on H100 / H200 / B200, SDPA on A100 |
| GPU placement | `--offload` | `auto`: every model on the GPU from 150 GB, else one at a time |
| GPU memory | `--gpu-memory` | the GPU's own; a smaller number caps the process to it, to check that a run fits |
| Time per stage | `--stats` | Off by default. Pass the flag to print per-stage times. |
| Mode | `--mode` | `compress`: CodecOPSD (`baseline`: the teacher, every token) |

Bundled video examples: every folder in `assets/examples/minimax_h3_ref2va/` (`dog_frisbee`, `dolly_zoom_desert`, `wolf`,
`candy`, `deep_sea`, `qinglong`, `blanket`, ...).

</details>

<a name="h3-image-inference"></a>

**Image:** MiniMax-H3 $\color{#F0883E}{\textsf{Image}}$ (reference-to-image generation)

```bash
# a bundled example -> outputs/
python inference/generate.py minimax_h3_image --example desk_setup_edit

# your own inputs: <Picture 1>, <Picture 2> in the prompt are the images in order
python inference/generate.py minimax_h3_image --prompt "Put the lamp <Picture 1> on the desk in <Picture 2>." \
    --image lamp.jpg --image desk.jpg --out out.png
```

<details>
<summary>Python, settings, bundled examples</summary>

```python
import torch
from PIL import Image
from codecopsd import MiniMaxH3ImageCodecOPSDPipeline

pipe = MiniMaxH3ImageCodecOPSDPipeline.from_minimax_h3_image(
    "models/MiniMax-H3-Image", text_encoder_fp8="fp8",
    text_encoder_path="models/MiniMax-H3-ModelOpt-Mixed9-Dynamic-FP8/Ref2VA/text_encoder")
pipe.load_condition_lora("HikariDawn/CodecOPSD-H3-Image", weight_name="codecopsd_minimax_h3_image.safetensors")
pipe.enable_model_cpu_offload()

image = pipe(
    prompt="Put the lamp <Picture 1> on the desk in <Picture 2>.",
    images=[Image.open("lamp.jpg"), Image.open("desk.jpg")],
    generator=torch.Generator().manual_seed(42),
).images[0]
image.save("output.png")
```

| Setting | Flag | Standard CLI default |
|---|---|---|
| Output size, height x width | `--height`, `--width` | the first picture's aspect ratio on the 2048 x 2048 area |
| Steps | | the released 6-step grid |
| Seed | `--seed` | 42 |
| Codec thresholds, pictures | `--picture-thresholds MOTION_PX RESIDUAL` | 4.0 1.5 (the residual threshold falls with the short side above 1024 px) |
| Text encoder pruning | `--vlm-drop`, `--vlm-scale` | the picture thresholds x 0.25 |
| Text encoder weights | `--text-encoder` | `fp8` |
| Attention | `--attention` | `auto`: cuDNN on H100 / H200 / B200, SDPA on A100 |
| GPU placement | `--offload` | `auto`: every model on the GPU from 150 GB, else one at a time |
| Mode | `--mode` | `compress`: CodecOPSD (`baseline`: the teacher, every token) |

Bundled image examples: every folder in `assets/examples/minimax_h3_image/` (`desk_setup_edit`, `product_poster`,
`farm_barn`, `lineart_to_photo`, ...).

</details>

### <a name="extra-acceleration-merged-in-this-repo"></a> Extra acceleration for MiniMax-H3 Ref2VA

<details>
<summary>Standard CLI settings and sampler options</summary>

These defaults apply to the standard MiniMax-H3 Ref2VA CLI in `compress` mode. MAGI-2 uses its own [inference settings](#magi2-inference).

- Text encoder (VLM) pruning: it reads the kept vision tokens
- Few-step sampler: Pika H3 Flex, 6 steps
- FP8 text encoder
- Video VAE decoder in bf16
- AdaLN as per-timestep tables: less GPU memory, same output
- Attention kernel per GPU: cuDNN on H100 / H200 / B200, SDPA on A100
- With `--offload auto`, all models stay on the GPU from 150 GB. Smaller GPUs load one model at a time.
  The standard Gradio demos default to `--offload model`. For 12–32 GB GPUs, see the separate [consumer GPU path](docs/consumer_gpus.md).

| `--sampler` | Files (next to `MiniMax-H3-Ref2VA/`) | Transformer calls |
|---|---|---|
| `pika` (default) | [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) `Pika-H3-Flex/ref2va/adapter.safetensors` | 6 |
| `base` (baseline) | none | 49 |

For a full-token comparison with the same six-step sampler and FP8 text encoder as the student, use
`--mode baseline --sampler pika --text-encoder fp8`. By itself, `--mode baseline` selects the base sampler and BF16 text encoder.

</details>

## <a name="codec_pruning"></a> Codec Pruning 🧩

Codec pruning uses motion and residuals from an H.264 encode to identify redundant visual reference tokens.
Mask preparation runs on the CPU and can overlap GPU work. If the masks are still being prepared when the DiT needs them,
it waits for them.

It is also a training-free design: on the released models without the LoRA, codec pruning already provides good
results in many cases, especially on images. The CodecOPSD LoRA keeps the teacher's quality at larger drops.

### Recommended mask settings

The tables below apply to **MiniMax-H3**. Threshold pruning keeps tokens with enough motion or residual.
For video, the default uses the larger of the threshold drop rate and the requested share. Some bundled examples
explicitly select a fixed share. [MAGI-2](docs/magi2.md#parallel-reference-processing) prunes visual references
only in the DiT and uses a 16 × 16 spatial grid. Its VLM sees all references.

**Pictures and general videos** (MiniMax-H3 Ref2VA and MiniMax-H3-Image): the settings we ship and find stable.

| Condition | Mode | Setting |
|---|---|---|
| Pictures | threshold | `--picture-thresholds 4.0 1.5`. The residual threshold decreases above a 1024 px short side. The VLM scales the thresholds by 0.25 (`--vlm-scale 0.25`). |
| General videos (RGB footage) | priority drop | Default `--video-drop 0.7` sets a 70% minimum. The VLM reuses the DiT mask. For busy scenes or strong camera movement, try a lower minimum. |

**Condition videos** (sketch, surface normal, depth, edge, ...): the threshold, for an almost lossless drop (the
output stays as close to the full-token one as a change of seed). Regular conditions share one setting; sparse marks
get lower thresholds so that their small moving parts stay. Pass the `kind` to `drop_mask` (all in
[`codec_pruning.yaml`](src/codecopsd/configs/codec_pruning.yaml), `conditions`):

| Condition | `kind` | Motion px / residual | Why |
|---|---|---|---|
| Regular: sketch, surface normal, depth, edge, segmentation, human pose, dense tracks, grayscale, inpainting, outpainting, given frames | `"video"` (default) | 5 / 1.0 | dense maps |
| Motion tracks | `"motion_track"` | 1 / 0.5 | small markers that move a little |
| Boxes | `"bbox"` | 1 / 0.1 | flat shapes, only the corners move |
| Blur, low resolution | `"degradation"` | 5 / 1.0, x264 preset veryfast | a finer motion search on degraded footage |

Motion px at 480 x 640, scaled with the size. Flags and Python calls: [docs/mask_settings.md](docs/mask_settings.md).

Prune the tokens of any condition in a few lines (`python inference/test_drop_mask.py` checks it):

```python
import torch
from codecopsd.codec_pruning import drop_mask

video = torch.rand(124, 3, 480, 832) * 2 - 1   # a condition video [T, 3, H, W], float in [-1, 1] or uint8
picture = torch.rand(3, 1536, 1536) * 2 - 1    # a condition picture [3, H, W]

dropped = drop_mask(video, drop=0.7)           # bool [37, 15, 26] = [T', H / 32, W / 32], True = drop
dropped = drop_mask(video)                     # no rate: the threshold decision
dropped_picture = drop_mask(picture)           # bool [1, 48, 48]; pictures use the threshold decision

tokens = torch.randn(*dropped.shape, 64)       # your condition tokens on the same grid [T', H / 32, W / 32, C]
kept = tokens[~dropped]                        # [N_kept, C]: give these to the model
positions = (~dropped).nonzero()               # [N_kept, 3]: their (t, h, w) positions, for the rotary embedding
```

The token grid follows MiniMax-H3's VAE (32 × 32 pixels per token). See the [pruning guide](docs/codec_pruning.md)
to adapt it to another VAE or adjust the [mask settings](docs/mask_settings.md).

## <a name="training"></a> Training 🏋️

We fine-tune **MiniMax-H3 Ref2VA** to generate video and audio with fewer reference tokens.
H3 V1.5 cycles through all six Pika H3 Flex denoising steps in random order. Each update computes
the distillation loss at one step, so the teacher runs once per sample.

Set `data.samples` in the [training config](train/config/train_ref2va.yaml) to your [dataset](train/README.md#1-prepare-the-dataset).
The default run uses FSDP2 on 8 GPUs for 3,000 updates. We recommend 80 GB per GPU. Run both commands from the repository root.

```bash
python scripts/download_training_weights.py --config train/config/train_ref2va.yaml
python train/train.py --config train/config/train_ref2va.yaml
```

The [training guide](train/README.md) covers the loss, checkpointing, and how to use your LoRA for inference.

<details>
<summary>Repo layout</summary>

```
app.py                            the Gradio demos: python app.py ref2va | ref2va_extreme (the default) | ref2image
inference/
  magi2/                          MAGI-2 launcher, SGLang plugin and isolated environments (docs/magi2.md)
  generate.py                     MiniMax-H3 inference (bundled examples or your own inputs)
  cli/                            each model's command line: minimax_h3_ref2va.py, minimax_h3_ref2va_extreme.py,
                                  minimax_h3_image.py
  demo/                           the Gradio demo, one module per part (demo/__init__.py lists them)
  load.py                         the models, building a pipeline, offload (shared)
  extreme/                        consumer GPU inference, memory plans, INT8 and fused kernels
  hardware.py                     the GPU, CPU memory and kernels of this machine (python -m inference.hardware)
  examples.py, utils.py           the bundled examples' flags; dropped-token counts, run summary lines
  vlm_fp8.py                      saves the FP8 VLM once from the bf16 release (python -m inference.vlm_fp8)
  test_drop_mask.py               drop_mask on synthetic inputs (CPU, about 20 s)
assets/examples/                  bundled examples: <model>/<name>/example.json + prompt.txt (media downloaded on first use)
docs/                             codec pruning, mask settings and consumer GPUs
src/codecopsd/
  codec_pruning/                  codec pruning: drop_mask, submit_prune, README
  configs/                        every setting, commented (codec_pruning.yaml: the thresholds and the priority drop)
  download.py                     the first-use download into models/ and assets/examples/refs/
  attention.py                    attention kernels of the transformer
  offload.py                      pinned model offload, layer streaming
  stats.py                        where the seconds of a request go, stage by stage
  models/                         LoRA transformers, FP8 linears
  pipelines/minimax_h3_ref2va/    Ref2VA (reference to video): MiniMaxH3CodecOPSDPipeline, few-step samplers, VLM drop
  pipelines/minimax_h3_image/     reference to image: MiniMaxH3ImageCodecOPSDPipeline
train/
  train.py                        Ref2VA training entry point
  config/train_ref2va.yaml        default Pika H3 Flex training settings
  dataloader/                     reference inputs and batch sampling
  architecture/                   model loading, student rollouts and distillation loss
  checkpoint.py                   LoRA export and training state
scripts/
  download_examples.py            the bundled examples' media into assets/examples/refs/
  download_training_weights.py    missing Ref2VA training weights at the paths in the training YAML
```

</details>

## <a name="awesome"></a> Awesome Projects Using CodecOPSD 🌟

- [tela](https://github.com/sfumato-ai/tela) pairs H.264 reference pruning
  ([`--ref-tokens codec`](https://github.com/sfumato-ai/tela/blob/main/docs/cli.md)) with the
  [CodecOPSD-H3-Ref2VA LoRA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) in C++20/CUDA.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) provides
  [standard](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/minimax_h3/model_inference/MiniMax-H3-CodecOPSD-Ref2VA.py),
  [low-VRAM](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/minimax_h3/model_inference_low_vram/MiniMax-H3-CodecOPSD-Ref2VA.py),
  and [multi-GPU](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/minimax_h3/model_inference_parallel/MiniMax-H3-CodecOPSD-Ref2VA.py)
  inference examples for CodecOPSD-H3-Ref2VA.
- [WanGP](https://github.com/deepbeepmeep/WanGP) lets you set
  [reference compression](https://github.com/deepbeepmeep/WanGP/blob/main/models/minimax_h3/reference_compression.py)
  to **On** or **Strong** for MiniMax-H3 Ref2VA.
- [Maestro](https://github.com/Blizaine/Maestro) prunes image and video references with the
  [Compress references](https://github.com/Blizaine/Maestro/blob/main/docs/RELEASE_NOTES_V4.6.0.md#try-h3-reference-compression)
  option in H3 Full.

## <a name="license"></a> License 📜

We release our original code on `main` under the [Apache License 2.0](LICENSE).

| Release | Code and training data |
| :--- | :--- |
| MAGI-2 | The [Apache License 2.0](LICENSE) covers our original CodecOPSD inference code for MAGI-2. |
| [H3 V1.0](https://github.com/Kiteretsu77/CodecOPSD/tree/initial) | The [Adobe Research License](https://github.com/Kiteretsu77/CodecOPSD/blob/initial/LICENSE) restricts Adobe materials and their derivatives to non-commercial research. |
| H3 V1.5 | We retrained Ref2VA on a new dataset. Apache 2.0 covers our training code, dataset compilation, and original annotations. Source media retain their own licenses. |

**MAGI-2 weights.** The base weights and derived adapters follow Sand AI’s [MAGI Model Community License Agreement v1.0](https://huggingface.co/sand-ai/MAGI-2/blob/main/LICENSE).
The [RadixArk MAGI-2 GPTQ INT4 V1](https://huggingface.co/RadixArk/MAGI-2-INT4#license) checkpoint is a third-party quantization under the same terms.

**MiniMax-H3 weights.** The base weights and CodecOPSD LoRAs follow the applicable [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
or [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) license.
The patched FFmpeg in `codecopsd-codec` uses LGPL 2.1 or later. See the package for its notices and patch.

## <a name="citation"></a> Citation

```bibtex
@article{wang2026policy,
  title={On-Policy Codec Distillation for Efficient All-in-One Video Generation},
  author={Wang, Boyang and Blackburn-Matzen, Kevin and Saha, Oindrila and Gadelha, Matheus and Cheng, Zezhou},
  journal={arXiv preprint arXiv:2611.31184},
  year={2026}
}
```

## 🤗 Acknowledgment

We thank Sand AI for [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), RadixArk for
[GPTQ INT4](https://huggingface.co/RadixArk/MAGI-2-INT4), the [SGLang](https://github.com/sgl-project/sglang) team
for the MAGI-2 runtime, MiniMax for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and
[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), Pika for
[Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), Lakonik for [pi-H3](https://huggingface.co/Lakonik/pi-H3),
and Comfy-Org for the [INT8 MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). Our code builds on
[diffusers](https://github.com/huggingface/diffusers), and codec pruning uses FFmpeg and x264.


## <a name="contact"></a> Contact 📬

Please feel free to email Boyang Wang at [hikaridawn412316@gmail.com](mailto:hikaridawn412316@gmail.com). We really
hope CodecOPSD is useful to others, and we enjoy using it ourselves every day.
