---
license: other
license_name: minimax-h3-community-license-agreement
license_link: LICENSE
base_model: MiniMaxAI/MiniMax-H3
base_model_relation: adapter
pipeline_tag: image-text-to-video
language:
- en
tags:
- lora
- video-generation
- reference-to-video
- token-pruning
- distillation
- minimax-h3
---

<div align="center">
  <img width="100%" src="assets/codecopsd_header.gif" alt="CodecOPSD">
</div>

<p align="center">
  <a href="https://github.com/Kiteretsu77/CodecOPSD" target="_blank"><img src="https://img.shields.io/github/stars/Kiteretsu77/CodecOPSD?style=flat&logo=github&logoColor=white&label=GitHub%20Stars&labelColor=181717&color=1f4e9c" alt="GitHub Stars"></a>
  <a href="https://kiteretsu77.github.io/CodecOPSD_website/" target="_blank"><img src="https://img.shields.io/badge/Project%20Page-E91E63?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.31184" target="_blank"><img src="https://img.shields.io/badge/arXiv-2611.31184-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-Demo-1f4e9c" alt="HF Space Demo"></a>
  <a href="https://huggingface.co/collections/HikariDawn/codecopsdopsd-6b04b49f98f5b4b68c5f7f9a"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E" alt="Models"></a>
</p>

# CodecOPSD-H3-Ref2VA

**On-Policy Codec Distillation for Efficient All-in-One Video Generation**

<p style="color:#2563eb">You can run the video demo <a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA" style="color:#2563eb">here</a>. Other demos: <a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image" style="color:#2563eb">HF H3 Image <strong>Demo</strong></a>.</p>

Sequence-wise generators (MiniMax-H3 Ref2VA, MiniMax-H3-Image, Qwen-Image 2.1, FLUX 3 Image Klein) append every
reference picture or video to the input token sequence, so the token cost grows sharply as more references are added.

We propose **CodecOPSD** to prune the redundant condition tokens with a video codec, and we train a small LoRA on the
kept tokens via on-policy self-distillation.

In the V1.0 evaluation, CodecOPSD dropped about 70% of the condition tokens on MiniMax-H3 Ref2VA with almost unchanged quality and
1.87x faster denoising, and up to 8.4x faster with more conditions (three reference videos, higher-resolution
references, more frames, and a higher drop rate).

On MiniMax-H3-Image, it drops about 65% of the reference tokens and makes denoising about 2x faster.

This repo holds the CodecOPSD LoRA for **MiniMax-H3 Ref2VA** (reference-to-video generation).

⭐ <span style="color:#4493F8">**If you like CodecOPSD, please help ⭐⭐star⭐⭐ the [GitHub repo](https://github.com/Kiteretsu77/CodecOPSD). Thanks!**</span> 🤗

- **2026-12-28** · The [MiniMax-H3 Ref2VA V1.5 weights](#weights) are available under the [MiniMax H3 Community License](#license). We trained the LoRA jointly on audio and video with Pika H3 Flex using a broader mix of anime, live-action footage, and gameplay.
- **2026-12-28** · We released the [Ref2VA V1.5 training code](https://github.com/Kiteretsu77/CodecOPSD/tree/main/train) under the [Apache License 2.0](https://github.com/Kiteretsu77/CodecOPSD/blob/main/LICENSE). The training dataset release date is TBD.

## Model Variants

| Variant | Base model | Task | Weights | Demo |
|---|---|---|---|---|
| **CodecOPSD-H3-Ref2VA** (this repo) | [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3) | Reference-to-video generation | [HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) | [HF H3 Ref2VA **Demo**](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA) |
| **CodecOPSD-H3-Image** | [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | Reference-to-image generation | [HikariDawn/CodecOPSD-H3-Image](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image) | [HF H3 Image **Demo**](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image) |
| CodecOPSD on Cosmos 3 Nano | Cosmos 3 Nano | | Coming soon | |
| CodecOPSD on Qwen-Image 2.1 | Qwen-Image 2.1 | | Coming soon | |
| CodecOPSD on FLUX 3 Image Klein | FLUX 3 Image Klein | | Coming soon | |

## Short Film

**Robot versus Monster**: made with MiniMax-H3 Ref2VA + CodecOPSD in five generations, no Teacher run, no post-editing.<br>
<sub>Greybox video + pictures → video · 768 x 1344, 737 frames · tokens 279,552 → 90,396 (−68%) · denoising 348.0 s on 1x B200</sub>

<video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/film.mp4" autoplay muted loop playsinline controls width="100%"></video>
<p align="right"><sub>Audio is available</sub></p>

Conditions of each part (hatched = tokens dropped by codec pruning):

<details>
<summary><b>References of all five parts</b>: the mech (front, back), the monster, two scenes</summary>

<table><tr><td width="20%" align="center"><img src="assets/shortfilm/shared0.jpg" width="100%"><br><sub>Identity: mech, front −53%</sub></td><td width="20%" align="center"><img src="assets/shortfilm/shared1.jpg" width="100%"><br><sub>Identity: mech, back −54%</sub></td><td width="20%" align="center"><img src="assets/shortfilm/shared2.jpg" width="100%"><br><sub>Identity: monster −65%</sub></td><td width="20%" align="center"><img src="assets/shortfilm/shared3.jpg" width="100%"><br><sub>Scene: street −18%</sub></td><td width="20%" align="center"><img src="assets/shortfilm/shared4.jpg" width="100%"><br><sub>Scene: city from above −32%</sub></td></tr></table>

</details>

<details>
<summary><b>Part 1</b>: The mech charges and takes off · 141 frames · tokens 53.6k → 18.9k (−65%) · 67.1 s</summary>

<table><tr><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part1.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Output, part 1</sub></td><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part1_greybox.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Greybox video −70%</sub></td></tr></table>
<table><tr><td width="33%" align="center"><img src="assets/shortfilm/part1_in6.jpg" width="100%"><br><sub>First frame −13%</sub></td><td width="33%" align="center"><img src="assets/shortfilm/part1_in7.jpg" width="100%"><br><sub>Last frame −16%</sub></td><td width="33%" align="center"><img src="assets/shortfilm/part1_in5.jpg" width="100%"><br><sub>Thruster effect −87%</sub></td></tr></table>

</details>

<details>
<summary><b>Part 2</b>: The monster slaps the mech away · 175 frames · tokens 64.9k → 18.3k (−72%) · 82.1 s</summary>

<table><tr><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part2.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Output, part 2</sub></td><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part2_greybox.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Greybox video −79%</sub></td></tr></table>
<table><tr><td width="25%" align="center"><img src="assets/shortfilm/part2_6.jpg" width="100%"><br><sub>First frame −30%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part2_7.jpg" width="100%"><br><sub>Last frame −24%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part2_5.jpg" width="100%"><br><sub>Key pose: hand −52%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part2_8.jpg" width="100%"><br><sub>Particle effect −34%</sub></td></tr></table>

</details>

<details>
<summary><b>Part 3</b>: Giant-blade dive attack · 175 frames · tokens 62.1k → 19.0k (−69%) · 82.6 s</summary>

<table><tr><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part3.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Output, part 3</sub></td><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part3_greybox.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Greybox video −75%</sub></td></tr></table>
<table><tr><td width="50%" align="center"><img src="assets/shortfilm/part3_5.jpg" width="100%"><br><sub>First frame −23%</sub></td><td width="50%" align="center"><img src="assets/shortfilm/part3_6.jpg" width="100%"><br><sub>Last frame −23%</sub></td></tr></table>

</details>

<details>
<summary><b>Part 4</b>: The cut and its wide replay · 106 frames · tokens 45.1k → 15.8k (−65%) · 50.8 s</summary>

<table><tr><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part4.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Output, part 4</sub></td><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part4_greybox.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Greybox video −72%</sub></td></tr></table>
<table><tr><td width="25%" align="center"><img src="assets/shortfilm/part4_5.jpg" width="100%"><br><sub>First frame −28%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part4_8.jpg" width="100%"><br><sub>Slash effect −62%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part4_6.jpg" width="100%"><br><sub>Wound, front −47%</sub></td><td width="25%" align="center"><img src="assets/shortfilm/part4_7.jpg" width="100%"><br><sub>Wound, back −54%</sub></td></tr></table>

</details>

<details>
<summary><b>Part 5</b>: Landing and push-in on the shield · 140 frames · tokens 53.9k → 18.4k (−66%) · 65.4 s</summary>

<table><tr><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part5.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Output, part 5</sub></td><td width="50%" align="center"><video src="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/assets/shortfilm/part5_greybox.mp4" autoplay muted loop playsinline width="100%"></video><br><sub>Greybox video −70%</sub></td></tr></table>
<table><tr><td width="33%" align="center"><img src="assets/shortfilm/part5_6.jpg" width="100%"><br><sub>First frame −46%</sub></td><td width="33%" align="center"><img src="assets/shortfilm/part5_5.jpg" width="100%"><br><sub>Ring effect −82%</sub></td><td width="33%" align="center"><img src="assets/shortfilm/part5_7.jpg" width="100%"><br><sub>Wound, back −54%</sub></td></tr></table>

</details>

## Gallery

<a href="https://kiteretsu77.github.io/CodecOPSD_website/#gallery" target="_blank"><img src="assets/gallery_ref2va.webp" width="100%" alt="CodecOPSD MiniMax-H3 Ref2VA gallery"></a>

## Run it

Install the [CodecOPSD code](https://github.com/Kiteretsu77/CodecOPSD) and download the base models into `models/`:

```bash
git clone https://github.com/Kiteretsu77/CodecOPSD.git && cd CodecOPSD
pip install -e ".[app]"
python -m codecopsd.download minimax_h3_ref2va --no-examples
python app.py ref2va     # Gradio demo
```

The Python example uses V1.5. To use V1.0, change `weight_name` to the original filename in [Weights](#weights).

The CodecOPSD pipeline is a diffusers `DiffusionPipeline` on diffusers' own MiniMax-H3 modules, with codec pruning in
front of the transformer:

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

## Weights

| Version | Weights | Training |
| :--- | :--- | :--- |
| V1.0 | [`codecopsd_minimax_h3_ref2va.safetensors`](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/blob/main/codecopsd_minimax_h3_ref2va.safetensors) | Original release |
| V1.5 | [`codecopsd_minimax_h3_ref2va_v1.5.safetensors`](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/blob/main/codecopsd_minimax_h3_ref2va_v1.5.safetensors) | 3,000 updates with Pika H3 Flex |

Both adapters are rank-128 FP32 LoRAs for the MiniMax-H3 Ref2VA transformer.

## License

These LoRA weights are Model Derivatives of MiniMax H3 and are distributed under the
[MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/LICENSE).

See [NOTICE](NOTICE) for the required MiniMax notice and the CodecOPSD authors' copyright statement. The CodecOPSD code
is on [GitHub](https://github.com/Kiteretsu77/CodecOPSD) under its own license.

## Citation

```bibtex
@article{wang2026policy,
  title={On-Policy Codec Distillation for Efficient All-in-One Video Generation},
  author={Wang, Boyang and Blackburn-Matzen, Kevin and Saha, Oindrila and Gadelha, Matheus and Cheng, Zezhou},
  journal={arXiv preprint arXiv:2611.31184},
  year={2026}
}
```
