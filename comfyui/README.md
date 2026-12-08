# <img src="assets/readme/comfyui_logo.svg" height="36" alt="ComfyUI logo"> ComfyUI-CodecOPSD

<p align="center">
<a href="https://arxiv.org/abs/2611.31184"><img src="https://img.shields.io/badge/arXiv-2611.31184-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://kiteretsu77.github.io/CodecOPSD_website/"><img src="https://img.shields.io/badge/Project-Website-pink?logo=googlechrome&logoColor=white"></a>
<a href="https://github.com/Kiteretsu77/CodecOPSD#codec_pruning"><img src="https://img.shields.io/badge/Method-Codec%20Pruning-24292f?logo=github&logoColor=white"></a>
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Models&message=H3-Ref2VA&color=orange"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Space&message=H3-Ref2VA%20Demo&color=1f4e9c"></a>
<a href="https://huggingface.co/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Models&message=H3-Image&color=orange"></a>
<a href="https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Image"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF%20Space&message=H3-Image%20Demo&color=1f4e9c"></a>
</p>

**CodecOPSD** prunes redundant condition tokens with a video codec and trains a small LoRA on the kept tokens by
on-policy self-distillation. It drops $\color{#4493F8}{\boldsymbol{\mathsf{70}}}$ \% of the condition tokens on average
with almost unchanged quality: $\color{#1a7f37}{\boldsymbol{\mathsf{1.9x}}}$ faster denoising,
$\color{#CF222E}{\boldsymbol{\mathsf{3x}}}$ faster in total with our reference resolution, and up to
$\color{#CF222E}{\boldsymbol{\mathsf{8x}}}$ faster denoising with more conditions.

This folder brings CodecOPSD to ComfyUI's native models, one page per model:

- <a name="built-on"></a><a name="extra-accelerated-version"></a><a name="extreme-accelerated-version"></a><a name="install"></a><a name="models"></a><a name="notes"></a><a name="requirements"></a><a name="speed-and-memory"></a><a name="standard-version"></a><a name="two-modules"></a><a name="your-own-graph"></a>[MiniMax-H3 Ref2VA](README_H3_Ref2VA.md) (reference to video and audio): Standard, Extra Accelerated and
  Extreme Accelerated versions.
- [MiniMax-H3-Image](README_H3_Image.md) (reference pictures to image): Standard and Extra Accelerated versions.

⭐ **If you like CodecOPSD, please help ⭐⭐star⭐⭐ this repo. Thanks!** 🤗

## Updates

- **2026-12-02**: Initial code: our [two nodes](README_H3_Ref2VA.md#two-modules), with the reference resolution and the reference video frames read as in our training.
- **2026-12-02**: [Windows support](README_H3_Ref2VA.md#install).
- **2026-12-03**: Faster VLM: our encode node runs the VLM in bfloat16 (as MiniMax does) instead of ComfyUI's float32.
- **2026-12-04**: [Extra Acceleration](README_H3_Ref2VA.md#extra-accelerated-version): faster reference encode, DiT, attention and decode.
- **2026-12-05**: Extra Acceleration also runs ComfyUI's sparse attention ([Sol-Attn](https://arxiv.org/abs/2607.24027)) in the DiT.
- **2026-12-06**: [Extra Acceleration](README_H3_Ref2VA.md#extra-accelerated-version) keeps the standard version's 6 steps and saves videos on the GPU.
- **2026-12-06**: [Extreme Acceleration](README_H3_Ref2VA.md#extreme-accelerated-version): pi-H3 2-step with its DWD decode, for fast drafts.
- **2026-12-08**: [MiniMax-H3-Image](README_H3_Image.md) support: Standard and Extra Accelerated workflows.
