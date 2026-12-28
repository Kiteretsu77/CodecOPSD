# Consumer GPUs on Ref2VA

MiniMax-H3 Ref2VA on a 12 to 48 GB GPU (the extreme path), optimized for the RTX 3090, RTX 4090 and RTX 5090. The
standard app (`python app.py ref2va`, 80 GB GPUs and more) stays as it is; everything below concerns the extreme path
only. Its code is `inference/extreme/`, and it shares only codec pruning and the CodecOPSD LoRA with the standard path.

```bash
python app.py ref2va_extreme                                             # plans for the first GPU's memory
python app.py ref2va_extreme --gpu-memory 24                             # plans for a 12, 16, 24, 32 or 48 GB card
python inference/generate.py minimax_h3_ref2va_extreme --gpu-memory 24   # command line: a bundled example
python -m inference.hardware                                             # this machine: GPU, CPU memory, kernels, warnings
```

## General setting

Ref2VA uses V1.5 by default. Both the CLI and local app accept [`--lora-scope`](../README.md#lora-scope).
Leave it at `auto` to use all tokens with V1.5 and retained visual references with V1.0. The scope applies
only to the CodecOPSD adapter. It leaves the sampler, codec pruning, and VLM pruning unchanged.

1. **Transformer (`--dit`).** The released MiniMax-H3 transformer is replaced; the CodecOPSD LoRA runs on each choice
   unchanged, and the Teacher is the same transformer without it.

   | `--dit` | Transformer | Sampler |
   |---|---|---|
   | `pih3` (default) | the full MiniMax-H3 Ref2VA transformer as [Comfy-Org's pruned INT8 ConvRot file](https://huggingface.co/Comfy-Org/MiniMax-H3) | [pi-H3](https://huggingface.co/Lakonik/pi-H3), 4 steps |
   | `pika` | the same INT8 transformer | [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), 6 steps |
   | `flash` | [HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) (13.9B parameters, INT8 and low rank) | its own, 4 steps (`--steps 6` or `8`) |

   - **pi-H3.** pi-H3 was trained on the pruned FL2VA model, so its 4-step adapter is moved onto the Ref2VA model as
     its difference to that model: the rank-64 LoRA of every block runs in bf16 beside the INT8 layers, and the AdaLN
     difference is added in pi-H3's own time coordinates. Only the 58 tensors of the pruned FL2VA model that the
     difference needs are downloaded
     ([multimodalart/MiniMax-H3-Pruned](https://huggingface.co/multimodalart/MiniMax-H3-Pruned), read in part).
   - **Pika H3 Flex.** `--pika unmerged` (default) runs it as a bf16 LoRA beside every INT8 layer. `--pika merged`
     reads INT8 codes with Pika in them, built once on your machine by `python -m inference.extreme.build_pika_merged`
     from the 62 GB released transformer (`python -m codecopsd.download minimax_h3_ref2va`); it writes
     `models/minimax_h3_ref2va_int8_convrot_pika_flex_merged.safetensors`. Pika is never merged into the downloaded
     INT8 codes: that rounds twice and doubles the error.
   - **HyperFlow H3 Flash.** The CodecOPSD LoRA skips block 9, which Flash removed. With `--dit flash` the app shows
     Flash's own examples.
2. **VAE.** TAEH3, a small encoder, encodes the reference pictures and videos instead of the released VAE encoder,
   and NVIDIA's [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) decoder (the released decoder
   cut to 24 blocks and distilled, fp16, whole clips without tiles) decodes the video instead of the released VAE
   decoder, so the released VAE is not loaded. `--vae-encoder released` brings the released encoder back and
   `--vae-decoder released` the released decoder; the Sol decoder needs TAEH3, so with the released encoder the
   released VAE also decodes.
   On NVIDIA GPUs the consumer app and CLI use regional `torch.compile` and Triton for SOL video decoding.
   The first run may take longer while the kernels compile. To use eager SOL, set `CODECOPSD_SOL_FAST=0`
   before starting the app or CLI. Unsupported configurations fall back to eager decoding. The transformer
   fusion switch is independent of this setting.
3. **VLM.** Downloaded already quantized to FP8 (31.7 GB), so no machine has to read and convert the 66.7 GB bf16
   release. The download is pinned to one revision of a public Hub copy whose weights equal our own FP8 conversion; it
   keeps the 50 decoder layers MiniMax-H3 reads, one fewer than converting the release gives. If that copy cannot be
   had, the app falls back to a folder saved by `python -m inference.vlm_fp8`, then to the bf16 release, downloaded
   and converted at load as in the standard app (on the command line, `--vlm-fp8 none` forces this). Every source
   gives the same video, and the run prints which one it uses. The Teacher reads the FP8 VLM too.
4. **Attention.** [SageAttention2](https://github.com/thu-ml/SageAttention) runs the self-attention of the transformer
   blocks (`--sage2 on`, the default): faster, not exact. It needs the `sageattention` package built for your GPU;
   without it, the run says why and the blocks keep the attention kernel of the GPU generation (sections below).
   `--sage2 off` keeps that kernel everywhere. The RTX 5090 times in the README and in
   `inference/extreme/example_times/` were measured with it; how to install it is under Requirements below.
5. **GPU memory.** One plan per card size, picked from the GPU's memory or from `--gpu-memory` (on a larger GPU this
   also caps the process to that size, so it shows what that card does).

   | GPU | On the GPU | Waits in CPU memory |
   |---|---|---|
   | 64 GB and more | every model, all the time | nothing |
   | 12 to 48 GB | the model that runs; of the transformer, the blocks the request keeps resident | the other models; the VLM, streamed layer by layer; the streamed transformer blocks |

   With the INT8 transformer (`--dit pih3` or `pika`) each request streams the fewest of its 50 blocks with which it
   fits, decided from its token count just before the denoising (`--stream-blocks auto`, the default). The estimate: the
   transformer's weights on the GPU, plus 0.169 GB of activations per 1,000 tokens of the packed sequence, plus the two
   streamed blocks on the GPU at once, with 1.5 GB kept free (the fused kernels add 0.022 GB per 1,000 tokens and 0.23
   GB; on the RTX 30 and 40 series, whose INT8 products run on cuBLAS with an accumulator of up to 1 GB, 1.1 GB is added
   for Ours and the Teacher alike). A request that does not fit even with every block streamed is refused before its
   denoising, with the reason. A request that still runs out of GPU memory says in which stage, and hands the GPU back,
   so the next request runs as in a fresh process. `--stream-blocks plan` gives the plan's fixed count (24 GB: 26 of
   50), `all` or a number that count. HyperFlow H3 Flash keeps fixed counts: 16 of its 49 blocks on 24 GB, all of them
   on 16 and 12 GB. A streamed block is copied to the GPU just before it runs (the next one is copied ahead, on a side
   stream) and dropped after it runs. Every plan and every count computes the same products from the same weights and
   gives the same video.
6. **CPU memory.** The models that wait in CPU memory are page-locked, so they cross the PCIe link at full speed. On a
   12 to 48 GB plan this keeps about 60 GB while generating with the INT8 transformer (about 55 GB with Flash): the
   FP8 VLM (25.7 GB), the transformer and the Sol decoder, plus Python, PyTorch and CUDA. With less than 64 GB of CPU
   memory available, the VLM is not locked but read from the page cache at each request: about 26 GB less, and a
   slower VLM step. In a container whose CPU quota is below the cores it sees, PyTorch's CPU threads are capped to
   that quota. `python -m inference.hardware` prints what this machine gets.
7. **Kernels.** The attention and INT8 kernels follow the GPU generation (sections below); both INT8 kernels give the
   same video. Fused Triton kernels run the small operations of the INT8 transformer's blocks (norms, modulation, RoPE,
   LoRA additions, gates; `--fused on`, the default): the same video bit for bit, each kernel checked against eager
   PyTorch on the GPU before use and compiled on first use. `--fused off` runs eager PyTorch.
8. **Audio.** The app's Audio switch (Settings) and `--audio on` on the command line generate the soundtrack with the
   video, with each of the three transformers. Audio is off by default. V1.5 was trained jointly on video and audio.
9. **Output and references.** 480p by default (`480 x 832`; portrait and larger sizes are offered, and a larger size
   needs more GPU memory), 56, 90 or 124 frames. References are read as in the standard app: a picture at its own
   short edge, kept between 1024 and 2048 px (a smaller one enlarged to 1024, a larger one reduced to 2048; resized,
   never cropped; sides rounded to multiples of 32), a video at the output's tier as Pika H3 Flex reads it (480 for a
   320 to 480p output, 768 for 576p and up). The app shows the examples of the standard app at 480p: their videos are
   the stored results of the online demo (RTX PRO 6000), their times were measured on an RTX 5090 with the app's
   defaults (`inference/extreme/example_times/`).

**Requirements:**
- Linux x86_64 and an NVIDIA GPU with 12 GB or more.
- 64 GB of CPU memory for the fastest path; less works, with the VLM read from the page cache.
- 70.6 GB of disk, all downloaded on the first launch: the FP8 VLM (31.7 GB), `models/MiniMax-H3-Ref2VA/` without its
  transformer and bf16 text encoder (11.0 GB), Comfy-Org's INT8 file (`models/MiniMax-H3-Comfy-Org/`, 21.0 GB), pi-H3's
  adapter and base tensors (`models/pi-H3/`, 0.6 GB), the Sol-H3-VAE decoder (3.6 GB), TAEH3 (23 MB) and the LoRA
  (2.6 GB). `--dit pika` reads Pika H3 Flex (2.8 GB) instead of pi-H3; `--dit flash` reads
  `models/hyperflow-h3-flash/ref2va_int8_convrot/` (16.3 GB) instead of both.
- SageAttention2, for the measured speed (item 4). `pip install` does not install it; build it once for your GPU, in
  the same environment (CUDA 12.8 or newer):

  ```bash
  git clone https://github.com/thu-ml/SageAttention.git && cd SageAttention
  TORCH_CUDA_ARCH_LIST=12.0 pip install . --no-build-isolation   # 12.0: RTX 50, 8.9: RTX 40, 8.6: RTX 30
  ```

  Without it the app still runs on the GPU's own attention kernel, with slower transformer steps.

## RTX 30 series (Ampere)

- **Attention:** SageAttention2 in the transformer blocks; elsewhere PyTorch SDPA, as cuDNN attention is slower on
  this generation.
- **INT8 GEMMs:** cuBLAS, which is faster here than Flash's own Triton kernel and gives the same output.
- **VLM:** these GPUs have no FP8 tensor cores, so the FP8 weights are multiplied in bf16. The weights still take only
  FP8 memory.
- **Plan:** 24 GB on an RTX 3090.

## RTX 40 series (Ada Lovelace)

- **Attention:** SageAttention2 in the transformer blocks; elsewhere PyTorch SDPA.
- **INT8 GEMMs:** cuBLAS, as on the RTX 30 series.
- **VLM:** FP8 tensor cores.
- **Plan:** 24 GB on an RTX 4090. Streamed blocks cross the PCIe link at every step, so a host with PCIe 4.0 or newer
  runs faster than one with PCIe 3.0.

## RTX 50 series (Blackwell)

- **Attention:** SageAttention2 in the transformer blocks; elsewhere cuDNN.
- **INT8 GEMMs:** Triton, which is faster here than Flash's default cuBLASLt and gives the same output.
- **VLM:** FP8 tensor cores.
- **Plan:** 32 GB on an RTX 5090. Most 480p requests leave every block of the transformer on the GPU while it runs, so
  no block crosses the PCIe link during the denoising steps.
