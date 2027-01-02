# MAGI-2 reference-to-video inference

[The MAGI-2 launcher](../inference/magi2/generate.py) uses SGLang for the base model and media encoders.
The [CodecOPSD plugin](../inference/magi2/codecopsd_magi2.py) merges the student LoRA in memory and prunes
visual references. Both runs leave the base checkpoint intact.

| Mode | Base | Visual references in the DiT | Additional files |
| :--- | :--- | :--- | :--- |
| `baseline` (Teacher) | MAGI-2 GPTQ INT4 V1 | All tokens | None |
| `compress` (+ CodecOPSD) | Same as Teacher | Retained tokens at their original positions | MAGI-2 CodecOPSD LoRA |

The **v0.1** student is the 443,547,648-parameter MAGI-2 adapter from **training step 2,000**. Its rank is 128.
The earlier rank-64 preview comes from a separate training run.
Check the rank and layout when selecting a checkpoint. The optional six-step DMD2 adapter can be
applied to either mode.

## Setup

**Original inference setup tested on 8 × H100 GPUs (80 GB each).** The launcher uses all eight GPUs
on a single Linux x86_64 host. Other GPU counts are unsupported by this launcher. Check the
[SGLang CUDA prerequisites](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2) first. You need Python 3.12,
`uv`, Git, Rust, FFmpeg, and a compatible NVIDIA driver. Run the commands below from the CodecOPSD repository root.

```bash
bash inference/magi2/setup.sh
MAGI2_PYTHON="$PWD/inference/magi2/.venv/runtime/bin/python"
"$MAGI2_PYTHON" -I inference/magi2/generate.py --help
```

The [MAGI-2 project](../inference/magi2/pyproject.toml) has two environments. The [setup script](../inference/magi2/setup.sh)
creates both under `inference/magi2/.venv/` and stops if that directory already exists. You can keep your H3
environment active. The commands use explicit Python paths and leave H3 packages and pins unchanged.

| Environment | Responsibility | Key dependencies |
| :--- | :--- | :--- |
| `runtime/` | GPTQ INT4 inference, media preprocessing and decoding | [SGLang 6af44a3](https://github.com/sgl-project/sglang/tree/6af44a321b9abc1199461f1805ef71d3927eb194/python/sglang/multimodal_gen), `imageio-ffmpeg==0.5.1` |
| `codec/` | CPU mask generation for the student | PyTorch 2.8 CPU, `imageio-ffmpeg==0.7.0`, `codecopsd-codec` |

Install the two extras separately. The package reuses the codec functions and pruning settings under
`codecopsd_magi2_core`, without importing MiniMax-H3 models or pipelines. The runtime sends preprocessed RGB
frames to the worker and reads back one mask per reference. No H3 interpreter is needed.

### Updating an existing installation

If the runtime and codec environments were created with the earlier plugin, refresh just the two local
plugin installations. Stop active inference on those environments before updating. The launcher requires
confirmation from the v0.1 hooks on every worker when either adapter is enabled.

```bash
for env in runtime codec; do
  inference/magi2/.venv/"$env"/bin/python -I -m pip install \
      --no-deps --force-reinstall ./inference/magi2
done
```

### Weights

Run this from the repository root after [setup](#setup). Choose a disk with **at least 360 GB free**.
Set `MAGI2_ROOT` to a directory on that disk. Both modes use the same GPTQ INT4 V1 files.

**Already have the base?** Append `--only lora` to the last line and point `MAGI2_MODEL` at your existing base.

```bash
MAGI2_PYTHON="$PWD/inference/magi2/.venv/runtime/bin/python"
export MAGI2_ROOT="$PWD/models/magi2"
export MAGI2_MODEL="$MAGI2_ROOT/v1/MAGI-2-int4"
export MAGI2_LORA="$MAGI2_ROOT/adapters/codecopsd_magi2_v0.1.safetensors"
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT"
```

**Upgrading v0.1 from step 1,000.** The step-2,000 checkpoint keeps the same filename. Update your checkout to get the current
`inference/magi2/weights.lock`. After setting the variables above, move your old adapter to a backup and download just the LoRA.
The downloader checks the file contents even when the size matches.

```bash
mv -n "$MAGI2_LORA" "$MAGI2_LORA.step-1000.bak"
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --only lora
```

The [downloader](../inference/magi2/download.py) fetches **70 files (352.24 GB)** one at a time.
The [manifest](../inference/magi2/weights.lock) pins each repository revision, file size and SHA-256.
The launcher only reads local files. It does not download weights during inference.

**Interrupted download.** Keep the directory and its `.cache/huggingface` metadata. Repeat the last command
in the same shell. In a fresh shell, repeat the block with the same `MAGI2_ROOT`. The downloader checks
existing files, retries temporary network errors and requests the missing bytes when the server supports
HTTP ranges. If a file fails verification, move that file aside and rerun. Other files stay in place.

**Partial downloads and verification.** Set the four variables above, then choose one command.

```bash
# Preview the file list and total size without downloading.
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --dry-run
# Teacher only, including the companion components (350.47 GB).
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --only base
# CodecOPSD v0.1 only (training step 2,000, 1.77 GB).
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --only lora
# Verify the full set offline. Append --only base or --only lora for a partial set.
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --verify
```

| Source | Local path |
| :--- | :--- |
| [RadixArk MAGI-2 GPTQ INT4 V1](https://huggingface.co/RadixArk/MAGI-2-INT4#using-v1) · 41 shards, index and checksums | `$MAGI2_MODEL/base/` |
| [Sand AI audio statistics](https://huggingface.co/sand-ai/MAGI-2) · only this file from the BF16 repository | `$MAGI2_MODEL/base/audio_latent_stats.safetensors` |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) · VLM and processor | `$MAGI2_MODEL/text_encoder/` |
| [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · visual reference encoder | `$MAGI2_MODEL/vae/Wan2.2_VAE.pth` |
| [EAR VAE](https://huggingface.co/earlab/EAR_VAE) · audio codec | `$MAGI2_MODEL/ear_vae/pretrained_weight/ear_vae_44k.pyt` |
| [MAGI-2 TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) · video decoder | `$MAGI2_MODEL/turbo_vae/` |
| [CodecOPSD v0.1](https://huggingface.co/HikariDawn/CodecOPSD-MAGI-2/blob/main/codecopsd_magi2_v0.1.safetensors) · student only | `$MAGI2_LORA` |

For manual assembly, follow the [SGLang component layout](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#prepare-the-checkpoint).
Point `MAGI2_MODEL` at the directory containing all five subdirectories. Use an exported MAGI-2 `.safetensors`
adapter with `rank` and `alpha` metadata. H3 adapters and optimizer checkpoints are incompatible.
The [base and adapter licenses](../README.md#license) apply. The six-step DMD2 adapter is optional and downloads separately.

## References

Pass one `--reference` per local file in prompt order. In this example, `ref_1` supplies the subject, `ref_2`
the location and `ref_3` the camera movement. Save the following text as `prompt.txt`.

```text
The cyclist from ref_1 rides through the market in ref_2. Follow the camera movement in ref_3.
Keep the yellow jacket and the bicycle in view as the camera rounds the corner.
```

- A picture guides appearance without fixing frame one. A video supplies its visual track only.
- The VLM reads all references in prompt order. The DiT packs images before videos. The plugin follows that
  packing order and applies each mask to both the reference features and their position coordinates.
- Masks use the pixels after SGLang preprocessing. Images use its aspect-ratio buckets. Video references
  are resampled to 12.5 fps and padded to `4n + 1` frames. Their 16 × 16 spatial cells follow the VAE grid.
- The launcher defaults to 16 sampling steps and 896 × 512, MAGI-2’s 16:9 preset. For 16:9 reference images, the VAE uses
  1360 × 768. Square images use 1024 × 1024.
  Reference videos fit within the area of 896 × 512, preserving the aspect ratio on a 16-pixel grid.
- At 25 fps, pass `--frames 121` for 121 decoded frames (`4n + 1`). The launcher requests 122 delivered frames
  (`4n + 2`) because SGLang repeats the last frame. The MP4 lasts 4.88 s. An explicit delivered count such as
  `--frames 122` also works and produces the same request.
- To match a 121-frame reference at its native conditioning rate, pass `--fps 12.5 --frames 121` to both runs.
  The output is exactly 121 frames (9.68 s) with no repeated last frame. Trim the reference to 121 frames
  at 12.5 fps before launching. The output settings do not truncate reference media.

## Run

Use Bash from the repository root. Replace the paths with your own inputs. Add `--dry-run` to either command
to inspect the argument list before loading a model. A dry run reads the prompt and skips media and weight checks.

```bash
args=(--model "$MAGI2_MODEL" --prompt-file prompt.txt
      --reference subject.jpg --reference scene.jpg --reference motion.mp4
      --width 896 --height 512 --frames 121 --fps 25 --steps 16 --seed 202)

"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode baseline --out outputs/teacher.mp4
"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode compress --lora "$MAGI2_LORA" --out outputs/student.mp4
```

Both commands use eight-way Ulysses sequence parallelism, FlashAttention, guidance scale 1 and no Cache-DiT.
Keep the seed, prompt, files, their order and the sampling schedule fixed for a comparison. Choose a fresh
output path for each run. A student output is saved only after all eight workers confirm the merge and masking.

### Six-step DMD2 and CodecOPSD

Use the [revised DMD2 v3 g0042 checkpoint](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors)
(rank 32, alpha 32, 144 projections). An older file with the same name has a different layout.
The revised file has SHA-256 `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091`.
DMD2 is a separate dependency with its own terms. The command below uses the same DMD2 strength of 1
and six Euler steps on both sides.

```bash
"$MAGI2_PYTHON" -I inference/magi2/download.py --root "$MAGI2_ROOT" --only dmd2
export MAGI2_DMD2="$MAGI2_ROOT/adapters/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
args=(--model "$MAGI2_MODEL" --prompt-file prompt.txt
      --reference subject.jpg --reference scene.jpg --reference motion.mp4
      --width 864 --height 480 --frames 121 --fps 12.5 --steps 6 --seed 202
      --dmd2 "$MAGI2_DMD2" --square-images)

"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode baseline --out outputs/dmd2_teacher.mp4
"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode compress \
    --lora "$MAGI2_LORA" --video-drop 0.70 --out outputs/dmd2_student.mp4
```

For a two-person case, pass the two identity images, one motion video per person and a camera video
as five `--reference` arguments in that order. Assign `ref_3` to the person in `ref_1`, `ref_4` to
the person in `ref_2` and `ref_5` to the camera in the prompt.

The example requests 864 × 480, 121 frames at 12.5 fps (9.68 seconds). The launcher enables this extra
size for the current process and its workers. It leaves the installed SGLang source intact.
`--square-images` preserves aspect ratio and adds black padding to produce 1024 × 1024 reference images
for the VLM, VAE and mask worker. Omit this flag to use the usual image buckets. The VLM can subsequently
resize its own inputs. Both modes always encode all reference videos at 12.5 fps.

### Virginia at the gas station

The [Teacher](../assets/readme/vis/virginia/out_0.webp) and [student](../assets/readme/vis/virginia/out_1.webp) previews use the earlier **rank-64, 8-step** setup. The commands below run **16 steps** by default. The preview uses three images (mean 1136 × 939 after preprocessing)
and one motion clip (896 × 512, 121 frames at 12.5 fps). Both outputs match the clip’s 9.68 s duration.
Each contains 242 frames at 25 fps, including one copy of the final decoded frame.

After [setup](#setup), run the [bundled example](../inference/magi2/virginia.sh) from the repository root.
The first command needs only `MAGI2_MODEL`. Set `MAGI2_LORA` for the second command.

```bash
bash inference/magi2/virginia.sh baseline
bash inference/magi2/virginia.sh compress
```

To run the three SGLang variants in descending order, set `MAGI2_DMD2` and `MAGI2_LORA` as above.

```bash
bash inference/magi2/virginia.sh 4   # INT4, DMD2, CodecOPSD, six steps
bash inference/magi2/virginia.sh 3   # INT4, DMD2, full references, six steps
bash inference/magi2/virginia.sh 2   # INT4, full references, sixteen steps
```

Group 1 uses the [Sand AI BF16 implementation](https://github.com/SandAI-org/MAGI-2/tree/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c)
with its own environment and checkpoint, sixteen steps and full references. It runs separately.
The wrapper uses seed 202 and 896 × 512, 242 frames at 25 fps (9.68 seconds).
Its reported process time includes startup. Warm-request benchmarks need a separate warmed process.

Append `--dry-run` to inspect any command without loading weights. Set `MAGI2_OUTPUT` to choose a fresh
output directory. The bundled JPEGs are previews. Re-encoding the reference images can change which
tokens the codec keeps. For the original inputs, set `MAGI2_EXAMPLE` to a directory containing
`prompt.txt`, `ref_1.jpg`, `ref_2.jpg`, `ref_3.jpg` and `ref_4.mp4`, or use the full command below
with your original file paths.

For the full command, save this prompt as `virginia.txt`. Supply the shirt, can, gas station and
motion clip in that order. Both animations are silent, downscaled previews.

```text
Edit ref_4 in one continuous handheld shot. Preserve the woman's face, hair, lip movements, gestures, timing, and camera movement. Replace her black graphic shirt with the navy T-shirt in ref_1, with VIRGINIA printed across the chest in large orange letters. Replace the blue drink can with the pastel pink peach KIRA can from ref_2. Keep the same pink can when she rotates it, sets it down on the ledge and points behind her. Replace the convenience store in the background with the gas station from ref_3. Change night to a bright sunny afternoon. Preserve the original framing of the action. Natural outdoor ambience.
```

```bash
args=(--model "$MAGI2_MODEL" --prompt-file virginia.txt
      --reference shirt.jpg --reference can.jpg --reference station.jpg --reference motion.mp4
      --width 896 --height 512 --frames 242 --fps 25 --steps 16 --seed 202)

"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode baseline --out outputs/virginia_teacher.mp4
"$MAGI2_PYTHON" -I inference/magi2/generate.py "${args[@]}" --mode compress \
    --lora "$MAGI2_LORA" --video-drop 0.70 --out outputs/virginia_student.mp4
```

| Measurement | Teacher | + CodecOPSD v0.1 (training step 2,000) |
|---|---:|---:|
| Visual reference tokens | 67,824 | 19,922 |
| Denoising | 167.17 s | 99.76 s |
| Full request | 173.20 s | 105.57 s |

The table reports 16-step inference with the original reference files, seed 202 and a 70% video pruning floor.
We timed one request per model after warmup on 8 × H100 (80 GB each) with GPTQ INT4 experts resident on the GPUs.
Request time includes encoding, denoising, decoding and writing the output. Model loading, warmup and CPU mask
preparation are excluded. We used the evaluation runtime with precomputed masks for these measurements.

## Parallel reference processing

On a single node, SGLang distributes independent VAE inputs across available GPUs in high quality mode.
Longer videos go first. Each video stays on one GPU to preserve its temporal state. Four unique references
can use four encoders. The DiT still runs on all eight GPUs.

In student mode, CPU mask preparation starts alongside model loading. Two decoder threads feed two codec
workers in a separate environment. The codec uses the same resize functions as the VAE. The two paths
decode inputs independently. The DiT waits only if the masks are still in flight. An error or timeout
stops the run before the launcher publishes a result.

Use `--profile-references` on both commands for per-rank decode, resize, VAE and reference stage timings.
The student logs both CPU preparation time and the time spent waiting for masks at the DiT boundary.
Run timing comparisons without tracing as well. Profiling can introduce synchronization.

The v0.1 launcher defaults to a 70% floor on video token pruning. Pass `--video-drop 0.66` in
**compress** mode to reproduce the previous 66% setting. Image masks remain content-dependent. A lower token count
does not imply a proportional reduction in wall time.

## Adapter scope

Both adapter generations target blocks 2–37, counting from zero. Each worker validates tensor names
and dimensions, adds DMD2 first if requested, then CodecOPSD, all in FP32. It writes each projection
once in BF16 and clears the projection cache. The router and GPTQ INT4 routed experts stay frozen.
Pruning only affects visual reference rows in the DiT. Retained rows keep their original coordinates.

| Adapter | Rank | Target projections per block | Total parameters |
|---|---:|---|---:|
| CodecOPSD v0.1 | 128 | QKV, attention output, shared MLP gate/up and down, video slices of modality MLP gate/up and down, split and merge | 443,547,648 |
| Legacy CodecOPSD | 64 | QKV, attention output, shared MLP gate/up and down | 113,246,208 |
| DMD2 v3 g0042 | 32 | QKV, attention output, shared MLP gate/up and down | 56,623,104 |

The v0.1 export has `layout=magi2_visual_444_v1`, `rank=128`, `alpha=128` and `update=2000`.
The loader supports other updates of the same layout. The modality MLP has three packed output slices.
Only its first slice, for video, receives a delta. The audio and text slices stay unchanged.

## Local checks

Run `"$MAGI2_PYTHON" -m unittest inference.magi2.test_inference` from the repository root.
The CPU checks exercise both CodecOPSD layouts, DMD2 alone, joint rounding, video-only updates,
malformed checkpoints, reference ordering, padding, mask alignment and worker confirmation.
The packaged plugin still needs an end-to-end test on eight GPUs.

The [CodecOPSD integration](../LICENSE) is Apache-2.0. For the base weights, quantization and derivatives,
see the [model licenses](../README.md#license).
