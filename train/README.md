# Fine-tune MiniMax-H3 Ref2VA with CodecOPSD

Here, we introduce a LoRA fine-tuning recipe for [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3).
We train the model to generate video and audio with fewer reference tokens while preserving the details that
matter in the input images and videos.

Our [first official code release](https://github.com/Kiteretsu77/CodecOPSD/tree/initial) is **V1.0**.
This guide covers **V1.5**, which uses a new dataset and the six-step Pika H3 Flex schedule.

We originally trained on an internal dataset during the internship. To make the recipe easier to reproduce,
we rebuilt the training set from other sources. The new dataset is smaller but covers a broader mix of
anime, live-action footage, and gameplay.

By default, we freeze the base model and train a **rank-128 LoRA** (665.2M parameters, 2.66 GB in FP32)
for **3,000 optimizer updates**.
The adapter acts on text, audio, video, and all reference tokens kept by codec pruning.

## How it works

The [dense objective in our paper](https://arxiv.org/html/2611.31184v1#S6.SS2) averages losses over the first
eight high-noise states of each rollout. The original Ref2VA recipe samples one state from a 16-step schedule.

V1.5 trains on [all six Pika steps in shuffled order](dataloader/sampler.py), computing the distillation loss
and backpropagating at **one step per update**.

![At step 3, the teacher and student predict video and audio velocities from the same noisy inputs. Only the student LoRA receives gradients.](../assets/readme/ref2va-danceopd.svg)

For example, the student runs steps 1 and 2 without gradients. At step 3, the teacher sees all reference tokens
and the student sees the pruned set. We match their video and audio velocities with
[equally weighted MSE losses](architecture/denoise.py) and skip steps 4 to 6. This approach, inspired by
[DanceOPD](https://arxiv.org/abs/2606.27377), needs just one teacher evaluation per sample.

## Default settings

We trained on **8 NVIDIA H100 GPUs**. The highest memory use we observed on any GPU was **76.3 GiB**
as sampled by `nvidia-smi`.

| Setting | Default |
| :--- | :--- |
| Hardware | 8 GPUs on one node with FSDP2. We recommend 80 GB per GPU. |
| Training budget | 3,000 optimizer updates, one sample per GPU, global batch size 8 |
| Optimizer | AdamW, 40 warmup updates, peak learning rate 1e-5, minimum 1e-6 |
| Reference videos | The drop floor rises from 66% to 70% with output area. The [codec thresholds](../docs/mask_settings.md) can drop more. |
| Text encoder | Video references reuse the DiT mask. Image thresholds are scaled by 0.25. |

## Run

Install the [project dependencies](../README.md#installation) and run the commands below from the repository root.

### 1. Prepare the dataset

Set `data.samples` in [train_ref2va.yaml](config/train_ref2va.yaml) to the dataset directory or its `dataset.json`.
Each case contains a prompt, output dimensions and duration, and an ordered list of references.
If your dataset has no WAV inputs, set `codecopsd.audio_reference` to `false`. The model still learns to generate audio.

<details>
<summary>Dataset format and examples</summary>

The [data loader](dataloader/dataset.py) reads cases in the order listed in `dataset.json`.

- Each index entry gives the case ID, type, path to `case.json`, and its SHA-256 digest.
- Each `case.json` contains `text_prompt`, output `setting`, and ordered `conditions`. Each condition has a one-based index, file, type, and SHA-256 digest.
- Use dimensions divisible by 32, 24 fps, and `17k + 5` frames. In each length group (up to 56 frames and over 56 frames), include at least two single-reference and six multi-reference cases.
- Audio references require a visual input and matching prompt tags such as `<Audio 1>`.

Number files in input order under each case's `conditions/` directory. Prompt tags count each media type separately.

| Case | File | Prompt tag | Role |
| :--- | :--- | :--- | :--- |
| 8448 | `01.mp4` | `<Video 1>` | Grayscale source for motion, timing, and camera position |
| 8448 | `02.jpg` | `<Picture 1>` | Color and surface detail in the upper left |
| 8448 | `03.jpg` | `<Picture 2>` | Color and surface detail at center right |
| 8448 | `04.jpg` | `<Picture 3>` | Color and surface detail in the lower right |
| 5705 | `01.png` | `<Picture 1>` | Subject identity |
| 5705 | `02.mp4` | `<Video 1>` | Luminance, framing, and motion |
| 5705 | `03.mp4` | `<Video 2>` | Opening frame and palette, with later frames masked |

</details>

Choose an empty `run.output` for a new run. To check the files and batch plan on CPU, set `run.check_data` to
`true`, run the training command in step 3, then set it back to `false`.

### 2. Prepare the base weights

Training uses three sets of frozen weights.

- `models.base` · [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main) backbone and autoencoders
- `models.pika` · [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/main/ref2va) adapter for six-step denoising
- `models.vlm` · [Qwen3-VL 32B NVFP4 AWQ](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) text encoder (we use NVFP4 to save GPU memory)

Each GPU holds a copy of the VLM. For the same 50 language layers, embeddings, and vision tower, estimated
weight memory per GPU is **BF16 48.0 GiB → FP8 25.3 GiB → NVFP4 14.6 GiB**. This includes quantization
scales and excludes activations and temporary buffers.

```bash
python scripts/download_training_weights.py --config train/config/train_ref2va.yaml
```

The [downloader](../scripts/download_training_weights.py) reuses existing files. A fresh setup needs about
96 GB. Add `--dry-run` to check which files are missing.

### 3. Start training

```bash
python train/train.py --config train/config/train_ref2va.yaml
```

The [trainer](train.py) launches one worker per GPU and records losses, sample IDs, and pruning counts in
`steps.jsonl` under `run.output`.

## Checkpoints and resume

By default, the trainer saves a numbered LoRA every 200 updates in `outputs/train/minimax_h3_ref2va/`.
It also saves `state.pt` at each checkpoint and hourly between checkpoints. Keep the run directory together so the
[trainer](checkpoint.py) can restore the matching adapter and optimizer state.

To stop after the current update, create an empty `SAVE_AND_STOP` file in `run.output`. To resume, remove that file,
set `run.resume` to `true`, keep `run.init_lora` set to `null`, and repeat the training command with the same data,
training budget, and GPU count.

## Inference

To try the [released CodecOPSD weights](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) on the
[Frisbee example](../assets/examples/minimax_h3_ref2va/dog_frisbee/example.json), run the command below.
It uses `models/codecopsd_minimax_h3_ref2va_v1.5.safetensors` and downloads missing files on first use.

```bash
python inference/generate.py minimax_h3_ref2va --example dog_frisbee
```

To run the same example with your own 3,000-step checkpoint, pass its path with `--lora`.

```bash
python inference/generate.py minimax_h3_ref2va --example dog_frisbee \
  --lora outputs/train/minimax_h3_ref2va/lora_003000.safetensors \
  --out outputs/train/minimax_h3_ref2va/dog_frisbee.mp4
```

If you changed the model paths, pass `models.base` as `--model` and `models.pika` as `--sampler-weights`.
