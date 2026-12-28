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
  - reference-to-video
  - distillation
---

# CodecOPSD-H3-Ref2VA V1.5

## Release

- **2026-12-28** · The [MiniMax-H3 Ref2VA V1.5 weights](#weights) are available under the [MiniMax H3 Community License](#license). We trained the LoRA jointly on audio and video with Pika H3 Flex using a broader mix of anime, live-action footage, and gameplay.
- **2026-12-28** · We released the [Ref2VA V1.5 training code](https://github.com/Kiteretsu77/CodecOPSD/tree/main/train) under the [Apache License 2.0](https://github.com/Kiteretsu77/CodecOPSD/blob/main/LICENSE). The training dataset release date is TBD.

## Weights

| Version | Weights | Training |
| :--- | :--- | :--- |
| V1.0 | `codecopsd_minimax_h3_ref2va.safetensors` | Original release |
| V1.5 | `codecopsd_minimax_h3_ref2va_v1.5.safetensors` | 3,000 updates with Pika H3 Flex |

## Run it

Use the release version of the inference code. Pass the exact adapter path to the CLI.

```bash
python inference/generate.py minimax_h3_ref2va --model models/MiniMax-H3-Ref2VA \
  --lora /path/to/codecopsd_minimax_h3_ref2va_v1.5.safetensors --sampler pika \
  --prompt-file /path/to/prompt.txt --reference /path/to/reference.jpg \
  --out output.mp4
```

## License

The adapter is a derivative of MiniMax H3. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
