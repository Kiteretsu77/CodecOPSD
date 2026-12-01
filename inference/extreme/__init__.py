"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The extreme path: MiniMax-H3 Ref2VA with the CodecOPSD LoRA on a 12 to 48 GB GPU (edge and consumer GPUs). It shares
only codec pruning and the CodecOPSD LoRA with the standard path (`src/codecopsd/`, `inference/cli/minimax_h3_ref2va.py`,
`python app.py ref2va`); everything else that differs lives here, and the standard path never imports this package.

    python inference/generate.py minimax_h3_ref2va_extreme       # the command line (inference/cli/minimax_h3_ref2va_extreme.py)
    python app.py ref2va_extreme                                 # the demo page (hooks: demo.py)

    dits.py               the transformers (`--dit pih3 | pika | flash`), their downloads, the pipeline around each
    pipeline.py           ExtremeRef2VAPipeline: the standard Ref2VA pipeline plus this path's samplers, audio and
                          per-request block streaming
    samplers.py           pi-H3 4-step, Pika H3 Flex, HyperFlow H3 Flash; the soundtrack's schedules
    plans.py              the GPU memory plans, the start of a run (`setup`) and the placement (`place`)
    auto_stream.py        how many transformer blocks each request streams, from its token count
    offload.py            the pinned offload with resident blocks (a copy of codecopsd.offload with that addition)
    sage2.py              SageAttention2 in the transformer blocks
    taeh3.py, sol_vae.py  the VAE parts: TAEH3 encodes the references, the Sol-H3-VAE decoder decodes
    demo.py               what the extreme page adds to the shared demo (inference/demo/)
    build_pika_merged.py  the merged Pika H3 Flex INT8 file, built once (`--dit pika --pika merged`)
    example_times/        the extreme page's example times measured on a consumer GPU (RTX 5090)
    models/               the full INT8 DiT, its fused kernels and HyperFlow H3 Flash (vendored, Apache-2.0)
"""
