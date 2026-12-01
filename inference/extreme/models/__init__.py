"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The transformers of the extreme path, each with the CodecOPSD condition LoRA on the reference rows:

    int8_dit.py        the full MiniMax-H3 Ref2VA DiT read from Comfy-Org's pruned INT8 ConvRot file, with pi-H3 or
                       Pika H3 Flex (`--dit pih3`, `--dit pika`)
    fused_block.py     fused Triton kernels for the small operations of its blocks (`--fused`, on by default)
    flash.py           HyperFlow H3 Flash (`--dit flash`) and the INT8 GEMM kernel choice of every INT8 layer here
    int8.py            the INT8 W8A8 linears (Hadamard-rotated input) and their Triton / cuBLAS kernels, used by every
                       DiT here; HyperFlow's code, unchanged (Apache-2.0, hyperflow_flash/LICENSE)
    hyperflow_flash/   HyperFlow H3 Flash's transformer, vendored (Apache-2.0, its LICENSE)
"""
