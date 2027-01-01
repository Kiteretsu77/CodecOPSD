"""Enable the extra 864 × 480 evaluation size only in this SGLang process and its workers."""

import runpy


def enable_eval_size():
    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams

    # The pinned runtime validates widths and heights against its preset tuple.
    # Both evaluation dimensions are multiples of the VAE stride of 16.
    size = (864, 480)
    if size not in Magi2BaseSamplingParams.resolutions:
        Magi2BaseSamplingParams.resolutions += (size,)


if __name__ in ("__main__", "__mp_main__"):
    enable_eval_size()
if __name__ == "__main__":
    runpy.run_module("sglang.cli.main", run_name="__main__")
