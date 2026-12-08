"""ComfyUI-CodecOPSD: CodecOPSD codec pruning for ComfyUI's native MiniMax-H3 Ref2VA.

Two nodes (nodes.py): "MiniMax H3 Reference to Video with CodecOPSD" and "CodecOPSD LoRA", plus "Save Video (fast)"
(save_video.py), the same MP4 as ComfyUI's Save Video, written faster. For ComfyUI's native MiniMax-H3-Image, two more
nodes (image_nodes.py): "MiniMax H3 Image Conditioning with CodecOPSD" and "CodecOPSD Image LoRA". Ready graphs:
example_workflows/. Dependencies: requirements.txt (the codec reader codecopsd-codec, imageio-ffmpeg); the CodecOPSD
code the nodes run is bundled in codecopsd_lib/. Linux and Windows: on macOS the nodes are registered, and a Run
with codec pruning on stops with a clear message.
"""

import logging
import sys
from pathlib import Path

try:
    from .nodes import comfy_entrypoint
    from . import codecopsd_glue as _glue
except ImportError as e:  # a package of requirements.txt is missing (e.g. imageio-ffmpeg, pyyaml)
    if e.name and e.name.split(".")[0] in ("imageio_ffmpeg", "yaml", "huggingface_hub", "safetensors"):
        _req = Path(__file__).resolve().parent / "requirements.txt"
        logging.error(f"[CodecOPSD] missing package {e.name}: run `{sys.executable} -m pip install -r {_req}`")
    raise

_problem = _glue.reader_problem()
if _problem:
    logging.warning(f"[CodecOPSD] {_problem}. The nodes are registered; a Run with codec pruning on stops with this "
                    "message.")
else:
    logging.info(f"[CodecOPSD] codec pruning ready (code: {_glue.CODE_SOURCE})")

WEB_DIRECTORY = "./web"  # web/codecopsd.js: red title bars on the CodecOPSD nodes

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
