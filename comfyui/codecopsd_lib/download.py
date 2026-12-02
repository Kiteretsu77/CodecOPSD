"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The load counter of the CodecOPSD LoRAs, from src/codecopsd/download.py of the CodecOPSD repo (`LORA_REPOS`,
`count_lora_load`). The nodes download nothing: the LoRA file is placed in ComfyUI's models/loras/ by the user.
"""

from pathlib import Path

# The CodecOPSD LoRAs: their file name -> (Hugging Face repo, pinned revision). Each repo also holds a small
# config.json (counted downloads, `count_lora_load`).
LORA_REPOS = {
    "codecopsd_minimax_h3_ref2va.safetensors": ("HikariDawn/CodecOPSD-H3-Ref2VA", "d93fbaa59fc918a99f6a714a50d65ec1555a08ec"),
    "codecopsd_minimax_h3_image.safetensors": ("HikariDawn/CodecOPSD-H3-Image", "4cb7e0fbc5532ba209a0a5826b297955f8e78136"),
}
# A renamed copy of our Ref2VA LoRA is still ours: its safetensors metadata names codec pruning ("gazer": "codec").
REF2VA_REPO = LORA_REPOS["codecopsd_minimax_h3_ref2va.safetensors"][0]


def count_lora_load(path, metadata=None):
    """Count one load of a CodecOPSD LoRA in its repo's Hugging Face download statistics: one request for the repo's
    config.json, which the Hub counts (a cached copy still sends a HEAD request). The repo is found by the file name
    (`LORA_REPOS`), or, for a renamed file, by its metadata (`metadata["gazer"] == "codec"`: the Ref2VA LoRA, the only
    one these nodes load). Other LoRA files are not ours and are not counted. Failures (offline, no access,
    `HF_HUB_OFFLINE=1`) are ignored."""
    entry = LORA_REPOS.get(Path(path).name)
    repo = entry[0] if entry is not None else (REF2VA_REPO if (metadata or {}).get("gazer") == "codec" else None)
    if repo is None:
        return
    try:
        from huggingface_hub import constants, hf_hub_download

        if constants.HF_HUB_OFFLINE:  # a cached config.json would come back without any request: nothing counted
            print(f"[download] not counted: one load of {repo} (HF_HUB_OFFLINE=1)", flush=True)
            return
        hf_hub_download(repo, "config.json")
        print(f"[download] counted: one load of {repo} (config.json request)", flush=True)
    except Exception as e:
        print(f"[download] not counted: one load of {repo} ({type(e).__name__})", flush=True)
