"""Prepare the frozen weights required by a Ref2VA training YAML.

    python scripts/download_training_weights.py --config train/config/train_ref2va.yaml
"""

import argparse
import hashlib
import json
import os
import ssl
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from huggingface_hub import constants, hf_hub_download, hf_hub_url, try_to_load_from_cache

from codecopsd.download import LORA_REPOS, REF2VA_V1, REPOS, lora_path, model_dir

from train.config import ANYFLOW, PIKA, active_teachers, load_config, run_settings
from train.dataloader import file_sha256

WEIGHTS = json.loads((ROOT / "train/config/weights.json").read_text())
H3 = "MiniMax-H3-Ref2VA"
NORM = "model.language_model.norm.weight"


def present(path, size=None):
    """Never refresh a local file or write through a dangling symlink."""
    if not os.path.lexists(path):
        return False
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Unexpected file or size at {path}. Preserved it. Check the path in the YAML.")
    return True


def prepare_file(dst, repo, revision, name, size, sources, dry_run, sha256=None):
    if present(dst, size):
        return "present"
    source = next((p for p in sources if p.is_file() and p.stat().st_size == size), None)
    if source is None:
        cached = try_to_load_from_cache(repo, name, revision=revision)
        if isinstance(cached, str) and present(Path(cached), size):
            source = Path(cached)
    if source is not None:
        print(f"Reuse {source} -> {dst}")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(source.absolute())
        return "linked"

    print(f"Download {name} ({size:,} bytes) -> {dst}", flush=True)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Stage beside the destination. A concurrent writer can win but cannot be overwritten.
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            file = Path(hf_hub_download(repo, name, revision=revision, local_dir=tmp, token=False))
            if not present(file, size) or (sha256 and file_sha256(file) != sha256):
                raise ValueError(f"Invalid download from {repo} for {name}")
            os.link(file, dst)
    return "downloaded"


def prepare_norm(base, compact, dry_run, *, shared=None):
    """Keep an FP8 inference install usable without creating a partial BF16 text_encoder/."""
    from safetensors.torch import save_file
    import torch

    spec = WEIGHTS["norm"]
    shard = base / spec["file"]
    target = compact / "norm.safetensors"
    if present(target):
        from safetensors import safe_open

        with safe_open(str(target), framework="pt", device="cpu") as fh:
            weight = fh.get_tensor(NORM)
        raw = weight.contiguous().view(torch.uint8).numpy().tobytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected H3 final norm in {target}. Preserved existing weights.")
        return "present"
    index = base / "text_encoder/model.safetensors.index.json"
    if index.is_file() and shard.is_file() and json.loads(index.read_text())["weight_map"].get(NORM) == shard.name:
        with shard.open("rb") as stream:
            stream.seek(spec["start"])
            digest = hashlib.sha256(stream.read(spec["size"])).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"Unexpected H3 final norm in {shard}. Preserved existing weights.")
        return "present"

    repo, revision, _ = REPOS[H3]
    start, length = spec["start"], spec["size"]
    default_norm = model_dir(WEIGHTS["vlm"]["file"]).with_suffix("") / target.name
    candidates = [shard, (shared or model_dir(H3)) / spec["file"],
                  model_dir("MiniMax-H3-Image") / spec["file"], default_norm]
    cached = try_to_load_from_cache(repo, spec["file"], revision=revision)
    if isinstance(cached, str):
        candidates.append(Path(cached))
    local = next((p for p in candidates if p.is_file()), None)
    action = "extracted" if local else "downloaded"
    print(f"H3 final norm ({length} bytes, {action}) -> {target}", flush=True)
    if dry_run:
        return action
    if local == default_norm:
        from safetensors import safe_open

        with safe_open(str(local), framework="pt", device="cpu") as fh:
            raw = fh.get_tensor(NORM).contiguous().view(torch.uint8).numpy().tobytes()
    elif local:
        with local.open("rb") as stream:
            stream.seek(start)
            raw = stream.read(length)
    else:
        if constants.HF_HUB_OFFLINE:
            raise FileNotFoundError("The H3 final norm is missing and HF_HUB_OFFLINE is enabled")
        import certifi

        url = hf_hub_url(repo, spec["file"], revision=revision)
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(request, timeout=90, context=context) as stream:
            raw = stream.read(length + 1)
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Could not verify the H3 final norm. Check the local shard or HTTP range support.")
    compact.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=compact) as tmp:
        file = Path(tmp) / target.name
        save_file({NORM: torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)}, file)
        os.link(file, target)
    return action


def prepare(cfg, dry_run=False):
    args = run_settings(cfg)
    teachers = active_teachers(cfg["codecopsd"]["sampler"])
    if not args.model or not args.vlm_file:
        raise ValueError("Set models.base and models.vlm in the training YAML")
    repo, revision, _ = REPOS[H3]
    if revision != WEIGHTS["base"]["revision"] or REPOS["Pika-H3-Flex"][:2] != (
        WEIGHTS["pika"]["repo"], WEIGHTS["pika"]["revision"]
    ):
        raise ValueError("The training weight manifest and inference revisions differ")
    # Resolve the old inference layout before creating anything under models/.
    shared = model_dir(H3)
    pika = model_dir("Pika-H3-Flex")
    stats = Counter()
    compact = args.vlm_file.with_suffix("")
    for name, size in WEIGHTS["base"]["files"].items():
        dst = args.model / name
        sources = [shared / name]
        if name == "text_encoder/config.json" and not dst.is_file():
            dst = compact / "config.json"
            sources.append(model_dir(WEIGHTS["vlm"]["file"]).with_suffix("") / "config.json")
        stats[prepare_file(dst, repo, revision, name, size, sources, dry_run)] += 1
    stats[prepare_norm(args.model, compact, dry_run, shared=shared)] += 1
    required = {"vlm": args.vlm_file}
    if PIKA in teachers:
        required["pika"] = args.pika
    if ANYFLOW in teachers:
        required["anyflow"] = args.anyflow
    for key, dst in required.items():
        if not dst:
            raise ValueError(f"Set models.{key} in the training YAML")
        spec = WEIGHTS[key]
        source = pika / spec["file"] if key == "pika" else model_dir(spec["file"])
        stats[prepare_file(dst, spec["repo"], spec["revision"], spec["file"], spec["size"],
                           [source], dry_run, spec["sha256"])] += 1
    if args.init_lora:
        source = lora_path("minimax_h3_ref2va", filename=REF2VA_V1)
        repo, revision = LORA_REPOS[source.name]
        stats[prepare_file(args.init_lora, repo, revision, source.name, WEIGHTS["init_lora"]["size"],
                           [source], dry_run, WEIGHTS["init_lora"]["sha256"])] += 1
    print("Plan" if dry_run else "Ready", dict(stats))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="The same YAML used by train.py")
    parser.add_argument("--dry-run", action="store_true", help="Inspect local files without network access or writes")
    args = parser.parse_args()
    prepare(load_config(args.config), args.dry_run)


if __name__ == "__main__":
    main()
