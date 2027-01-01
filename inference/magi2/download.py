"""Fetch the pinned MAGI-2 GPTQ INT4 V1 components and CodecOPSD adapter."""

import argparse
import hashlib
import os
import time
from pathlib import Path


def files(root, only):
    for line in Path(__file__).with_name("weights.lock").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            group, repo, revision, folder = line[1:-1].split()
            continue
        if group == only or (only is None and group in ("base", "lora")):
            digest, size, name = line.split()
            yield root / folder, repo, revision, name, int(size), digest


def download(folder, repo, revision, name):
    # Use HTTP Range requests, keep the Hub's local-dir metadata across restarts.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from httpx import TransportError

    for delay in (2, 4, 8, 16, None):
        try:
            hf_hub_download(repo, name, revision=revision, local_dir=folder)
            return
        except (TransportError, HfHubHTTPError, LocalEntryNotFoundError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if delay is None or (status and status < 500 and status not in (408, 429)):
                raise
            print(f"{name}: {type(exc).__name__}, retrying in {delay} s", flush=True)
            time.sleep(delay)


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f"Missing file or unexpected size: {path}. Move any incorrect file aside and retry.")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise SystemExit(f"SHA-256 mismatch: {path}. Move this file aside and retry.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("models/magi2"))
    parser.add_argument("--only", choices=("base", "lora", "dmd2"),
                        help="select one group (default: base and CodecOPSD LoRA)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list paths and sizes offline")
    mode.add_argument("--verify", action="store_true", help="check local SHA-256 hashes offline")
    args = parser.parse_args()
    plan = list(files(args.root.expanduser().resolve(), args.only))
    if not plan:
        parser.error("empty weight selection")
    count = f"{len(plan)} file" + ("s" if len(plan) != 1 else "")
    print(f"{count} · {sum(item[4] for item in plan) / 1e9:.2f} GB total", flush=True)
    for i, (folder, repo, revision, name, size, digest) in enumerate(plan, 1):
        path = folder / name
        print(f"[{i}/{len(plan)}] {size:,} bytes  {path}", flush=True)
        if args.dry_run:
            continue
        if not args.verify and not os.path.lexists(path):
            download(folder, repo, revision, name)
        verify(path, size, digest)
    if not args.dry_run:
        print(f"Verified {count} (SHA-256).")


if __name__ == "__main__":
    main()
