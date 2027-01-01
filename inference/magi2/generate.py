"""MAGI-2 reference-to-video generation on one 8-GPU node. Original runs used 8 H100 GPUs."""

import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLUGIN = "codecopsd_magi2"
ROOT = Path(__file__).resolve().parent
VIDEO_DROP = 0.70


def reference(path):
    """One slot per file, in prompt order. A video contributes its visual track."""
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return {"image_path": str(path)}
    if suffix in {".mp4", ".mov", ".mkv", ".webm"}:
        return {"video_path": str(path)}
    raise argparse.ArgumentTypeError(f"unsupported image or video reference: {path}")


def square_images(groups, run):
    """Match the 1024-square evaluation inputs for both SGLang and the mask worker."""
    from PIL import Image, ImageOps

    prepared = []
    for i, group in enumerate(groups):
        if "image_path" not in group:
            prepared.append(group)
            continue
        dest = run / f"ref_{i}.png"
        with Image.open(group["image_path"]) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            ImageOps.pad(rgb, (1024, 1024), method=Image.Resampling.LANCZOS, color="black").save(dest)
        prepared.append({"image_path": str(dest)})
    return prepared


def prepare_masks(groups, python, run, video_drop=VIDEO_DROP):
    """Resize with the runtime. The separate CodecOPSD interpreter only sees RGB arrays."""
    import numpy as np
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_media,
    )

    # The VLM reads input order. The DiT packs images first, then videos.
    ordered = [(kind, group[kind + "_path"]) for kind in ("image", "video")
               for group in groups if kind + "_path" in group]
    # Import the codec once per request, even with many references. Only the tiny masks go to disk.
    command = [python, "-I", str(ROOT / "mask.py"), str(run), str(video_drop), *(kind for kind, _ in ordered)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with subprocess.Popen(command, stdin=subprocess.PIPE, env=env) as worker, ThreadPoolExecutor(max_workers=2) as pool:
        with worker.stdin as stream:
            pending = {}
            for i, (_, path) in enumerate(ordered):
                # Bound decoded pixels in memory and preserve the original per-kind order.
                for j in range(i, min(i + 2, len(ordered))):
                    if j not in pending:
                        kind, src = ordered[j]
                        pending[j] = pool.submit(getattr(base_media, f"prepare_reference_{kind}"), src)
                pixels = np.ascontiguousarray(pending.pop(i).result())
                if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
                    raise ValueError(f"expected uint8 RGB frames for {path}")
                stream.write(struct.pack("!3I", *pixels.shape[:3]))
                stream.write(memoryview(pixels).cast("B"))
                del pixels
        if worker.wait():
            raise subprocess.CalledProcessError(worker.returncode, command)


def publish_masks(groups, python, run, video_drop):
    """Readers only see the completion marker after the codec has closed every mask."""
    t0 = time.monotonic()
    try:
        prepare_masks(groups, python, run, video_drop)
        (run / "masks.ready").touch()
    except BaseException:
        (run / "masks.failed").touch()
        raise
    print(f"[codec] prepared {len(groups)} masks in {time.monotonic()-t0:.3f} s (overlapped)", flush=True)


def delivered_frames(frames, fps=25):
    """At 25 fps MAGI-2 adds one copy of the last decoded frame to the output."""
    if fps == 12.5:
        if frames < 1 or frames % 4 != 1:
            raise ValueError("use 4n+1 frames at 12.5 fps")
        return frames
    if frames < 1 or frames % 4 not in (1, 2):
        raise ValueError("use 4n+1 decoded frames or 4n+2 delivered frames at 25 fps")
    return frames + (frames % 4 == 1)


def command(args, groups, prompt, out):
    # SGLang's shared --fps accepts integers. MAGI-2 uses target.fps for half rate.
    rate = ["--target", json.dumps({"fps": 12.5})] if args.fps == 12.5 else ["--fps", "25"]
    entry = [str(ROOT / "eval_size.py")] if (args.width, args.height) == (864, 480) else ["-m", "sglang.cli.main"]
    return [
        sys.executable, "-I", *entry, "generate", "--model-path", str(args.model),
        "--num-gpus", "8", "--ulysses-degree", "8", "--tp-size", "1", "--attention-backend", "fa",
        "--use-fsdp-inference", "false", "--warmup-mode", "off", "--disable-conditioning-cache",
        "--quality", "high", "--enable-cache-dit", "false", "--guidance-scale", "1",
        "--component-residency", "dit=resident", "text_encoder=layerwise-offload", "vae=component-offload",
        "turbo_vae=component-offload", "audio_vae=component-offload",
        "--width", str(args.width), "--height", str(args.height), "--num-frames", str(delivered_frames(args.frames, args.fps)),
        *rate, "--num-inference-steps", str(args.steps), "--seed", str(args.seed),
        "--reference-groups", json.dumps(groups), "--prompt", prompt, "--save-output", "--output-file-path", str(out),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python inference/magi2/generate.py", description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="assembled local MAGI-2 GPTQ INT4 V1 directory")
    parser.add_argument("--mode", choices=("baseline", "compress"), default="baseline")
    parser.add_argument("--lora", type=Path, help="local CodecOPSD MAGI-2 .safetensors adapter for compress mode")
    parser.add_argument("--dmd2", type=Path, help="optional revised DMD2 v3 g0042 .safetensors for either mode")
    codec_python = ROOT / ".venv" / "codec" / "bin" / "python"
    parser.add_argument("--codec-python", type=Path, default=codec_python, help="Python in the isolated MAGI-2 codec venv")
    parser.add_argument("--video-drop", type=float,
                        help="minimum video token drop fraction in compress mode (default 0.70)")
    parser.add_argument("--square-images", action="store_true",
                        help="pad images to 1024 × 1024 before encoding and masking, as in the ten-case evaluation")
    parser.add_argument("--profile-references", action="store_true", help="trace reference dispatch and VAE timing")
    text = parser.add_mutually_exclusive_group(required=True)
    text.add_argument("--prompt")
    text.add_argument("--prompt-file", type=Path)
    parser.add_argument("--reference", action="append", type=lambda value: reference(Path(value)), required=True,
                        help="repeat once per image or silent video in ref_1, ref_2, ... order")
    parser.add_argument("--width", type=int, default=896, help="output width (default 896)")
    parser.add_argument("--height", type=int, default=512, help="output height (default 512)")
    parser.add_argument("--frames", type=int, default=121, help="4n+1 decoded frames (default 121). Only 25 fps adds a tail frame.")
    parser.add_argument("--fps", type=float, choices=(25, 12.5), default=25)
    parser.add_argument("--steps", type=int, help="Euler steps (default 16, or 6 with --dmd2)")
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without checking weights or loading a model")
    args = parser.parse_args(argv)
    student = args.mode == "compress"
    adapters = student or bool(args.dmd2)
    if args.steps is None:
        args.steps = 6 if args.dmd2 else 16
    if args.video_drop is not None and (not student or not 0 < args.video_drop < 1):
        parser.error("--video-drop must be between 0 and 1 and only applies to compress mode")
    if args.video_drop is None:
        args.video_drop = VIDEO_DROP
    if student != bool(args.lora):
        parser.error("supply --lora only and always in compress mode")
    if student and args.lora.suffix != ".safetensors":
        parser.error("expected a .safetensors adapter, not a training checkpoint")
    if args.dmd2 and args.dmd2.suffix != ".safetensors":
        parser.error("expected a .safetensors DMD2 adapter")
    try:
        frames = delivered_frames(args.frames, args.fps)
    except ValueError as error:
        parser.error(str(error))
    if min(args.width, args.height, args.steps) <= 0:
        parser.error("width, height and steps must be positive")
    if args.out.suffix.lower() != ".mp4":
        parser.error("--out must be an MP4 file")
    if args.prompt_file and not args.prompt_file.is_file():
        parser.error(f"missing prompt file: {args.prompt_file}")
    prompt = (args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt).strip()
    if not prompt:
        parser.error("empty prompt")
    print(f"MAGI-2 GPTQ INT4 · {args.mode} · 8 GPUs · {args.width} × {args.height} · {args.fps:g} fps · "
          f"{frames - int(args.fps == 25)} decoded / {frames} delivered · {args.steps} steps", flush=True)
    if args.dry_run:
        print(f"DMD2 {args.dmd2 or 'off'} · CodecOPSD {args.lora or 'off'}")
        if args.square_images:
            print("Reference images will be padded to 1024 × 1024 in a temporary directory")
        if student:
            print(f"Concurrent codec · minimum video drop {args.video_drop:.1%}")
        print(shlex.join(command(args, args.reference, prompt, args.out)))
        return

    inputs = [Path(value) for group in args.reference for value in group.values()]
    if student:
        inputs.append(args.lora)
    if args.dmd2:
        inputs.append(args.dmd2)
    for path in inputs:
        if not path.is_file():
            parser.error(f"missing local input: {path}")
    for component in ("base", "text_encoder", "vae", "ear_vae", "turbo_vae"):
        if not (args.model / component).is_dir():
            parser.error(f"missing model component: {args.model / component}")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SGLANG_MAGI2_BASE_TIER": "gptq_int4", "SGLANG_MAGI2_QWEN_TP": "1"}
    for key in ("RUN", "LORA", "DMD2", "PROFILE"):
        env.pop("CODECOPSD_MAGI2_" + key, None)
    # Publish the file only after all workers confirm the intended adapter hooks ran.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        run = Path(tmp).resolve()
        groups = square_images(args.reference, run) if args.square_images else args.reference
        if adapters or args.profile_references:
            from importlib.metadata import entry_points

            if not entry_points(group="sglang.multimodal_gen.plugins", name=PLUGIN):
                parser.error("install the isolated MAGI-2 plugin (docs/magi2.md)")
            env["SGLANG_PLUGINS"] = PLUGIN
        if args.profile_references:
            env["CODECOPSD_MAGI2_PROFILE"] = str(run)
        if adapters:
            env["CODECOPSD_MAGI2_RUN"] = str(run)
        if args.dmd2:
            env["CODECOPSD_MAGI2_DMD2"] = str(args.dmd2.resolve())
        if student:
            if not args.codec_python.is_file():
                parser.error("compress mode needs the isolated MAGI-2 codec venv (docs/magi2.md)")
            if args.codec_python.absolute().parent == Path(sys.executable).absolute().parent:
                parser.error("use separate MAGI-2 runtime and codec environments")
            env["CODECOPSD_MAGI2_LORA"] = str(args.lora.resolve())
        output = run / "video.mp4"
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as pool:
            if student:
                job = pool.submit(publish_masks, groups, args.codec_python, run, args.video_drop)
            try:
                subprocess.run(command(args, groups, prompt, output), env=env, check=True)
            finally:
                if student:
                    job.result()
        if args.profile_references and not (run / "reference_profiled").is_file():
            raise RuntimeError("reference profiling hook did not run")
        if adapters and any(not (run / f"v01_applied_{rank}").is_file() for rank in range(8)):
            raise RuntimeError("Missing v0.1 adapter confirmation from one or more workers. Check the installed plugin.")
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError("SGLang did not produce the requested video")
        os.link(output, args.out)
    print(f"Saved {args.out} · {time.monotonic()-started:.3f} s including startup")


if __name__ == "__main__":
    main()
