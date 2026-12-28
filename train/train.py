"""Train the V1.5 Ref2VA student with four or eight GPUs."""

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    __package__ = "train"

from .config import (
    ANYFLOW, PIKA, STEPS, active_teachers, load_config, run_settings, teacher_for_update, video_drop_floor, world_size,
)
from .dataloader import Samples, check_files, load_references, read_inputs


def launch(config, world):
    """Start a single-node torchrun group once, or validate the current worker."""
    if any(name in os.environ for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")):
        if (os.environ.get("WORLD_SIZE") != str(world) or os.environ.get("LOCAL_WORLD_SIZE") != str(world)
                or "RANK" not in os.environ or "LOCAL_RANK" not in os.environ):
            raise RuntimeError(f"Expected one node with {world} local workers. Check distributed.gpus")
        return
    import torch

    available = torch.cuda.device_count()
    if available < world:
        raise RuntimeError(f"distributed.gpus requests {world} GPUs, but only {available} are visible")
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}",
        str(Path(__file__).resolve()), "--config", str(config.resolve()),
    ])


def check_paths(args, teachers):
    """Report missing local inputs before creating workers or loading the DiT."""
    required = {"models.vlm": args.vlm_file}
    if PIKA in teachers:
        required["models.pika"] = args.pika
    if ANYFLOW in teachers:
        required["models.anyflow"] = args.anyflow
    if args.resume:
        required["run.resume"] = args.out / "state.pt"
    if args.init_lora:
        required["run.init_lora"] = args.init_lora
    if not args.model or not args.model.is_dir():
        raise FileNotFoundError(f"Set models.base to the MiniMax-H3 directory, got {args.model}")
    for key, path in required.items():
        if not path or not path.is_file():
            raise FileNotFoundError(f"Missing file for {key} in the training YAML: {path}")
    for name in ("samples", "revisions", "validation"):
        path = getattr(args, name)
        if path is not None and not path.exists():
            raise FileNotFoundError(f"Missing data.{name}: {path}")
    try:
        from codecopsd_codec import read
    except ImportError as exc:
        raise ImportError("Training requires the codecopsd-codec reader listed in pyproject.toml") from exc
    if not callable(read):
        raise ImportError("The installed codecopsd-codec reader is incompatible")


def distribute(model, cfg, device):
    """Shard the DiT by block or synchronize full replicas with DDP."""
    from torch.distributed.fsdp import fully_shard
    from torch.nn.parallel import DistributedDataParallel

    distributed = cfg.get("distributed", {})
    if not distributed.get("fsdp", True):
        return DistributedDataParallel(model.to(device), device_ids=[device.index], broadcast_buffers=False)
    for block in model.transformer_blocks:
        fully_shard(block, reshard_after_forward=distributed.get("reshard_after_forward", True))
    fully_shard(model)
    return model


def lr_for(cfg, step):
    opt = cfg["optimizer"]
    peak, warm = opt["lr"], opt["warmup"]
    if step <= warm:
        return peak * (0.15 + 0.85 * step / warm)
    return max(opt["floor"], peak / math.sqrt(1.0 + (step - warm) / opt["decay_steps"]))


def check_devices(accelerator, expected_world=4):
    """One finite CUDA calculation on each assigned GPU, before loading any weights."""
    import torch
    import torch.distributed as dist

    rank, device = accelerator.process_index, accelerator.device
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 0))
    if device.type != "cuda" or accelerator.num_processes != expected_world or local_world != expected_world:
        raise RuntimeError(f"Expected {expected_world} local CUDA workers. Check distributed.gpus")
    x = torch.arange(32, device=device, dtype=torch.float32)
    value = (x @ x).item()
    del x
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    props = torch.cuda.get_device_properties(device)
    receipt = dict(
        rank=rank,
        job=os.getenv("SLURM_JOB_ID", "local"),
        host=socket.gethostname(),
        attempt=os.getenv("SLURM_RESTART_COUNT", "0"),
        device=str(device),
        uuid=str(getattr(props, "uuid", device)),
        gpu=props.name,
        result=value,
    )
    receipts = [None] * expected_world
    dist.all_gather_object(receipts, receipt)
    ok = (
        len({r["host"] for r in receipts}) == 1
        and len({r["uuid"] for r in receipts}) == expected_world
        and all(r["result"] == 10416 for r in receipts)
    )
    accelerator.print("GPU check", "PASS" if ok else "FAIL", receipts, flush=True)
    if not ok:
        raise RuntimeError(f"{expected_world} distinct GPUs did not pass the startup check")


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(record, allow_nan=False), file=stream)


def identity(item):
    return item


def train(args, cfg, rows, held, plan):
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict
    from torch.utils.data import DataLoader

    from . import checkpoint
    from .architecture import memory
    from .architecture.denoise import distillation_loss, rollout
    from .architecture.model import encode_conditions, load_encoders, load_transformer
    from .architecture.vae import save_preview

    accumulation = cfg["batch"]["gradient_accumulation"]
    world = world_size(cfg)
    accelerator = Accelerator(gradient_accumulation_steps=accumulation, mixed_precision="no")
    check_devices(accelerator, world)
    rank, device = accelerator.process_index, accelerator.device
    codec, opt = cfg["codecopsd"], cfg["optimizer"]
    policy = codec["video_drop"]
    sampler = codec["sampler"]
    meta, state, adapter = checkpoint.start_run(args, cfg)
    start = state["step"] if state else 0
    stop = min(cfg["updates"], start + args.max_updates) if args.max_updates else cfg["updates"]
    if start == stop:
        accelerator.print("The requested run is complete.")
        return

    # Finish the empty-directory check on all ranks before rank zero writes the launch record.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        check_files(rows + held)
        args.out.mkdir(parents=True, exist_ok=True)
        append(args.out / "launch.jsonl", dict(meta=meta, config=cfg, start=start, stop=stop, world=world))
    accelerator.wait_for_everyone()

    model, teacher_switch, adapter_info = load_transformer(args, sampler)
    teachers = teacher_switch.teachers
    accelerator.print(adapter_info)
    checkpoint.initialize(model, cfg["lora"], adapter, meta, start)
    del adapter
    model.table_adaln()
    if cfg["memory"].get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()
    memory.configure(model, cfg["memory"])
    base_model = model
    model = distribute(base_model, cfg, device)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != 600:
        raise RuntimeError("Only the two factors of each of the 300 projections should train")
    optimizer = torch.optim.AdamW(
        params, lr=opt["lr"], betas=opt["betas"], eps=opt["eps"], weight_decay=opt["weight_decay"]
    )
    if state:
        set_optimizer_state_dict(base_model, optimizer, state["optimizer"], options=checkpoint.FULL)
        if len(optimizer.state) != len(params):
            raise ValueError("Incomplete optimizer state")
        del state
    # The model and sample order are managed explicitly. Accelerate wraps only the optimizer.
    raw_optimizer = optimizer
    optimizer = accelerator.prepare(raw_optimizer)
    pipe, audio_vae, audio_rate = load_encoders(args, codec, device)
    encode_options = dict(audio_vae=audio_vae, vlm_picture_scale=codec.get("vlm_picture_scale"))
    loader = DataLoader(
        Samples(rows, plan[:stop], rank, start, world, audio_rate),
        batch_size=None,
        collate_fn=identity,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    items = iter(loader)
    accelerator.print(f"Starting {meta['init_kind']} at {start}, world={world}, seed={cfg['seed']}, teachers={teachers}")

    @torch.no_grad()
    def validate(step):
        model.eval()
        # All ranks participate. Report the four distinct probes once.
        held_rank = rank % len(held)
        raw = held[held_rank]
        refs = load_references(raw["references"], raw["frames"], audio_rate)
        sample = encode_conditions(pipe, raw, refs, device, policy, **encode_options)
        seed = 479113 + held_rank
        masks = [None] * world
        dist.all_gather_object(masks, sample["pruning"])
        for teacher in teachers:
            teacher_switch.select(teacher)
            terms = distillation_loss(
                model, sample, 0, torch.Generator(device).manual_seed(seed), device, codec["audio_loss_weight"],
                teacher=teacher,
            )
            values = accelerator.gather(torch.stack(terms)).reshape(world, 3)
            if not torch.isfinite(values).all():
                raise RuntimeError("Nonfinite held-out loss")
            values = values[:len(held)]
            if accelerator.is_main_process:
                loss, video, audio = values.mean(0).tolist()
                append(args.out / "validation.jsonl", dict(
                    step=step, teacher=teacher, k=0, loss=loss, video=video, audio=audio,
                    pruning={row["id"]: masks[i] for i, row in enumerate(held)},
                    by_id={row["id"]: v for row, v in zip(held, values.tolist(), strict=True)},
                ))
            if step in (0, 10, 50) or step % 200 == 0:
                frames, sound = rollout(model, sample, STEPS[teacher], torch.Generator(device).manual_seed(seed),
                                        device, teacher=teacher)
                accelerator.wait_for_everyone()
                if rank < len(held):
                    save_preview(args.out, step, held_rank, sample, pipe, args.model, device, frames, sound,
                                 teacher=teacher, steps=STEPS[teacher])
                torch.cuda.empty_cache()
            accelerator.wait_for_everyone()
        model.train()

    model.train()
    if held and not start:
        validate(0)
    latest_interval = cfg.get("save_latest_every_seconds", 0)
    last_checkpoint = time.monotonic()
    for update in range(start, stop):
        begin = time.monotonic()
        step = update + 1
        lr = lr_for(cfg, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        k, indices = plan[update]
        teacher = teacher_for_update(sampler, update)
        teacher_switch.select(teacher)
        details, losses = [], []
        for micro in range(accumulation):
            sid, raw, refs = next(items)
            if sid != indices[micro * world + rank]:
                raise RuntimeError("Batch order changed")
            sample = encode_conditions(pipe, raw, refs, device, policy, **encode_options)
            details.append(
                dict(
                    id=raw["id"],
                    index=sid,
                    height=raw["height"],
                    width=raw["width"],
                    frames=raw["frames"],
                    references=sample["pruning"],
                    audio_reference_rows=sample["dense"].get("num_audio_reference", 0),
                )
            )
            seed = (cfg["seed"] * 1_000_003 + update) * 1_000_003 + sid
            with accelerator.accumulate(model):
                loss, video, audio = distillation_loss(
                    model, sample, k, torch.Generator(device).manual_seed(seed), device, codec["audio_loss_weight"],
                    teacher=teacher,
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    norm = accelerator.clip_grad_norm_(params, opt["max_grad_norm"])
                    norm = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
                    if not torch.isfinite(norm) or norm <= 0:
                        raise RuntimeError(f"Invalid gradient norm at step {step}")
                optimizer.step()
                optimizer.zero_grad()
            losses.append(torch.stack([loss.detach(), video, audio]))
            del sample, loss
        values = accelerator.gather(torch.stack(losses)).reshape(8, 3)
        if not torch.isfinite(values).all():
            raise RuntimeError(f"Nonfinite loss at step {step}")
        gathered = [None] * world
        dist.all_gather_object(gathered, details)
        if accelerator.is_main_process:
            total, video_loss, audio_loss = values.mean(0).tolist()
            record = dict(
                step=step,
                teacher=teacher,
                k=k,
                loss=total,
                video=video_loss,
                audio=audio_loss,
                lr=lr,
                grad_norm=float(norm),
                seconds=time.monotonic() - begin,
            )
            print(record, flush=True)
            append(args.out / "steps.jsonl", dict(record, samples=[item for pair in gathered for item in pair]))
        timed_save = accelerator.is_main_process and 0 < latest_interval <= time.monotonic() - last_checkpoint
        requested = torch.tensor(
            [int((args.out / "SAVE_AND_STOP").exists()), int(timed_save)], device=device
        )
        stop_requested, timed_save = accelerator.reduce(requested, reduction="sum").tolist()
        archive = checkpoint.should_save(cfg, step, stop, bool(stop_requested))
        if archive or timed_save:
            checkpoint.save(accelerator, args.out, base_model, raw_optimizer, step, meta, archive=archive)
            last_checkpoint = time.monotonic()
        if stop_requested:
            break
        if held and (step in (10, 50) or step % cfg.get("validate_every", 100) == 0):
            validate(step)
    accelerator.end_training()


def execute(args, cfg):
    teachers = active_teachers(cfg["codecopsd"]["sampler"])
    rows, held, plan = read_inputs(args, cfg)
    if args.check_data:
        check_files(rows + held)
        probes = f", {len(held)} held out" if held else ""
        print(f"{len(rows)} training{probes}, {len(plan)} updates, 8 examples per update, teachers={teachers}")
        mode = "FSDP2" if cfg.get("distributed", {}).get("fsdp", True) else "DDP"
        print(f"{world_size(cfg)} GPUs, {mode}, accumulation={cfg['batch']['gradient_accumulation']}")
        for height, width in sorted({(r["height"], r["width"]) for r in rows + held}):
            floor = video_drop_floor(height, width, cfg["codecopsd"]["video_drop"])
            print(f"{width}x{height} video floor {floor:.4%}")
        return
    train(args, cfg, rows, held, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Ref2VA training YAML")
    config = parser.parse_args().config
    cfg = load_config(config)
    args = run_settings(cfg)
    if not args.check_data:
        try:
            check_paths(args, active_teachers(cfg["codecopsd"]["sampler"]))
        except (FileNotFoundError, ImportError) as exc:
            parser.error(str(exc))
        launch(config, world_size(cfg))
    execute(args, cfg)


if __name__ == "__main__":
    main()
