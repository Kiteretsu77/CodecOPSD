"""Ref2VA training parameters and teacher selection."""

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("train_ref2va.yaml")
ANYFLOW = "anyflow2"
PIKA = "pika"
ALTERNATING = "anyflow2_pika"
STEPS = {ANYFLOW: 4, PIKA: 6}


def active_teachers(sampler):
    if sampler == ALTERNATING:
        return ANYFLOW, PIKA
    if sampler not in STEPS:
        raise ValueError(f"Unknown teacher {sampler!r}")
    return (sampler,)


def teacher_for_update(sampler, update):
    teachers = active_teachers(sampler)
    return teachers[update % len(teachers)]


def world_size(cfg):
    """Keep eight samples per update on four or eight ranks."""
    batch = cfg["batch"]
    accumulation = batch["gradient_accumulation"]
    if type(accumulation) is not int or accumulation not in (1, 2) or batch != {
        "per_gpu": 1, "gradient_accumulation": accumulation,
    }:
        raise ValueError("Expected one sample per GPU and one or two accumulation steps")
    return 8 // accumulation


def _distributed(cfg):
    """Choose one process per device without changing the eight-sample batch."""
    distributed = cfg.get("distributed")
    if distributed is not None:
        count = distributed.get("gpus")
        if type(count) is not int or count not in (4, 8):
            raise ValueError("distributed.gpus must be 4 or 8 on one node")
        if type(distributed.get("fsdp")) is not bool or type(distributed.get("reshard_after_forward", True)) is not bool:
            raise ValueError("Use true or false for distributed.fsdp and distributed.reshard_after_forward")
        batch = cfg["batch"]
        if batch["gradient_accumulation"] == "auto":
            batch["gradient_accumulation"] = 8 // count
        if world_size(cfg) != count:
            raise ValueError("Use batch.gradient_accumulation: auto to keep the global batch at 8")
    world = world_size(cfg)
    if cfg.get("balance_batches") == "auto":
        cfg["balance_batches"] = world == 8
    if type(cfg.get("balance_batches", False)) is not bool or (cfg.get("balance_batches") and world != 8):
        raise ValueError("Use balance_batches: auto or disable cost balancing on four GPUs")
    if type(cfg["memory"].get("gradient_checkpointing", True)) is not bool:
        raise ValueError("memory.gradient_checkpointing must be true or false")


def run_settings(cfg):
    """Resolve the local paths and invocation controls from a training recipe."""
    models, run, data = cfg["models"], cfg["run"], cfg["data"]

    def path(value):
        return Path(value).expanduser() if value else None

    if "distributed" not in cfg:
        raise ValueError("Specify distributed.gpus and distributed.fsdp in the training YAML")
    if type(run["resume"]) is not bool or type(run["check_data"]) is not bool:
        raise ValueError("Use true or false for run.resume and run.check_data")
    if run["resume"] and run.get("init_lora"):
        raise ValueError("Clear run.init_lora when resuming an existing run")
    if type(run["workers"]) is not int or run["workers"] < 0:
        raise ValueError("run.workers must be a nonnegative integer")
    limit = run.get("max_updates")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("run.max_updates must be null or a positive integer")
    if not data.get("samples") or not run.get("output"):
        raise ValueError("Set data.samples and run.output in the training YAML")
    teachers = active_teachers(cfg["codecopsd"]["sampler"])
    return SimpleNamespace(
        model=path(models["base"]), pika=path(models.get("pika")), vlm_file=path(models["vlm"]),
        anyflow=path(models.get("anyflow")) if ANYFLOW in teachers else None,
        samples=path(data["samples"]), revisions=path(data.get("revisions")), validation=path(data.get("validation")),
        out=path(run["output"]), resume=run["resume"], init_lora=path(run.get("init_lora")),
        check_data=run["check_data"], workers=run["workers"], max_updates=limit,
    )


def video_drop_floor(height, width, policy):
    """Interpolate by pixel area, saturating at both training anchors."""
    lo, hi = policy["low"], policy["high"]
    small, large = policy["low_area"], policy["high_area"]
    if height <= 0 or width <= 0 or not (0 < small < large and 0 < lo <= hi < 1):
        raise ValueError("Invalid output canvas or video drop policy")
    if policy["select"] != "max":
        raise ValueError("V1.5 requires the larger of threshold and priority drop")
    area = min(max(height * width, small), large)
    t = (area - small) / (large - small)
    return lo * (1 - t) + hi * t


def load_config(path=None, *, resume_dir=None):
    """Use the original launch recipe for an implicit resume, including older runs."""
    if path is None and resume_dir is not None:
        with (resume_dir / "launch.jsonl").open(encoding="utf-8") as stream:
            cfg = json.loads(next(stream))["config"]
    else:
        cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    codec = cfg["codecopsd"]
    if "multi_teacher" in codec:
        enabled = codec.pop("multi_teacher")
        if type(enabled) is not bool or "sampler" in codec or "rollout_steps" in codec:
            raise ValueError("Use multi_teacher true or false without sampler or rollout_steps")
        codec["sampler"] = ALTERNATING if enabled else PIKA
    elif codec.get("sampler") not in (ANYFLOW, ALTERNATING, PIKA):
        raise ValueError("Set codecopsd.multi_teacher to true or false")
    if (
        (codec["sampler"] == ANYFLOW and codec.get("rollout_steps") != STEPS[ANYFLOW])
        or codec["audio"] != "generate"
        or not codec["vlm_drop"]
        or cfg["lora"]["rows"] != "all"
    ):
        raise ValueError("Expected generated audio, VLM drop and all-row LoRA with the selected teacher")
    if codec.get("vlm_threshold_scale") is not None:
        raise ValueError(
            "This recipe uses a shared image and video threshold. Resume it with its original code "
            "or start a new run with vlm_picture_scale and a separate output directory."
        )
    scale = codec.get("vlm_picture_scale", 0.25)
    if type(scale) not in (int, float) or not 0 < scale <= 1:
        raise ValueError("vlm_picture_scale must be in (0, 1]")
    _distributed(cfg)
    video_drop_floor(480, 832, codec["video_drop"])
    # Earlier runs could change their archive interval after step 1,000.
    cfg.setdefault("save_every_after_1000", cfg["save_every"])
    intervals = (cfg["updates"], cfg["save_every"], cfg["save_every_after_1000"], cfg.get("validate_every", 100))
    if any(type(n) is not int or n < 1 for n in intervals):
        raise ValueError("Update and logging intervals must be positive")
    latest_interval = cfg.get("save_latest_every_seconds", 0)
    if type(latest_interval) is not int or latest_interval < 0:
        raise ValueError("The rolling checkpoint interval must be a nonnegative number of seconds")
    return cfg
