"""Save inference adapters and restore training state.

Numbered saves pair state.pt with a LoRA file. Rolling saves embed the LoRA
in state.pt so a restart can recover the exact optimizer update between archives.
"""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
)

from codecopsd.configs import load
from codecopsd.models.transformers.transformer_minimax_h3 import ReferenceRowLoRALinear

from .architecture.anyflow import ANYFLOW_SHA
from .architecture.denoise import PIKA_SHA
from .config import ANYFLOW, PIKA, world_size
from .dataloader import file_sha256

V1_SHA = "6836d3496613f806e2c3bd69b81e267c9f8741a0bb9ef24ad1ea3692ed1b79c8"
FULL = StateDictOptions(full_state_dict=True, cpu_offload=True)
# Frozen fingerprints for resume only. New runs hash the current implementation.
PRE_COMPACT_VLM = {
    "config/__init__.py": "89233fcd3715ced1546ef7e0f53e4b47c847173f87a7056b84c1f2fe66916583",
    "architecture/vlm.py": "073768d9f68b626b293b9fe6a0ee76dcc10f330138efa35a13ef24eb78bb7d6a",
}
PRE_YAML_LAUNCH = {
    "architecture/vlm.py": PRE_COMPACT_VLM["architecture/vlm.py"],
    "config/__init__.py": "1836c305bcdce0602a9b08698c68968e112ad84db68fdea2c115892ef13184dd",
    "architecture/denoise.py": "6f515093d8d930fb926393e87c468fae0652854a6a4041fe32b0aca6ad66547d",
    "architecture/memory.py": "8401fd76122aae0f3b5d3683fcd168e5424c8f5e6febcd03bfbec87038986615",
}
PRE_PIKA_DEFAULT = {"config/__init__.py": "702e0a03b453be826a62f0be1aad06cdd607b88ab201e752fce1c34753b3e94d"}
FLAT_IMPLEMENTATION = {
    "config/__init__.py": "b8a10c7aada35405174ca9c4493f0b1304b4d985960e2a8f1299f7dbb4966f51",
    "data/__init__.py": "2317b78726021c7749c30c939c523cbf0a65cebec28e4fb3ee01bad6602820f0",
    "data/audio.py": "209c665716b6d2bdffda18e7b510677248fcf0d51d30d29e4760dcfe4132f132",
    "data/dataset.py": "83b126d0bfabd77a40770df7579628c75f5338d5b4cf5aab4797432a8c9a7c34",
    "data/sampler.py": "cd4af6ad3f4e5a9c3a2c81680f093f7d694465b16c8ee51ae13997c7d683447c",
    "denoise.py": "f7438e8b63c37f2851e7a4bd6214c92288653a546a600136be8afc1dfd9ec5b8",
    "vae.py": "76fb978cd99db84aa92765dab3af3857b4659201fe403ad529f76106e39a222b",
    "vlm.py": "c369cd2990899d55aef5e032ecc83acf2e702c128d8abd80b4cbad278d44099a",
    "anyflow.py": "6715c104f4ee189ebe0c8c98bfa80bdeb6ad1602e23d415cc7849c2c0173e0de",
}
V15_IMPLEMENTATION = {
    "schedule.py": "0549f6de35228866e29d4de7bbe1b7d6f4e7882ebc645ea8f564c5919ae9d404",
    "teachers.py": "f95844ae574d5db6f6eb5193380418092fa63a47410f1e4a4ee8f6fb4827467b",
    "distill.py": "9ab8cffa7e6ac6deb1483204910f50897346608418db168495b5a16b609abc34",
    "audio_reference.py": "2a8778724d76b6f37211b31fb50a641c6f1430ab6df9af4aaadbccf7991eeb34",
    "case_dataset.py": "2e8718db10b7148a540c2fcdddaf6e9c26cdf9b04401db1fbf53d5a3cf4c74ee",
}
V15_PLAN_FILES = {
    "pruning": "ebb9beb7f93e4d51027e09c087190fa4e5719cc615e6acd15c8249b2496b04a2",
    "schedule": "2d61416a08930c37fe1d9e7aa44933273e0e574869b2006cb76db1b5a12c4ec8",
}
LEGACY_PLAN_FILES = {
    "pruning": "228c796ea246276549f34ebfc917205a2a60dab4d9d2f3b45acf470ff7e80576",
    "schedule": "9ca398ec6524788f5c2d5abcbcfc51f5be067c30c372581257f0ef65bb23b929",
}


def should_save(cfg, step, stop, stop_requested):
    """Save scheduled updates, the final update, or a graceful stop."""
    interval = cfg["save_every"] if step <= 1000 else cfg["save_every_after_1000"]
    return stop_requested or step == stop or step % interval == 0


def _implementation_hashes(*, old_layout):
    """Reproduce the pre-rename file keys and imports only when reading older checkpoints."""
    root = Path(__file__).parent
    result = {}
    for name in (
        "config/__init__.py", "dataloader/__init__.py", "dataloader/audio.py", "dataloader/dataset.py",
        "dataloader/sampler.py", "architecture/anyflow.py", "architecture/denoise.py", "architecture/memory.py",
        "architecture/model.py", "architecture/vae.py", "architecture/vlm.py",
    ):
        source = (root / name).read_bytes()
        if old_layout:
            name = name.replace("dataloader/", "data/").replace("architecture/model.py", "architecture/ref2va.py")
            if name in ("architecture/anyflow.py", "architecture/denoise.py"):
                source = source.replace(b"from ..dataloader import file_sha256", b"from ..data import file_sha256")
        result[name] = hashlib.sha256(source).hexdigest()
    return result


def provenance(cfg, args, *, previous_files=None, previous_loader=None, old_layout=False):
    """A changed manifest, mask policy or batch plan must start a separate run."""
    def manifest_digest(path):
        return file_sha256(path / "dataset.json" if path.is_dir() else path)

    codec = cfg["codecopsd"]
    # Paths and invocation controls may change on resume. Check the data by
    # content and the teacher adapters by the hashes enforced at load time.
    recipe = {k: v for k, v in cfg.items() if k not in ("data", "run", "models", "save_latest_every_seconds")}
    if previous_files or (previous_loader and previous_loader != PRE_COMPACT_VLM):
        # Older versions always used FSDP2, default resharding and activation checkpointing.
        dist = recipe.get("distributed", {})
        if dist.get("fsdp", True) and dist.get("reshard_after_forward", True):
            recipe.pop("distributed", None)
        if recipe["memory"].get("gradient_checkpointing", True):
            recipe["memory"] = {k: v for k, v in recipe["memory"].items() if k != "gradient_checkpointing"}
    plan = dict(
        config=recipe,
        codec=load("codec_pruning"),
        samples=manifest_digest(args.samples),
    )
    if args.validation is not None:
        plan["validation"] = manifest_digest(args.validation)
    if getattr(args, "revisions", None) is not None:
        plan["revisions"] = manifest_digest(args.revisions)
    features = {}
    if codec["sampler"] != ANYFLOW:
        features["pika_sha256"] = PIKA_SHA
    if codec.get("audio_reference"):
        features["audio_reference"] = "true"
    if "vlm_picture_scale" in codec:
        features["vlm_picture_scale"] = str(codec["vlm_picture_scale"])
    if previous_files is None:
        plan["implementation"] = _implementation_hashes(old_layout=old_layout or previous_loader is not None)
        if previous_loader:
            if previous_loader != PRE_COMPACT_VLM:
                plan["implementation"].update(PRE_YAML_LAUNCH)
            plan["implementation"].update(previous_loader)
    else:
        plan.update(previous_files)
        if "implementation" not in plan and (features or cfg.get("balance_batches")):
            plan["implementation"] = V15_IMPLEMENTATION
    plan.update(features)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if codec["sampler"] != PIKA:
        features["anyflow_sha256"] = ANYFLOW_SHA
    return dict(
        plan_sha256=digest,
        seed=str(cfg["seed"]),
        method="codecopsd_v15",
        task="ref2va",
        transformer="transformer_ref",
        text_encoder="nvfp4",
        lora_rows="all",
        lora_rank=str(cfg["lora"]["rank"]),
        lora_alpha=str(float(cfg["lora"]["alpha"])),
        sampler=codec["sampler"],
        audio="generate",
        audio_loss_weight=str(cfg["codecopsd"]["audio_loss_weight"]),
        vlm_drop="true",
        gazer="codec",
        video_drop_policy=json.dumps(cfg["codecopsd"]["video_drop"], sort_keys=True),
        **features,
    )


def start_run(args, cfg):
    """Check the saved run before restoring it, or require an empty directory for a new run."""
    meta = provenance(cfg, args)
    if args.resume:
        state = torch.load(args.out / "state.pt", map_location="cpu", weights_only=True, mmap=True)
        saved = state["meta"]

        def matches(expected):
            return all(saved.get(k) == v for k, v in expected.items())

        compatible = matches(meta) or matches(provenance(cfg, args, old_layout=True))
        # The former VLM loader used the identical final norm from the full H3 shard.
        # Its early archive at step 100 did not change the optimizer or data order.
        if not compatible:
            prior = dict(cfg, first_checkpoint=cfg.get("first_checkpoint", 100))
            compatible = matches(provenance(prior, args, previous_loader=PRE_COMPACT_VLM))
        if not compatible:
            compatible = matches(provenance(cfg, args, previous_loader=PRE_YAML_LAUNCH))
        if not compatible:
            compatible = matches(provenance(cfg, args, previous_loader=PRE_PIKA_DEFAULT))
        if not compatible and args.validation is not None:
            loader = {name: FLAT_IMPLEMENTATION[name] for name in ("config/__init__.py", "data/__init__.py")}
            compatible = matches(provenance(cfg, args, previous_loader=loader))
        if not compatible:
            compatible = matches(provenance(cfg, args, previous_files={"implementation": FLAT_IMPLEMENTATION}))
        if not compatible and cfg["codecopsd"]["sampler"] != PIKA:
            compatible = matches(provenance(cfg, args, previous_files=V15_PLAN_FILES))
            if not compatible and world_size(cfg) == 4 and getattr(args, "revisions", None) is None:
                compatible = matches(provenance(cfg, args, previous_files=LEGACY_PLAN_FILES))
        if state.get("world") != world_size(cfg) or not compatible:
            raise ValueError("Incompatible resume. Use a new output directory for a changed recipe or data.")
        if saved.get("init_kind") == "v1":
            if saved.get("v1_sha256") != V1_SHA:
                raise ValueError("Unexpected V1.0 parent")
        elif saved.get("init_kind") != "scratch_lora" or "v1_sha256" in saved:
            raise ValueError("Invalid LoRA initialization history")
        step = state["step"]
        if not 0 < step <= cfg["updates"]:
            raise ValueError("Invalid resume step")
        if "lora" in state:
            adapter = state["lora"]
            if not isinstance(adapter, dict):
                raise ValueError("Invalid adapter in the rolling checkpoint")
        else:
            adapter = args.out / f"lora_{step:06d}.safetensors"
        return state["meta"], state, adapter
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use an empty run.output for new training or set run.resume to true")
    if args.init_lora:
        if file_sha256(args.init_lora) != V1_SHA:
            raise ValueError("Expected the released V1.0 Ref2VA LoRA")
        meta.update(init_kind="v1", v1_sha256=V1_SHA)
    else:
        meta.update(init_kind="scratch_lora")
    return meta, None, args.init_lora


@torch.no_grad()
def initialize(model, cfg, adapter, meta, step):
    """Train all six projections per block, preserving the four new projections at zero contribution."""
    torch.manual_seed(int(meta["seed"]))
    targets = cfg["targets"]
    model.init_condition_lora(cfg["rank"], cfg["alpha"], targets, targets)
    layers = {n: m for n, m in model.named_modules() if isinstance(m, ReferenceRowLoRALinear)}
    if len(layers) != 300 or any(torch.count_nonzero(m.up) for m in layers.values()):
        raise ValueError("Expected 300 fresh LoRA projections with zero B")
    if adapter is None:
        if step or meta["init_kind"] != "scratch_lora":
            raise ValueError("Missing initialization weights")
        return
    names = set(layers)
    if not step:
        names -= {
            f"transformer_blocks.49.{k}" for k in ("attn.to_q", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
        }
    inline = isinstance(adapter, dict)
    source = nullcontext(adapter) if inline else safe_open(str(adapter), framework="pt", device="cpu")
    with source as f:
        if inline:
            if not step:
                raise ValueError("An inline adapter requires a resumed update")
            get_tensor = f.__getitem__
        else:
            attrs = f.metadata() or {}
            if attrs.get("gazer") != "codec" or attrs.get("task", attrs.get("model", "ref2va")) != "ref2va":
                raise ValueError("Expected a CodecOPSD Ref2VA adapter")
            if float(attrs.get("lora_alpha", 0)) != cfg["alpha"]:
                raise ValueError("LoRA scaling mismatch")
            if step and any(attrs.get(k) != v for k, v in dict(meta, step=str(step)).items()):
                raise ValueError("Adapter and optimizer do not belong to the same run and update")
            get_tensor = f.get_tensor
        if set(f.keys()) != {f"{n}.lora_{side}.weight" for n in names for side in ("A", "B")}:
            raise ValueError("Unexpected adapter projection set")
        for name in sorted(names):
            for side, param in (("A", layers[name].down), ("B", layers[name].up)):
                value = get_tensor(f"{name}.lora_{side}.weight")
                if value.shape != param.shape or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid factor for {name}")
                param.copy_(value)


def save(accelerator, out, model, optimizer, step, meta, *, archive=True):
    """Gather on all ranks and publish state.pt only after its LoRA is available."""
    weights = model.condition_lora_state_dict()
    optim = get_optimizer_state_dict(model, optimizer, options=FULL)
    if accelerator.is_main_process:
        state = dict(step=step, world=accelerator.num_processes, meta=meta, optimizer=optim)
        destination = out / "state.pt"
        if archive:
            tmp = out / "lora.tmp"
            destination = out / f"lora_{step:06d}.safetensors"
            save_file(weights, tmp, dict(meta, step=str(step)))
            if destination.exists():
                if file_sha256(destination) != file_sha256(tmp):
                    raise FileExistsError(f"Preserved different existing adapter {destination}")
                tmp.unlink()
            else:
                os.replace(tmp, destination)
        else:
            state["lora"] = weights
        torch.save(state, out / "state.tmp")
        os.replace(out / "state.tmp", out / "state.pt")
        print(f"Saved update {step} to {destination}", flush=True)
    accelerator.wait_for_everyone()
