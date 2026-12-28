"""Resolve training inputs and optional held-out cases before distributing batches to ranks."""

from .audio import is_audio, load_references
from .dataset import apply_case_replacements, check_files, file_sha256, read_training_input
from .sampler import training_plan

__all__ = ["Samples", "check_files", "file_sha256", "load_references", "read_inputs"]


def read_inputs(args, cfg):
    codec = cfg["codecopsd"]
    audio_reference = codec.get("audio_reference", False)
    rows = read_training_input(args.samples, audio_reference=audio_reference)
    if args.revisions is not None:
        rows = apply_case_replacements(rows, read_training_input(args.revisions, audio_reference=audio_reference))
    held = []
    if args.validation is not None:
        held = read_training_input(args.validation, audio_reference=audio_reference)
        if len(held) != 4 or {r["id"] for r in rows} & {r["id"] for r in held}:
            raise ValueError("Provide exactly four held-out IDs disjoint from training")
    if audio_reference and not any(is_audio(path) for row in rows for path in row["references"]):
        raise ValueError("Audio conditioning is enabled but the training data contains no WAV references")
    plan = training_plan(cfg, rows)
    return rows, held, plan


class Samples:
    """Read this rank's ordered inputs at each optimizer update."""

    def __init__(self, rows, plan, rank, start, world=4, audio_sample_rate=None):
        self.rows, self.plan, self.rank, self.start = rows, plan, rank, start
        self.world, self.accumulation = world, 8 // world
        self.audio_sample_rate = audio_sample_rate

    def __len__(self):
        return self.accumulation * (len(self.plan) - self.start)

    def __getitem__(self, index):
        step, micro = divmod(index, self.accumulation)
        sid = self.plan[self.start + step][1][micro * self.world + self.rank]
        raw = self.rows[sid]
        return sid, raw, load_references(raw["references"], raw["frames"], self.audio_sample_rate)
