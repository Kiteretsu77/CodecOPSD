"""Read a portable Ref2VA case directory into the existing training rows."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
import re
from pathlib import Path

from .audio import check_audio_binding, is_audio

PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
FORMAT = "codecopsd.ref2va.case_dataset"
SCHEMA_VERSION = 2


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path, *, audio_reference=False):
    """Resolve relative media paths from the manifest directory."""
    path = Path(path)
    seen = set()
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            label = f"{path}:{line_no}"
            if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
                raise ValueError(f"{label}: missing or repeated id")
            seen.add(row["id"])
            refs = row.get("references")
            if (
                not isinstance(refs, list)
                or not refs
                or not isinstance(row.get("prompt"), str)
                or not row["prompt"].strip()
            ):
                raise ValueError(f"{label}: expected a prompt and ordered references")
            if any(type(row.get(k)) is not int or row[k] <= 0 or row[k] % 32 for k in ("height", "width")):
                raise ValueError(f"{label}: output height and width must be positive multiples of 32")
            if type(row.get("frames")) is not int or row["frames"] < 5 or (row["frames"] - 5) % 17:
                raise ValueError(f"{label}: frames must follow the 17k + 5 grid")
            if audio_reference:
                check_audio_binding(refs, row["prompt"], label)
                if row.get("reference_audio_consumed") and not any(is_audio(ref) for ref in refs):
                    raise ValueError(f"{label}: supply the audio reference as a separate WAV file")
            elif row.get("reference_audio_consumed") or "<Audio " in row["prompt"] or any(is_audio(ref) for ref in refs):
                raise ValueError(f"{label}: this recipe generates audio without reference audio")
            row["references"] = [str(path.parent / ref) for ref in refs]
            rows.append(row)
    return rows


def check_files(rows):
    """Check media before building the model, including optional per-reference hashes."""
    for row in rows:
        paths = row["references"]
        hashes = row.get("asset_hashes", [None] * len(paths))
        for path, digest in zip(paths, hashes, strict=True):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            if digest is not None and file_sha256(path) != digest:
                raise ValueError(f"Reference hash mismatch for {row['id']}: {path}")


def _check(condition, location, message):
    if not condition:
        raise ValueError(f"{location}: {message}")


def _integer(value):
    return type(value) is int


def _safe_case_file(root, relative):
    path = root / relative
    _check(path.resolve(strict=True) == path and path.is_file(), path, "expected a regular package file")
    return path


def _read_case(root, index_path, version, indexed_case):
    number, entry = indexed_case
    case_id = entry.get("id")
    _check(isinstance(case_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", case_id),
           index_path, "invalid case identifier")
    folder = f"case_{number:04d}" if version == SCHEMA_VERSION else case_id
    relative = f"cases/{folder}/case.json"
    _check(entry.get("case_json") == relative,
           index_path, "unexpected case path")
    case_path = _safe_case_file(root, relative)
    data = case_path.read_bytes()
    _check(hashlib.sha256(data).hexdigest() == entry.get("sha256"),
           case_path, "case JSON digest mismatch")
    case = json.loads(data)
    _check(case.get("schema_version") == version and case.get("id") == case_id,
           case_path, "case schema or ID does not match the index")
    case_type = "video"
    if version == SCHEMA_VERSION:
        case_type = case.get("case_type")
        _check(case.get("case_number") == number, case_path, "incorrect case number")
        _check(case_type in ("video", "audio_reference") and case_type == entry.get("case_type"),
               case_path, "case type does not match the index")
    stable = case.get("original_id")
    task = case.get("task")
    prompt = case.get("text_prompt")
    _check(isinstance(stable, str) and stable.strip(),
           case_path, "missing stable case ID")
    _check(isinstance(task, str) and task.strip() and isinstance(prompt, str) and prompt.strip(),
           case_path, "expected a task and text prompt")
    audio_reference = case_type == "audio_reference"
    _check(audio_reference or "<Audio " not in prompt,
           case_path, "a video training prompt cannot refer to audio inputs")
    settings = case.get("setting", {})
    resolution = settings.get("resolution", {})
    width, height = resolution.get("width"), resolution.get("height")
    frames = settings.get("number_of_frames")
    _check(all(_integer(v) and v > 0 and v % 32 == 0 for v in (width, height)),
           case_path, "output width and height must be positive multiples of 32")
    _check(_integer(frames) and frames >= 5 and (frames - 5) % 17 == 0,
           case_path, "output frames must follow the 17k + 5 grid")
    _check(settings.get("frames_per_second") == 24, case_path, "expected 24 fps output")
    count = settings.get("generation_count")
    _check(_integer(count) and count > 0, case_path, "expected a positive generation count")
    conditions = case.get("conditions")
    _check(isinstance(conditions, list) and conditions and case.get("condition_count") == len(conditions),
           case_path, "missing ordered conditions or inconsistent condition count")
    paths, hashes = [], []
    expected_types = dict.fromkeys(PICTURES, "image")
    expected_types[".mp4"] = "video"
    if audio_reference:
        expected_types[".wav"] = "audio"
    has_audio = False
    for number, ref in enumerate(conditions, 1):
        name, sha = ref.get("file"), ref.get("sha256")
        _check(isinstance(name, str) and ref.get("index") == number,
               case_path, "condition indices must follow the input order")
        suffix = Path(name).suffix.lower()
        kind = expected_types.get(suffix)
        _check(kind and ref.get("type") == kind and name == f"conditions/{number:02d}{suffix}",
               case_path, "unexpected condition file name or type")
        _check(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha),
               case_path, "missing condition SHA-256 digest")
        paths.append(str(_safe_case_file(root, f"cases/{folder}/{name}")))
        hashes.append(sha)
        has_audio |= kind == "audio"
    _check(has_audio == audio_reference, case_path, "an audio reference case needs an audio input")
    _check(len(hashes) == len(set(hashes)), case_path, "duplicate condition within the case")
    return case_type, dict(id=case_id, original_id=stable, task=task, prompt=prompt,
                           references=paths, asset_hashes=hashes, width=width, height=height, frames=frames)


def read_case_dataset(index_path, *, audio_reference=False):
    """Validate the sealed catalog and return its ordered Ref2VA training rows."""
    index_path = Path(index_path).resolve()
    root = index_path.parent
    index = json.loads(index_path.read_bytes())
    version = index.get("schema_version")
    _check(index.get("format") == FORMAT and version in (1, SCHEMA_VERSION),
           index_path, "unsupported case dataset format")
    entries = index.get("cases")
    _check(isinstance(entries, list) and entries and index.get("case_count") == len(entries),
           index_path, "missing ordered case index or inconsistent case count")
    # Map preserves the manifest order while overlapping small-file reads.
    ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    loader = partial(_read_case, root, index_path, version)
    with ThreadPoolExecutor(max_workers=max(1, min(len(entries), 8 // max(1, ranks)))) as pool:
        cases = list(pool.map(loader, enumerate(entries, 1)))
    rows = [row for _, row in cases]
    _check(len({r["id"] for r in rows}) == len(rows), index_path, "duplicate case identifier")
    _check(len({r["original_id"] for r in rows}) == len(rows), index_path, "duplicate stable case identifier")
    _check(len({tuple(r["asset_hashes"]) for r in rows}) == len(rows),
           index_path, "repeated ordered input sets")
    _check(index.get("condition_count") == sum(len(row["references"]) for row in rows),
           index_path, "dataset condition count disagrees with indexed cases")
    training_rows = [row for case_type, row in cases if case_type == "video"]
    if version == SCHEMA_VERSION:
        _check(index.get("video_training_case_count") == len(training_rows)
               and index.get("audio_reference_case_count") == len(cases) - len(training_rows),
               index_path, "case type counts disagree with indexed cases")
    if audio_reference:
        for kind, row in cases:
            if kind == "audio_reference":
                check_audio_binding(row["references"], row["prompt"], row["id"])
        return rows
    return training_rows


def read_training_input(path, *, audio_reference=False):
    """Accept the portable package directory, its index, or existing JSONL."""
    path = Path(path)
    if path.is_dir():
        return read_case_dataset(path / "dataset.json", audio_reference=audio_reference)
    if path.name == "dataset.json":
        return read_case_dataset(path, audio_reference=audio_reference)
    return read_manifest(path, audio_reference=audio_reference)


def apply_case_replacements(rows, revisions):
    """Select at most one revised request for each existing stable case."""
    source_ids = [row.get("original_id", row["id"]) for row in rows]
    updates = {row.get("original_id", row["id"]): row for row in revisions}
    _check(len(source_ids) == len(set(source_ids)), "training input", "ambiguous base case IDs")
    _check(len(updates) == len(revisions) and set(updates) <= set(source_ids),
           "revisions", "expected a unique existing stable case ID for each replacement")
    selected = [updates.get(stable, row) for stable, row in zip(source_ids, rows, strict=True)]
    _check(len({row["id"] for row in selected}) == len(selected),
           "revisions", "selected rows contain repeated request IDs")
    _check(len({tuple(row["asset_hashes"]) for row in selected}) == len(selected),
           "revisions", "selected rows contain repeated ordered conditions")
    return selected
