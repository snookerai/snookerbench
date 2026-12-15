"""Freeze seven-class human-origin truth and extract five actual video frames."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


LABELS = [
    {"category_id": "category-3", "key": "standard_overhead", "name": "标准俯瞰"},
    {"category_id": "category-7", "key": "zoomed_overhead", "name": "俯瞰放大"},
    {"category_id": "category-5", "key": "lower_left_pocket_close_up", "name": "左下角袋口特写"},
    {"category_id": "category-6", "key": "lower_right_pocket_close_up", "name": "右下角袋口特写"},
    {"category_id": "category-10", "key": "middle_pocket_shot", "name": "中袋击球"},
    {"category_id": "category-4", "key": "player_close_up", "name": "球员特写"},
    {"category_id": "category-11", "key": "other_view", "name": "其他镜头"},
]
FRACTIONS = [0.1, 0.3, 0.5, 0.7, 0.9]
CONTEXT_IDS = ["segment-000411", "segment-001135", "segment-000278", "segment-000995",
               "segment-000526", "segment-001232", "segment-000350", "segment-001033",
               "segment-000167", "segment-001169", "segment-000365", "segment-001186",
               "segment-000337", "segment-001004"]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible_records(state, provenance):
    labels = {r["category_id"]: r for r in LABELS}
    enabled = {c["id"] for c in state["categories"] if c["enabled"] and c["scope"] == "primary"}
    records = []
    for sid, scene in sorted(state["scenes"].items()):
        meta = provenance["scenes"][sid]
        if meta["kind"] == "replay":
            continue
        human = (scene.get("human_label") in enabled and scene.get("last_source") == "human"
                 and scene.get("review_status") in {"human_labeled", "vlm_accepted", "vlm_corrected"})
        category = scene.get("human_label") if human else scene.get("manifest_label")
        if category not in labels:
            if category in {"category-1", "category-2", "category-9"}:
                continue
            raise ValueError(f"normal clip has no valid benchmark truth: {sid}")
        if not human:
            if (scene.get("last_source") != "manifest" or meta["mapping_status"] != "inherited_human_label"
                    or meta["mapping_reason"] != "full_coverage_same_primary_label" or meta["label"] != category):
                raise ValueError(f"invalid inherited truth: {sid}")
            cursor = meta["source_start_frame"]
            overlaps = sorted(meta["legacy_overlaps"], key=lambda x: x["overlap_start_frame"])
            for overlap in overlaps:
                if (not overlap["human_reviewed"] or overlap["has_replay"] or overlap["label"] != category
                        or overlap["overlap_start_frame"] != cursor
                        or overlap["overlap_end_frame"] <= cursor):
                    raise ValueError(f"unverified inherited coverage: {sid}")
                cursor = overlap["overlap_end_frame"]
            if cursor != meta["source_end_frame_exclusive"]:
                raise ValueError(f"incomplete inherited coverage: {sid}")
        label = labels[category]
        records.append(dict(id=sid, category_id=category, truth_label=label["key"], truth_name=label["name"],
            truth_origin="current_human" if human else "inherited_human",
            source_video=scene["clip_path"], source_poster=scene["thumbnail_path"],
            source_clip_sha256=meta.get("clip_sha256"), start=meta["source_start_seconds"],
            end=meta["source_end_seconds"], frame_count=meta["frame_count"],
            duration=round(meta["source_end_seconds"] - meta["source_start_seconds"], 6),
            legacy_scenes=[o.get("scene") for o in meta["legacy_overlaps"]]))
    return records


def build_split(records, context_ids):
    ids = {r["id"] for r in records}
    if len(set(context_ids)) != len(context_ids) or not set(context_ids) <= ids:
        raise ValueError("unknown or duplicate context IDs")
    context = set(context_ids)
    def touched(row):
        end = row.get("end", row["start"] + 0.000001)
        return set(range(int(row["start"] // 300), int((end - 0.0000001) // 300) + 1))
    blocks = set().union(*(touched(r) for r in records if r["id"] in context))
    result = {"context": [], "development": [], "test": []}
    for row in records:
        split = "context" if row["id"] in context else "development" if touched(row) & blocks else "test"
        result[split].append(row["id"])
    return result


def frame_indices(frame_count):
    if type(frame_count) is not int or frame_count < 6:
        raise ValueError("clip too short for five distinct frames")
    indices = [round((frame_count - 1) * fraction) for fraction in FRACTIONS]
    if len(set(indices)) != 5:
        raise ValueError("five distinct temporal frames required")
    return indices


def prepare_dataset(source, output):
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    folder = output / "dataset"
    if folder.exists():
        raise ValueError("dataset exists; frozen inputs cannot be overwritten")
    state_file, provenance_file = source / "annotation_state.json", source / "pipeline_provenance.json"
    state_bytes, provenance_bytes = state_file.read_bytes(), provenance_file.read_bytes()
    state, provenance = json.loads(state_bytes), json.loads(provenance_bytes)
    rows = eligible_records(state, provenance)
    if any(not Path(r[k]).is_file() for r in rows for k in ("source_video", "source_poster")):
        raise ValueError("missing source media")
    split = build_split(rows, CONTEXT_IDS)
    by_id = {r["id"]: r for r in rows}
    expected = [label["category_id"] for label in LABELS for _ in range(2)]
    if [by_id[s]["category_id"] for s in CONTEXT_IDS] != expected:
        raise ValueError("discussion examples changed category; review before preparing")
    membership = {sid: name for name, values in split.items() for sid in values}
    folder.mkdir(parents=True)
    (folder / "source_state.json").write_bytes(state_bytes)
    (folder / "source_provenance.json").write_bytes(provenance_bytes)
    for row in rows:
        row["split"] = membership[row["id"]]
        for source_key, kind, suffix in [("source_video", "videos", ".mp4"), ("source_poster", "posters", ".jpg")]:
            link = output / "media" / kind / (row["id"] + suffix)
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.exists() or link.is_symlink():
                raise ValueError(f"media path already exists: {link}")
            link.symlink_to(Path(row[source_key]).resolve(strict=True))
    atomic_json(folder / "manifest.json", rows)
    atomic_json(folder / "split.json", split)
    atomic_json(folder / "labels.json", LABELS)
    manifest = dict(schema_version=1, created_at=now(), annotation_revision=state["revision"],
        source_annotation_dir=str(source), source_state_sha256=hashlib.sha256(state_bytes).hexdigest(),
        source_provenance_sha256=hashlib.sha256(provenance_bytes).hexdigest(),
        total=len(rows), excluded_source_records=len(state["scenes"]) - len(rows),
        labels=dict(Counter(r["truth_label"] for r in rows)),
        split_counts={k: len(v) for k, v in split.items()}, frame_fractions=FRACTIONS,
        split_policy="five-minute blocks containing context are development; remaining blocks test",
        evaluation_note="Single-match fixed benchmark; historical prompt-development exposure; not blind cross-match evaluation.",
        hashes={name: sha256(folder / name) for name in ["source_state.json", "source_provenance.json", "manifest.json", "split.json", "labels.json"]})
    if state_file.read_bytes() != state_bytes or provenance_file.read_bytes() != provenance_bytes:
        raise ValueError("source annotation changed while preparing; do not use this dataset")
    atomic_json(folder / "freeze.json", manifest)
    return manifest


def verify_dataset(root):
    root = Path(root)
    freeze = read_json(root / "dataset/freeze.json")
    for name, expected in freeze["hashes"].items():
        if sha256(root / "dataset" / name) != expected:
            raise ValueError(f"frozen dataset changed: {name}")
    return freeze


def _extract_one(root, row, ffmpeg):
    folder = root / "frames" / row["id"]
    receipt = folder / "manifest.json"
    if receipt.exists():
        data = read_json(receipt)
        if data["indices"] != frame_indices(row["frame_count"]) or any(sha256(root / f["path"]) != f["sha256"] for f in data["frames"]):
            raise ValueError(f"cached frame inputs changed: {row['id']}")
        return data
    clip = root / "media/videos" / (row["id"] + ".mp4")
    if clip.resolve(strict=True) != Path(row["source_video"]).resolve(strict=True):
        raise ValueError("video symlink changed")
    digest = sha256(clip)
    if row.get("source_clip_sha256") and digest != row["source_clip_sha256"]:
        raise ValueError(f"video bytes differ from source provenance: {row['id']}")
    indices = frame_indices(row["frame_count"])
    folder.mkdir(parents=True, exist_ok=True)
    expression = "+".join(f"eq(n\\,{n})" for n in indices)
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-threads", "1", "-filter_threads", "1", "-i", str(clip), "-vf", f"select={expression},scale=960:-2",
        "-vsync", "0", "-frames:v", "5", "-q:v", "2", str(folder / "frame-%02d.jpg")],
        capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise ValueError(f"FFmpeg failed for {row['id']}: {result.stderr[-500:]}")
    from PIL import Image
    frames = []
    for number, fraction in enumerate(FRACTIONS, 1):
        path = folder / f"frame-{number:02d}.jpg"
        with Image.open(path) as image:
            image.verify()
        frames.append(dict(path=path.relative_to(root).as_posix(), sha256=sha256(path), fraction=fraction,
                           frame_index=indices[number - 1], seconds=round(row["duration"] * fraction, 4)))
    data = dict(id=row["id"], clip_sha256=digest, indices=indices, frames=frames)
    atomic_json(receipt, data)
    return data


def extract_frames(root, workers=4, ffmpeg=None):
    root = Path(root)
    verify_dataset(root)
    ffmpeg = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg is not available")
    rows = read_json(root / "dataset/manifest.json")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(_extract_one, root, row, ffmpeg) for row in rows]
        for number, task in enumerate(as_completed(tasks), 1):
            task.result()
            if number % 25 == 0 or number == len(rows):
                atomic_json(root / "preparation.json", dict(status="extracting", completed=number, total=len(rows), updated_at=now()))
                print(f"frames {number}/{len(rows)}", flush=True)
    paths = {r["id"]: read_json(root / "frames" / r["id"] / "manifest.json") for r in rows}
    atomic_json(root / "dataset/frame_manifest.json", paths)
    atomic_json(root / "dataset/inputs.json", dict(frame_manifest_sha256=sha256(root / "dataset/frame_manifest.json"),
                                                  dataset_freeze_sha256=sha256(root / "dataset/freeze.json")))
    atomic_json(root / "preparation.json", dict(status="complete", completed=len(rows), total=len(rows), updated_at=now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "frames"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.source is None:
            parser.error("prepare requires --source")
        print(json.dumps(prepare_dataset(args.source, args.root), ensure_ascii=False))
    else:
        extract_frames(args.root, args.workers, args.ffmpeg)


if __name__ == "__main__":
    main()
