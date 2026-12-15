#!/usr/bin/env python3
"""Create a portable research package from one existing snooker match directory."""

import argparse
import concurrent.futures
import csv
import fnmatch
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


FULL = Path("scenedetect/adaptive_t2_c10_min2s/full_video")
DINO = FULL / "view_classification/dinov3"
EXCLUDED = (".env*", "*cookies*", "*.sqlite3-wal", "*.sqlite3-shm")


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(source, output):
    """Run where the source match directory lives, before copying; never change labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Snapshot must be outside source match tree")
    output.mkdir(parents=True, exist_ok=True)
    state_path = source / DINO / "manual_annotation/annotation_state.json"
    before = state_path.read_bytes()
    annotation = source / DINO / "manual_annotation"
    for name in ("annotation_state.json", "annotation_export.csv", "manual_labels.csv"):
        shutil.copy2(annotation / name, output / name)
    db_target = output / "audit_snapshot.sqlite3"
    with sqlite3.connect(f"file:{annotation}/audit.sqlite3?mode=ro", uri=True) as src:
        with sqlite3.connect(db_target) as dest:
            src.backup(dest)
        audit_rows = src.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
    if state_path.read_bytes() != before:
        raise RuntimeError("Annotations changed during snapshot; repeat snapshot")
    entries, exclusions = [], []
    for directory, dirs, files in os.walk(source, followlinks=False):
        for name in sorted(files + [d for d in dirs if (Path(directory) / d).is_symlink()]):
            path = Path(directory) / name
            relative = path.relative_to(source).as_posix()
            if any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDED):
                exclusions.append(relative)
                continue
            if path.is_symlink():
                entries.append(dict(path=relative, kind="symlink", target=os.readlink(path)))
            elif path.is_file():
                stat = path.stat()
                entries.append(dict(path=relative, kind="file", bytes=stat.st_size,
                                    sha256=sha256(path)))
            if len(entries) % 1000 == 0:
                print(f"inventory {len(entries)}", flush=True)
    if state_path.read_bytes() != before:
        raise RuntimeError("Annotations changed during inventory; repeat snapshot")
    data = dict(
        captured_at=now(), source_root=str(source), source_host=os.environ.get("SNOOKER_SOURCE_HOST", ""),
        annotation_revision=json.loads(before)["revision"],
        annotation_sha256=hashlib.sha256(before).hexdigest(), audit_rows=audit_rows,
        files=entries, excluded_paths=exclusions,
        regular_files=sum(e["kind"] == "file" for e in entries),
        regular_bytes=sum(e.get("bytes", 0) for e in entries),
    )
    dump(output / "source_inventory.json", data)
    print(json.dumps({k: v for k, v in data.items() if k not in {"files", "excluded_paths"}},
                     ensure_ascii=False), flush=True)


def verify_source(archive, inventory, report):
    inventory = json.loads(Path(inventory).read_text())
    failures = []
    for index, item in enumerate(inventory["files"], 1):
        if item["kind"] != "file":
            continue
        path = Path(archive) / item["path"]
        if not path.is_file():
            failures.append(dict(path=item["path"], error="missing"))
        elif path.stat().st_size != item["bytes"]:
            failures.append(dict(path=item["path"], error="size_mismatch"))
        elif sha256(path) != item["sha256"]:
            failures.append(dict(path=item["path"], error="sha256_mismatch"))
        if index % 2000 == 0:
            print(f"verify {index}/{len(inventory['files'])}", flush=True)
    result = dict(checked_at=now(), regular_files=inventory["regular_files"],
                  regular_bytes=inventory["regular_bytes"], failures=failures,
                  passed=not failures)
    dump(report, result)
    if failures:
        raise RuntimeError(f"{len(failures)} source files missing/different; resume transfer first")
    return inventory


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def relative_link(link, target):
    link, target = Path(link), Path(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {link}")
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())


def repair_archive_links(archive, inventory):
    """Translate source-absolute media links into portable package-relative links."""
    source = Path(inventory["source_root"])
    for item in inventory["files"]:
        if item["kind"] != "symlink":
            continue
        link = archive / item["path"]
        original = Path(item["target"])
        if original.is_absolute():
            try:
                relative = original.relative_to(source)
            except ValueError:
                # macOS /var -> /private/var aliases can occur in local reproductions.
                relative = original.resolve().relative_to(source)
        else:
            relative = Path(os.path.normpath(str(Path(item["path"]).parent / original)))
            if relative.parts[0] == "..":
                raise ValueError(f"External source symlink: {item['path']}")
        target = archive / relative
        if not target.exists():
            raise FileNotFoundError(target)
        relative_link(link, target)


def scene_times(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("Scene Number,"))
    result = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[first:]))):
        sid = f"scene-{int(row['Scene Number']):04d}"
        result[sid] = dict(
            source_start_sec=float(row["Start Time (seconds)"]),
            source_end_sec=float(row["End Time (seconds)"]),
            source_start_frame=int(row["Start Frame"]),
            source_end_frame=int(row["End Frame"]),
        )
    return result


def bool_value(value):
    return str(value).lower() in {"true", "1", "yes"}


def prepare_labels(package, inventory, filter_run, tracking_run):
    archive = package / "00_source_archive"
    annotation = archive / DINO / "manual_annotation"
    state = json.loads((annotation / "annotation_state.json").read_text())
    frozen = package / "90_provenance/source_snapshot/annotation_state.json"
    if frozen.exists():
        state = json.loads(frozen.read_text())
    if state["revision"] != inventory["annotation_revision"]:
        raise ValueError("Snapshot and inventory revisions differ")
    categories = {c["id"]: c for c in state["categories"]}
    dino_root = archive / DINO
    filter_root = dino_root / "overhead_filter" / filter_run
    run = json.loads((filter_root / "run.json").read_text())
    if run["status"] != "complete":
        raise ValueError("Chosen DINO run is not complete")
    dino = {r["scene"]: r for r in csv_rows(filter_root / "labels.csv")}
    clusters = {r["scene"]: r for r in csv_rows(dino_root / "view_labels.csv")}
    times = scene_times(archive / FULL / "scenes.csv")
    if set(state["scenes"]) != set(dino) or set(dino) != set(times):
        raise ValueError("Scene state, DINO labels, and source timeline do not cover the same scenes")
    collection = {}
    for group in ("sampled_pure", "mixed", "needs_review"):
        for link in (filter_root / "collection" / group).iterdir():
            collection[link.stem] = group
    tracking_root = archive / FULL / "ball_tracking" / tracking_run
    tracked = {p.parent.name for p in tracking_root.glob("scene-*/tracks.csv")}
    rows = []
    for sid, scene in sorted(state["scenes"].items()):
        clip = archive / FULL / "clips" / f"{sid}.mkv"
        if not clip.is_file():
            raise FileNotFoundError(clip)
        reviewed = (scene.get("last_source") == "human" and scene.get("review_status") in
                    {"human_labeled", "vlm_accepted", "vlm_corrected"} and
                    scene.get("final_label") in categories)
        human = scene["final_label"] if reviewed else ""
        d = dino[sid]
        row = dict(
            scene=sid, clip_path=f"02_scene_clips/{sid}.mkv", **times[sid],
            human_reviewed=bool(reviewed), human_label_id=human,
            human_label_zh=categories[human]["name"] if human else "",
            recorded_final_label_id=scene.get("final_label") or "",
            recorded_final_label_source=scene.get("last_source") or "",
            review_status=scene.get("review_status") or "",
            replay="category-8" in scene.get("auxiliary_labels", []),
            auxiliary_labels=";".join(scene.get("auxiliary_labels", [])),
            dino_label=d["label"], dino_positive_fraction=float(d["positive_fraction"]),
            dino_mixed=bool_value(d["mixed"]), dino_needs_review=bool_value(d["needs_review"]),
            dino_human_conflict=bool_value(d["human_conflict"]),
            dino_geometry_warning=bool_value(d["geometry_warning"]),
            dino_collection=collection.get(sid, ""),
            cluster_record=json.dumps(clusters.get(sid, {}), ensure_ascii=False),
            archived_vlm_label_id=scene.get("vlm_label") or "",
            archived_vlm_run_id=scene.get("vlm_run_id") or "",
            context=bool_value(d["context"]),
            tracking_available=sid in tracked,
            tracking_path=f"05_tracking/latest/{sid}/tracks.csv" if sid in tracked else "",
        )
        rows.append(row)
    labels = package / "03_labels"
    labels.mkdir(exist_ok=True)
    csv_write(labels / "all_scene_labels.csv", rows)
    csv_write(labels / "human_reviewed_labels.csv", [r for r in rows if r["human_reviewed"]])
    csv_write(labels / "dino_standard_overhead.csv", [r for r in rows if r["dino_label"] == "standard_overhead"])
    dump(labels / "categories.json", state["categories"])
    dump(labels / "all_scene_labels.json", rows)
    for source, name in ((filter_root / "labels.csv", "original_dino_binary_labels.csv"),
                         (dino_root / "view_labels.csv", "original_dino_clusters.csv"),
                         (filter_root / "evaluation.json", "dino_evaluation.json")):
        shutil.copy2(source, labels / name)
    relative_link(package / "02_scene_clips", archive / FULL / "clips")
    for source in archive.iterdir():
        if source.is_file():
            relative_link(package / "01_original_video" / source.name, source)
    relative_link(package / "05_tracking/latest", tracking_root)
    relative_link(package / "05_tracking/all_runs", archive / FULL / "ball_tracking")
    for row in rows:
        clip = package / row["clip_path"]
        if row["dino_label"] == "standard_overhead":
            relative_link(package / "04_standard_overhead/all_dino_standard" / clip.name, clip)
        if row["dino_collection"]:
            relative_link(package / "04_standard_overhead" / row["dino_collection"] / clip.name, clip)
    return rows, tracking_root


def probe_duration(path, count_packets=False):
    command = ["ffprobe", "-v", "error"]
    if count_packets:
        command.append("-count_packets")
    command += ["-show_entries",
               "format=duration:stream=codec_type,codec_name,width,height,time_base,nb_read_packets",
               "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def concat_sequence(package, rows, name, make_video):
    selected = (r for r in rows if r["dino_collection"] == "sampled_pure") if name == "sampled_pure" else (
        r for r in rows if r["dino_label"] == "standard_overhead")
    selected = list(selected)
    output = package / "07_sequences"
    output.mkdir(exist_ok=True)
    list_path = output / f"{name}.ffconcat"
    lines = ["ffconcat version 1.0"]
    for row in selected:
        # Stable portable relative names; no shell interpolation.
        relative = "../" + row["clip_path"]
        lines.append("file '" + relative.replace("'", "'\\''") + "'")
    list_path.write_text("\n".join(lines) + "\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        probes = list(pool.map(lambda p: probe_duration(p, count_packets=make_video),
                               [package / r["clip_path"] for r in selected]))
    cursor, timeline = 0., []
    for row, probe in zip(selected, probes):
        duration = float(probe["format"]["duration"])
        timeline.append(dict(scene=row["scene"], clip_path=row["clip_path"],
                             joined_start_sec=cursor, joined_end_sec=cursor + duration,
                             clip_duration_sec=duration,
                             source_start_sec=row["source_start_sec"],
                             source_end_sec=row["source_end_sec"],
                             boundary_is_camera_cut=True))
        cursor += duration
    csv_write(output / f"{name}_timeline.csv", timeline)
    info = dict(scene_count=len(selected), expected_duration_sec=cursor,
                stream_signatures=Counter(
                    json.dumps([{k: v for k, v in s.items() if k != "nb_read_packets"}
                                for s in p["streams"]], sort_keys=True) for p in probes))
    dump(output / f"{name}_metadata.json", info)
    if not make_video:
        return dict(name=name, **info, rendered=False)
    target = output / f"{name}_sequence.mkv"
    temporary = output / f"{name}_sequence.partial.mkv"
    command = ["ffmpeg", "-nostdin", "-y", "-v", "warning", "-f", "concat",
               "-safe", "0", "-i", list_path.name, "-map", "0:v:0", "-map", "0:a?",
               "-c", "copy", "-avoid_negative_ts", "make_zero", temporary.name]
    with (output / f"{name}_concat.log").open("w") as log:
        subprocess.run(command, cwd=output, stdout=log, stderr=log, check=True)
    measured = probe_duration(temporary, count_packets=True)
    actual = float(measured["format"]["duration"])
    if abs(actual - cursor) > max(2., len(selected) * .08):
        raise RuntimeError(f"Joined duration differs unexpectedly: {actual} vs {cursor}")
    expected_packets = sum(int(s["nb_read_packets"]) for p in probes for s in p["streams"]
                           if s["codec_type"] == "video")
    actual_packets = sum(int(s["nb_read_packets"]) for s in measured["streams"]
                         if s["codec_type"] == "video")
    if actual_packets != expected_packets:
        raise RuntimeError(f"Joined video lost/added packets: {actual_packets} vs {expected_packets}")
    temporary.replace(target)
    info.update(rendered=True, actual_duration_sec=actual, output_path=str(target.relative_to(package)),
                source_video_packets=expected_packets, output_video_packets=actual_packets,
                file_sha256=sha256(target))
    dump(output / f"{name}_metadata.json", info)
    return dict(name=name, **info)


def keypoint_results(package, rows, tracking_root, tracking_run):
    from keypoints import process_scene
    by_scene = {r["scene"]: r for r in rows}
    results = []
    aggregate = []
    aggregate_tracks = []
    for tracks in sorted(tracking_root.glob("scene-*/tracks.csv")):
        sid = tracks.parent.name
        output = package / "06_keypoints" / sid
        result = process_scene(tracks, package / by_scene[sid]["clip_path"], output)
        # The saved metadata must survive moving the entire package.
        result["source_tracks"] = f"05_tracking/latest/{sid}/tracks.csv"
        result["source_video"] = by_scene[sid]["clip_path"]
        for shot in result["shots"]:
            for point in shot["points"]:
                point["match_time_sec"] = by_scene[sid]["source_start_sec"] + point["time_sec"]
                aggregate.append(dict(scene=sid, shot_id=shot["shot_id"], **point))
        dump(output / "keypoints.json", result)
        scene_points = [dict(shot_id=s["shot_id"], **p)
                        for s in result["shots"] for p in s["points"]]
        if scene_points:
            csv_write(output / "keypoints.csv", scene_points)
        results.append(result)
        for row in csv_rows(tracks):
            aggregate_tracks.append(dict(
                scene=sid, tracking_run=tracking_run,
                match_time_sec=by_scene[sid]["source_start_sec"] + float(row["relative_time_sec"]),
                **row,
            ))
        print(f"keypoints {sid}: {result['shot_count']} moving paths", flush=True)
    dump(package / "06_keypoints/all_keypoints.json", results)
    csv_write(package / "06_keypoints/all_keypoints.csv", aggregate)
    csv_write(package / "05_tracking/all_tracks.csv", aggregate_tracks)
    return results


def summarize(rows, results):
    counts = Counter(r["dino_label"] for r in rows)
    collections = Counter(r["dino_collection"] for r in rows)
    return dict(scenes=len(rows), dino_counts=dict(counts), collection_counts=dict(collections),
                tracked_scenes=len(results), moving_paths=sum(r["shot_count"] for r in results),
                human_reviewed=sum(r["human_reviewed"] for r in rows))


def verify_package(package):
    source = package / "90_provenance/source_snapshot/source_inventory.json"
    inventory = verify_source(package / "00_source_archive", source,
                              package / "90_provenance/source_verification.json")
    rows = csv_rows(package / "03_labels/all_scene_labels.csv")
    failures = []
    if len(rows) != len({r["scene"] for r in rows}):
        failures.append("duplicate scene")
    for row in rows:
        if not (package / row["clip_path"]).is_file():
            failures.append("missing clip " + row["scene"])
    results = json.loads((package / "06_keypoints/all_keypoints.json").read_text())
    for result in results:
        source_rows = {int(r["frame_index"]): r for r in
                       csv_rows(package / result["source_tracks"])}
        source_scene = next(r for r in rows if r["scene"] == result["scene"])
        for shot in result["shots"]:
            points = shot["points"]
            if len(points) < 3 or any(a["frame_index"] >= b["frame_index"] for a, b in zip(points, points[1:])):
                failures.append(f"bad point sequence {result['scene']}/{shot['shot_id']}")
            if not (package / "06_keypoints" / result["scene"] / shot["diagram"]).is_file():
                failures.append("missing diagram")
            for point in points:
                source_row = source_rows.get(point["frame_index"])
                if source_row is None or any(
                    abs(point[field] - float(source_row[key])) > 1e-6
                    for field, key in (("x", "track_x"), ("y", "track_y"),
                                       ("time_sec", "relative_time_sec"))
                ):
                    failures.append("keypoint does not match source track")
                expected_time = float(source_scene["source_start_sec"]) + point["time_sec"]
                if abs(point["match_time_sec"] - expected_time) > 1e-6:
                    failures.append("bad original-match time mapping")
                if not (package / "06_keypoints" / result["scene"] / point["evidence_image"]).is_file():
                    failures.append("missing point evidence")
    track_rows = csv_rows(package / "05_tracking/all_tracks.csv")
    expected_track_rows = sum(r["trajectory_frames"] for r in results)
    if len(track_rows) != expected_track_rows:
        failures.append("aggregate track row count differs from source")
    if len({(r["scene"], r["frame_index"]) for r in track_rows}) != len(track_rows):
        failures.append("duplicate scene/frame in aggregate tracks")
    broken = [str(p.relative_to(package)) for p in package.rglob("*") if p.is_symlink() and not p.exists()]
    failures.extend("broken link " + p for p in broken)
    for name in ("sampled_pure", "all_dino_standard"):
        sequence = package / f"07_sequences/{name}_sequence.mkv"
        if not sequence.is_file() or sequence.stat().st_size == 0:
            failures.append(f"missing merged overhead video: {name}")
        metadata_path = package / f"07_sequences/{name}_metadata.json"
        if not metadata_path.is_file():
            failures.append(f"missing merged metadata: {name}")
            continue
        metadata = json.loads(metadata_path.read_text())
        expected = [r["scene"] for r in rows if (
            r["dino_collection"] == "sampled_pure" if name == "sampled_pure"
            else r["dino_label"] == "standard_overhead")]
        timeline = csv_rows(package / f"07_sequences/{name}_timeline.csv")
        if [r["scene"] for r in timeline] != expected or metadata["scene_count"] != len(expected):
            failures.append(f"merged selection does not match labels: {name}")
        if (not isinstance(metadata.get("source_video_packets"), int)
                or metadata["source_video_packets"] <= 0
                or metadata["source_video_packets"] != metadata.get("output_video_packets")):
            failures.append(f"merged packet counts differ: {name}")
        if sequence.is_file() and sha256(sequence) != metadata.get("file_sha256"):
            failures.append(f"merged video hash differs: {name}")
    report = dict(verified_at=now(), passed=not failures, failures=failures,
                  scene_labels=len(rows), source_regular_files=inventory["regular_files"],
                  tracking_scenes=len(results), track_rows=len(track_rows),
                  paths=sum(r["shot_count"] for r in results))
    dump(package / "90_provenance/package_verification.json", report)
    if failures:
        raise RuntimeError(str(failures))
    return report


def build(package, filter_run, tracking_run):
    package = Path(package).resolve()
    progress = package / "90_provenance/package_status.json"
    dump(progress, dict(status="building", started_at=now()))
    inventory = verify_source(
        package / "00_source_archive", package / "90_provenance/source_snapshot/source_inventory.json",
        package / "90_provenance/source_verification.json")
    repair_archive_links(package / "00_source_archive", inventory)
    rows, tracking_root = prepare_labels(package, inventory, filter_run, tracking_run)
    results = keypoint_results(package, rows, tracking_root, tracking_run)
    concat_sequence(package, rows, "sampled_pure", True)
    concat_sequence(package, rows, "all_dino_standard", True)
    summary = dict(summarize(rows, results), filter_run=filter_run, tracking_run=tracking_run)
    source_code = Path(__file__).resolve().parent
    tools = package / "99_tools"
    tools.mkdir(exist_ok=True)
    for name in ("package.py", "keypoints.py", "README.md", "test_keypoints.py",
                 "test_package.py"):
        if (source_code / name).resolve() != (tools / name).resolve():
            shutil.copy2(source_code / name, tools / name)
    report = verify_package(package)
    dump(progress, dict(status="complete", completed_at=now(), **summary, verification=report))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--source", type=Path, required=True)
    snap.add_argument("--output", type=Path, required=True)
    for name in ("build", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--package", type=Path, required=True)
        if name == "build":
            cmd.add_argument("--filter-run", required=True,
                             help="run directory under <DINO>/overhead_filter/ to package")
            cmd.add_argument("--tracking-run", required=True,
                             help="run directory under <FULL>/ball_tracking/ to package")
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.source, args.output)
    elif args.command == "verify":
        print(json.dumps(verify_package(args.package), ensure_ascii=False, indent=2))
    else:
        build(args.package, args.filter_run, args.tracking_run)


if __name__ == "__main__":
    main()
