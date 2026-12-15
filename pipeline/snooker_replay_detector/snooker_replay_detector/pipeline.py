import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


FIELDNAMES = (
    "scene",
    "clip_path",
    "label_namespace",
    "auxiliary_labels",
    "status",
    "min_mse",
    "matched_frame",
    "matched_time_seconds",
    "template_index",
    "frames_checked",
    "evidence_path",
    "error",
)


def build_label_row(clip_path, result, evidence_path=""):
    clip = Path(clip_path)
    return {
        "scene": clip.stem,
        "clip_path": str(clip),
        "label_namespace": "auxiliary",
        "auxiliary_labels": "replay" if result.matched else "",
        "status": "matched" if result.matched else "not_matched",
        "min_mse": f"{result.mse:.8f}",
        "matched_frame": str(result.frame_index),
        "matched_time_seconds": f"{result.time_seconds:.6f}",
        "template_index": str(result.template_index),
        "frames_checked": str(result.frames_checked),
        "evidence_path": str(evidence_path) if evidence_path else "",
        "error": "",
    }


def scan_clips(clips, scan_one, *, workers, on_match=None):
    paths = [Path(path) for path in clips]
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(scan_one, path): path for path in paths}
        for future in as_completed(futures):
            path = futures[future]
            try:
                result = future.result()
                evidence_path = on_match(path, result) if on_match and result.matched else ""
                rows.append(build_label_row(path, result, evidence_path))
            except Exception as exc:
                rows.append(
                    {
                        "scene": path.stem,
                        "clip_path": str(path),
                        "label_namespace": "auxiliary",
                        "auxiliary_labels": "",
                        "status": "failed",
                        "min_mse": "",
                        "matched_frame": "",
                        "matched_time_seconds": "",
                        "template_index": "",
                        "frames_checked": "",
                        "evidence_path": "",
                        "error": str(exc),
                    }
                )
    return sorted(rows, key=lambda row: row["scene"])


def write_label_csv(rows, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.name}.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, output)
