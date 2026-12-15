import argparse
import json
import os
from pathlib import Path

from .pipeline import scan_clips, write_label_csv
from .video_scanner import load_templates, scan_video, write_evidence_frame


def run_scan(
    clips_dir,
    template_paths,
    output_dir,
    *,
    threshold,
    workers,
    template_loader=None,
    scan_function=None,
    evidence_writer=None,
):
    clips_root = Path(clips_dir)
    output = Path(output_dir)
    loader = template_loader or load_templates
    scanner = scan_function or scan_video
    writer = evidence_writer or write_evidence_frame
    templates = loader([Path(path) for path in template_paths])
    clips = sorted(
        path
        for path in clips_root.iterdir()
        if path.is_file() and path.suffix.lower() in {".mkv", ".mp4", ".mov", ".webm"}
    )
    if not clips:
        raise ValueError(f"no scene videos found in {clips_root}")
    evidence_dir = output / "evidence"

    def scan_one(path):
        return scanner(path, templates, threshold=threshold)

    def save_evidence(path, result):
        evidence_path = evidence_dir / f"{path.stem}-frame-{result.frame_index:06d}.jpg"
        return writer(path, result.frame_index, evidence_path)

    rows = scan_clips(clips, scan_one, workers=workers, on_match=save_evidence)
    write_label_csv(rows, output / "replay_labels.csv")
    summary = {
        "scenes": len(rows),
        "replay_hits": sum(row["status"] == "matched" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "threshold": threshold,
        "workers": workers,
        "templates": [str(Path(path)) for path in template_paths],
        "output_csv": str(output / "replay_labels.csv"),
    }
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    partial = summary_path.with_name(f"{summary_path.name}.partial")
    partial.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, summary_path)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Scan every frame of scene clips for a fixed snooker replay bumper."
    )
    parser.add_argument("--clips-dir", required=True, type=Path)
    parser.add_argument("--template", required=True, action="append", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run_scan(
        args.clips_dir,
        args.template,
        args.output_dir,
        threshold=args.threshold,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0
