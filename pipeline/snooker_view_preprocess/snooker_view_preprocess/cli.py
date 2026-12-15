import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .extractor import extract_video


FIELDS = ("scene", "video_path", "frame_path", "ratio", "timestamp", "duration", "status", "error")


def parse_ratios(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def write_manifest(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (str(row["scene"]), float(row["ratio"]))))
    os.replace(partial, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract resumable frame samples from scene clips")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pattern", default="scene-*.mkv")
    parser.add_argument("--ratios", type=parse_ratios, default=(0.2, 0.5, 0.8))
    parser.add_argument("--edge-margin", type=float, default=0.25)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    videos = sorted(args.input.glob(args.pattern))
    if not videos:
        parser.error(f"no videos match {args.input / args.pattern}")
    frames_dir = args.output / "frames"
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                extract_video,
                video,
                frames_dir,
                ratios=args.ratios,
                edge_margin=args.edge_margin,
                width=args.width,
            ): video
            for video in videos
        }
        for future in as_completed(futures):
            video = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                rows.append(
                    {
                        "scene": video.stem,
                        "video_path": str(video.resolve()),
                        "frame_path": "",
                        "ratio": "",
                        "timestamp": "",
                        "duration": "",
                        "status": "failed",
                        "error": str(exc),
                    }
                )
    write_manifest(rows, args.output / "frame_manifest.csv")
    failures = sum(row["status"] == "failed" for row in rows)
    print(f"videos={len(videos)} frames={len(rows)} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
