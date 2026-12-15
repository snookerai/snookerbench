"""Rebuild the SnookerBench pre-strike images from your own copies of the broadcasts.

The released annotations contain no images. Each row gives the WST video id, the
SHA-256 of the broadcast file we processed, and the exact broadcast time of the
pre-strike frame (``source.image_time_s``). This tool decodes that frame with
ffmpeg, checks it against the row's 256-bit perceptual hash (``image_dhash``) and
writes ``<output>/<row["image"]>`` as a 1920x1080 JPEG (quality 98).

JPEG bytes depend on the encoder, so a rebuilt file will usually not reproduce
``image_sha256``; the perceptual hash is the check that you got the right frame
from the right video. Requires ``ffmpeg`` on PATH and Pillow.

    snookerbench-rebuild-images --manifest test.jsonl train.jsonl \
        --videos downloads/ --output snookerbench-data/
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def dhash(image) -> str:
    """256-bit difference hash (16x16), exactly as used to build ``image_dhash``."""
    from PIL import Image

    g = image.convert("L").resize((17, 16), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for y in range(16):
        for x in range(16):
            bits = bits << 1 | (px[y * 17 + x] < px[y * 17 + x + 1])
    return f"{bits:064x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def find_videos(root: Path, ids: set[str]) -> dict[str, Path]:
    """Map each WST video id to the largest .mp4 under a directory named ``... [<id>]``."""
    found: dict[str, Path] = {}
    for d in root.rglob("*]"):
        if not d.is_dir() or "[" not in d.name:
            continue
        vid = d.name.rsplit("[", 1)[1].rstrip("]")
        if vid not in ids:
            continue
        mp4s = [p for p in d.rglob("*.mp4") if p.is_file()]
        if mp4s:
            best = max(mp4s, key=lambda p: p.stat().st_size)
            if vid not in found or best.stat().st_size > found[vid].stat().st_size:
                found[vid] = best
    return found


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def grab(video: Path, t: float):
    from PIL import Image

    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.6f}", "-i", str(video), "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True,
    ).stdout
    if not out:
        raise RuntimeError(f"no frame at {t:.3f}s")
    return Image.open(io.BytesIO(out)).convert("RGB")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", nargs="+", type=Path, required=True, help="train.jsonl / test.jsonl")
    p.add_argument("--videos", type=Path, required=True, help="folder that holds the downloaded broadcasts")
    p.add_argument("--output", type=Path, required=True, help="dataset root; images go to <output>/images/")
    p.add_argument("--max-distance", type=int, default=12, help="largest accepted dHash Hamming distance out of 256 bits (default 12)")
    p.add_argument("--check-video-sha256", action="store_true", help="hash each broadcast and report mismatches (slow)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (for a quick test)")
    args = p.parse_args(argv)

    rows = [json.loads(line) for m in args.manifest for line in m.open() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    ids = {r["source"]["wst_content_id"] for r in rows}
    videos = find_videos(args.videos, ids)
    report: dict = {"rows": len(rows), "videos_needed": len(ids), "videos_found": len(videos),
                    "written": 0, "skipped_existing": 0, "missing_video": [], "rejected": [], "errors": [],
                    "video_sha256_mismatch": []}
    if args.check_video_sha256:
        expected = {r["source"]["wst_content_id"]: r["source"]["video_sha256"] for r in rows}
        for vid, path in sorted(videos.items()):
            if sha256_file(path) != expected[vid]:
                report["video_sha256_mismatch"].append({"wst_content_id": vid, "path": str(path)})

    by_video = defaultdict(list)
    for r in rows:
        vid = r["source"]["wst_content_id"]
        if vid in videos:
            by_video[vid].append(r)
        else:
            report["missing_video"].append(r["id"])

    def work(r: dict) -> tuple[str, dict | None]:
        dest = args.output / r["image"]
        if dest.exists() and not args.overwrite:
            return "skipped_existing", None
        try:
            im = grab(videos[r["source"]["wst_content_id"]], r["source"]["image_time_s"])
        except Exception as e:  # noqa: BLE001 - reported per row
            return "errors", {"id": r["id"], "error": str(e)}
        d = hamming(dhash(im), r["image_dhash"])
        if im.size != (1920, 1080) or d > args.max_distance:
            return "rejected", {"id": r["id"], "dhash_distance": d, "size": list(im.size)}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        im.save(tmp, "JPEG", quality=98)
        tmp.replace(dest)
        return "written", None

    todo = [r for vid in sorted(by_video) for r in sorted(by_video[vid], key=lambda r: r["source"]["image_time_s"])]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, (kind, detail) in enumerate(pool.map(work, todo), 1):
            if detail is None:
                report[kind] += 1
            else:
                report[kind].append(detail)
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)

    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(summary, indent=2))
    (args.output / "rebuild_report.json").parent.mkdir(parents=True, exist_ok=True)
    (args.output / "rebuild_report.json").write_text(json.dumps(report, indent=2))
    return 0 if not (report["rejected"] or report["errors"]) else 1


if __name__ == "__main__":
    sys.exit(main())
