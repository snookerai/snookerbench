import csv
import math
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def _middle_frame(frames_root: Path, scene: str) -> Path | None:
    scene_dir = frames_root / scene
    preferred = sorted(scene_dir.glob("*r50.jpg"))
    candidates = preferred or sorted(scene_dir.glob("*.jpg"))
    return candidates[0] if candidates else None


def create_contact_sheets(
    labels_csv: str | Path,
    frames_root: str | Path,
    output_dir: str | Path,
    *,
    columns: int = 5,
    limit_per_group: int = 100,
) -> list[Path]:
    frames_root = Path(frames_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path(labels_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in rows:
        groups[f"label-{row['label']}"] .append(row)
    outputs = []
    tile_width, tile_height, caption_height = 256, 144, 28
    for group_name, group_rows in sorted(groups.items()):
        selected = group_rows[:limit_per_group]
        available = [(row, _middle_frame(frames_root, row["scene"])) for row in selected]
        available = [(row, path) for row, path in available if path is not None]
        if not available:
            continue
        rows_count = math.ceil(len(available) / columns)
        sheet = Image.new("RGB", (columns * tile_width, rows_count * (tile_height + caption_height)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (row, path) in enumerate(available):
            x = (index % columns) * tile_width
            y = (index // columns) * (tile_height + caption_height)
            with Image.open(path) as image:
                tile = image.convert("RGB")
                tile.thumbnail((tile_width, tile_height))
                sheet.paste(tile, (x, y))
            draw.text((x + 3, y + tile_height + 4), row["scene"], fill="black")
        output = output_dir / f"{group_name}.jpg"
        sheet.save(output, quality=90)
        outputs.append(output)
    return outputs


def _scene_number(scene: str) -> str:
    return scene.rsplit("-", 1)[-1]


def create_scene_pages(
    frame_manifest: str | Path,
    output_dir: str | Path,
    *,
    page_size: int = 25,
    columns: int = 5,
) -> tuple[list[Path], Path]:
    """Create numbered review pages and a blank human-annotation CSV."""
    if page_size <= 0 or columns <= 0:
        raise ValueError("page_size and columns must be positive")
    output_dir = Path(output_dir)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    with Path(frame_manifest).open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))

    by_scene: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        if row.get("status") in {"created", "skipped"} and Path(row["frame_path"]).is_file():
            by_scene[row["scene"]].append(row)
    selected = []
    for scene, rows in sorted(by_scene.items()):
        middle = min(rows, key=lambda row: abs(float(row.get("ratio") or 0.5) - 0.5))
        selected.append(middle)

    tile_width, tile_height, caption_height = 384, 216, 36
    outputs = []
    annotation_rows = []
    for offset in range(0, len(selected), page_size):
        page_rows = selected[offset : offset + page_size]
        first_number = _scene_number(page_rows[0]["scene"])
        last_number = _scene_number(page_rows[-1]["scene"])
        page_name = f"page-{offset // page_size + 1:03d}-scenes-{first_number}-{last_number}.jpg"
        row_count = math.ceil(len(page_rows) / columns)
        sheet = Image.new(
            "RGB", (columns * tile_width, row_count * (tile_height + caption_height)), "white"
        )
        draw = ImageDraw.Draw(sheet)
        for position, row in enumerate(page_rows, start=1):
            x = ((position - 1) % columns) * tile_width
            y = ((position - 1) // columns) * (tile_height + caption_height)
            with Image.open(row["frame_path"]) as image:
                tile = image.convert("RGB")
                tile.thumbnail((tile_width, tile_height))
                image_x = x + (tile_width - tile.width) // 2
                image_y = y + (tile_height - tile.height) // 2
                sheet.paste(tile, (image_x, image_y))
            draw.text((x + 8, y + tile_height + 8), row["scene"], fill="black")
            annotation_rows.append(
                {
                    "scene": row["scene"],
                    "page": page_name,
                    "position": position,
                    "clip_path": row["video_path"],
                    "thumbnail_path": row["frame_path"],
                    "label": "",
                    "notes": "",
                }
            )
        output_path = pages_dir / page_name
        partial_path = pages_dir / f"{output_path.stem}.partial.jpg"
        sheet.save(partial_path, quality=92)
        os.replace(partial_path, output_path)
        outputs.append(output_path)

    annotation_csv = output_dir / "manual_labels.csv"
    partial_csv = output_dir / "manual_labels.csv.partial"
    fields = ("scene", "page", "position", "clip_path", "thumbnail_path", "label", "notes")
    with partial_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(annotation_rows)
    os.replace(partial_csv, annotation_csv)
    return outputs, annotation_csv
