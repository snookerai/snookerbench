import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .feature_store import FeatureStore


def frame_id_from_path(frame_path: str | Path) -> str:
    path = Path(frame_path)
    return f"{path.parent.name}__{path.stem}"


def read_frames(manifest_path: str | Path) -> list[Path]:
    with Path(manifest_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid = []
    for row in rows:
        if row.get("status") not in {"created", "skipped"}:
            continue
        path = Path(row["frame_path"])
        if path.is_file() and path.stat().st_size > 0:
            valid.append(path)
    return sorted(valid)


def _write_status(rows: list[dict[str, str]], path: Path) -> None:
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("frame_id", "frame_path", "status", "error"))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def run_extraction(
    manifest_path: str | Path,
    output_dir: str | Path,
    backend,
    *,
    batch_size: int = 16,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    store = FeatureStore(output_dir)
    paths = read_frames(manifest_path)
    pending = [path for path in paths if not store.exists(frame_id_from_path(path))]
    status_rows = []
    for start in range(0, len(pending), max(1, batch_size)):
        batch = pending[start : start + max(1, batch_size)]
        try:
            vectors = backend.encode(batch)
            if len(vectors) != len(batch):
                raise ValueError("model returned the wrong number of embeddings")
            for path, vector in zip(batch, vectors):
                frame_id = frame_id_from_path(path)
                store.save(frame_id, vector)
                status_rows.append(
                    {"frame_id": frame_id, "frame_path": str(path), "status": "created", "error": ""}
                )
        except Exception as exc:
            for path in batch:
                status_rows.append(
                    {
                        "frame_id": frame_id_from_path(path),
                        "frame_path": str(path),
                        "status": "failed",
                        "error": str(exc),
                    }
                )
    for path in paths:
        frame_id = frame_id_from_path(path)
        if store.exists(frame_id) and not any(row["frame_id"] == frame_id for row in status_rows):
            status_rows.append(
                {"frame_id": frame_id, "frame_path": str(path), "status": "skipped", "error": ""}
            )
    _write_status(sorted(status_rows, key=lambda row: row["frame_id"]), output_dir / "feature_manifest.csv")
    consolidated = store.consolidate()
    failed = sum(r["status"] == "failed" for r in status_rows)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(getattr(backend, "model_path", "custom-backend")),
        "device": str(getattr(backend, "device", "unknown")),
        "batch_size": batch_size,
        "frames": len(paths),
        "pending_at_start": len(pending),
        "failed": failed,
        "scene_count": len(consolidated[2]),
        "embedding_dimension": int(consolidated[3].shape[1]),
    }
    metadata_partial = output_dir / "feature_metadata.json.partial"
    metadata_partial.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(metadata_partial, output_dir / "feature_metadata.json")
    return {"frames": len(paths), "pending": len(pending), "failed": failed, "data": consolidated}
