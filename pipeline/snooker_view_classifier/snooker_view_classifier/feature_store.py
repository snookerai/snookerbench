import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


class FeatureStore:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.shard_dir = self.output_dir / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def safe_id(frame_id: str) -> str:
        if not frame_id or any(char in frame_id for char in "/\\\0"):
            raise ValueError(f"unsafe frame id: {frame_id!r}")
        return frame_id

    def path_for(self, frame_id: str) -> Path:
        return self.shard_dir / f"{self.safe_id(frame_id)}.npy"

    def exists(self, frame_id: str) -> bool:
        path = self.path_for(frame_id)
        return path.is_file() and path.stat().st_size > 0

    def save(self, frame_id: str, vector: np.ndarray) -> Path:
        target = self.path_for(frame_id)
        partial = target.with_name(f"{target.stem}.partial.npy")
        np.save(partial, np.asarray(vector, dtype=np.float32), allow_pickle=False)
        os.replace(partial, target)
        return target

    def load(self, frame_id: str) -> np.ndarray:
        return np.load(self.path_for(frame_id), allow_pickle=False)

    def consolidate(self):
        frame_ids = sorted(path.stem for path in self.shard_dir.glob("*.npy") if ".partial" not in path.stem)
        if not frame_ids:
            raise ValueError("no feature shards found")
        frame_matrix = np.stack([self.load(frame_id) for frame_id in frame_ids]).astype(np.float32)
        grouped: dict[str, list[np.ndarray]] = defaultdict(list)
        for frame_id, vector in zip(frame_ids, frame_matrix):
            grouped[frame_id.split("__", 1)[0]].append(vector)
        scene_ids = sorted(grouped)
        scene_matrix = np.stack([np.mean(grouped[scene_id], axis=0) for scene_id in scene_ids]).astype(
            np.float32
        )
        self._save_outputs(frame_ids, frame_matrix, scene_ids, scene_matrix)
        return frame_ids, frame_matrix, scene_ids, scene_matrix

    def _save_outputs(self, frame_ids, frame_matrix, scene_ids, scene_matrix) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        frame_target = self.output_dir / "frame_embeddings.npz"
        frame_partial = self.output_dir / "frame_embeddings.partial.npz"
        np.savez_compressed(frame_partial, ids=np.asarray(frame_ids), embeddings=frame_matrix)
        os.replace(frame_partial, frame_target)

        scene_target = self.output_dir / "scene_embeddings.npy"
        scene_partial = self.output_dir / "scene_embeddings.partial.npy"
        np.save(scene_partial, scene_matrix, allow_pickle=False)
        os.replace(scene_partial, scene_target)

        index_target = self.output_dir / "scene_index.csv"
        index_partial = self.output_dir / "scene_index.csv.partial"
        with index_partial.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("row", "scene"))
            writer.writeheader()
            writer.writerows({"row": index, "scene": scene} for index, scene in enumerate(scene_ids))
        os.replace(index_partial, index_target)
