from pathlib import Path
import csv
import tempfile
import unittest

import numpy as np

from snooker_view_classifier.extract_features import run_extraction


class FakeBackend:
    def __init__(self):
        self.calls = 0

    def encode(self, paths):
        self.calls += 1
        return np.array([[index, index + 1] for index, _ in enumerate(paths)], dtype=np.float32)


class ExtractionTests(unittest.TestCase):
    def test_batch_extraction_resumes_existing_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames" / "scene-0001"
            frames.mkdir(parents=True)
            paths = [frames / f"frame-{index:02d}-r50.jpg" for index in range(1, 4)]
            for path in paths:
                path.write_bytes(b"image")
            manifest = root / "frame_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["scene", "frame_path", "status"])
                writer.writeheader()
                for path in paths:
                    writer.writerow({"scene": "scene-0001", "frame_path": path, "status": "created"})
            backend = FakeBackend()
            run_extraction(manifest, root / "features", backend, batch_size=2)
            run_extraction(manifest, root / "features", backend, batch_size=2)
            self.assertEqual(backend.calls, 2)
            self.assertTrue((root / "features" / "frame_embeddings.npz").is_file())
            self.assertTrue((root / "features" / "scene_embeddings.npy").is_file())
