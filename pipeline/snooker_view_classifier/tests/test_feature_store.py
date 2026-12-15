from pathlib import Path
import tempfile
import unittest

import numpy as np

from snooker_view_classifier.feature_store import FeatureStore


class FeatureStoreTests(unittest.TestCase):
    def test_atomic_save_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FeatureStore(Path(directory))
            vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            path = store.save("scene-0001__frame-02-r50", vector)
            self.assertTrue(path.is_file())
            self.assertTrue(store.exists("scene-0001__frame-02-r50"))
            np.testing.assert_array_equal(store.load("scene-0001__frame-02-r50"), vector)
            self.assertFalse(list(Path(directory).rglob("*.partial.npy")))

    def test_consolidate_scene_means(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FeatureStore(Path(directory))
            store.save("scene-0001__frame-01-r20", np.array([1.0, 0.0], dtype=np.float32))
            store.save("scene-0001__frame-02-r50", np.array([3.0, 2.0], dtype=np.float32))
            store.save("scene-0002__frame-01-r20", np.array([5.0, 4.0], dtype=np.float32))
            frame_ids, frames, scene_ids, scenes = store.consolidate()
            self.assertEqual(frame_ids, ["scene-0001__frame-01-r20", "scene-0001__frame-02-r50", "scene-0002__frame-01-r20"])
            self.assertEqual(scene_ids, ["scene-0001", "scene-0002"])
            np.testing.assert_allclose(scenes, [[2.0, 1.0], [5.0, 4.0]])
            self.assertEqual(frames.shape, (3, 2))
