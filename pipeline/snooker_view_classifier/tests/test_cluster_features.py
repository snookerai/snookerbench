import unittest

import numpy as np

from snooker_view_classifier.cluster_features import assign_prototype_labels, reduce_pca


class ClusterTests(unittest.TestCase):
    def test_pca_reduces_to_available_rank(self):
        values = np.arange(24, dtype=np.float32).reshape(6, 4)
        reduced = reduce_pca(values, max_components=3)
        self.assertEqual(reduced.shape, (6, 3))

    def test_assigns_nearest_cosine_prototype(self):
        scene_ids = ["scene-0001", "scene-0002", "scene-0003", "scene-0006"]
        values = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
        labels, scores = assign_prototype_labels(
            scene_ids,
            values,
            {"other_view": ["scene-0001"], "overhead_clean": ["scene-0003", "scene-0006"]},
            uncertainty_margin=0.05,
        )
        self.assertEqual(labels, ["other_view", "other_view", "overhead_clean", "overhead_clean"])
        self.assertTrue(all(score > 0.9 for score in scores))
