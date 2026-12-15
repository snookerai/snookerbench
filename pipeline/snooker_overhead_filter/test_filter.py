"""Behavior tests: no averaging, no reference leakage, no silent missing frames."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


class FilterTests(unittest.TestCase):
    def load(self):
        path = Path(__file__).with_name("filter.py")
        self.assertTrue(path.exists(), "overhead filter is not implemented")
        spec = importlib.util.spec_from_file_location("overhead_filter", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_mixed_scene_keeps_positive_frames_instead_of_averaging(self):
        m = self.load()
        delta = m.frame_scores(np.array([[1, 0], [1, 0], [0, 1]]),
                               np.array([[1, 0], [0, 1]]), [True, False])
        r = m.scene_decision(delta)
        self.assertEqual(r['label'], 'standard_overhead')
        self.assertTrue(r['mixed'])
        self.assertEqual(r['positive_samples'], [0, 1])

    def test_uncertain_tie_is_not_silently_negative(self):
        m = self.load()
        r = m.scene_decision([0.0, -0.1, -0.2])
        self.assertEqual(r['label'], 'needs_review')
        self.assertTrue(r['needs_review'])

    def test_one_positive_frame_is_candidate_not_majority_standard(self):
        m = self.load()
        r = m.scene_decision([0.1, -0.2, -0.3])
        self.assertEqual(r['label'], 'needs_review')
        self.assertTrue(r['contains_standard'])
        self.assertTrue(r['mixed'])

    def test_zero_or_nan_embedding_is_rejected(self):
        m = self.load()
        for vectors in (np.array([[0., 0.]]), np.array([[np.nan, 1.]])):
            with self.assertRaises(ValueError):
                m.frame_scores(vectors, np.eye(2), [True, False])

    def test_evaluation_excludes_context_replay_and_ai_only_truth(self):
        m = self.load()
        def human(label):
            return dict(final_label=label, last_source='human', review_status='human_labeled', auxiliary_labels=[])
        state = {'scenes': {'scene-0001': human('category-3'),
                            'scene-0002': human('category-3'),
                            'scene-0003': human('category-4'),
                            'scene-0004': {**human('category-3'), 'last_source': 'vlm'},
                            'scene-0005': {**human('category-3'), 'auxiliary_labels': ['category-8']}}}
        predictions = {k: {'label': 'standard_overhead'} for k in state['scenes']}
        r = m.evaluate(state, predictions, {'scene-0001'}, 250)
        self.assertEqual(r['n'], 2)
        self.assertEqual((r['tp'], r['fp'], r['fn'], r['tn']), (1, 1, 0, 0))
        self.assertEqual(r['accuracy'], 0.5)

    def test_missing_prediction_is_counted_not_removed(self):
        m = self.load()
        state = {'scenes': {'scene-0001': dict(final_label='category-3', last_source='human', review_status='human_labeled', auxiliary_labels=[])}}
        r = m.evaluate(state, {}, set(), 250)
        self.assertEqual(r['n'], 1)
        self.assertEqual(r['missing'], ['scene-0001'])
        self.assertEqual(r['accuracy'], 0.0)
        self.assertEqual(r['recall'], 0.0)

    def test_tracking_collection_separates_mixed_replay_and_human_conflicts(self):
        m = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / 'source.mkv'
            clip.write_bytes(b'fixture-video')
            rows = [{'scene': 'scene-0001', 'label': 'standard_overhead', 'clip_path': str(clip),
                     'mixed': False, 'needs_review': False, 'replay': False},
                    {'scene': 'scene-0002', 'label': 'standard_overhead', 'clip_path': str(clip),
                     'mixed': True, 'needs_review': False, 'replay': False},
                    {'scene': 'scene-0003', 'label': 'standard_overhead', 'clip_path': str(clip),
                     'mixed': False, 'needs_review': True, 'replay': True}]
            m.collect(rows, root / 'collection')
            self.assertTrue((root / 'collection/sampled_pure/scene-0001.mkv').is_symlink())
            self.assertTrue((root / 'collection/mixed/scene-0002.mkv').is_symlink())
            self.assertTrue((root / 'collection/needs_review/scene-0003.mkv').is_symlink())
            self.assertEqual(clip.read_bytes(), b'fixture-video')

    def test_complete_run_keeps_human_state_and_exports_all_scenes(self):
        m = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = root / 'features'
            features.mkdir()
            scenes = {}
            ids, vectors, manifest = [], [], []
            for sid, label, frames in [('scene-0001', 'category-3', [[1, 0]] * 3),
                                       ('scene-0002', 'category-4', [[0, 1]] * 3),
                                       ('scene-0003', 'category-3', [[1, 0], [1, 0], [0, 1]]),
                                       ('scene-0004', 'category-4', [[0, 1]] * 3)]:
                clip = root / (sid + '.mkv')
                clip.write_bytes(b'video')
                scenes[sid] = dict(clip_path=str(clip), final_label=label, last_source='human',
                                   review_status='human_labeled', auxiliary_labels=[])
                for i, frame in enumerate(frames):
                    stem = f'frame-{i+1:02d}'
                    ids.append(sid + '__' + stem)
                    vectors.append(frame)
                    manifest.append(dict(scene=sid, frame_path=f'{sid}/{stem}.jpg', timestamp=i))
            state = root / 'state.json'
            state.write_text(json.dumps({'scenes': scenes}))
            before = state.read_bytes()
            scope = root / 'scope.json'
            scope.write_text(json.dumps({'context': ['scene-0001', 'scene-0002']}))
            np.savez(features / 'frame_embeddings.npz', ids=ids, embeddings=vectors)
            import csv
            fm = root / 'frames.csv'
            with fm.open('w') as handle:
                writer = csv.DictWriter(handle, fieldnames=['scene', 'frame_path', 'timestamp'])
                writer.writeheader()
                writer.writerows(manifest)
            args = SimpleNamespace(state=state, scope=scope, features=features, frame_manifest=fm,
                                   output=root / 'output', model=None, dense_interval=None, resume=False)
            m.run(args)
            run = json.loads((args.output / 'run.json').read_text())
            self.assertEqual((run['status'], run['completed']), ('complete', 4))
            self.assertEqual(run['evaluation']['first250']['accuracy'], 1.0)
            self.assertEqual(state.read_bytes(), before)
            self.assertTrue((args.output / 'collection/mixed/scene-0003.mkv').is_symlink())
            with self.assertRaises(ValueError):
                m.run(args)
            args.resume = True
            m.run(args)

    def test_geometry_warning_distinguishes_full_table_from_enlarged_crop(self):
        m = self.load()
        self.assertTrue(callable(getattr(m, 'table_footprint', None)), 'geometry audit missing')
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = np.zeros((180, 320, 3), dtype=np.uint8)
            full[8:150, 65:255] = [10, 150, 10]
            enlarged = np.zeros_like(full)
            enlarged[:, 10:310] = [10, 150, 10]
            a, b = root / 'full.png', root / 'zoom.png'
            Image.fromarray(full).save(a)
            Image.fromarray(enlarged).save(b)
            template = m.table_footprint(a)
            self.assertTrue(m.geometry_matches(template, [template]))
            self.assertFalse(m.geometry_matches(m.table_footprint(b), [template]))

    def test_dense_scan_decodes_intervening_frames_in_batches(self):
        m = self.load()
        import cv2
        from PIL import Image
        class PixelBackend:
            # Replace only the expensive GPU dependency; real video IO stays real.
            def encode(self, paths):
                return np.array([np.array(Image.open(p)).mean(axis=(0, 1)) for p in paths])
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'tiny.avi'
            writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
            self.assertTrue(writer.isOpened())
            for i in range(10):
                writer.write(np.full((48, 64, 3), 20 + i * 10, dtype=np.uint8))
            writer.release()
            times, vectors = m.scan_clip(file, 0.5, PixelBackend(), batch_size=2)
            np.testing.assert_allclose(times, [0.0, 0.6, 1.0, 1.6])
            self.assertEqual(vectors.shape, (4, 3))
            self.assertGreater(float(vectors[-1].mean()), float(vectors[0].mean()))

    def test_decode_validation_accepts_estimated_metadata_but_not_real_frame_loss(self):
        m = self.load()
        self.assertTrue(callable(getattr(m, 'decode_complete', None)), 'real-count validation missing')
        self.assertTrue(m.decode_complete(616, 623, confirmed=616))
        self.assertFalse(m.decode_complete(615, 623, confirmed=616))
        self.assertFalse(m.decode_complete(616, 623))
        self.assertFalse(m.decode_complete(615, 616))

    def test_dense_sparse_disagreement_is_mixed_not_pure(self):
        m = self.load()
        self.assertTrue(callable(getattr(m, 'merge_dense', None)), 'dense disagreement handling missing')
        for sparse, dense in [([.1, .1, .1], [-.2, -.2, -.2]),
                              ([-.2, -.2, -.2], [.1, .1, .1])]:
            r = m.merge_dense(m.scene_decision(sparse), m.scene_decision(dense))
            self.assertTrue(r['mixed'])
            self.assertTrue(r['contains_standard'])
            self.assertTrue(r['needs_review'])

    def test_nonfinite_dense_intervals_are_rejected(self):
        m = self.load()
        self.assertTrue(callable(getattr(m, 'validate_interval', None)), 'interval validation missing')
        for value in [float('nan'), float('inf'), 0, -1]:
            with self.assertRaises(ValueError):
                m.validate_interval(value)
        m.validate_interval(0.5)

    def test_unresolved_positive_stays_in_recall_denominator(self):
        m = self.load()
        human = dict(final_label='category-3', last_source='human', review_status='human_labeled', auxiliary_labels=[])
        r = m.evaluate({'scenes': {'scene-0001': human, 'scene-0002': human}},
                       {'scene-0001': {'label': 'standard_overhead'},
                        'scene-0002': {'label': 'needs_review'}}, set())
        self.assertEqual(r['recall'], 0.5)
        self.assertEqual(r['accuracy'], 0.5)

    def test_real_ffprobe_confirms_metadata_error_and_rejects_one_frame_loss(self):
        m = self.load()
        import cv2
        from unittest.mock import patch
        from PIL import Image
        class PixelBackend:
            def encode(self, paths):
                return np.array([np.asarray(Image.open(p)).mean(axis=(0, 1)) for p in paths])
        class CaptureMetadata:
            # Only the unreliable metadata/early-EOF boundary is controlled;
            # frames and the independent ffprobe decoding are real.
            def __init__(self, capture, stop=None):
                self.capture, self.stop, self.reads = capture, stop, 0
            def isOpened(self):
                return self.capture.isOpened()
            def get(self, key):
                value = self.capture.get(key)
                return value + 1 if key == cv2.CAP_PROP_FRAME_COUNT else value
            def read(self):
                if self.stop is not None and self.reads >= self.stop:
                    return False, None
                self.reads += 1
                return self.capture.read()
            def release(self):
                self.capture.release()
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'actual.avi'
            writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
            self.assertTrue(writer.isOpened())
            for i in range(10):
                writer.write(np.full((48, 64, 3), 50, dtype=np.uint8))
            writer.release()
            capture = CaptureMetadata(cv2.VideoCapture(str(file)))
            with patch.object(cv2, 'VideoCapture', return_value=capture):
                times, _ = m.scan_clip(file, .5, PixelBackend())
                self.assertEqual(len(times), 4)
            capture = CaptureMetadata(cv2.VideoCapture(str(file)), stop=9)
            with patch.object(cv2, 'VideoCapture', return_value=capture):
                with self.assertRaisesRegex(ValueError, 'early decode end 9/10'):
                    m.scan_clip(file, .5, PixelBackend())


if __name__ == '__main__':
    unittest.main()
