import unittest
from pathlib import Path

import numpy as np

from snooker_replay_detector.video_scanner import scan_video, write_evidence_frame


class ArrayDecoder:
    def __init__(self, frames, fps=25.0):
        self._frames = frames
        self.fps = fps
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def frames(self):
        yield from enumerate(self._frames)


class VideoScannerTests(unittest.TestCase):
    def test_scan_video_compares_every_decoded_frame_and_closes_decoder(self):
        """Catches an all-frame scan silently sampling or leaking video handles."""
        template = np.zeros((18, 32, 3), dtype=np.uint8)
        template[:, 8:24] = (20, 180, 240)
        frames = [np.full((18, 32, 3), 255, dtype=np.uint8) for _ in range(12)]
        frames[6] = template.copy()
        decoder = ArrayDecoder(frames)

        result = scan_video(
            Path("scene-0031.mkv"),
            [template],
            threshold=0.001,
            decoder_factory=lambda _: decoder,
        )

        self.assertTrue(result.matched)
        self.assertEqual(result.frame_index, 6)
        self.assertEqual(result.frames_checked, 12)
        self.assertTrue(decoder.closed)

    def test_write_evidence_frame_saves_the_exact_matched_frame(self):
        """Catches evidence screenshots pointing at a different video frame."""
        expected = np.full((3, 4, 3), 91, dtype=np.uint8)
        observed = {}

        class Extractor:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                observed["closed"] = True

            def read_at(self, frame_index):
                observed["frame_index"] = frame_index
                return expected

        def writer(path, image):
            observed["path"] = str(path)
            observed["image"] = image.copy()
            return True

        saved = write_evidence_frame(
            Path("scene-0031.mkv"),
            6,
            Path("evidence/scene-0031.jpg"),
            extractor_factory=lambda _: Extractor(),
            image_writer=writer,
        )

        self.assertEqual(saved, Path("evidence/scene-0031.jpg"))
        self.assertEqual(observed["frame_index"], 6)
        self.assertTrue(np.array_equal(observed["image"], expected))
        self.assertTrue(observed["closed"])


if __name__ == "__main__":
    unittest.main()
