from pathlib import Path

from .matcher import find_best_match


class OpenCVDecoder:
    def __init__(self, clip_path):
        import cv2

        self._capture = cv2.VideoCapture(str(clip_path))
        if not self._capture.isOpened():
            raise ValueError(f"cannot open video: {clip_path}")
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        if self.fps <= 0:
            self._capture.release()
            raise ValueError(f"video has invalid fps: {clip_path}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()

    def frames(self):
        index = 0
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break
            yield index, frame
            index += 1


class OpenCVFrameExtractor:
    def __init__(self, clip_path):
        import cv2

        self._cv2 = cv2
        self._capture = cv2.VideoCapture(str(clip_path))
        if not self._capture.isOpened():
            raise ValueError(f"cannot open video for evidence: {clip_path}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()

    def read_at(self, frame_index):
        self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = self._capture.read()
        if not ok:
            raise ValueError(f"cannot decode evidence frame {frame_index}")
        return frame


def load_templates(template_paths):
    import cv2

    templates = []
    for path in template_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read template image: {path}")
        templates.append(image)
    if not templates:
        raise ValueError("at least one template path is required")
    return templates


def scan_video(clip_path, templates, *, threshold, decoder_factory=None):
    factory = decoder_factory or OpenCVDecoder
    with factory(Path(clip_path)) as decoder:
        return find_best_match(
            decoder.frames(),
            templates,
            threshold=threshold,
            fps=decoder.fps,
        )


def write_evidence_frame(
    clip_path,
    frame_index,
    output_path,
    *,
    extractor_factory=None,
    image_writer=None,
):
    output = Path(output_path)
    factory = extractor_factory or OpenCVFrameExtractor
    with factory(Path(clip_path)) as extractor:
        image = extractor.read_at(frame_index)
    if image_writer is None:
        import cv2

        output.parent.mkdir(parents=True, exist_ok=True)
        saved = cv2.imwrite(str(output), image)
    else:
        saved = image_writer(output, image)
    if not saved:
        raise ValueError(f"cannot write evidence image: {output}")
    return output
