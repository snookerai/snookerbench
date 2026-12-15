from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    mse: float
    frame_index: int
    time_seconds: float
    template_index: int
    frames_checked: int


def _prepare_frame(frame, size: tuple[int, int]) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("frame must be a grayscale or color image")
    array = array[:, :, :3]
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("comparison size must be positive")
    y_indices = np.minimum(
        ((np.arange(height) + 0.5) * array.shape[0] / height).astype(int),
        array.shape[0] - 1,
    )
    x_indices = np.minimum(
        ((np.arange(width) + 0.5) * array.shape[1] / width).astype(int),
        array.shape[1] - 1,
    )
    return array[y_indices[:, None], x_indices[None, :], :].astype(np.float32) / 255.0


def normalized_mse(frame, template, *, size=(160, 90)) -> float:
    prepared_frame = _prepare_frame(frame, size)
    prepared_template = _prepare_frame(template, size)
    difference = prepared_frame - prepared_template
    return float(np.mean(difference * difference))


def find_best_match(frames, templates, *, threshold: float, fps: float) -> MatchResult:
    if not templates:
        raise ValueError("at least one replay template is required")
    if fps <= 0:
        raise ValueError("fps must be positive")
    size = (160, 90)
    prepared_templates = [_prepare_frame(template, size) for template in templates]
    best_mse = float("inf")
    best_frame = -1
    best_template = -1
    frames_checked = 0
    for frame_index, frame in frames:
        prepared = _prepare_frame(frame, size)
        frames_checked += 1
        for template_index, template in enumerate(prepared_templates):
            difference = prepared - template
            mse = float(np.mean(difference * difference))
            if mse < best_mse:
                best_mse = mse
                best_frame = int(frame_index)
                best_template = template_index
    if frames_checked == 0:
        raise ValueError("video contained no decodable frames")
    return MatchResult(
        matched=best_mse <= threshold,
        mse=best_mse,
        frame_index=best_frame,
        time_seconds=best_frame / fps,
        template_index=best_template,
        frames_checked=frames_checked,
    )
