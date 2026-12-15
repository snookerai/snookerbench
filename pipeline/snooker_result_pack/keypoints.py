"""Turn existing per-frame cue-ball tracks into ordered, inspectable shot paths.

Coordinates remain in source-image pixels. Events are geometric candidates:
single-point tracks cannot by themselves prove contact with another ball.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


KINDS_ZH = {
    "stationary_start": "静止起点",
    "clip_or_observed_motion_start": "片段开始时已在运动／可见运动起点",
    "rest_end": "静止终点",
    "observed_motion_end": "可见运动末端",
    "path_sample": "轨迹中间采样点（不代表碰撞）",
    "trajectory_bend": "轨迹折点",
    "ball_contact_or_turn_candidate": "碰球或转向候选点",
    "cushion_contact_candidate": "吃库候选点",
}


def read_tracks(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ("track_x", "track_y", "relative_time_sec", "source_pts_sec"):
            row[name] = float(row[name]) if row.get(name) else None
        row["frame_index"] = int(row["frame_index"])
        row["model_visible"] = str(row.get("model_visible", "")).lower() == "true"
    return rows


def median_smooth(xy, width=5):
    padded = np.pad(xy, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.array([np.median(padded[i:i + width], axis=0) for i in range(len(xy))])


def rdp_indices(xy, epsilon):
    """Keep ordered geometric bends; distance is to a bounded line segment."""
    if len(xy) < 3:
        return list(range(len(xy)))
    vector = xy[-1] - xy[0]
    norm = float(vector @ vector)
    projected = (np.clip(((xy - xy[0]) @ vector) / norm, 0, 1)[:, None] * vector
                 if norm > 1e-12 else np.zeros_like(xy))
    distances = np.linalg.norm(xy - xy[0] - projected, axis=1)
    pivot = int(np.argmax(distances))
    if distances[pivot] <= epsilon or pivot in (0, len(xy) - 1):
        return [0, len(xy) - 1]
    return (rdp_indices(xy[:pivot + 1], epsilon)[:-1] +
            [pivot + i for i in rdp_indices(xy[pivot:], epsilon)])


def contiguous_valid_tracks(rows):
    groups, current = [], []
    for row in rows:
        valid = all(row.get(k) is not None and math.isfinite(row[k])
                    for k in ("track_x", "track_y", "relative_time_sec"))
        if current and (
            not valid or row["segment_id"] != current[-1]["segment_id"] or
            row["frame_index"] != current[-1]["frame_index"] + 1 or
            row["relative_time_sec"] <= current[-1]["relative_time_sec"]
        ):
            groups.append(current)
            current = []
        if valid:
            current.append(row)
    if current:
        groups.append(current)
    return groups


def motion_intervals(xy, times, diagonal):
    """Separate moving episodes using sustained rest, retaining slow tails."""
    smooth = median_smooth(xy)
    left = np.maximum(np.arange(len(xy)) - 3, 0)
    right = np.minimum(np.arange(len(xy)) + 3, len(xy) - 1)
    speed = np.linalg.norm(smooth[right] - smooth[left], axis=1) / np.maximum(
        times[right] - times[left], 1e-6)
    active = np.flatnonzero(speed >= max(10.0, diagonal * .005))
    if not len(active):
        return [], smooth
    # A short slow interval around impact is still part of the same shot.
    groups = np.split(active, np.flatnonzero(np.diff(times[active]) > .60) + 1)
    intervals = []
    for group in groups:
        start, end = int(group[0]), int(group[-1])
        if times[end] - times[start] < .12:
            continue
        low_speed = max(3.0, diagonal * .0015)
        while start > 0 and speed[start - 1] > low_speed:
            start -= 1
        while end < len(xy) - 1 and speed[end + 1] > low_speed:
            end += 1
        start = max(0, start - 3)
        end = min(len(xy) - 1, end + 3)
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    result = []
    for start, end in intervals:
        path = smooth[start:end + 1]
        if np.linalg.norm(np.ptp(path, axis=0)) >= max(12.0, diagonal * .008):
            result.append((start, end))
    return result, smooth


def table_polygon(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 65, 35), (90, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < .10 * frame.shape[0] * frame.shape[1]:
        return None
    return cv2.convexHull(contour).reshape(-1, 2).astype(float)


def classify_turn(previous, point, following, polygon, diagonal):
    before, after = point - previous, following - point
    lengths = np.linalg.norm(before), np.linalg.norm(after)
    if min(lengths) < 1e-6:
        return "path_sample", 0.0, None
    angle = math.degrees(math.acos(float(np.clip(
        (before @ after) / (lengths[0] * lengths[1]), -1, 1))))
    distance = (abs(cv2.pointPolygonTest(polygon.astype(np.float32),
                                        tuple(map(float, point)), True))
                if polygon is not None else None)
    if angle >= 25 and distance is not None and distance <= diagonal * .018:
        kind = "cushion_contact_candidate"
    elif angle >= 25:
        kind = "ball_contact_or_turn_candidate"
    else:
        kind = "trajectory_bend"
    return kind, angle, distance


def extract_paths(rows, width, height, polygon=None):
    diagonal = math.hypot(width, height)
    paths = []
    for group in contiguous_valid_tracks(rows):
        if len(group) < 4:
            continue
        xy = np.array([[r["track_x"], r["track_y"]] for r in group])
        times = np.array([r["relative_time_sec"] for r in group])
        intervals, smooth = motion_intervals(xy, times, diagonal)
        for start, end in intervals:
            start_rest = (times[start] - times[0] >= .35 and
                          np.linalg.norm(np.ptp(smooth[
                              np.searchsorted(times, times[start] - .35):start + 1], axis=0))
                          <= diagonal * .003)
            end_rest = (times[-1] - times[end] >= .35 and
                        np.linalg.norm(np.ptp(smooth[end:
                            np.searchsorted(times, times[end] + .35) + 1], axis=0))
                        <= diagonal * .003)
            chosen = [start + i for i in rdp_indices(
                smooth[start:end + 1], max(4., diagonal * .003))]
            inserted_midpoint = None
            if len(chosen) == 2 and end - start >= 2:
                cumulative = np.r_[0., np.cumsum(
                    np.linalg.norm(np.diff(smooth[start:end + 1], axis=0), axis=1))]
                middle = start + int(np.searchsorted(cumulative, cumulative[-1] / 2))
                middle = min(end - 1, max(start + 1, middle))
                chosen.insert(1, middle)
                inserted_midpoint = middle
            points = []
            for number, index in enumerate(chosen, 1):
                row = group[index]
                angle = distance = None
                if index == start:
                    kind = "stationary_start" if start_rest else "clip_or_observed_motion_start"
                elif index == end:
                    kind = "rest_end" if end_rest else "observed_motion_end"
                elif index == inserted_midpoint:
                    kind = "path_sample"
                else:
                    kind, angle, distance = classify_turn(
                        smooth[chosen[number - 2]], smooth[index], smooth[chosen[number]],
                        polygon, diagonal)
                points.append(dict(
                    name=f"p{number}", kind=kind, kind_zh=KINDS_ZH[kind],
                    frame_index=row["frame_index"],
                    time_sec=row["relative_time_sec"], source_pts_sec=row["source_pts_sec"],
                    x=row["track_x"], y=row["track_y"],
                    x_normalized=row["track_x"] / width, y_normalized=row["track_y"] / height,
                    detection_smoothed_x=float(smooth[index, 0]),
                    detection_smoothed_y=float(smooth[index, 1]),
                    turn_angle_deg=angle, table_boundary_distance_px=distance,
                    model_visible=row["model_visible"], point_status=row.get("point_status"),
                    contact_verified=False,
                ))
            visible = sum(r["model_visible"] for r in group[start:end + 1])
            paths.append(dict(
                shot_id=f"shot-{len(paths) + 1:02d}", segment_id=group[start]["segment_id"],
                start_frame=group[start]["frame_index"], end_frame=group[end]["frame_index"],
                start_time_sec=float(times[start]), end_time_sec=float(times[end]),
                p1_has_preceding_rest=bool(start_rest), ends_at_rest=bool(end_rest),
                trajectory_frames=end - start + 1, model_estimated_frames=end - start + 1 - visible,
                review_status="automatic_candidates_pending_review", points=points,
            ))
    return paths


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Unable to read video frame {index}")
    return frame


def draw_path(frame, points, title):
    image = frame.copy()
    scale = max(.7, frame.shape[1] / 1500)
    xy = np.rint([[p["x"], p["y"]] for p in points]).astype(np.int32)
    cv2.polylines(image, [xy], False, (25, 25, 25), max(4, round(scale * 7)), cv2.LINE_AA)
    cv2.polylines(image, [xy], False, (255, 255, 255), max(2, round(scale * 4)), cv2.LINE_AA)
    occupied = []
    for point, (x, y) in zip(points, xy):
        color = (255, 255, 255) if point["model_visible"] else (0, 175, 255)
        cv2.circle(image, (int(x), int(y)), max(4, round(5 * scale)), color, -1, cv2.LINE_AA)
        tx, ty = int(x + 13 * scale), int(y - 15 * scale)
        while any(abs(tx - a) < 55 * scale and abs(ty - b) < 30 * scale for a, b in occupied):
            ty += int(33 * scale)
        tx = max(5, min(tx, image.shape[1] - int(65 * scale)))
        ty = max(int(35 * scale), min(ty, image.shape[0] - 15))
        occupied.append((tx, ty))
        for color_text, thickness in (((0, 0, 0), 6), (color, 2)):
            cv2.putText(image, point["name"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color_text, thickness, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (20, 20, 20), -1)
    cv2.putText(image, title, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return image


def process_scene(tracks_path, video_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_tracks(tracks_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    try:
        first = read_frame(cap, 0)
        polygon = table_polygon(first)
        paths = extract_paths(rows, first.shape[1], first.shape[0], polygon)
        flattened = []
        for shot in paths:
            frame = read_frame(cap, shot["start_frame"])
            diagram = draw_path(frame, shot["points"],
                                f'{Path(tracks_path).parent.name} / {shot["shot_id"]} / candidate keypoints')
            shot["diagram"] = f'{shot["shot_id"]}.png'
            cv2.imwrite(str(output / shot["diagram"]), diagram)
            for point in shot["points"]:
                evidence = read_frame(cap, point["frame_index"])
                cx, cy = int(point["x"]), int(point["y"])
                cv2.circle(evidence, (cx, cy), 16, (255, 255, 255), 2, cv2.LINE_AA)
                evidence_name = f'{shot["shot_id"]}_{point["name"]}_frame-{point["frame_index"]:05d}.jpg'
                cv2.imwrite(str(output / evidence_name), evidence)
                point["evidence_image"] = evidence_name
                flattened.append(dict(shot_id=shot["shot_id"], **point))
        result = dict(
            scene=Path(tracks_path).parent.name, width=first.shape[1], height=first.shape[0],
            source_tracks=str(tracks_path), source_video=str(video_path),
            coordinate_system="source_image_pixels_xy_origin_top_left",
            method="median5_motion_rest_segmentation_RDP_geometric_event_candidates",
            rest_window_seconds=.35, movement_gap_seconds=.60,
            minimum_points_for_a_moving_path=3,
            contact_ground_truth_available=False,
            notes=[
                "p1 is stationary only when preceding stationary evidence is present.",
                "p2..pn are ordered geometry points. Contact types require human confirmation.",
                "A straight path gets a midpoint named path_sample, not an invented impact.",
                "No points are generated for an entirely stationary or missing trajectory.",
                "Orange points use tracker estimates marked invisible by the model.",
            ],
            table_polygon=polygon.tolist() if polygon is not None else None,
            trajectory_frames=len(rows), shot_count=len(paths), shots=paths,
        )
        (output / "keypoints.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        fields = (list(flattened[0]) if flattened else
                  ["shot_id", "name", "kind", "frame_index", "time_sec", "x", "y"])
        with (output / "keypoints.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flattened)
        return result
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = process_scene(args.tracks, args.video, args.output)
    print(json.dumps({"scene": result["scene"], "shot_count": result["shot_count"]}))


if __name__ == "__main__":
    main()
