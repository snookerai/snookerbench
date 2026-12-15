"""Exercise the actual portable export with tiny synthetic media, no model calls."""

import csv
import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

import package as export

FILTER_RUN = "overhead-filter-run"
TRACKING_RUN = "tracking-run"


class PackageTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_complete_package_preserves_labels_paths_and_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, packed = root / "source", root / "packed"
            clips = source / export.FULL / "clips"
            clips.mkdir(parents=True)
            for sid in ("scene-0001", "scene-0002"):
                subprocess.run([
                    "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=green:s=320x180:r=25:d=1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(clips / f"{sid}.mkv"),
                ], check=True)
            shutil.copy2(clips / "scene-0001.mkv", source / "original.mkv")
            times = source / export.FULL / "scenes.csv"
            times.write_text(
                "Timecode List:,00:00:01.000\n"
                "Scene Number,Start Frame,Start Time (seconds),End Frame,End Time (seconds)\n"
                "1,1,0.0,25,1.0\n2,26,1.0,50,2.0\n")
            annotation = source / export.DINO / "manual_annotation"
            annotation.mkdir(parents=True)
            state = dict(revision=5, categories=[
                dict(id="category-3", name="标准俯瞰", enabled=True, scope="primary"),
                dict(id="category-4", name="球员特写", enabled=True, scope="primary"),
            ], scenes={sid: dict(
                final_label="category-3" if sid.endswith("1") else "category-4",
                last_source="human", review_status="human_labeled", auxiliary_labels=[],
            ) for sid in ("scene-0001", "scene-0002")})
            export.dump(annotation / "annotation_state.json", state)
            for name in ("annotation_export.csv", "manual_labels.csv"):
                (annotation / name).write_text("scene,label\n")
            with sqlite3.connect(annotation / "audit.sqlite3") as conn:
                conn.execute("CREATE TABLE audit_events (id INTEGER)")
                conn.execute("INSERT INTO audit_events VALUES (1)")
            dino = source / export.DINO
            (dino / "view_labels.csv").write_text(
                "scene,cluster,label,prototype_score\nscene-0001,6,overhead,0.9\nscene-0002,1,player,0.8\n")
            filtered = dino / "overhead_filter" / FILTER_RUN
            filtered.mkdir(parents=True)
            export.dump(filtered / "run.json", dict(status="complete", completed=2))
            export.dump(filtered / "evaluation.json", {})
            labels = []
            for sid in state["scenes"]:
                labels.append(dict(
                    scene=sid, label="standard_overhead" if sid.endswith("1") else "nonstandard",
                    positive_fraction=1 if sid.endswith("1") else 0, mixed=False, needs_review=False,
                    human_conflict=False, geometry_warning=False, context=False))
            export.csv_write(filtered / "labels.csv", labels)
            for group in ("sampled_pure", "mixed", "needs_review"):
                (filtered / "collection" / group).mkdir(parents=True)
            (filtered / "collection/sampled_pure/scene-0001.mkv").symlink_to(clips / "scene-0001.mkv")
            tracking = source / export.FULL / "ball_tracking" / TRACKING_RUN / "scene-0001"
            tracking.mkdir(parents=True)
            track_rows = [
                dict(frame_index=i, relative_time_sec=i / 25, source_pts_sec=i / 25,
                     track_x=50 + 5 * i, track_y=90, segment_id=1, model_visible=True,
                     point_status="model_visible") for i in range(25)]
            export.csv_write(tracking / "tracks.csv", track_rows)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i",
                            str(clips / "scene-0001.mkv"), "-c", "copy",
                            str(tracking / "overlay.mp4")], check=True)
            (tracking / "review_frames").mkdir()
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i",
                            str(clips / "scene-0001.mkv"), "-frames:v", "1",
                            str(tracking / "review_frames/frame-00000.jpg")], check=True)
            before = (annotation / "annotation_state.json").read_bytes()
            snapshot = packed / "90_provenance/source_snapshot"
            export.snapshot(source, snapshot)
            shutil.copytree(source, packed / "00_source_archive", symlinks=True)
            export.build(packed, FILTER_RUN, TRACKING_RUN)
            self.assertEqual((annotation / "annotation_state.json").read_bytes(), before)
            status = json.loads((packed / "90_provenance/package_status.json").read_text())
            self.assertEqual(status["status"], "complete")
            self.assertEqual(status["scenes"], 2)
            self.assertEqual(status["human_reviewed"], 2)
            self.assertEqual(status["tracked_scenes"], 1)
            self.assertEqual(len(export.csv_rows(packed / "03_labels/all_scene_labels.csv")), 2)
            self.assertTrue((packed / "07_sequences/sampled_pure_sequence.mkv").is_file())
            self.assertTrue((packed / "06_keypoints/scene-0001/shot-01.png").is_file())
            link = packed / "00_source_archive" / export.DINO / "overhead_filter" / FILTER_RUN / "collection/sampled_pure/scene-0001.mkv"
            self.assertTrue(link.is_symlink())
            self.assertFalse(Path(link.readlink()).is_absolute())
            self.assertEqual(link.resolve(), (packed / "02_scene_clips/scene-0001.mkv").resolve())


if __name__ == "__main__":
    unittest.main()
