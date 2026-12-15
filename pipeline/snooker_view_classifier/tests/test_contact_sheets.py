from pathlib import Path
import csv
import tempfile
import unittest

from PIL import Image

from snooker_view_classifier.contact_sheets import create_contact_sheets


class ContactSheetTests(unittest.TestCase):
    def test_creates_one_sheet_per_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames"
            labels = root / "labels.csv"
            rows = []
            for index, label in enumerate(("overhead_clean", "other_view"), start=1):
                scene = f"scene-{index:04d}"
                frame_dir = frames / scene
                frame_dir.mkdir(parents=True)
                Image.new("RGB", (80, 45), color=(index * 50, 10, 10)).save(
                    frame_dir / "frame-02-r50.jpg"
                )
                rows.append({"scene": scene, "label": label, "cluster": index})
            with labels.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("scene", "label", "cluster"))
                writer.writeheader()
                writer.writerows(rows)
            outputs = create_contact_sheets(labels, frames, root / "sheets", columns=2)
            self.assertEqual(len(outputs), 2)
            self.assertTrue(all(path.is_file() for path in outputs))
