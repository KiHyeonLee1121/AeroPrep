import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from aeroprep.backup import BackupError, inspect_backup, inspect_backups


class BackupTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def backup(
        self, name="task.zip", *, media=None, manifest=None, data=None, jobs=None, annotations=None
    ):
        media = {"img10.jpg": b"ten", "img2.jpg": b"two"} if media is None else media
        if jobs is None:
            jobs = [{"type": "annotation", "start_frame": 0, "stop_frame": len(media) - 1}]
        if annotations is None:
            annotations = [{
                "shapes": [{
                    "frame": 0, "type": "polygon", "label": "panel",
                    "points": [1, 1, 3, 1, 2, 3],
                }],
                "tags": [], "tracks": [],
            }]
        task = {
            "version": "1.0", "name": name, "jobs": jobs,
            "labels": [{"name": "panel", "type": "polygon"}],
            "data": {"sorting_method": "lexicographical", **(data or {})},
        }
        path = self.root / name
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("task.json", json.dumps(task))
            archive.writestr("annotations.json", json.dumps(annotations))
            for filename, content in media.items():
                archive.writestr(f"data/{filename}", content)
            if manifest is not None:
                rows = [{"version": "1.0"}, {"type": "images"}]
                rows.extend({
                    "name": path.removesuffix(".jpg"), "extension": ".jpg", "width": 640, "height": 480
                } for path in manifest)
                archive.writestr("data/manifest.jsonl", "\n".join(map(json.dumps, rows)))
        return path

    def test_manifest_order_and_job_frame_number(self):
        task = inspect_backup(self.backup(
            media={"roof/img10.jpg": b"ten", "roof/img2.jpg": b"two"},
            manifest=["roof/img2.jpg", "roof/img10.jpg"],
            data={"sorting_method": "predefined"},
            jobs=[{"start_frame": 0, "stop_frame": 0}, {"start_frame": 1, "stop_frame": 1}],
            annotations=[{"shapes": []}, {"shapes": [
                {"type": "rectangle", "frame": 1, "label": "panel", "points": [0, 1, 3, 4]}
            ]}],
        ))
        self.assertEqual(task["frames"][0]["path"], "data/roof/img2.jpg")
        self.assertEqual(task["frames"][1]["path"], "data/roof/img10.jpg")
        self.assertEqual(task["frames"][1]["annotations"][0]["job_index"], 1)
        self.assertEqual(task["frames"][0]["width"], 640)
        self.assertEqual(task["unlabeled_frames"], [0])

    def test_lexicographical_order_with_manifest(self):
        task = inspect_backup(self.backup(manifest=["img2.jpg", "img10.jpg"]))
        self.assertEqual(task["frames"][0]["path"], "data/img10.jpg")
        self.assertEqual(task["class_counts"], {"panel": 1})

    def test_duplicate_images_across_backups(self):
        first = self.backup("a.zip")
        second = self.backup("b.zip", media={"different.jpg": b"ten"})
        report = inspect_backups([first, second])
        self.assertEqual(report["errors"], [])
        matches = report["exact_duplicate_groups"][0]["frames"]
        self.assertEqual([item["path"] for item in matches], ["data/img10.jpg", "data/different.jpg"])

    def test_missing_original_does_not_fall_back_to_path_sort(self):
        path = self.backup(manifest=["img2.jpg", "missing.jpg"])
        with self.assertRaisesRegex(BackupError, "Manifest image is missing"):
            inspect_backup(path)

    def test_random_order_requires_manifest(self):
        with self.assertRaisesRegex(BackupError, "require a manifest"):
            inspect_backup(self.backup(data={"sorting_method": "random"}))

    def test_filename_escape_rejected(self):
        with self.assertRaisesRegex(BackupError, "Invalid ZIP path"):
            inspect_backup(self.backup(media={"../outside.jpg": b"bytes"}))

    def test_reports_invalid_coordinates_and_deleted_frames(self):
        task = inspect_backup(self.backup(
            data={"deleted_frames": [1]},
            annotations=[{"shapes": [
                {"type": "polygon", "frame": 0, "label": "panel", "points": [0, 1, 2]}
            ]}],
        ))
        self.assertTrue(task["frames"][1]["deleted"])
        self.assertEqual(task["unlabeled_frames"], [])
        self.assertEqual(task["warnings"][0]["frame"], 0)

    def test_cli_reports_valid_and_missing_backups(self):
        first = self.backup()
        report_file = self.root / "report.json"
        result = subprocess.run(
            [sys.executable, "-m", "aeroprep", "inspect", str(first),
             str(self.root / "missing.zip"), "--report", str(report_file)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertEqual(len(report["tasks"]), 1)
        self.assertEqual(len(report["errors"]), 1)
