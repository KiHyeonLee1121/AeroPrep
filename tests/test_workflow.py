import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from aeroprep import dataset, project
from aeroprep.matching import evidence


def backup(path, colors, label="panel", offset=0):
    task = dict(version="1.0", name=path.stem, labels=[dict(name=label, type="polygon")],
                data=dict(sorting_method="lexicographical"), jobs=[dict(start_frame=0, stop_frame=len(colors)-1)])
    annotations = []
    with ZipFile(path, "w") as z:
        z.writestr("task.json", json.dumps(task))
        for i, color in enumerate(colors):
            buf = io.BytesIO()
            Image.new("RGB", (80, 40), (color, 80, 120)).save(buf, "PNG")
            z.writestr(f"data/{i}.png", buf.getvalue())
            annotations.append(dict(frame=i, type="polygon", label=label,
                               points=[offset, 0, 40, 0, 40, 20, offset, 20]))
        z.writestr("annotations.json", json.dumps([{"shapes": annotations}]))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = project.new_project()
        self.a = self.root/"a.zip"
        backup(self.a, range(8))
        project.import_archive(self.p, self.a)
        for i, row in enumerate(self.p["images"].values()):
            row["site"] = str(i//2)

    def test_merge_and_roundtrip(self):
        b = self.root/"b.zip"
        backup(b, [0], "roof")
        project.import_archive(self.p, b)
        self.assertEqual(len(self.p["images"]), 8)
        row = next(iter(self.p["images"].values()))
        self.assertIsNone(project.selected(self.p, row))
        with self.assertRaisesRegex(ValueError, "Confirm"):
            dataset.plan(self.p, [70, 15, 15], 17)
        project.set_mapping(self.p, str(b), "roof", "panel")
        self.assertEqual(project.selected(self.p, row), 0)
        row["chosen"] = 1
        project.save(self.p, self.root/"p.json")
        restored = project.load(self.root/"p.json")
        self.assertEqual(project.selected(restored, next(iter(restored["images"].values()))), 1)
        backup(self.a, [233])
        with self.assertRaises((ValueError, KeyError)):
            dataset.export(self.p, self.root/"bad.zip", "COCO", [1, 1, 1], 42)
        self.assertFalse((self.root/"bad.zip").exists())

    def test_exports_and_frozen_membership(self):
        splits = {}
        for fmt in dataset.FORMATS:
            path = self.root/(fmt+".zip")
            report = dataset.export(self.p, path, fmt, [60, 20, 20], 4)
            splits = report["assignments"]
            with ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(json.loads(z.read("provenance.json"))), 8)
                self.assertEqual(len({v["site"] for v in splits.values()}), 4)
                self.assertEqual(sum(v["sites"] for v in report["stats"].values()), 4)
                if fmt == "COCO":
                    doc = json.loads(z.read("annotations/instances_train.json"))
                    ann = doc["annotations"][0]
                    self.assertEqual((ann["area"], ann["bbox"]), (800, [0, 0, 40, 20]))
                    self.assertIn(doc["images"][0]["file_name"], z.namelist())
                else:
                    name = next(n for n in z.namelist() if n.endswith(".txt"))
                    vals = z.read(name).decode().split()
                    if fmt == "YOLO Detection":
                        self.assertEqual(list(map(float, vals)), [0, .25, .25, .5, .5])
                    else:
                        self.assertEqual(len(vals), 9)
        fixed = dataset.frozen_report(path)
        b = self.root/"more.zip"
        backup(b, [140])
        project.import_archive(self.p, b)
        k = next(reversed(self.p["images"]))
        self.p["images"][k]["site"] = next(iter(fixed.values()))
        report, _ = dataset.plan(self.p, [60, 20, 20], 99, fixed)
        self.assertEqual(report["reserved_from_test_sites"], [k])
        self.assertEqual({k for k, a in report["assignments"].items() if a["split"] == "test"}, set(fixed))
        self.p["images"][next(iter(fixed))]["excluded"] = True
        with self.assertRaisesRegex(ValueError, "fixed test"):
            dataset.plan(self.p, [60, 20, 20], 99, fixed)

    def test_candidates_and_geometric_evidence(self):
        grid = np.random.default_rng(21).integers(0, 256, (16, 16), dtype="uint8")
        p = project.new_project()
        for i, desc in enumerate((grid, np.rot90(grid), np.zeros_like(grid))):
            p["images"][str(i)] = dict(descriptor=desc.ravel().tolist(), site="", excluded=False)
        pairs = project.candidates(p)
        self.assertEqual([k for k, s in pairs], [("0", "1")])
        p["rejected"] = [["0", "1"]]
        self.assertEqual(project.candidates(p), [])
        pixels = np.random.default_rng(14).integers(0, 256, (240, 240), dtype="uint8")
        im = Image.fromarray(pixels)
        shifted = Image.fromarray(np.roll(pixels, 16, axis=1))
        matches, inliers = evidence(im, shifted)
        self.assertGreater(inliers, 8)
        self.assertLessEqual(inliers, matches)
