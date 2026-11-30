import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

from aeroprep.audit import run
from aeroprep.coverage import interval
from aeroprep.imaging import coordinate_image, geometry, measure, quality, transform
from aeroprep.audit_config import DEFAULT_MODEL


def image_bytes(image, fmt="PNG", **args):
    stream = io.BytesIO()
    image.save(stream, fmt, **args)
    return stream.getvalue()


def box(label, coords, frame=0):
    return dict(type="rectangle", label=label, points=coords, frame=frame)


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pixel = image_bytes(Image.new("RGB", (64, 64), "gray"))
        self.model = dict(DEFAULT_MODEL, width=64, height=64, allow_upscale=False)
        self.goal = dict(class_name="rust", view="oblique", object_short_side_px={"lt": 10},
                         min_unique_images=30, min_confirmed_sites=3)

    def archive(self, name, media, objects=(), deleted=()):
        path = self.root/name
        task = dict(version="1.0", name=name, labels=[dict(name=c, type="any") for c in ("rust", "moss")],
                    jobs=[dict(start_frame=0, stop_frame=len(media)-1)],
                    data=dict(sorting_method="lexicographical", deleted_frames=deleted))
        with ZipFile(path, "w") as z:
            z.writestr("task.json", json.dumps(task))
            z.writestr("annotations.json", json.dumps([{"shapes": objects}]))
            for fn, content in media.items():
                z.writestr("data/"+fn, content)
        return path

    def audit(self, paths, meta=(), out="out", goals=None):
        profile = self.root/"profile.json"
        profile.write_text(json.dumps(dict(version=1, model_input=self.model,
                                           coverage_goals=[self.goal] if goals is None else goals)))
        sidecar = self.root/"meta.csv"
        with sidecar.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["archive", "path", "view", "site_id", "review"])
            w.writerows(meta)
        target = self.root/out
        status = run(Namespace(backups=paths, profile=profile, metadata=sidecar, out=target))
        return status, json.loads((target/"audit.json").read_text(encoding="utf-8"))

    def test_duplicate_rename_and_multiclass(self):
        objects = [box("rust", [0, 0, 16, 16]), box("moss", [30, 30, 34, 34])]
        a = self.archive("a.zip", {"same.png": self.pixel}, objects)
        b = self.archive("b.zip", {"renamed.png": self.pixel}, objects)
        meta = [(a, "data/same.png", "oblique", "A", ""), (b, "data/renamed.png", "oblique", "A", "")]
        status, data = self.audit([b, a], meta)
        group = data["combined"]
        self.assertEqual((status, group["unique_files"], group["sites"]), (0, 1, 1))
        self.assertEqual(group["goals"][0]["known"], 0)
        self.assertFalse(group["conflicts"])
        self.assertEqual(self.audit([a, b], meta, out="reverse")[1]["combined"], group)
        self.assertTrue((self.root/"out/report.html").exists())

    def test_conflicting_duplicate(self):
        a = self.archive("a.zip", {"image.png": self.pixel}, [box("rust", [0, 0, 5, 5])])
        b = self.archive("b.zip", {"image.png": self.pixel}, [box("moss", [0, 0, 5, 5])])
        meta = [(p, "data/image.png", "oblique", "A", "") for p in (a, b)]
        _, data = self.audit([a, b], meta)
        self.assertEqual(data["combined"]["goals"][0]["unknown"], 1)
        self.assertEqual(data["combined"]["conflicts"][0]["iou"], 1)

    def test_review_background_and_corrupt(self):
        media = {"a.png": self.pixel, "b.png": image_bytes(Image.new("RGB", (24, 24))),
                 "c.png": b"not an image", "d.png": self.pixel}
        a = self.archive("a.zip", media, deleted=[3])
        status, data = self.audit([a], [(a, "data/a.png", "", "", "verified_background")])
        self.assertEqual(status, 1)
        self.assertEqual([r["background"] for r in data["images"][:2]],
                         ["verified_background", "unreviewed"])
        self.assertEqual(data["combined"]["states"]["deleted"], 1)
        self.assertEqual(data["combined"]["goals"][0]["unknown"], 2)

    def test_coverage_bounds_and_sites(self):
        self.assertEqual(interval(8, 0, 30)["minimum_missing"], 22)
        self.assertEqual(interval(8, 25, 30)["status"], "review_first")
        media = {f"{i:03}.png": image_bytes(Image.new("RGB", (16, 16), (i, 0, 0))) for i in range(100)}
        a = self.archive("a.zip", media, [box("rust", [1, 1, 4, 4], i) for i in range(100)])
        _, data = self.audit([a], [(a, "data/"+p, "oblique", "field", "reviewed") for p in media])
        g = data["combined"]["goals"][0]
        self.assertEqual((g["known"], g["sites"], g["site_status"]), (100, 1, "short"))

    def test_pixels_geometry_and_rotation(self):
        image = Image.new("L", (4000, 3000))
        pts = [(0, 0), (50, 0), (50, 25), (0, 25)]
        obj = measure(pts, image, DEFAULT_MODEL, True)
        self.assertEqual(obj["input_wh"], [8, 4])
        self.assertEqual(obj["mask_pixels"], 32)
        thin = measure([(0, 0), (50, 0), (50, .1), (0, .1)], image, DEFAULT_MODEL, True)
        self.assertEqual(thin["mask_pixels"], 0)
        self.assertEqual(transform((10, 5), self.model), (1, 1, 27, 29))
        for coords, reason in (([0, 0, 20, 0, 0, 15], None), ([0, 0, 21, 0, 0, 15], "outside_image"),
                               ([0, 0, 9, 9, 0, 9, 9, 0], "self_intersection"), ([0, 0, 5, 5, 10, 10], "zero_area")):
            self.assertEqual(geometry(dict(type="polygon", points=coords), (20, 15), "any")[1], reason)
        exif = Image.Exif()
        exif[274] = 6
        with Image.open(io.BytesIO(image_bytes(Image.new("RGB", (30, 20)), "JPEG", exif=exif))) as im:
            upright, ok = coordinate_image(im, (20, 30))
            self.assertTrue(ok)
            self.assertEqual(upright.size, (20, 30))
            self.assertFalse(coordinate_image(im, (None, None))[1])

    def test_texture_blur_and_noise(self):
        pattern = ((np.indices((128, 128))//12).sum(axis=0) % 2*180+30).astype("uint8")
        sharp = Image.fromarray(pattern)
        blurred = sharp.filter(ImageFilter.GaussianBlur(3))
        self.assertLess(quality(blurred)["tenengrad"], quality(sharp)["tenengrad"])
        self.assertEqual(quality(Image.new("L", (128, 128), 100))["focus"], "insufficient_evidence")
        noise = Image.fromarray(np.random.default_rng(42).integers(0, 256, (128, 128), dtype="uint8"))
        self.assertEqual(quality(noise)["focus"], "insufficient_evidence")
        sharp.paste(blurred.crop((32, 32, 64, 64)), (32, 32))
        obj = measure([(40, 40), (56, 40), (56, 56), (40, 56)], sharp, self.model, True)
        self.assertLess(obj["quality"]["tenengrad"], quality(sharp)["tenengrad"])

    def test_metadata_conflicts_and_distance(self):
        a = self.archive("a.zip", {"i.png": self.pixel}, [box("rust", [0, 0, 5, 5])])
        b = self.archive("b.zip", {"i.png": self.pixel}, [box("rust", [0, 0, 5, 5])])
        goal = {**self.goal, "min_surface_distance_m": 5}
        _, data = self.audit([a, b], [(a, "data/i.png", "oblique", "A", ""),
                             (b, "data/i.png", "nadir", "B", "")], goals=[goal])
        self.assertEqual(data["combined"]["goals"][0]["unknown"], 1)
        self.assertEqual({d["field"] for d in data["combined"]["metadata_conflicts"]}, {"view", "site_id"})
        self.assertEqual(data["combined"]["sites"], 0)

    def test_no_profile_partial_archive_and_output_path(self):
        a = self.archive("a.zip", {"photo.png": self.pixel})
        args = Namespace(backups=[a, self.root/"absent.zip"], profile=None,
                         metadata=None, out=self.root/"results")
        self.assertEqual(run(args), 1)
        report = json.loads((args.out/"audit.json").read_text(encoding="utf-8"))
        self.assertTrue(report["partial"])
        self.assertTrue(report["profile"]["input_assumed"])
        self.assertFalse(report["combined"]["goals"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            run(args)
