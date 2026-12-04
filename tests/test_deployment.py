import copy
import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec
from zipfile import ZipFile

import numpy as np
from PIL import Image

from aeroprep import analysis, audit_config, dataset, deployment, derivatives, evaluation, flight
from aeroprep import project, reliability, site_graph
from test_workflow import backup


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.data = project.new_project()
        self.archive = self.dir / "images.zip"
        backup(self.archive, range(8))
        project.import_archive(self.data, self.archive)
        self.keys = list(self.data["images"])
        for i, key in enumerate(self.keys):
            self.data["images"][key]["site"] = f"site-{i // 2}"
        self.cfg = deployment.template()
        self.cfg.update(
            image_px=[200, 100],
            intrinsics_px=[100, 100, 100, 50],
            distance_m=[10, 10],
            incidence_deg=[0, 0],
            objects_m={"panel": [2, 1]},
        )
        del self.cfg["fov_deg"]
        self.cfg["model_input"].update(width=100, height=50)
        self.cfg["coverage_goals"] = [
            dict(
                class_name="panel",
                min_unique_images=10,
                min_confirmed_sites=5,
                min_sessions=3,
                min_surface_distance_m=5,
                incidence_deg=[10, 60],
            )
        ]

    def test_geometry_and_audit_profile(self):
        (r,) = deployment.project_geometry(self.cfg)
        self.assertEqual(r["native_wh"], [20, 10])
        self.assertEqual(r["input_wh"], [10, 5])
        self.assertEqual(r["surface_footprint_m"], [[-10, -5], [10, -5], [10, 5], [-10, 5]])
        self.cfg["incidence_deg"] = [45, 45]
        self.assertLess(deployment.project_geometry(self.cfg)[0]["input_wh"][1], 5)
        self.cfg["incidence_deg"] = [80, 80]
        self.assertIsNone(deployment.project_geometry(self.cfg)[0]["surface_footprint_m"])
        path = self.dir / "profile.json"
        project.save(self.cfg, path)
        self.assertEqual(audit_config.profile(path)["coverage_goals"], self.cfg["coverage_goals"])
        with self.assertRaises(ValueError):
            deployment.validate(dict(self.cfg, fov_deg=[90, 60]))

    def test_clock_alignment_and_missing_conditions(self):
        csv_path = self.dir / "flight.csv"
        csv_path.write_text("time_s,altitude_msl_m,view,session\n100,14,oblique,flight-1\n")
        for i, key in enumerate(self.keys[:2]):
            self.data["images"][key]["sources"][0]["capture"] = dict(capture_epoch_s=10 + i)
        r = flight.integrate(self.data, csv_path, str(self.archive), 90.1, 0.2)
        self.assertEqual(r["matched"], 1)
        row = self.data["images"][self.keys[0]]
        meta, _ = flight.metadata(row)
        self.assertEqual(meta["altitude_msl_m"], 14)
        self.assertNotIn("surface_distance_m", meta)
        item = next(iter(row["flight"].values()))["view"]
        self.assertAlmostEqual(item["delta_s"], -0.1)
        flight.integrate(self.data, csv_path, str(self.archive), 95, 0.1)
        self.assertNotIn("session", flight.metadata(row)[0])
        csv_path.write_text("sha256,surface_distance_m\nunknown,3\n")
        with self.assertRaisesRegex(ValueError, "archive"):
            flight.integrate(self.data, csv_path, str(self.archive))

    def test_profile_to_coverage_guide_budget(self):
        path = self.dir / "metadata.csv"
        with path.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["sha256", "surface_distance_m", "incidence_deg", "session", "lighting"])
            for k in self.keys[:3]:
                writer.writerow([k, 6, 30, "flight-1", "low"])
        flight.integrate(self.data, path, str(self.archive))
        r = analysis.analyze(self.data, self.cfg, ("class", "lighting", "angle"))
        self.assertEqual(sum(x["images"] for x in r["matrix"]), 8)
        self.assertEqual(r["goals"][0]["known"], 3)
        self.assertEqual(r["guide"][0]["missing"]["images"], [2, 7])
        self.assertEqual(r["guide"][0]["missing"]["sites"], [1, 3])
        self.assertEqual(r["guide"][0]["missing"]["sessions"], [0, 2])
        original = copy.deepcopy(self.data)
        subset = analysis.subset(self.data, self.cfg, 3, exclude=self.keys[:1])
        self.assertEqual(len(subset["selected"]), 3)
        self.assertNotIn(self.keys[0], [v["sha256"] for v in subset["selected"]])
        tiny = analysis.subset(self.data, self.cfg, 8, 1)
        self.assertEqual(tiny["selected"], [])
        self.assertEqual(self.data, original)

    def test_graph_decisions_and_split_leakage(self):
        a, b, c = self.keys[:3]
        site_graph.decide(self.data, [a, c], False)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            site_graph.decide(self.data, [b, c], True, self.data["images"][a]["site"])
        site_graph.decide(self.data, [a, b], True, "site-0")
        with self.assertRaises(ValueError):
            site_graph.assign(self.data, [b], "new-site")
        path = self.dir / "project.json"
        project.save(self.data, path)
        self.assertEqual(project.load(path)["confirmed_pairs"], [sorted([a, b])])
        for row in self.data["images"].values():
            row["flight"] = {"manual": {"session": {"value": "one-session"}}}
        report, _ = dataset.plan(self.data, [1, 1, 1], 17)
        self.assertEqual(reliability.leakage(self.data, report)["shared"][0]["field"], "session")
        self.assertEqual(dataset.plan(self.data, [1, 1, 1], 17)[0], report)
        for k in self.keys[:2]:
            self.data["images"][k]["flight"]["manual"]["environment"] = dict(value="coast")
        r, _ = dataset.plan(self.data, [1, 1, 1], 9, holdout=("environment", "coast"))
        self.assertEqual({k for k, v in r["assignments"].items() if v["split"] == "test"}, set(self.keys[:2]))

    def test_fixed_integrity_and_archive_tampering(self):
        dest = self.dir / "data.zip"
        report = dataset.export(self.data, dest, "COCO", [1, 1, 1], 42)
        fixed = dataset.frozen_report(dest)
        key = next(iter(fixed))
        row = self.data["images"][key]
        row["sources"][0]["objects"][0]["points"][0] = [1, 1]
        with self.assertRaisesRegex(ValueError, "label"):
            dataset.plan(self.data, [1, 1, 1], 42, fixed)
        changed, _ = dataset.plan(self.data, [1, 1, 1], 42)
        self.assertEqual(reliability.diff(report, changed)["labels_changed"], [key])
        with ZipFile(dest) as source, ZipFile(self.dir / "bad.zip", "w") as bad:
            for n in source.namelist():
                bad.writestr(n, b"corruption" if n.endswith(".png") else source.read(n))
        with self.assertRaisesRegex(ValueError, "hash"):
            dataset.frozen_report(self.dir / "bad.zip")

    @unittest.skipUnless(find_spec("shapely"), "tiling extra")
    def test_tiles_coordinates_background_lineage(self):
        obj = dict(id=1, points=[(0, 0), (20, 0), (20, 10), (0, 10)], type="polygon", box=[0, 0, 20, 10])
        (clipped,) = derivatives.tile_objects([obj], (10, 0, 30, 20))
        self.assertEqual(clipped["box"], [0, 0, 10, 10])
        self.assertAlmostEqual(clipped["retained_area_fraction"], 0.5)
        self.assertEqual(derivatives.tile_objects([obj], (20, 0, 30, 20)), [])
        cfg = dict(self.cfg["model_input"], width=16, height=16)
        for row in self.data["images"].values():
            for o in row["sources"][0]["objects"]:
                o.update(box=[2, 2, 5, 5], points=[[2, 2], [5, 2], [5, 5], [2, 5]])
        for fmt in dataset.FORMATS:
            path = self.dir / (fmt + ".zip")
            report = dataset.export(
                self.data, path, fmt, [1, 1, 1], 7, options=dict(mode="tiling", model_input=cfg)
            )
            with ZipFile(path) as z:
                entries = json.loads(z.read("provenance.json"))
                self.assertTrue(any(not e["object_lineage"] for e in entries))
                for e in entries:
                    self.assertEqual(e["split"], report["assignments"][e["sha256_original"]]["split"])
                    self.assertEqual(e["site"], report["assignments"][e["sha256_original"]]["site"])
                    if e["split"] != "train":
                        self.assertEqual(e["transform"]["kind"], "original")
                    if e["transform"]["kind"] == "tile" and fmt.startswith("YOLO"):
                        line = z.read(e["image"].replace("images/", "labels/").replace(".png", ".txt"))
                        self.assertTrue(all(0 <= float(v) <= 1 for v in line.split()[1:]))

    @unittest.skipUnless(find_spec("sahi"), "SAHI extra")
    def test_sahi_windows(self):
        native = derivatives.windows((937, 501), 300, 0.15)
        external = derivatives.windows((937, 501), 300, 0.15, "sahi")
        self.assertEqual(set(native), set(map(tuple, external)))

    def stress_zip(self):
        path = self.dir / "stress.zip"
        options = dict(
            mode="stress",
            conditions=list(derivatives.CONDITIONS),
            severity=0.6,
            seed=5,
            split="val",
            model_input=dict(self.cfg["model_input"], width=80, height=40),
        )
        return path, dataset.export(self.data, path, "COCO", [1, 1, 1], 42, options=options)

    def test_stress_geometry_and_atomic_cancel(self):
        path, r = self.stress_zip()
        with ZipFile(path) as z:
            rows = json.loads(z.read("provenance.json"))
            doc = json.loads(z.read("annotations/instances_val.json"))
            self.assertEqual(len(rows), r["stats"]["val"]["images"] * len(derivatives.CONDITIONS))
            for row, image, ann in zip(rows, doc["images"], doc["annotations"]):
                self.assertEqual(row["split"], "val")
                h = np.array(row["transform"]["homography"])
                points = np.array([[0, 0, 1], [40, 0, 1], [40, 20, 1], [0, 20, 1]]) @ h.T
                np.testing.assert_allclose(ann["segmentation"][0], (points[:, :2] / points[:, 2:]).ravel())
        count = 0

        def stop():
            nonlocal count
            count += 1
            if count == 3:
                raise RuntimeError("cancel")

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            dataset.export(self.data, self.dir / "cancel.zip", "COCO", [1, 1, 1], 5, tick=stop)
        self.assertFalse((self.dir / "cancel.zip").exists())

    @unittest.skipUnless(
        all(find_spec(m) for m in ("onnx", "onnxruntime", "pycocotools")), "evaluation extras"
    )
    def test_local_onnx_and_paired_coco_metrics(self):
        import onnx
        from onnx import helper, TensorProto

        path, r = self.stress_zip()
        # Deterministic contract fixture, never reported as field/model performance.
        tensor = helper.make_tensor("fixture", TensorProto.FLOAT, [1, 1, 6], [0, 0, 40, 20, 0.9, 0])
        node = helper.make_node("Constant", [], ["detections"], value=tensor)
        graph = helper.make_graph(
            [node],
            "fixture",
            [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, 40, 80])],
            [helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 1, 6])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        weights = self.dir / "fixture.onnx"
        onnx.save(model, weights)
        weights.with_suffix(".names.json").write_text('["panel"]')
        result = evaluation.evaluate(path, weights)
        self.assertAlmostEqual(result["results"]["baseline"]["bbox"]["mAP"], 1)
        self.assertLess(result["results"]["object_scale"]["bbox"]["delta_mAP"], 0)
        self.assertTrue(result["feedback"])

    @unittest.skipUnless(find_spec("pycocotools"), "COCO metrics extra")
    def test_mask_metric_distinguishes_wrong_geometry(self):
        d = dict(
            images=[dict(id=1, width=20, height=20)],
            categories=[dict(id=1, name="thing")],
            annotations=[
                dict(
                    id=1,
                    image_id=1,
                    category_id=1,
                    area=100,
                    bbox=[0, 0, 10, 10],
                    iscrowd=0,
                    segmentation=[[0, 0, 10, 0, 10, 10, 0, 10]],
                )
            ],
        )
        from pycocotools.mask import encode

        mask = np.zeros((20, 20), dtype="uint8")
        mask[10:, 10:] = 1
        det = dict(
            image_id=1,
            category_id=1,
            bbox=[0, 0, 10, 10],
            score=0.9,
            segmentation=encode(np.asfortranarray(mask)),
        )
        self.assertAlmostEqual(evaluation.metrics(d, [det], "bbox", 0.25)["mAP"], 1)
        self.assertEqual(evaluation.metrics(d, [det], "segm", 0.25)["miss_rate"], 1)

    def test_large_compressed_backup_and_batch_index(self):
        buf = BytesIO()
        Image.new("RGB", (4096, 3072), (30, 70, 90)).save(buf, "PNG")
        path = self.dir / "large.zip"
        with ZipFile(self.archive) as z, ZipFile(path, "w") as out:
            for name in z.namelist():
                out.writestr(name, buf.getvalue() if name == "data/0.png" else z.read(name))
        data = project.new_project()
        project.import_archive(data, path)
        self.assertTrue(any(r["sources"][0]["size"] == [4096, 3072] for r in data["images"].values()))
        rng = np.random.default_rng(4)
        data["images"] = {
            str(i): dict(site="", excluded=False, descriptor=rng.integers(0, 255, 256).tolist())
            for i in range(1000)
        }
        self.assertLess(len(site_graph.candidates(data)), 1000 * 64)

    @unittest.skipUnless(find_spec("mcap_ros2"), "MCAP extra")
    def test_mcap_offline_reader(self):
        from mcap_ros2.writer import Writer

        path = self.dir / "nav.mcap"
        with path.open("wb") as f:
            writer = Writer(f)
            schema = writer.register_msgdef(
                "sensor_msgs/msg/NavSatFix",
                "std_msgs/Header header\nsensor_msgs/NavSatStatus status\nfloat64 latitude\nfloat64 longitude\nfloat64 altitude\n"
                "================================================================================\nMSG: std_msgs/Header\nstring frame_id\n"
                "================================================================================\nMSG: sensor_msgs/NavSatStatus\nint8 status\n",
            )
            writer.write_message(
                "/fix",
                schema,
                dict(
                    header=dict(frame_id="gps"),
                    status=dict(status=0),
                    latitude=10.0,
                    longitude=20.0,
                    altitude=30.0,
                ),
                log_time=1000000000,
            )
            writer.finish()
        stamp, _, obs = next(flight.mcap_records(path))
        self.assertEqual(stamp, 1.0)
        self.assertEqual(obs["altitude_ellipsoid_m"], 30.0)
        self.assertNotIn("surface_distance_m", obs)

    def test_plain_image_project_and_audit(self):
        from argparse import Namespace
        from aeroprep import audit

        folder = self.dir / "capture"
        folder.mkdir()
        Image.new("RGB", (80, 60)).save(folder / "sample.png")
        p = project.new_project()
        project.import_archive(p, folder)
        (row,) = p["images"].values()
        row["site"] = "manual-site"
        with self.assertRaisesRegex(ValueError, "background"):
            dataset.plan(p, [1, 0, 0], 1)
        row["background"] = True
        path = self.dir / "plain.zip"
        dataset.export(p, path, "COCO", [1, 0, 0], 1)
        self.assertEqual(
            audit.run(Namespace(backups=[folder], profile=None, metadata=None, out=self.dir / "audit")), 0
        )
        with ZipFile(path) as z:
            from aeroprep.integrity import verify

            self.assertGreater(verify(z)["verified_members"], 0)

    @unittest.skipUnless(find_spec("pyulog"), "ULog extra")
    def test_ulog_timestamped_attitude(self):
        import struct

        path = self.dir / "attitude.ulg"

        def message(kind, body):
            return struct.pack("<HB", len(body), ord(kind)) + body

        name = b"vehicle_attitude"
        fmt = name + b":uint64_t timestamp;float[4] q;"
        path.write_bytes(
            b"ULog\x01\x12\x35"
            + struct.pack("<BQ", 1, 1000000)
            + message("F", fmt)
            + message("A", struct.pack("<BH", 0, 7) + name)
            + message("D", struct.pack("<HQffff", 7, 2000000, 1, 0, 0, 0))
        )
        stamp, _, fields = next(flight.ulog_records(path))
        self.assertEqual(stamp, 2)
        self.assertEqual(fields["pitch_deg"], 0)
        self.assertNotIn("incidence_deg", fields)

    def test_ambiguous_clock_sample_is_unknown(self):
        path = self.dir / "samples.csv"
        path.write_text("time_s,lighting,surface_distance_m\n10,low,2\n10,low,4\n12,day,6\n")
        k = self.keys[0]
        row = self.data["images"][k]
        row["sources"][0]["capture"] = dict(capture_epoch_s=10)
        flight.integrate(self.data, path, self.archive, tolerance_s=2)
        values, _ = flight.metadata(row)
        self.assertNotIn("surface_distance_m", values)
        self.assertEqual(values["lighting"], "low")
        row["sources"][0]["capture"]["capture_epoch_s"] = 11
        flight.integrate(self.data, path, self.archive, tolerance_s=2)
        self.assertNotIn("lighting", flight.metadata(row)[0])

    def test_multi_part_polygon_and_wrong_parent(self):
        if not find_spec("shapely"):
            self.skipTest("tiling extra")
        from aeroprep.integrity import verify
        from hashlib import sha256

        concave = dict(points=[(0, 0), (10, 0), (10, 10), (7, 10), (7, 2), (3, 2), (3, 10), (0, 10)])
        (pieces,) = derivatives.tile_objects([concave], (0, 4, 10, 8))
        self.assertEqual(len(pieces["rings"]), 2)
        original = self.dir / "export.zip"
        dataset.export(self.data, original, "COCO", [1, 1, 1], 123)
        with ZipFile(original) as z:
            contents = {n: z.read(n) for n in z.namelist()}
        provenance = json.loads(contents["provenance.json"])
        provenance[0]["split"] = "test" if provenance[0]["split"] != "test" else "train"
        contents["provenance.json"] = json.dumps(provenance).encode()
        inventory = json.loads(contents["integrity.json"])
        inventory["sha256"]["provenance.json"] = sha256(contents["provenance.json"]).hexdigest()
        contents["integrity.json"] = json.dumps(inventory).encode()
        altered = self.dir / "altered.zip"
        with ZipFile(altered, "w") as z:
            for name, data in contents.items():
                z.writestr(name, data)
        with ZipFile(altered) as z, self.assertRaisesRegex(ValueError, "split"):
            verify(z)

    def test_color_candidates_need_review(self):
        from aeroprep.imaging import color_signature

        pixels = np.zeros((40, 40, 3), dtype="uint8")
        pixels[:20, :, 0] = 255
        pixels[20:, :, 1] = 255
        signature = color_signature(Image.fromarray(pixels))
        p = project.new_project()
        for key in ("a", "b"):
            p["images"][key] = dict(excluded=False, site="", sources=[dict(color_signature=signature)])
        (edge,) = site_graph.candidates(p)
        self.assertIn("color", edge["evidence"])
        self.assertFalse(p["images"]["a"]["site"])

    def test_stress_sweep_shares_one_baseline_per_parent(self):
        path = self.dir / "sweep.zip"
        options = dict(
            mode="stress",
            conditions=["baseline", "defocus", "noise"],
            severities=[0.25, 0.75],
            model_input=self.cfg["model_input"],
            seed=9,
            split="val",
        )
        report = dataset.export(self.data, path, "COCO", [1, 1, 1], 42, options=options)
        parents = report["stats"]["val"]["images"]
        self.assertEqual(report["exported_counts"]["val"], parents * 5)
        self.assertEqual(report["simulated_geometry"]["baseline"]["images"], parents)
        with ZipFile(path) as z:
            records = json.loads(z.read("provenance.json"))
            levels = {r["transform"]["severity"] for r in records}
            self.assertEqual(levels, {0, 0.25, 0.75})
