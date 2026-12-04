"""Local prediction adapters and COCO metrics for paired simulated conditions."""

from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .imaging import transform
from .integrity import verify


def predictor(path, model_input):
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        names = json.loads(path.with_suffix(".names.json").read_text("utf-8"))
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Expected ordered unique class names in model.names.json.")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (inp,) = session.get_inputs()
        shape = inp.shape
        size = model_input["width"], model_input["height"]
        if (
            len(shape) != 4
            or any(isinstance(a, int) and a != b for a, b in zip(shape, (1, 3, size[1], size[0])))
            or inp.type != "tensor(float)"
        ):
            raise ValueError("ONNX needs an RGB float32 NCHW input matching the profile.")

        def predict(image):
            w, h = image.size
            sx, sy, dx, dy = transform((w, h), model_input)
            canvas = Image.new("RGB", size, (114, 114, 114))
            canvas.paste(image.resize((round(w * sx), round(h * sy)), Image.Resampling.BILINEAR), (dx, dy))
            data = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
            (result,) = session.run(None, {inp.name: data})
            if result.ndim == 3 and result.shape[0] == 1:
                result = result[0]
            if result.ndim != 2 or result.shape[1] != 6 or not np.isfinite(result).all():
                raise ValueError("Expected post-NMS [N,6] xyxy, confidence, class index.")
            for x, y, u, v, score, idx in result.tolist():
                if score < 0.001:
                    continue
                if not 0 <= idx < len(names) or idx != int(idx) or score > 1:
                    raise ValueError("Invalid prediction class or score.")
                yield (
                    names[int(idx)],
                    score,
                    [
                        max(0, (x - dx) / sx),
                        max(0, (y - dy) / sy),
                        min(w, (u - dx) / sx),
                        min(h, (v - dy) / sy),
                    ],
                    None,
                )

        return predict, names, False
    if path.suffix.lower() != ".pt":
        raise ValueError("Expected a local .pt or .onnx model.")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    from ultralytics import YOLO

    model = YOLO(str(path))
    if model.task not in ("detect", "segment"):
        raise ValueError("Expected a detection or instance segmentation model.")

    def predict(image):
        (result,) = model.predict(
            image,
            device="cpu",
            verbose=False,
            conf=0.001,
            max_det=100,
            imgsz=(model_input["height"], model_input["width"]),
            rect=False,
            retina_masks=True,
        )
        for i, (coords, score, idx) in enumerate(
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())
        ):
            mask = None
            if result.masks is not None:
                from pycocotools.mask import encode

                mask = encode(np.asfortranarray(result.masks.data[i].cpu().numpy().astype("uint8")))
            yield model.names[int(idx)], score, coords, mask

    return predict, list(model.names.values()), model.task == "segment"


def metrics(doc, predictions, kind, threshold):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt, dt = COCO(), COCO()
    with redirect_stdout(StringIO()):
        gt.dataset = dict(doc, info={})
        gt.createIndex()
        # COCO loadRes uses bbox area for masks when both bbox and mask are supplied.
        rows = [dict(r) for r in predictions if kind == "bbox" or "segmentation" in r]
        if kind == "segm":
            for r in rows:
                r.pop("bbox", None)
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt.dataset = dict(doc, annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, kind)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    counts = defaultdict(lambda: [0, 0, 0])
    for item in ev.evalImgs:
        if item is None or item["aRng"] != ev.params.areaRng[0]:
            continue
        eligible = np.asarray(item["dtScores"]) >= threshold
        valid = eligible & ~np.asarray(item["dtIgnore"][0], dtype=bool)
        matches = item["dtMatches"][0] > 0
        v = counts[item["category_id"]]
        v[0] += int((matches & valid).sum())
        v[1] += int((~matches & valid).sum())
        v[2] += int((~item["gtIgnore"].astype(bool)).sum())

    def rates(tp, fp, n):
        return dict(
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / n if n else None,
            miss_rate=(n - tp) / n if n else None,
            truth=n,
            tp=tp,
            fp=fp,
        )

    totals = [sum(v[i] for v in counts.values()) for i in range(3)]
    return dict(
        **rates(*totals),
        mAP=float(ev.stats[0]) if ev.stats[0] >= 0 else None,
        AP50=float(ev.stats[1]) if ev.stats[1] >= 0 else None,
        per_class={c["name"]: rates(*counts[c["id"]]) for c in doc["categories"]},
    )


def evaluate(archive, model_path, threshold=0.25, tick=lambda: None):
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid confidence threshold.")
    with ZipFile(archive) as z:
        verify(z, tick)
        inventory = sha256(z.read("integrity.json")).hexdigest()
        report = json.loads(z.read("split-report.json"))
        settings = report.get("derivation", {})
        if settings.get("mode") != "stress" or "baseline" not in settings["conditions"]:
            raise ValueError("Choose a simulated COCO evaluation archive with baseline.")
        doc = json.loads(z.read(f"annotations/instances_{settings['split']}.json"))
        provenance = {v["image"]: v for v in json.loads(z.read("provenance.json"))}
        predict, names, segmentation = predictor(model_path, settings["model_input"])
        cats = {c["name"]: c["id"] for c in doc["categories"]}
        if set(names) != set(cats):
            raise ValueError("Model class names must match the dataset's canonical class names.")
        levels = {}
        groups, labels, predictions = defaultdict(list), defaultdict(list), defaultdict(list)
        for ann in doc["annotations"]:
            labels[ann["image_id"]].append(ann)
        for sample in doc["images"]:
            tick()
            name = sample["file_name"]
            transform_info = provenance[name]["transform"]
            cond = transform_info.get("group", transform_info["condition"])
            levels[cond] = dict(
                condition=transform_info["condition"],
                severity=0 if cond == "baseline" else transform_info["severity"],
            )
            groups[cond].append(sample)
            with Image.open(BytesIO(z.read(name))) as im:
                for label, score, (x, y, u, v), mask in predict(im.convert("RGB")):
                    if u <= x or v <= y:
                        continue
                    det = dict(
                        image_id=sample["id"], category_id=cats[label], score=score, bbox=[x, y, u - x, v - y]
                    )
                    if mask is not None:
                        det["segmentation"] = mask
                    predictions[cond].append(det)
    results = {}
    for cond, samples in groups.items():
        tick()
        truth = [ann for sample in samples for ann in labels[sample["id"]]]
        subset = dict(images=samples, categories=doc["categories"], annotations=truth)
        results[cond] = dict(bbox=metrics(subset, predictions[cond], "bbox", threshold))
        if segmentation and all("segmentation" in a for a in truth):
            results[cond]["segm"] = metrics(subset, predictions[cond], "segm", threshold)
    feedback = []
    for cond, result in results.items():
        for kind, scores in result.items():
            base = results["baseline"][kind]
            scores["delta_mAP"] = (
                scores["mAP"] - base["mAP"] if scores["mAP"] is not None and base["mAP"] is not None else None
            )
            for label, m in scores["per_class"].items():
                recall = base["per_class"][label]["recall"]
                if m["recall"] is not None and recall is not None and m["recall"] < recall:
                    feedback.append(
                        dict(class_name=label, **levels[cond], metric=kind, recall_drop=recall - m["recall"])
                    )
    with open(model_path, "rb") as fp:
        model_hash = file_digest(fp, "sha256").hexdigest()
    return dict(
        results=results,
        levels=levels,
        feedback=feedback,
        model_sha256=model_hash,
        class_names=names,
        simulation=settings,
        inventory_sha256=inventory,
        runtime_versions={
            name: version(name)
            for name in (
                "Pillow",
                "numpy",
                "pycocotools",
                "onnxruntime" if Path(model_path).suffix.lower() == ".onnx" else "ultralytics",
            )
        },
        prediction_confidence_floor=0.001,
        split=settings["split"],
        manifest=report["manifest"],
        threshold=threshold,
        iou_for_rates=0.5,
        method="Paired simulated evaluation; COCO AP at IoU .50:.95, max 100 detections/image.",
    )
