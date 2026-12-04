"""Deterministic site grouping, exact test membership and training formats."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

from . import reliability
from .flight import metadata
from .imaging import area
from .project import mapped, read_image, selected


SPLITS = ("train", "val", "test")
FORMATS = ("YOLO Detection", "YOLO Segmentation", "COCO")


def frozen_report(path):
    if not path:
        return None
    if Path(path).suffix.lower() == ".zip":
        with ZipFile(path) as z:
            report = json.loads(z.read("split-report.json"))
    else:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("version") != 1 or not isinstance(report.get("assignments"), dict):
        raise ValueError("Choose a previous AeroPrep split report or export ZIP.")
    return reliability.FixedSet(report)


def plan(project, ratios, seed, frozen=None, holdout=None):
    if reliability.contradictions(project):
        raise ValueError("Contradictory site review decisions.")
    if len(ratios) != 3 or any(not math.isfinite(x) or x < 0 for x in ratios) or sum(ratios) <= 0:
        raise ValueError("Enter three nonnegative split weights.")
    by_site = defaultdict(list)
    chosen = {}
    for key, row in project["images"].items():
        if row["excluded"]:
            continue
        idx = selected(project, row)
        name = row["sources"][0]["path"]
        if idx is None or not row["site"].strip():
            raise ValueError(f"Confirm a site and label source for {name}")
        source = row["sources"][idx]
        if source["errors"] or (not source["objects"] and not row["background"]):
            raise ValueError(f"Review source errors or confirm the background for {name}")
        chosen[key] = idx
        by_site[row["site"]].append(key)
    if not chosen:
        raise ValueError("No included images.")
    if holdout:
        if frozen is not None:
            raise ValueError("Clear the fixed set before designing a new holdout.")
        field,value = holdout
        if field not in {"site_id","environment","lighting","view","session"} or not value:
            raise ValueError("Invalid holdout condition.")
        hold_sites = {site for site,keys in by_site.items() if any(
            metadata(project["images"][k])[0].get(field)==value for k in keys)}
        if not hold_sites or len(hold_sites)==len(by_site):
            raise ValueError("Holdout needs matching sites and independent development sites.")
        frozen = {k:s for s in hold_sites for k in by_site[s]}
    fixed = frozen or {}
    if any(k not in chosen or project["images"][k]["site"] != site for k, site in fixed.items()):
        raise ValueError("A fixed test image is missing, excluded or assigned to a different site.")
    locked = getattr(frozen,"manifest",None)
    if locked and (locked["classes"]!=reliability.classes(project) or any(
            reliability.signature(project,k,chosen[k])!=locked["labels"][k] for k in fixed)):
        raise ValueError("A fixed test label or class index changed.")
    locked_sites = set(fixed.values())
    assignments = {k: dict(site=s, split="test") for k, s in fixed.items()}
    reserved = sorted(k for s in locked_sites for k in by_site[s] if k not in fixed)
    counts = Counter(test=len(fixed))
    targets = {s: w for s, w in zip(SPLITS, ratios) if w and (s != "test" or frozen is None)}
    sites = sorted(by_site.keys()-locked_sites,
                   key=lambda s: (-len(by_site[s]), sha256(f"{seed}/{s}".encode()).digest()))
    if len(sites) < len(targets) or (sites and not targets):
        raise ValueError(
            "Insufficient independent sites for the requested nonempty splits. Adjust split weights.")
    total = sum(len(by_site[s]) for s in sites)
    site_features = {s:reliability.strata(project,by_site[s],chosen) for s in sites}
    totals = Counter()
    for features in site_features.values():
        totals.update(features)
    distributions = {s:Counter() for s in targets}
    for i, site in enumerate(sites):
        empty = [s for s in targets if not counts[s]]
        options = empty if len(sites)-i == len(empty) else targets
        def deficit(s):
            share = targets[s]/sum(targets.values())
            f = site_features[site]
            balance = sum((share-distributions[s][k]/totals[k])*v for k,v in f.items())/max(1,sum(f.values()))
            return share-counts[s]/max(1,total)+balance
        split = max(options,key=deficit)
        distributions[split].update(site_features[site])
        counts[split] += len(by_site[site])
        assignments.update({k: dict(site=site, split=split) for k in by_site[site]})
    stats = {}
    for split in SPLITS:
        keys = [k for k, v in assignments.items() if v["split"] == split]
        objects = Counter(o["class"] for k in keys for o in mapped(
            project, project["images"][k]["sources"][chosen[k]]))
        stats[split] = dict(images=len(keys), sites=len(
            {assignments[k]["site"] for k in keys}), objects=dict(objects))
    settings = dict(ratios=list(ratios),seed=seed,holdout=holdout,algorithm="group-balance-v2")
    manifest = reliability.manifest(project,assignments,chosen,settings)
    if locked and locked["profile_digest"]!=manifest["profile_digest"]:
        raise ValueError("Fixed test deployment profile changed.")
    imbalance = {s:[list(k) for k in totals if not distributions[s][k]] for s in targets}
    return dict(version=1, seed=seed, ratios=list(ratios), assignments=assignments,
                manifest=manifest,missing_strata=imbalance,
                reserved_from_test_sites=reserved, stats=stats), chosen


def export(project, path, fmt, ratios, seed, frozen=None):
    if fmt not in FORMATS:
        raise ValueError("Unknown dataset format")
    report, choices = plan(project, ratios, seed, frozen)
    assignments = report["assignments"]
    classes = sorted({v for archive in project["archives"].values() for k, v in archive["mapping"].items()
                      if archive["labels"][k] != "tag"})
    cat = {name: i for i, name in enumerate(classes)}
    categories = [dict(id=i+1, name=n) for n, i in cat.items()]
    coco = {s: dict(images=[], annotations=[], categories=categories) for s in SPLITS}
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with ExitStack() as stack:
            out = stack.enter_context(ZipFile(temp, "w", ZIP_DEFLATED, allowZip64=True))
            archives = {}
            provenance = []
            annotation_id = 0
            for serial, (key, assignment) in enumerate(sorted(assignments.items()), 1):
                row = project["images"][key]
                src = row["sources"][choices[key]]
                if src["archive"] not in archives:
                    archives[src["archive"]] = stack.enter_context(ZipFile(src["archive"]))
                image = read_image(archives[src["archive"]], src, key)
                w, h = image.size
                split = assignment["split"]
                dest = f"images/{split}/{key}.png"
                with out.open(dest, "w", force_zip64=True) as fp:
                    image.save(fp, "PNG")
                provenance.append(dict(image=dest, sha256_original=key, selected_source=choices[key],
                                       sources=[{k: s[k] for k in ("archive", "task", "frame", "path", "objects", "tags", "errors")} for s in row["sources"]]))
                labels = []
                coco[split]["images"].append(dict(id=serial, width=w, height=h, file_name=dest))
                for obj in mapped(project, src):
                    cid = cat[obj["class"]]
                    x, y, u, v = obj["box"]
                    points = obj["points"]
                    coords = [n for pair in points for n in pair]
                    if fmt == "YOLO Segmentation" and obj["type"] != "polygon":
                        raise ValueError(
                            f"Segmentation requires a polygon for {src['path']} object {obj['id']}")
                    if fmt == "COCO":
                        annotation_id += 1
                        ann = dict(id=annotation_id, image_id=serial, category_id=cid+1, bbox=[x, y, u-x, v-y],
                                   area=area(points), iscrowd=0)
                        if obj["type"] == "polygon":
                            ann["segmentation"] = [coords]
                        coco[split]["annotations"].append(ann)
                    else:
                        values = ([(x+u)/(2*w), (y+v)/(2*h), (u-x)/w, (v-y)/h] if fmt == "YOLO Detection" else
                                  [val/(h if i % 2 else w) for i, val in enumerate(coords)])
                        labels.append(" ".join([str(cid), *(f"{n:.12g}" for n in values)]))
                if fmt != "COCO":
                    out.writestr(f"labels/{split}/{key}.txt", "".join(line+"\n" for line in labels))
            if fmt == "COCO":
                for s, doc in coco.items():
                    out.writestr(f"annotations/instances_{s}.json", json.dumps(doc))
            else:
                lines = [f"{s}: images/{s}" for s in SPLITS if report["stats"][s]["images"]]
                if not report["stats"]["train"]["images"]:
                    raise ValueError("YOLO training export requires at least one training site.")
                if not report["stats"]["val"]["images"]:
                    lines.append("val: []")
                out.writestr("data.yaml", "\n".join(lines)+"\nnames: " +
                             json.dumps(classes, ensure_ascii=False)+"\n")
            report["excluded_images"] = [k for k, row in project["images"].items() if row["excluded"]]
            report["class_mapping"] = {a: v["mapping"] for a, v in project["archives"].items()}
            out.writestr("split-report.json", json.dumps(report, ensure_ascii=False))
            out.writestr("provenance.json", json.dumps(provenance, ensure_ascii=False))
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return report
