# Local aerial data audit

From the repository root, install the audit-only dependencies and inspect one or more full image task backups.

```sh
python -m pip install -r requirements-audit.txt
python -m aeroprep audit roof-a.zip roof-b.zip --out audit-result
```

Open `audit-result/report.html` locally. Use a new output directory for each run. A partial audit writes the report and returns 1. An input/configuration or output error returns 2. The original `inspect` command works with the Python standard library.

To evaluate capture targets, adapt the example class and the CSV rows to the actual tasks.

```sh
python -m aeroprep audit roof-a.zip roof-b.zip --profile examples/audit-profile.json --metadata examples/audit-metadata.csv --out capture-review
```

CSV archive paths resolve relative to the working directory. The internal path is the exact CVAT frame member (including `data/`). Sites, sessions, view categories and surface distances in this file represent operator-verified information. Supported view values are nadir, oblique, horizontal and other. Missing cells mean unknown. Only mark an empty frame verified_background after reviewing it. Ordinary EXIF and available DJI XMP fields appear under capture. Relative altitude does not supply a distance to the inspected surface.

Goals support class_name, object_short_side_px.lt, view, focus, exposure and min_surface_distance_m. Select only the conditions that matter for deployment. Source SHA-256 identifies byte-identical files. Same-site frames with different content still count individually toward the image target. Site coverage is reported separately. Object counts labeled “records” retain each annotator’s observations. An image may contribute to multiple size bins. A 0–22 shortfall means that reviewing unknown evidence could eliminate the need for additional captures.

The default 640 × 640 letterbox is explicitly assumed when model_input is omitted. Pixel-center mask sampling is a diagnostic approximation to a training pipeline. Image focus uses a median-filtered grayscale thumbnail with a maximum long side of 512 pixels, 32-pixel tiles, minimum tile range 20 and a median-filter residual cutoff of 12. These review heuristics need calibration on the deployment cameras. Exposure clipping flags do not determine lighting errors or the cause of blur. Site identity and annotation semantics require independent evidence. Rotated boxes and unsupported shape types remain open for review. Duplicate-label IoU is estimated on a grid up to 512 pixels on the long side of the pair. An ambiguous correspondence is retained for review. Preview generation is capped at 24 representative frames. audit.json retains every frame and issue.
