# AeroPrep Desktop

Open the [Windows build](https://github.com/KiHyeonLee1121/AeroPrep/actions/workflows/checks.yml), select a successful run, download the AeroPrep-Windows-x64 artifact, extract the entire ZIP and start AeroPrep.exe. Keep the accompanying _internal folder beside the executable. To run from source with Python 3.11 and Tk:

```shell
python -m pip install -r requirements-audit.txt
python -m aeroprep desktop
```

1. Import one or more full CVAT image task backups or use **Import image folder** for loose images. Choose a project JSON location. AeroPrep saves review decisions there and reads pixels from the original archives. Keep the ZIPs at their imported paths. For revised tasks, import the new ZIP under a distinct path. Use **Audit backups** for the existing image-quality and capture-coverage report.
2. In **Class mapping**, select a task label and enter its canonical class. Identical names share a class by default. In **Images & labels**, select a duplicate image to compare source overlays and object IDs. Pick the source you want on the right and choose **Keep right-hand labels**. Each choice selects a complete label set for one image. Source errors can be resolved by choosing a valid alternative or excluding the image. Confirm empty background images explicitly.
3. Select images together with Shift or Ctrl to assign their site ID. **Site candidates** retrieves pairs using intensity layouts, color histograms, and available capture metadata, and shows local feature agreement for the selected pair. Confirm or reject each pair visually. A match assigns the chosen site to the two displayed photos. Large viewpoint or lighting changes can prevent a suggestion. Manual site assignment is always available.
4. In **Split & export**, enter weights and seed, then preview image, site and per-class object counts. Each confirmed site stays in one split. Positive weights require enough independent sites. Larger sites are placed first and the seed breaks ties. The planner accounts for class and capture-condition balance within whole-site constraints. Size ratios are approximate. **Reuse test set** loads a previous dataset ZIP or split-report.json. All fixed images must still be present under their original site IDs. Newly added images from those sites are reserved outside the training, validation and fixed test sets.
5. Export to a new ZIP. YOLO Detection writes normalized bounding boxes. YOLO Segmentation requires polygon source labels. COCO uses pixel coordinates and includes segmentation for polygons. Each export includes split-report.json and provenance.json. Images use content-based filenames and lossless RGB PNG so the exported pixel grid matches the labels. For YOLO extract the ZIP and point the trainer at data.yaml. For COCO use the extracted dataset root as the image root.

Projects can contain original paths, label coordinates and field site identifiers. Exported provenance includes the task and archive paths for tracing each selected annotation.

Use the [deployment workspace guide](deployment.md) for camera profiles, coverage analysis, collection guidance, flight logs, tiles, dataset budgets, model evaluation and integrity checks.
