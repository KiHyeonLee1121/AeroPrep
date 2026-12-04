# Deployment workspace

Start with the [desktop workflow](desktop.md). Use **Import backups** for CVAT or **Import image folder** for loose images directly inside a local folder. Plain images remain unreviewed until annotated or confirmed as background. The four original tabs remain the entry points for importing backups, auditing original labels, resolving conflicts, assigning sites and exporting. **Deployment workspace** operates on that same project. Version 1 project files open directly. For older imports, run **Flight metadata → Refresh legacy image evidence** once to populate embedded metadata, compressed source byte counts and quality measurements.

## Feature status and workflow

| Phase | Desktop operation | Inputs and interpretation |
|---|---|---|
| 5 | Deployment profile → Edit / Load / Duplicate / Export / Project geometry / Compare with dataset | Save named operating envelopes in the project. Edit native and model dimensions, field of view or pixel intrinsics, sensor, environment, light, exposure, blur, target sizes and acquisition goals. |
| 6 | Coverage analysis → Coverage matrix | Enter one or more comma-separated dimensions from the dialog. Each cell shows unique image hashes, known sites, sessions and images with visual neighbors. The chart shows the five most populated cells. An image with several object types may appear in several cells. |
| 7 | Site candidates and Site identity graph | Review source images and local matches before confirming. Expand a group to see members. Merge whole groups or select images in Images & labels to reassign them. Different-place and same-place decisions constrain reassignment. Remove a superseded decision explicitly. |
| 8 | Data acquisition guide → Generate guide | Each goal returns minimum and maximum missing counts for images, sites and sessions. A guaranteed deficit calls for acquisition. A possible deficit identifies evidence for review. Sort priority uses the largest guaranteed shortfall relative to its target. Save JSON for the full evidence or CSV for the table. |
| 9 | Adaptive tiling → Preview / Export | Select a reviewed image in Images & labels for the overlay. **Tiling settings** selects a shared window engine and tile budget for preview and export. Export uses the format and weights in Split & export. Training tiles inherit the parent split and site. Validation and test images keep their original coordinates. All background tiles are kept. |
| 10 | Dataset value → Recommend training subset | Set image and optional compressed source byte budgets. This writes a separate project referencing the original archives. Only parents from the planned training split are eligible. Excluded rows remain traceable. Read initial and marginal priorities in the result JSON. Open this project with split weights 1,0,0 to export its selected training images. |
| 11 | Stress testing → Generate evaluation ZIP / Evaluate local model | Choose validation or final holdout, one or more comma-separated severities and a new ZIP path. A COCO archive contains paired baseline and nine simulated conditions with transformed annotations. A local model enables per-condition inference and evaluation. |
| 12 | Flight metadata → Link / Inspect selected image | Choose one source archive and one local log. Inspect field values, provenance, signed time residuals and conflicts. Image coordinates, camera orientation and operational incidence have separate meanings. |
| 13 | Evaluation reliability → Check split / Verify ZIP / Design holdout / Leave one site out / Compare versions | Identify shared sites, sessions, video or parents and possible visual leakage. Hold out all members of any site matching a chosen condition. LOSO produces a manifest per held-out site. Save the complete result to retain all folds. |

Analysis runs in the desktop worker. Cancel stops at the next processing checkpoint. A decoder, inference call or individual ZIP member may need to finish first. Use **Save result** and **Open result** to retain outputs. Matrix and graph views limit their displayed rows; exported analysis JSON retains all rows.

## Profile and measurements

[Load the example profile](deployment-profile.json) as a starting point. Its dimensions and acquisition counts are examples supplied by a user. An empty goal list sets no collection requirement. Objects use physical width and height in metres. FOV is horizontal and vertical in degrees. To use a calibrated camera, clear the FOV field and enter intrinsics as `[fx, fy, cx, cy]`. Model input uses the same letterbox transform as the audit. A version 2 deployment JSON can also be supplied directly to the original **Audit backups** action or the audit CLI.

Distance means optical depth at the centre of a planar object. Incidence is tilt relative to a front-facing surface, about its horizontal axis. Projection evaluates the endpoints of both ranges. Corner coordinates use a rectilinear pinhole model. The reported footprint intersects four camera rays with the target plane. An unbounded footprint appears as null. Objects crossing a frame edge are flagged. Observed label sizes and projected sizes share model-input pixel units. Eight pixels is the existing audit's review cue. Projected size, simulated performance and field accuracy have different evidence requirements. Lens distortion, nonplanar surfaces, unknown tilt axes and scene occlusion are outside this model.

Site and session fields require evidence. Exposure clipping and focus are image statistics. Illumination, background type and incidence remain Unknown unless supplied. Multiple differing observations of one field produce a conflict. Unknowns can contribute only to the optimistic endpoint of a goal. Achieving an image target at one location can still leave a site deficit.

## Flight input

CSV requires a `sha256` key for a direct observation or a finite `time_s` for timestamp alignment. Example:

```csv
time_s,latitude,longitude,altitude_msl_m,speed_m_s,session
100.25,37.1,127.1,64.2,1.4,session-a
```

Text columns include site_id, session, video, view, lighting, environment, background_type and frame_id. Numeric columns include latitude, longitude, altitude_msl_m, altitude_ellipsoid_m, height_agl_m, surface_distance_m, incidence_deg, speed_m_s, camera_pitch_deg, camera_yaw_deg, roll_deg, pitch_deg, yaw_deg and position_sigma_m. Supply surface_distance_m only for a known target-aligned measurement. Use the image hash from a saved report for a direct key. Site IDs from logs provide analysis evidence; confirm physical groups before splitting.

The alignment equation is `log seconds = camera epoch seconds + offset`. A user-supplied offset and maximum time difference control nearest-sample matching independently for each field. Conflicting simultaneous values and equidistant conflicting samples remain unknown. EXIF fractional seconds and the reported timestamp resolution accompany time-aligned observations; the residual alone cannot establish absolute timing accuracy. ULog uses PX4 boot seconds. MCAP uses recorder timestamps. Absolute clock alignment and correct frame interpretation require external evidence. EXIF DateTimeOriginal without a timezone needs an explicit UTC offset. Missing timestamps remain unmatched. Standard GPS fixes, available DJI gimbal fields, PX4 attitude/GNSS/bottom-distance and ROS 2 NavSatFix/Odometry are supported. ULog reads primary topic instances. Other ROS schemas, unspecified range sensor directions and arbitrary clock drift are outside the adapter. No log reader connects to a vehicle.

## Candidate search, subset selection and tiling

The site index uses four rotated intensity layouts, compact RGB histograms, seeded locality-sensitive hash bands and bounded neighborhoods for visual, session, video and coarse GPS buckets. Timestamp order guides search within buckets. Exact image hashes collapse duplicate bytes during import. Very large buckets, neighboring GPS cells, large viewpoint changes or textureless scenes can miss related images. An absent candidate is insufficient evidence of independence. Optional OpenCV uses ORB with a ratio filter and homography RANSAC in pair review. The built-in corner matcher remains available. A reviewer makes each grouping decision.

Subset selection uses diminishing returns for repeated class, size, site, session and operating-condition features. Quality flags, operational relevance and visual-neighbor counts adjust priority. Unresolved labels and unconfirmed backgrounds are ineligible. Greedy selection respects both budgets. Source byte sizes estimate archive image bytes and exclude derived PNG/storage overhead. Scores support relative review and do not measure actual training contribution.

Tile candidates vary window size and overlap under a per-image tile budget. The score rewards intact objects reaching the audit review size and penalizes window count and boundary intersections. Inspect input-pixel short sides, boundary counts, missing intact views and uncompressed RGB byte estimates. Export uses exact polygon intersection. COCO can represent disconnected fragments of one instance; YOLO segmentation rejects these cases because a single row cannot encode them reliably. Per-object retained fractions, crop coordinates and parent hashes are stored in provenance.json.

## Evaluation and integrity

Simulation supports object shrinkage with neutral margins, resolution reduction, horizontal motion blur, defocus, perspective, low light, overexposure, additive noise and JPEG compression. Each derived image carries its parent, split, site, severity, seed, transform matrix and object bounds. The generator keeps one baseline per parent across all severity levels. Select an evaluation row to plot the matching condition’s mAP against severity. Severity is a simulation control with no physical calibration. Evaluation uses COCO AP over IoU .50–.95, AP50 and precision, recall and miss rate at IoU .50 and confidence .25. An undefined metric appears as null. Segmentation metrics require a mask-producing model and polygon ground truth. Reopen a saved validation evaluation and regenerate the acquisition guide to include class-specific simulated recall drops for the matching manifest. Final holdout results are kept separate from development feedback.

The split planner prioritizes whole physical sites while balancing image counts, class presence and available environment, lighting and view fields. Missing strata and achieved distributions expose unavoidable imbalance. Exact fixed test membership survives new imports. Locked images retain their selected labels, class indices and profile fingerprint. Legacy manifests protect only the evidence they contain. New ZIPs include integrity.json, covering image bytes, labels, provenance and the split report. Verification also checks each derived image against its parent site and split. SHA-256 detects changes relative to the saved inventory; retain a trusted copy for comparison. Holdout matching uses known metadata, so unknown conditions limit claims of independence. Use validation for model selection and reserve final holdout for a predeclared evaluation.

## Optional runtime installation

The desktop core remains Pillow, NumPy and Tk on Python 3.11+. Install extras into the Python environment used to launch the source application.

| Capability | Installation |
|---|---|
| Polygon-safe tile export | `python -m pip install -r requirements-tiling.txt` |
| Optional SAHI window backend | `python -m pip install -r requirements-sahi.txt` |
| PX4 / ROS 2 log decoding | `python -m pip install -r requirements-flight.txt` |
| ORB / RANSAC pair review | `python -m pip install opencv-python-headless` |
| COCO metrics and local ONNX inference | `python -m pip install -r requirements-evaluation.txt` |
| Local Ultralytics detection or segmentation weights | `python -m pip install ultralytics pycocotools` |

The standalone Windows build includes native tile export and flight log readers. Use the source environment for SAHI, OpenCV pair verification and optional model inference. ONNX support requires one RGB float32 NCHW input, letterbox padding 114, pixel scaling to [0,1], and one post-NMS output of shape [N,6] or [1,N,6] with pixel xyxy, score and zero-based class index. Provide a sibling model.names.json containing ordered canonical class names. Raw YOLO heads and ONNX mask prototypes require another adapter. Ultralytics uses its own preprocessing and model-stride rules. Use a local model with class names matching the review project.
