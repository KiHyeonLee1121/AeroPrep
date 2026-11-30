<p align="center">
  <img src="assets/logo-light.svg#gh-light-mode-only" width="520" alt="AeroPrep">
  <img src="assets/logo-dark.svg#gh-dark-mode-only" width="520" alt="AeroPrep">
</p>

<p align="center">Aerial image dataset preparation, built around real-world sites.</p>

[Open the desktop guide](examples/desktop.md) · [Windows builds](https://github.com/KiHyeonLee1121/AeroPrep/actions/workflows/checks.yml)

## Overview

AeroPrep is a local desktop application being developed to prepare computer vision datasets from aerial imagery. It brings together multiple CVAT task backups, annotation review, site-level image grouping, and dataset splitting in a single workflow.

The project grew out of a practical problem with drone-based computer vision datasets: images collected during the same flight often show the same building, rooftop, or facility from several different viewpoints. When annotation work is distributed across a team, images of the same physical site can end up in separate CVAT tasks and backup archives.

A random image-level split can place photographs of the same rooftop in both the training and test sets. Even if those photographs are not exact duplicates, they may share enough visual information to make the model’s evaluation results overly optimistic.

A high test score does not necessarily mean that a model will perform well on a building it has never seen before.

AeroPrep is designed to address this problem by keeping track of where images come from, helping users resolve annotation conflicts, and keeping images of the same physical site together when building a dataset.

The goal is to make dataset preparation more reliable and model evaluation more representative of real-world deployment.

## Why Aerial Imagery?

Most general-purpose dataset preparation workflows treat individual images as independent samples. That assumption does not always hold for aerial imagery.

Drone footage often contains:

* Multiple views of the same physical structure.
* Consecutive video frames with substantial visual overlap.
* Images captured at different altitudes and viewing angles.
* Repeated visits to the same location.
* Visually similar but physically unrelated buildings and structures.
* Annotations distributed across multiple contributors and CVAT tasks.

Two photographs of the same building may look quite different because of changes in perspective, lighting, or capture altitude. Meanwhile, photographs of two unrelated buildings may look nearly identical.

This makes visual similarity alone an unreliable way to determine whether two images belong to the same site.

AeroPrep approaches dataset preparation with these characteristics in mind. Rather than relying entirely on image similarity or random splitting, it combines available source information, visual evidence, and human review to establish meaningful groups before splitting a dataset.

## Workflow

Import CVAT Backups → Review Annotations → Group Images by Site → Split Dataset → Export

The application is designed around four main steps.

### 1. Import CVAT Task Backups

AeroPrep is intended to read multiple ZIP archives created using CVAT’s Backup Task functionality.

The import process extracts images, class definitions, and annotations while resolving the relationship between annotation frame indices and their corresponding image files.

Each imported image retains information about its original source, including:

* Source backup archive
* Original CVAT task
* Frame index
* Original image filename
* Available capture metadata

Keeping this information allows users to trace problematic images and annotations back to their original tasks instead of losing that information during dataset merging.

The import stage also checks for missing files, duplicate images, invalid annotations, and inconsistencies in the input data.

### 2. Merge and Review Annotations

When several people work on the same dataset, differences in class definitions and annotation quality are difficult to avoid.

AeroPrep provides a workflow for consolidating class definitions across multiple CVAT tasks and identifying potential annotation conflicts.

For example, the same image might contain an object annotated as corrosion in one task and biological in another. Two annotators might also assign the same class to an object but draw substantially different polygon boundaries.

Instead of silently selecting one annotation or merging conflicting labels, AeroPrep is designed to present these cases for review.

Users can compare class assignments and polygon boundaries side by side, decide which annotation should be retained, and resolve inconsistencies before exporting the dataset.

### 3. Identify Images of the Same Site

Site-level grouping is a central part of AeroPrep.

The application uses available information to identify images that may have been captured at the same physical location.

Potential sources of evidence include:

* Original video or capture session identifiers
* User-defined site names
* GPS metadata
* Capture timestamps
* Visual similarity between images
* Local feature correspondences between candidate image pairs

Visual similarity helps narrow down the number of candidate images that need to be compared. Local feature matching provides additional geometric evidence by checking whether identifiable features, such as roof corners or structural details, correspond across different viewpoints.

Neither method is treated as definitive proof that two images belong to the same site.

When the available evidence is inconclusive, AeroPrep presents the images as candidates for manual review. Users can confirm or reject the proposed grouping before assigning a final site ID.

The distinction is important: finding similar-looking images is not the same as identifying images of the same physical location.

### 4. Split and Export the Dataset

Once site assignments have been confirmed, AeroPrep splits the dataset into training, validation, and test sets using site IDs as grouping constraints.

All images belonging to a particular site remain within the same split.

This helps prevent site-level data leakage and provides a more meaningful way to evaluate how well a model generalizes to previously unseen locations.

The planned export formats are:

* YOLO Object Detection
* YOLO Instance Segmentation
* COCO

Alongside the exported dataset, AeroPrep generates a report containing image provenance, site assignments, split assignments, and dataset statistics.

Users will also be able to preserve a fixed test set across dataset revisions, making it easier to compare model performance as training data and annotations improve.

## Example Use Case

Consider a team collecting aerial images for a rooftop inspection model.

Three contributors photograph the same building from different viewpoints and annotate their images in separate CVAT tasks. Each contributor then exports a task backup.

AeroPrep imports all three archives while preserving their individual source information.

Images confirmed to show the same building are assigned a shared site ID, even if they were captured from different angles or stored in different archives.

If the same image contains conflicting annotations, those annotations are flagged for review.

After the review process, the dataset might be split as follows:

| Physical Site | Dataset Split |
| --- | --- |
| Building A | Training |
| Building B | Validation |
| Building C | Testing |

Every image of Building A remains in the training set, regardless of its original CVAT task, capture angle, or filename.

The test results from Building C can then provide a better indication of how the model performs on a building that was not included in its training data.

## Built on Existing Open-Source Tools

AeroPrep builds on established open-source computer vision and data processing tools rather than implementing every component from scratch.

| Project | Intended Role in AeroPrep |
| --- | --- |
| CVAT | Task backup structure, image and annotation parsing |
| FiftyOne | Image similarity analysis and candidate retrieval through FiftyOne Brain |
| OpenCV | Local feature extraction, feature matching, and geometric verification |
| scikit-learn | Group-aware dataset splitting |
| SAHI | Potential future support for image slicing and small-object dataset preparation |

AeroPrep’s primary contribution is the integration of these tools into a workflow specifically designed for aerial imagery.

The project focuses on preserving data provenance across multiple annotation archives, resolving annotation conflicts, establishing meaningful site groups, and providing a practical interface for reviewing and exporting datasets.

It is not intended to replace CVAT as an annotation platform or to introduce a new computer vision model.

## Design Principles

### Preserve Data Provenance

Every image and annotation should remain traceable to its original source throughout the dataset preparation process.

### Keep Dataset Splits Meaningful

Images of the same physical site should not be distributed across training, validation, and test sets simply to satisfy a target split ratio.

Class distributions and dataset sizes matter, but so does the independence of the evaluation data.

### Keep Users in Control

Automated similarity analysis and geometric verification are useful for finding potential relationships between images, but they cannot reliably resolve every ambiguous case.

Uncertain site assignments and conflicting annotations should remain open to human review.

### Make Evaluation Reproducible

Dataset split assignments and test sets should be preserved so that model improvements can be evaluated under consistent conditions.

### Run Locally

AeroPrep is designed as a local application. Users should be able to prepare datasets on their own machines without having to upload their image collections to a separate cloud service.

## Development Roadmap

### Phase 1 — Import and Validation

* Read multiple CVAT task backup archives.
* Resolve image-to-annotation mappings.
* Preserve source information.
* Detect duplicate images and missing files.
* Identify malformed or inconsistent annotations.
* Generate input validation reports.

### Phase 2 — Dataset Merging and Review

* Consolidate class definitions across tasks.
* Support class mapping.
* Identify conflicting annotations.
* Compare polygon overlap and class assignments.
* Retrieve visually similar image candidates.
* Support manual review of proposed site groups.

### Phase 3 — Site-Aware Splitting and Export

* Split datasets using confirmed site IDs.
* Keep images from the same site within a single split.
* Preserve fixed test sets across dataset revisions.
* Report image counts, site counts, and class distributions.
* Export YOLO Detection, YOLO Segmentation, and COCO datasets.
* Generate dataset provenance and split reports.

### Phase 4 — Windows Desktop Application

* Provide a graphical interface for importing CVAT backups.
* Support visual annotation comparison.
* Allow users to review and manage site assignments.
* Provide dataset split configuration and previews.
* Export training-ready datasets and associated reports.

The intended result is a desktop application that handles the entire dataset preparation workflow, from importing raw annotation backups to exporting a dataset ready for model training.

## Future Direction

High-resolution aerial images often contain small objects that become difficult to recognize after resizing to a model’s input resolution.

A future extension of AeroPrep may introduce image slicing based on approaches used by SAHI. This would allow large images to be divided into smaller tiles while transforming their annotations accordingly.

Any tiles generated from the same source image must remain in the same dataset split. They must also inherit the site assignment of their parent image.

This ensures that introducing image slicing does not create a new source of data leakage.

## Project Scope

AeroPrep focuses on the work that takes place between annotation and model training.

It is intended for computer vision projects involving drone imagery, aerial inspection, infrastructure monitoring, and other applications where multiple images may represent the same physical location.

The project aims to make that part of the machine learning pipeline easier to manage, easier to reproduce, and less prone to misleading evaluation results.
