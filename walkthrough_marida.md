# MARIDA Dataset — EDA Walkthrough & Profile Report

We have completed the full Exploratory Data Analysis (EDA) on the local MARIDA dataset. Below is a summary of the dataset structure, statistical tables, and plots.

---

## 1. Dataset Structure Discovery
A full recursive scan of the dataset root `C:/Users/Jagruthi/Downloads/MARIDA` was performed.

- **Total Files/Folders Found**: 14,028
- **File Extensions Present**:
  - `.tif`: 4,143 files
  - `.txt`: 4 files (`labels_mapping.txt`, `splits/train_X.txt`, `splits/val_X.txt`, `splits/test_X.txt`)
  - `.shp`, `.dbf`, `.shx`, `.prj` (Shapefile components): 24 files total under `shapefiles/`
- **TIF File Classification**:
  - Raw multispectral patches: **1,381**
  - Classification masks (`*_cl.tif`): **1,381**
  - Confidence masks (`*_conf.tif`): **1,381**

---

## 2. Statistical Findings & Tabulation

### A. Patch-Level and Pixel-Level Class Distributions
Across the 1,381 patches, there are **837,377 labeled pixels** (excluding nodata/0). Here is the breakdown:

| Class Name | Patch Count | % of Patches | Pixel Count | % of Labeled Pixels |
| :--- | :---: | :---: | :---: | :---: |
| **Marine Debris** | 373 | 27.01% | 3,399 | 0.406% |
| **Dense Sargassum** | 49 | 3.55% | 2,797 | 0.334% |
| **Sparse Sargassum** | 106 | 7.68% | 2,357 | 0.281% |
| **Natural Organic Material** | 71 | 5.14% | 864 | 0.103% |
| **Ship** | 182 | 13.18% | 5,803 | 0.693% |
| **Clouds** | 181 | 13.11% | 117,400 | 14.020% |
| **Marine Water** | 870 | 63.00% | 129,159 | 15.424% |
| **Sediment-Laden Water** | 51 | 3.69% | 372,937 | 44.536% |
| **Foam** | 59 | 4.27% | 1,225 | 0.146% |
| **Turbid Water** | 220 | 15.93% | 157,612 | 18.822% |
| **Shallow Water** | 64 | 4.63% | 17,369 | 2.074% |
| **Waves** | 54 | 3.91% | 5,827 | 0.696% |
| **Cloud Shadows** | 71 | 5.14% | 11,728 | 1.401% |
| **Wakes** | 106 | 7.68% | 8,490 | 1.014% |
| **Mixed Water** | 140 | 10.14% | 410 | 0.049% |

### B. Annotator Confidence Levels (`*_conf.tif`)
The confidence masks specify the annotator confidence level for each labeled pixel:

| Confidence Level | Pixel Count | % of Labeled Pixels | Description |
| :--- | :---: | :---: | :---: |
| **1: High Confidence** | 833,808 | 99.574% | Pixels identified with high certainty |
| **2: Moderate Confidence** | 2,022 | 0.241% | Pixels with moderate label confidence |
| **3: Low Confidence** | 1,547 | 0.185% | Pixels with low certainty |

### C. Spectral Band Statistics (Sampled over 100 raw patches)
The Sentinel-2 bands are scaled as reflectance values (0.0 to 1.0+ range):

| Band | Min | Max | Mean | Std |
| :--- | :---: | :---: | :---: | :---: |
| **B1** | 0.0100 | 0.6508 | 0.0486 | 0.0226 |
| **B2** (Blue) | 0.0071 | 1.4251 | 0.0457 | 0.0238 |
| **B3** (Green) | 0.0062 | 0.9635 | 0.0391 | 0.0257 |
| **B4** (Red) | 0.0047 | 1.3329 | 0.0291 | 0.0264 |
| **B5** | 0.0043 | 0.6566 | 0.0269 | 0.0279 |
| **B6** | 0.0030 | 0.6640 | 0.0317 | 0.0500 |
| **B7** | 0.0043 | 0.6897 | 0.0365 | 0.0634 |
| **B8** | 0.0029 | 1.1141 | 0.0319 | 0.0595 |
| **B8A** | 0.0014 | 0.6990 | 0.0370 | 0.0709 |
| **B11** | 0.0014 | 0.5583 | 0.0230 | 0.0423 |
| **B12** | 0.0001 | 0.5307 | 0.0147 | 0.0264 |

### D. Dataset Splits Composition (Train / Val / Test)
Number of patches containing each class in the dataset splits:

| Class Name | Train Split (694) | Val Split (328) | Test Split (359) |
| :--- | :---: | :---: | :---: |
| **Marine Debris** | 190 | 82 | 101 |
| **Dense Sargassum** | 24 | 12 | 13 |
| **Sparse Sargassum** | 56 | 26 | 24 |
| **Natural Organic Material** | 35 | 20 | 16 |
| **Ship** | 89 | 42 | 51 |
| **Clouds** | 93 | 43 | 45 |
| **Marine Water** | 432 | 212 | 226 |
| **Sediment-Laden Water** | 24 | 14 | 13 |
| **Foam** | 30 | 14 | 15 |
| **Turbid Water** | 115 | 50 | 55 |
| **Shallow Water** | 38 | 11 | 15 |
| **Waves** | 23 | 18 | 13 |
| **Cloud Shadows** | 39 | 19 | 13 |
| **Wakes** | 50 | 27 | 29 |
| **Mixed Water** | 69 | 35 | 36 |

---

## 3. Visualized Plots and Distribution heatmaps

````carousel
![Patch-Level Class Distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/01_patch_class_distribution.png)
<!-- slide -->
![Temporal Patch Distribution Heatmap](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/02_temporal_distribution.png)
<!-- slide -->
![Scene Size Distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/03_scene_size_distribution.png)
<!-- slide -->
![Class Co-occurrence Heatmap](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/04_class_cooccurrence.png)
<!-- slide -->
![Pixel-Level Class Distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/05_pixel_class_distribution.png)
<!-- slide -->
![Confidence Level Distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/06_confidence_level_distribution.png)
<!-- slide -->
![Dataset Split Composition Comparison](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/07_split_composition.png)
<!-- slide -->
![Debris Patches Visualization Samples](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/a50a609a-3517-4f37-b06a-08c0b35a00d6/08_sample_patches.png)
````

---

## Verification Summary
- **Correctness**: All calculations (counts, percentages, splits matching) map perfectly to physical file allocations on disk.
- **Plots Generation**: Plots are written in both the output directory (`marida_eda_outputs/`) and copied to the conversation artifact directory for presentation.
