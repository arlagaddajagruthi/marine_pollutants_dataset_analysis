# MADOS Dataset — Full Exploratory Data Analysis Walkthrough

> **Script:** [mados_full_eda.py](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_full_eda.py)  
> **Output Folder:** [mados_eda_outputs/](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/)  
> **Data Root:** `C:\Users\Jagruthi\Downloads\MADOS\MADOS`

---

## Section 1 — Dataset Structure Discovery

The MADOS dataset is organized into **174 scene folders** (`Scene_0` through `Scene_173`), each representing a unique Sentinel-2 acquisition. Within each scene folder, data is further subdivided by native spatial resolution into three subfolders:

| Subfolder | Resolution | Contents |
|-----------|------------|----------|
| `10/`     | 10 m       | B2, B3, B4, B8 + class mask (`_cl`), confidence (`_conf`), report (`_rep`), RGB quicklook (`_rgb.png`), turbidity |
| `20/`     | 20 m       | B5, B6, B7, B8A, B11, B12 + class mask, confidence, report |
| `60/`     | 60 m       | B1 only |

**File inventory (56,063 total files):**

| File Type | Count | Description |
|-----------|-------|-------------|
| `.tif` spectral bands | 35,860 | `_rhorc_{wavelength}_*.tif` |
| `.tif` class masks | 5,606 | `_cl_*.tif` (2,803 × 2 resolutions) |
| `.tif` confidence masks | 5,606 | `_conf_*.tif` (2,803 × 2 resolutions) |
| `.tif` report masks | 5,606 | `_rep_*.tif` (2,803 × 2 resolutions) |
| `.png` RGB quicklooks | 2,803 | `_rgb_*.png` (1 per patch, 10m only) |
| Turbidity products | ~582 | `_TUR_Dogliotti`, `_TUR_Nechad2016_665` |
| Split text files | 3 | `train_X.txt`, `val_X.txt`, `test_X.txt` |

> [!NOTE]
> Unlike MARIDA, MADOS **does not** have a `labels_mapping.txt`. Class presence per patch is derived dynamically by scanning the `_cl.tif` masks. The EDA script auto-generates and saves `mados_eda_outputs/mados_labels_mapping.json` for reuse.

---

## Section 2 — Patch-Level Class Distribution

Total patches scanned: **2,803** (one `_cl.tif` at 10m per patch).

![Patch-level class distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/01_patch_class_distribution.png)

| Class | Patches | % of Patches |
|-------|---------|-------------|
| Marine Debris | 472 | 16.84% |
| Dense Sargassum | 77 | 2.75% |
| Sparse Floating Algae | 157 | 5.60% |
| Natural Organic Material | 92 | 3.28% |
| Ship | 298 | 10.63% |
| Oil Spill | 361 | 12.88% |
| Marine Water | 1,360 | 48.52% |
| Sediment-Laden Water | 57 | 2.03% |
| Foam | 58 | 2.07% |
| Turbid Water | 232 | 8.28% |
| Shallow Water | 140 | 4.99% |
| Waves & Wakes | 224 | 7.99% |
| Oil Platform | 348 | 12.42% |
| Jellyfish | 12 | 0.43% |
| Sea snot | 63 | 2.25% |

> [!IMPORTANT]
> **Marine Water** (48.52%) and **Marine Debris** (16.84%) are the most common patch-level classes. **Jellyfish** (0.43%) is the rarest, appearing in only 12 patches across the entire dataset.

---

## Section 3 — Pixel-Level Class Distribution

Total pixels read: **161,452,800**  
Labeled (non-zero) pixels: **1,544,187** (**0.96%** of dataset — MADOS uses **sparse annotation**)

![Pixel-level class distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/05_pixel_class_distribution.png)

| Class | Pixel Count | % of Labeled Pixels |
|-------|-------------|---------------------|
| Marine Debris | 55,423 | 3.590% |
| Dense Sargassum | 6,500 | 0.421% |
| Sparse Floating Algae | 16,049 | 1.039% |
| Natural Organic Material | 7,213 | 0.467% |
| Ship | 13,222 | 0.857% |
| **Oil Spill** | **234,568** | **15.19%** |
| **Marine Water** | **496,702** | **32.17%** |
| **Sediment-Laden Water** | **376,061** | **24.36%** |
| Foam | 1,225 | 0.079% |
| **Turbid Water** | **170,306** | **11.03%** |
| **Shallow Water** | **122,753** | **7.95%** |
| Waves & Wakes | 20,374 | 1.320% |
| Oil Platform | 15,701 | 1.017% |
| Jellyfish | 2,541 | 0.165% |
| Sea snot | 12,272 | 0.795% |

> [!NOTE]
> Despite appearing in ~49% of patches, Marine Water accounts for only ~32% of labeled pixels, suggesting many patches contain small water regions. Oil Spill has a disproportionately large pixel-level footprint (15.19%) relative to its patch-level frequency (12.88%), indicating that Oil Spill events tend to cover larger contiguous areas.

---

## Section 4 — Confidence-Level Distribution

The `_conf.tif` masks encode annotator confidence per labeled pixel:

| Confidence Level | Value | Pixel Count | % of Total Pixels |
|-----------------|-------|-------------|-------------------|
| Unlabeled / NoData | 0 | 159,908,613 | 99.04% |
| **High Confidence** | 1 | **1,506,042** | 0.93% |
| Moderate Confidence | 2 | 36,598 | 0.02% |
| Low Confidence | 3 | 1,547 | 0.00% |

![Confidence distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/08_confidence_distribution.png)

> [!TIP]
> **97.6% of all labeled pixels** carry High Confidence (value=1), making MADOS annotations predominantly high-quality and reliable for model training. Moderate and Low confidence annotations are very rare (<3% combined).

---

## Section 5 — Report Existence Distribution

The `_rep.tif` masks encode whether a verified marine debris report exists near the annotated region:

| Report Status | Value | Pixel Count | % of Total Pixels |
|--------------|-------|-------------|-------------------|
| Unlabeled / NoData | 0 | 159,908,613 | 99.04% |
| Very close | 1 | 498,246 | 0.31% |
| Away | 2 | 94,150 | 0.06% |
| **No** | **3** | **951,791** | **0.59%** |

![Report distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/09_report_distribution.png)

> [!NOTE]
> Among labeled pixels, **65%** have no nearby debris report (`No`), **32%** have a report "Very close" to the annotation, and only **6%** are classified as "Away". This auxiliary layer is **unique to MADOS** and is absent in MARIDA — it allows cross-validation of pixel-level labels with independent debris sighting reports.

---

## Section 6 — Band Statistics

Statistics computed from a random sample of **100 patches** at each band's native resolution:

| Band | Wavelength | Resolution | Min | Max | Mean | Std |
|------|-----------|------------|-----|-----|------|-----|
| B1 | 442 nm | 60 m | 0.0303 | 0.6580 | 0.0696 | 0.0354 |
| B2 | 492 nm | 10 m | 0.0031 | 0.9642 | 0.0582 | 0.0415 |
| B3 | 559 nm | 10 m | 0.0054 | 0.6593 | 0.0598 | 0.0497 |
| B4 | 665 nm | 10 m | 0.0020 | 0.9915 | 0.0427 | 0.0486 |
| B5 | 704 nm | 20 m | 0.0005 | 0.9862 | 0.0417 | 0.0493 |
| B6 | 739 nm | 20 m | 0.0024 | 0.7108 | 0.0506 | 0.0622 |
| B7 | 780 nm | 20 m | 0.0026 | 0.7358 | 0.0539 | 0.0666 |
| B8 | 833 nm | 10 m | 0.0008 | 1.0030 | 0.0455 | 0.0684 |
| B8A | 864 nm | 20 m | 0.0013 | 0.7584 | 0.0535 | 0.0696 |
| B11 | 1610 nm | 20 m | 0.0000 | 1.1133 | 0.0456 | 0.0730 |
| B12 | 2186 nm | 20 m | 0.0000 | 1.1667 | 0.0373 | 0.0628 |

> [!NOTE]
> Reflectance values (`rhorc` = Remote sensing reflectance corrected) are in the 0–1 range (surface reflectance). B11 and B12 (SWIR) reach slightly above 1.0 in some patches, likely due to atmospheric correction residuals. Low mean values (~0.04–0.07) are expected for marine/water-dominated scenes.

---

## Section 7 — Scene-Level Distribution

- **Total unique scenes:** 174
- **Total patches:** 2,803
- **Average patches per scene:** 16.1

![Scene distribution](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/03_scene_size_distribution.png)

**Top 10 scenes by patch count:**

| Scene | Patches | % of Dataset |
|-------|---------|-------------|
| Scene_99 | 94 | 3.35% |
| Scene_12 | 68 | 2.43% |
| Scene_127 | 65 | 2.32% |
| Scene_9 | 61 | 2.18% |
| Scene_1 | 57 | 2.03% |
| Scene_51 | 53 | 1.89% |
| Scene_141 | 48 | 1.71% |
| Scene_157 | 45 | 1.61% |
| Scene_120 | 43 | 1.53% |
| Scene_3 | 42 | 1.50% |

> [!NOTE]
> Scene sizes are highly imbalanced. The top 10 scenes (5.7% of all scenes) contribute ~22% of all patches. Some scenes have fewer than 3 patches. This reflects real-world variation in how densely different geographic locations were annotated.

---

## Section 8 — Train / Val / Test Split Composition

| Split | Total Patches |
|-------|--------------|
| Train | 1,433 (51.1%) |
| Validation | 642 (22.9%) |
| Test | 728 (26.0%) |

![Split composition per class](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/07_split_composition.png)

| Class | Train | Val | Test |
|-------|-------|-----|------|
| Marine Debris | 250 | 98 | 124 |
| Dense Sargassum | 44 | 12 | 21 |
| Sparse Floating Algae | 89 | 31 | 37 |
| Natural Organic Material | 52 | 22 | 18 |
| Ship | 137 | 75 | 86 |
| Oil Spill | 204 | 77 | 80 |
| Marine Water | 701 | 307 | 352 |
| Sediment-Laden Water | 29 | 15 | 13 |
| Foam | 31 | 13 | 14 |
| Turbid Water | 125 | 47 | 60 |
| Shallow Water | 72 | 29 | 39 |
| Waves & Wakes | 98 | 59 | 67 |
| Oil Platform | 149 | 92 | 107 |
| Jellyfish | 6 | 4 | 2 |
| Sea snot | 31 | 16 | 16 |

> [!IMPORTANT]
> **Jellyfish** is severely under-represented even in training (only 6 patches), making it the hardest class to learn. **Marine Water** is the dominant class across all splits (~49% train, ~48% val, ~48% test), reflecting the ocean-dominant nature of the dataset.

---

## Section 9 — Class Co-occurrence Matrix

![Class co-occurrence heatmap](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/04_class_cooccurrence.png)

**Key co-occurrence insights:**
- **Marine Water** co-occurs with almost every other class, as expected for a marine dataset.
- **Oil Spill** frequently co-occurs with **Marine Water**, **Ship**, and **Oil Platform** — all ecologically and operationally related.
- **Marine Debris** and **Sparse Floating Algae** show notable co-occurrence (spectral look-alikes).
- **Jellyfish** and **Sea Snot** appear only in isolated patches with minimal co-occurrence.

---

## Section 10 — Sample Patch Visualizations

RGB quicklook alongside the corresponding class mask for 4 randomly selected Marine Debris patches:

![Sample patches visualization](file:///C:/Users/Jagruthi/.gemini/antigravity/brain/6d467d30-8cf7-436f-80de-c37bc44d392f/06_sample_patches.png)

The class masks show sparse annotations — only some pixels are labeled (class 1–15), while most of the 240×240 patch is unlabeled (class 0, shown in dark). This is expected for MADOS's sparse annotation strategy.

---

## MADOS vs MARIDA: Dataset Comparison

| Feature | MARIDA | MADOS |
|---------|--------|-------|
| **Sentinel-2 Scenes** | ~20+ | **174** |
| **Total Patches** | ~1,800 | **2,803** |
| **Patch Size** | 256 × 256 px | **240 × 240 px** |
| **Temporal Coverage** | 2015–2021 | **2015–2022** |
| **Tiles Covered** | ~20 tiles | **47 MGRS tiles** |
| **Countries** | ~10 | **22** |
| **Annotated Pixels** | ~1.3M | **~1.54M** |
| **Annotation Style** | Dense per patch | **Sparse per scene** |
| **# Thematic Classes** | 15 | **15** |
| **Spectral Resolution** | 11 bands (all resampled to 10m, single stacked GeoTIFF) | **11 bands at native resolution** (10m/20m/60m in separate files) |
| **Class Mask File** | `*_cl.tif` | **`*_cl_*.tif`** |
| **Confidence File** | `*_conf.tif` (1–4 levels) | **`*_conf_*.tif`** (1–3 levels) |
| **Report Proximity File** | ❌ Not present | **✅ `*_rep_*.tif`** (1=Very close, 2=Away, 3=No) |
| **RGB Quicklooks** | ❌ Not provided | **✅ `*_rgb_*.png`** |
| **Turbidity Index** | ❌ Not present | **✅ ACOLITE Turbidity products** |
| **Labels Mapping File** | ✅ `labels_mapping.txt` (JSON, explicit date+tile in filename) | **❌ No central labels file** — derived from mask scan |
| **Acquisition Date in Filename** | ✅ `S2_dd-mm-yy_ttt_n.tif` | **❌ Anonymized** (`Scene_X_L2R_*`) |
| **Train/Val/Test Splits** | ✅ Multiple folds (`train_X.txt`) | **✅ Single fold** (`train_X.txt`, `val_X.txt`, `test_X.txt`) |

### Class Overlap and Differences

| Class | MARIDA | MADOS |
|-------|--------|-------|
| Marine Debris | ✅ | ✅ |
| Dense Sargassum | ✅ | ✅ |
| Sparse Sargassum / Floating Algae | ✅ (Sparse Sargassum) | ✅ (Sparse Floating Algae) |
| Natural Organic Material | ✅ | ✅ |
| Ship | ✅ | ✅ |
| Marine Water | ✅ | ✅ |
| Sediment-Laden Water | ✅ | ✅ |
| Foam | ✅ | ✅ |
| Turbid Water | ✅ | ✅ |
| Shallow Water | ✅ | ✅ |
| **Clouds** | ✅ MARIDA only | ❌ |
| **Cloud Shadows** | ✅ MARIDA only | ❌ |
| **Waves** (separate) | ✅ MARIDA only | ❌ |
| **Wakes** (separate) | ✅ MARIDA only | ❌ |
| **Mixed Water** | ✅ MARIDA only | ❌ |
| **Oil Spill** | ❌ | ✅ MADOS only |
| **Oil Platform** | ❌ | ✅ MADOS only |
| **Jellyfish** | ❌ | ✅ MADOS only |
| **Sea Snot** | ❌ | ✅ MADOS only |
| **Waves & Wakes** (combined) | ❌ | ✅ MADOS only |

### Key Takeaways

> [!TIP]
> **For marine pollution research**, MADOS is superior due to its Oil Spill class, Report layer for ground-truth cross-validation, turbidity products, and native-resolution spectral bands. It is also ~8× larger in scene count.

> [!NOTE]
> **For cloud and cloud-shadow studies**, MARIDA is the only option as it explicitly labels atmospheric obstructions that MADOS excludes from its annotation set.

> [!IMPORTANT]
> **Class imbalance** is significant in both datasets. Marine Water dominates MADOS (~49% patch-level) while Marine Water similarly dominates MARIDA. Rare classes (Jellyfish, Sea Snot in MADOS; Foam, Wakes in MARIDA) require oversampling or class-weighted loss functions when training models.

---

## Summary of Generated Outputs

| File | Description |
|------|-------------|
| [01_patch_class_distribution.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/01_patch_class_distribution.png) | Patch-level class frequency bar chart |
| [03_scene_size_distribution.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/03_scene_size_distribution.png) | Histogram: patches per scene |
| [04_class_cooccurrence.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/04_class_cooccurrence.png) | 15×15 class co-occurrence heatmap |
| [05_pixel_class_distribution.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/05_pixel_class_distribution.png) | Pixel-level class distribution (log scale) |
| [06_sample_patches.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/06_sample_patches.png) | RGB + class mask side-by-side for 4 patches |
| [07_split_composition.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/07_split_composition.png) | Train/Val/Test class distribution grouped bar chart |
| [08_confidence_distribution.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/08_confidence_distribution.png) | Confidence level pixel distribution |
| [09_report_distribution.png](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/09_report_distribution.png) | Report proximity pixel distribution |
| [mados_labels_mapping.json](file:///C:/Users/Jagruthi/Downloads/MADOS/mados_eda_outputs/mados_labels_mapping.json) | Auto-generated patch→class-presence mapping |
