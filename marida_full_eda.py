"""
MARIDA Dataset — Full Exploratory Data Analysis
=================================================

Covers, end to end:
  1. Dataset structure discovery (what files actually exist on disk)
  2. Patch-level class distribution (from labels_mapping.txt)
  3. Pixel-level class distribution (from *_cl.tif masks)
  4. Confidence-level distribution (from *_conf.tif masks)
  5. Band statistics (min/max/mean/std per spectral band)
  6. Temporal distribution (acquisition dates, parsed from filenames)
  7. Scene/tile distribution (which S2 tiles contribute the most data)
  8. Train / Validation / Test split composition, per class
  9. Class co-occurrence heatmap (which classes appear together in patches)
  10. Sample patch visualizations (RGB composite + class mask side by side)

Requirements:
    pip install rasterio numpy pandas matplotlib seaborn --break-system-packages

USAGE:
    python marida_full_eda.py
"""

import os
import re
import json
import glob
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Configure styling for premium look
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16
})

# ============================================================
# CONFIG — PATHS RESOLVED DYNAMICALLY TO WORKSPACE ROOT
# ============================================================
DATA_ROOT = os.path.dirname(os.path.abspath(__file__))
LABELS_MAPPING_PATH = os.path.join(DATA_ROOT, "labels_mapping.txt")
PATCHES_DIR = os.path.join(DATA_ROOT, "patches")
SPLITS_DIR = os.path.join(DATA_ROOT, "splits")
OUTPUT_DIR = os.path.join(DATA_ROOT, "marida_eda_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "Marine Debris", "Dense Sargassum", "Sparse Sargassum",
    "Natural Organic Material", "Ship", "Clouds", "Marine Water",
    "Sediment-Laden Water", "Foam", "Turbid Water", "Shallow Water",
    "Waves", "Cloud Shadows", "Wakes", "Mixed Water",
]
# Digital-number mapping used inside the *_cl.tif masks (1-indexed, 0 = unlabeled/nodata)
CLASS_DN_MAP = {i + 1: name for i, name in enumerate(CLASS_NAMES)}

BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]  # MARIDA's 11 bands

def section(title):
    print()
    print("=" * 80)
    print(title.center(80))
    print("=" * 80)


# ============================================================
# 1. DATASET STRUCTURE DISCOVERY
# ============================================================
def discover_structure():
    section("1. DATASET STRUCTURE DISCOVERY")

    if not os.path.isdir(DATA_ROOT):
        print(f"[!] DATA_ROOT not found: {DATA_ROOT}")
        return

    print(f"Scanning directory: {DATA_ROOT}")
    all_files = glob.glob(os.path.join(DATA_ROOT, "**", "*"), recursive=True)
    print(f"Total files/folders found: {len(all_files)}")

    ext_counts = Counter(os.path.splitext(f)[1] for f in all_files if os.path.isfile(f))
    print("\nFile extensions present:")
    for ext, count in sorted(ext_counts.items(), key=lambda x: -x[1]):
        print(f"  {ext or '(no extension)':<15} {count:>6} files")

    tifs = [f for f in all_files if f.lower().endswith(".tif")]
    raw_patches = [f for f in tifs if "_cl" not in f and "_conf" not in f]
    cl_masks = [f for f in tifs if "_cl.tif" in f]
    conf_masks = [f for f in tifs if "_conf.tif" in f]

    print(f"\nRaw spectral patches (*.tif):     {len(raw_patches)}")
    print(f"Class mask patches (*_cl.tif):     {len(cl_masks)}")
    print(f"Confidence patches (*_conf.tif):   {len(conf_masks)}")

    if raw_patches:
        print(f"\nExample patch path:\n  {os.path.relpath(raw_patches[0], DATA_ROOT)}")


# ============================================================
# 2. PATCH-LEVEL CLASS DISTRIBUTION & SCENE/TEMPORAL ANALYSES
# ============================================================
def patch_level_stats():
    section("2. PATCH-LEVEL & SCENE EXPLORATION")

    if not os.path.isfile(LABELS_MAPPING_PATH):
        print(f"[!] labels_mapping.txt not found at {LABELS_MAPPING_PATH}")
        return None

    with open(LABELS_MAPPING_PATH) as f:
        data = json.load(f)

    total_patches = len(data)
    print(f"Total patches in labels_mapping.txt: {total_patches}")

    class_patch_counts = Counter()
    scene_patch_counts = defaultdict(int)
    tile_patch_counts = defaultdict(int)
    n_classes_per_patch = []
    dates = []

    for filename, labels in data.items():
        # Clean filename to extract fields
        name_clean = filename.replace(".tif", "")
        # Format S2_dd-mm-yy_ttt_n
        parts = name_clean.split("_")
        if len(parts) >= 4:
            # scene_id: S2_dd-mm-yy_ttt
            scene_id = "_".join(parts[:-1])
            tile_id = parts[2]
        else:
            scene_id = "unknown_scene"
            tile_id = "unknown_tile"

        scene_patch_counts[scene_id] += 1
        tile_patch_counts[tile_id] += 1
        n_classes_per_patch.append(sum(labels))

        # Parse date from S2_dd-mm-yy_ttt_n
        m = re.match(r"S2_(\d{1,2})-(\d{1,2})-(\d{2})_", filename)
        if m:
            d, mth, y = m.groups()
            year = 2000 + int(y)
            dates.append((year, int(mth)))

        for idx, present in enumerate(labels):
            if present:
                class_patch_counts[CLASS_NAMES[idx]] += 1

    print(f"Total unique scenes (date+tile): {len(scene_patch_counts)}")
    print(f"Average patches per scene: {total_patches / len(scene_patch_counts):.1f}")
    print(f"Average classes present per patch: {np.mean(n_classes_per_patch):.2f}")
    print(f"Max classes in a single patch: {max(n_classes_per_patch)}")

    print(f"\n{'Class Name':<28}{'Patches':>10}{'% of Patches':>15}")
    print("-" * 53)
    for cls in CLASS_NAMES:
        count = class_patch_counts[cls]
        print(f"{cls:<28}{count:>10}{100*count/total_patches:>14.2f}%")

    print("\nTop 5 contributing Sentinel-2 tiles:")
    for tile, count in sorted(tile_patch_counts.items(), key=lambda x: -x[1])[:5]:
        print(f"  Tile {tile}: {count} patches ({100*count/total_patches:.1f}%)")

    # --- Plot 1: Patch-level class distribution ---
    plt.figure(figsize=(11, 7))
    counts = [class_patch_counts[c] for c in CLASS_NAMES]
    colors = sns.color_palette("viridis", len(CLASS_NAMES))
    plt.barh(CLASS_NAMES, counts, color=colors, edgecolor="black", alpha=0.85)
    plt.xlabel("Number of Patches Containing Class")
    plt.title("MARIDA: Patch-Level Class Distribution")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_patch_class_distribution.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/01_patch_class_distribution.png")

    # --- Plot 2: Temporal distribution (Month-Year heatmap or histogram) ---
    if dates:
        df_dates = pd.DataFrame(dates, columns=["Year", "Month"])
        df_pivot = df_dates.groupby(["Year", "Month"]).size().unstack(fill_value=0)
        
        plt.figure(figsize=(10, 5))
        sns.heatmap(df_pivot, annot=True, fmt="d", cmap="YlGnBu", cbar=True, linewidths=0.5)
        plt.title("MARIDA: Temporal Distribution of Acquired Patches (Year vs Month)")
        plt.xlabel("Month")
        plt.ylabel("Year")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "02_temporal_distribution.png"), dpi=150)
        plt.close()
        print(f"[saved] {OUTPUT_DIR}/02_temporal_distribution.png")

    # --- Plot 3: Scene size distribution ---
    plt.figure(figsize=(8, 5))
    sns.histplot(list(scene_patch_counts.values()), bins=20, kde=True, color="teal", edgecolor="black")
    plt.xlabel("Patches per Scene")
    plt.ylabel("Frequency (Number of Scenes)")
    plt.title("MARIDA: Distribution of Scene Sizes (Patches per Scene)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_scene_size_distribution.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/03_scene_size_distribution.png")

    # --- Plot 4: Class co-occurrence heatmap ---
    cooc = np.zeros((15, 15), dtype=int)
    for labels in data.values():
        present_idx = [i for i, v in enumerate(labels) if v]
        for i in present_idx:
            for j in present_idx:
                cooc[i, j] += 1

    df_cooc = pd.DataFrame(cooc, index=CLASS_NAMES, columns=CLASS_NAMES)
    plt.figure(figsize=(12, 10))
    sns.heatmap(df_cooc, cmap="rocket_r", annot=False, cbar_kws={'label': 'Co-occurring patch count'})
    plt.title("MARIDA: Class Co-occurrence Heatmap (patch-level)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_class_cooccurrence.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/04_class_cooccurrence.png")

    return data


# ============================================================
# 3. PIXEL-LEVEL CLASS DISTRIBUTION (*_cl.tif masks)
# ============================================================
def pixel_level_stats():
    section("3. PIXEL-LEVEL CLASS DISTRIBUTION (*_cl.tif masks)")

    try:
        import rasterio
    except ImportError:
        print("[!] rasterio not installed. Skipping pixel-level stats.")
        return

    cl_files = glob.glob(os.path.join(PATCHES_DIR, "**", "*_cl.tif"), recursive=True)
    if not cl_files:
        print(f"[!] No *_cl.tif mask files found under {PATCHES_DIR}")
        return

    print(f"Found {len(cl_files)} class mask files. Reading pixel values...")

    pixel_counts = Counter()
    total_pixels = 0
    for i, path in enumerate(cl_files):
        with rasterio.open(path) as src:
            arr = src.read(1)
        values, counts = np.unique(arr, return_counts=True)
        for v, c in zip(values, counts):
            pixel_counts[int(v)] += int(c)
            total_pixels += int(c)
        if (i + 1) % 200 == 0 or (i + 1) == len(cl_files):
            print(f"  ...processed {i+1}/{len(cl_files)} masks")

    print(f"\nTotal pixels read across all masks: {total_pixels:,}")
    labeled_pixels = sum(c for dn, c in pixel_counts.items() if dn != 0)
    print(f"Total labeled (non-zero / non-nodata) pixels: {labeled_pixels:,}")

    print(f"\n{'Class Name':<28}{'Pixel Count':>15}{'% of Labeled Pixels':>22}")
    print("-" * 65)
    for dn in sorted(CLASS_DN_MAP.keys()):
        name = CLASS_DN_MAP[dn]
        count = pixel_counts.get(dn, 0)
        pct = 100 * count / labeled_pixels if labeled_pixels else 0
        print(f"{name:<28}{count:>15,}{pct:>21.3f}%")

    # --- Plot 5: Pixel-level class distribution (log scale) ---
    plt.figure(figsize=(11, 7))
    names = [CLASS_DN_MAP[dn] for dn in sorted(CLASS_DN_MAP.keys())]
    vals = [pixel_counts.get(dn, 0) for dn in sorted(CLASS_DN_MAP.keys())]
    colors = sns.color_palette("plasma", len(names))
    plt.barh(names, vals, color=colors, edgecolor="black", alpha=0.85)
    plt.xscale("log")
    plt.xlabel("Pixel Count (Log Scale)")
    plt.title("MARIDA: Pixel-Level Class Distribution (All Labeled Pixels)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_pixel_class_distribution.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/05_pixel_class_distribution.png")


# ============================================================
# 4. CONFIDENCE-LEVEL DISTRIBUTION (*_conf.tif masks)
# ============================================================
def confidence_level_stats():
    section("4. CONFIDENCE-LEVEL DISTRIBUTION (*_conf.tif masks)")

    try:
        import rasterio
    except ImportError:
        print("[!] rasterio not installed. Skipping confidence-level stats.")
        return

    conf_files = glob.glob(os.path.join(PATCHES_DIR, "**", "*_conf.tif"), recursive=True)
    if not conf_files:
        print(f"[!] No *_conf.tif mask files found under {PATCHES_DIR}")
        return

    print(f"Found {len(conf_files)} confidence mask files. Reading pixel values...")

    conf_counts = Counter()
    total_pixels = 0
    for i, path in enumerate(conf_files):
        with rasterio.open(path) as src:
            arr = src.read(1)
        values, counts = np.unique(arr, return_counts=True)
        for v, c in zip(values, counts):
            conf_counts[int(v)] += int(c)
            total_pixels += int(c)
        if (i + 1) % 200 == 0 or (i + 1) == len(conf_files):
            print(f"  ...processed {i+1}/{len(conf_files)} confidence masks")

    print(f"\nTotal pixels read across confidence masks: {total_pixels:,}")
    labeled_pixels = sum(c for dn, c in conf_counts.items() if dn != 0)
    print(f"Total labeled (non-zero) confidence pixels: {labeled_pixels:,}")

    CONF_MAP = {
        1: "1: High Confidence",
        2: "2: Moderate Confidence",
        3: "3: Low Confidence"
    }

    print(f"\n{'Confidence Category':<28}{'Pixel Count':>15}{'% of Labeled Pixels':>22}")
    print("-" * 65)
    
    unique_dns = sorted([dn for dn in conf_counts.keys() if dn != 0])
    for dn in unique_dns:
        name = CONF_MAP.get(dn, f"Value {dn}")
        count = conf_counts.get(dn, 0)
        pct = 100 * count / labeled_pixels if labeled_pixels else 0
        print(f"{name:<28}{count:>15,}{pct:>21.3f}%")

    # --- Plot 6: Confidence Level Distribution ---
    plt.figure(figsize=(8, 5))
    plot_labels = [CONF_MAP.get(dn, f"Value {dn}") for dn in unique_dns]
    plot_vals = [conf_counts.get(dn, 0) for dn in unique_dns]
    
    sns.barplot(x=plot_labels, y=plot_vals, palette="coolwarm", edgecolor="black", alpha=0.9)
    plt.ylabel("Pixel Count")
    plt.xlabel("Confidence Category")
    plt.title("MARIDA: Annotator Confidence Level Distribution")
    plt.gca().ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_confidence_level_distribution.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/06_confidence_level_distribution.png")


# ============================================================
# 5. BAND STATISTICS (spectral value ranges per band)
# ============================================================
def band_statistics(sample_size=100):
    section(f"5. BAND STATISTICS (sampling {sample_size} raw patches)")

    try:
        import rasterio
    except ImportError:
        print("[!] rasterio not installed — skipping band statistics.")
        return

    raw_files = [f for f in glob.glob(os.path.join(PATCHES_DIR, "**", "*.tif"), recursive=True)
                 if "_cl" not in f and "_conf" not in f]
    if not raw_files:
        print(f"[!] No raw spectral patches found under {PATCHES_DIR}")
        return

    sample = raw_files[:sample_size]
    print(f"Reading {len(sample)} patches to compute per-band statistics...")

    band_values = defaultdict(list)
    for path in sample:
        with rasterio.open(path) as src:
            n_bands = src.count
            for b in range(1, n_bands + 1):
                arr = src.read(b).astype(np.float32)
                arr = arr[arr > 0]  # drop nodata
                if arr.size:
                    band_values[b].append(arr)

    print(f"\nDetected {n_bands} bands per patch.")
    print(f"\n{'Band':<8}{'Min':>10}{'Max':>10}{'Mean':>10}{'Std':>10}")
    print("-" * 48)
    for b in sorted(band_values.keys()):
        all_vals = np.concatenate(band_values[b])
        label = BAND_NAMES[b - 1] if b - 1 < len(BAND_NAMES) else f"Band{b}"
        print(f"{label:<8}{all_vals.min():>10.4f}{all_vals.max():>10.4f}"
              f"{all_vals.mean():>10.4f}{all_vals.std():>10.4f}")


# ============================================================
# 6. TRAIN / VAL / TEST SPLIT COMPOSITION
# ============================================================
def split_composition(labels_data):
    section("6. TRAIN / VAL / TEST SPLIT COMPOSITION")

    if labels_data is None:
        print("[!] Skipping — labels_mapping.txt was not loaded successfully.")
        return

    split_files = {
        "train": glob.glob(os.path.join(SPLITS_DIR, "*train*")),
        "val": glob.glob(os.path.join(SPLITS_DIR, "*val*")),
        "test": glob.glob(os.path.join(SPLITS_DIR, "*test*")),
    }

    if not any(split_files.values()):
        print(f"[!] No split files found under {SPLITS_DIR}")
        return

    split_counts = {}
    for split_name, files in split_files.items():
        if not files:
            print(f"[!] No file found for split: {split_name}")
            continue
        with open(files[0]) as f:
            patch_names = [line.strip() for line in f if line.strip()]

        print(f"\n{split_name.upper()} split: {len(patch_names)} patches")
        class_counts = Counter()
        for name in patch_names:
            # Reconstruct key: S2_{name}.tif
            key = name if name.startswith("S2_") else f"S2_{name}"
            key = key if key.endswith(".tif") else key + ".tif"
            
            labels = labels_data.get(key)
            if labels:
                for idx, present in enumerate(labels):
                    if present:
                        class_counts[CLASS_NAMES[idx]] += 1
            else:
                # Fallback if names differ slightly
                alt_key = key.replace("S2_", "")
                labels = labels_data.get(alt_key)
                if labels:
                    for idx, present in enumerate(labels):
                        if present:
                            class_counts[CLASS_NAMES[idx]] += 1

        split_counts[split_name] = class_counts
        
        # Display split stats text
        for cls in CLASS_NAMES:
            print(f"  {cls:<28}{class_counts[cls]:>6}")

    # Plot Split Comparison
    df_splits = pd.DataFrame(split_counts).fillna(0)
    plt.figure(figsize=(12, 7))
    df_splits.plot(kind="bar", ax=plt.gca(), edgecolor="black", alpha=0.8)
    plt.title("MARIDA: Split Composition Comparison")
    plt.ylabel("Number of Patches")
    plt.xlabel("Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_split_composition.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/07_split_composition.png")


# ============================================================
# 7. SAMPLE PATCH VISUALIZATION (RGB + mask side by side)
# ============================================================
def visualize_samples(labels_data, n_samples=4):
    section(f"7. SAMPLE PATCH VISUALIZATION ({n_samples} examples)")

    try:
        import rasterio
    except ImportError:
        print("[!] rasterio not installed — skipping visualization.")
        return

    if labels_data is None:
        print("[!] Skipping — no labels data available.")
        return

    # Pick patches that contain Marine Debris (index 0) for illustrative purposes
    debris_patches = [name for name, labels in labels_data.items() if labels[0] == 1]
    
    # Fallback to any patches if no debris patches found
    if not debris_patches:
        print("[!] No debris-containing patches found in labels_mapping.txt. Selecting first available.")
        debris_patches = list(labels_data.keys())

    if not debris_patches:
        print("[!] No patches found for visualization.")
        return

    sample_names = debris_patches[:n_samples]
    print(f"Visualizing patches: {sample_names}")

    fig, axes = plt.subplots(len(sample_names), 2, figsize=(10, 4 * len(sample_names)))
    if len(sample_names) == 1:
        axes = [axes]

    for row, name in enumerate(sample_names):
        raw_matches = glob.glob(os.path.join(PATCHES_DIR, "**", name), recursive=True)
        cl_matches = glob.glob(os.path.join(PATCHES_DIR, "**", name.replace(".tif", "_cl.tif")), recursive=True)

        if not raw_matches or not cl_matches:
            # Try matching without folder prefixes if any
            name_base = os.path.basename(name)
            raw_matches = glob.glob(os.path.join(PATCHES_DIR, "**", name_base), recursive=True)
            cl_matches = glob.glob(os.path.join(PATCHES_DIR, "**", name_base.replace(".tif", "_cl.tif")), recursive=True)

        if not raw_matches or not cl_matches:
            print(f"  [!] Could not locate files for {name}, skipping row")
            continue

        with rasterio.open(raw_matches[0]) as src:
            # Sentinel-2 Bands in MARIDA: B1, B2(Blue), B3(Green), B4(Red), ...
            # Red is Band 4, Green is Band 3, Blue is Band 2 (1-indexed in rasterio)
            n_bands = src.count
            if n_bands >= 4:
                r = src.read(4)
                g = src.read(3)
                b_ = src.read(2)
            elif n_bands >= 3:
                r = src.read(3)
                g = src.read(2)
                b_ = src.read(1)
            else:
                r = g = b_ = src.read(1)

            rgb = np.dstack([r, g, b_]).astype(np.float32)
            # Custom 2%-98% stretch for clear, premium rendering
            p2, p98 = np.percentile(rgb, (2, 98))
            rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-8), 0, 1)

        with rasterio.open(cl_matches[0]) as src_cl:
            mask = src_cl.read(1)

        axes[row][0].imshow(rgb)
        axes[row][0].set_title(f"{os.path.basename(name)} — RGB (B4/B3/B2)")
        axes[row][0].axis("off")

        # Custom colormap for classification masks
        im_mask = axes[row][1].imshow(mask, cmap="tab20", vmin=0, vmax=15)
        axes[row][1].set_title(f"{os.path.basename(name)} — Class Mask")
        axes[row][1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_sample_patches.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/08_sample_patches.png")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("MARIDA DATASET — FULL EXPLORATORY DATA ANALYSIS (EDA)".center(80))
    print("=" * 80)
    print(f"Data Root Directory: {os.path.abspath(DATA_ROOT)}")
    print(f"Output Plots Folder: {os.path.abspath(OUTPUT_DIR)}")

    discover_structure()
    labels_data = patch_level_stats()
    pixel_level_stats()
    confidence_level_stats()
    band_statistics(sample_size=100)
    split_composition(labels_data)
    visualize_samples(labels_data)

    section("EDA COMPLETED SUCCESSFULLY")
    print(f"All generated plots are saved under: {os.path.abspath(OUTPUT_DIR)}")
    print("Check the printed tables above for the dataset profile report.\n")
