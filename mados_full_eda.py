import os
import re
import json
import glob
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import rasterio
except ImportError:
    rasterio = None

# ============================================================
# CONFIG — EDIT THESE PATHS TO MATCH YOUR LOCAL SETUP
# ============================================================
DATA_ROOT = "./MADOS"                       # root folder of the downloaded dataset
SPLITS_DIR = os.path.join(DATA_ROOT, "splits")     # folder with train_X.txt / val_X.txt / test_X.txt
OUTPUT_DIR = "./mados_eda_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# MADOS 15 thematic classes
CLASS_NAMES = [
    "Marine Debris",          # 1
    "Dense Sargassum",        # 2
    "Sparse Floating Algae",  # 3
    "Natural Organic Material",# 4
    "Ship",                   # 5
    "Oil Spill",              # 6
    "Marine Water",           # 7
    "Sediment-Laden Water",   # 8
    "Foam",                   # 9
    "Turbid Water",           # 10
    "Shallow Water",          # 11
    "Waves & Wakes",          # 12
    "Oil Platform",           # 13
    "Jellyfish",              # 14
    "Sea snot",               # 15
]
# Digital-number mapping used inside the *_cl.tif masks (1-indexed, 0 = unlabeled/nodata)
CLASS_DN_MAP = {i + 1: name for i, name in enumerate(CLASS_NAMES)}

# Sentinel-2 bands in MADOS and their resolutions
BAND_WAVELENGTHS = ["442", "492", "559", "665", "704", "739", "780", "833", "864", "1610", "2186"]
BAND_RESOLUTIONS = {
    "442": "60",   # B1
    "492": "10",   # B2
    "559": "10",   # B3
    "665": "10",   # B4
    "704": "20",   # B5
    "739": "20",   # B6
    "780": "20",   # B7
    "833": "10",   # B8
    "864": "20",   # B8A
    "1610": "20",  # B11
    "2186": "20",  # B12
}
BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# Custom beautiful color palette for the 15 classes + 1 nodata
MADOS_COLORS = [
    "#1a2e40", # 0: NoData / Deep water (dark slate blue)
    "#e6194b", # 1: Marine Debris (Red)
    "#3cb44b", # 2: Dense Sargassum (Green)
    "#ffe119", # 3: Sparse Floating Algae (Yellow)
    "#4363d8", # 4: Natural Organic Material (Blue)
    "#f58231", # 5: Ship (Orange)
    "#911eb4", # 6: Oil Spill (Purple)
    "#46f0f0", # 7: Marine Water (Cyan)
    "#f032e6", # 8: Sediment-Laden Water (Magenta)
    "#bcf60c", # 9: Foam (Lime)
    "#fabebe", # 10: Turbid Water (Pink)
    "#008080", # 11: Shallow Water (Teal)
    "#e6beff", # 12: Waves & Wakes (Lavender)
    "#9a6324", # 13: Oil Platform (Brown)
    "#fffac8", # 14: Jellyfish (Beige)
    "#800000", # 15: Sea snot (Maroon)
]

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 1. DATASET STRUCTURE DISCOVERY
# ============================================================
def discover_structure():
    section("1. DATASET STRUCTURE DISCOVERY")

    if not os.path.isdir(DATA_ROOT):
        print(f"[!] DATA_ROOT not found: {DATA_ROOT}")
        print("    -> Edit the DATA_ROOT variable at the top of this script.")
        return

    print(f"Scanning: {DATA_ROOT}")
    all_files = glob.glob(os.path.join(DATA_ROOT, "**", "*"), recursive=True)
    files_only = [f for f in all_files if os.path.isfile(f)]
    print(f"Total files found: {len(files_only)}")

    ext_counts = Counter(os.path.splitext(f)[1] for f in files_only)
    print("\nFile extensions present:")
    for ext, count in sorted(ext_counts.items(), key=lambda x: -x[1]):
        print(f"  {ext or '(no extension)':<15} {count:>6} files")

    cl_masks_10 = [f for f in files_only if "_cl_" in f and f"{os.sep}10{os.sep}" in f]
    cl_masks_20 = [f for f in files_only if "_cl_" in f and f"{os.sep}20{os.sep}" in f]
    conf_masks = [f for f in files_only if "_conf_" in f]
    rep_masks = [f for f in files_only if "_rep_" in f]
    rgb_pngs = [f for f in files_only if "_rgb_" in f]
    rhorc_bands = [f for f in files_only if "_rhorc_" in f]
    turbidity = [f for f in files_only if "_TUR_" in f or "_Nechad2016_" in f]

    print(f"\nMADOS Core File Types:")
    print(f"  Class mask patches at 10m (*_cl_*.tif):       {len(cl_masks_10)}")
    print(f"  Class mask patches at 20m (*_cl_*.tif):       {len(cl_masks_20)}")
    print(f"  Confidence patches (*_conf_*.tif):            {len(conf_masks)}")
    print(f"  Report existence patches (*_rep_*.tif):       {len(rep_masks)}")
    print(f"  RGB visualization quicklooks (*_rgb_*.png):    {len(rgb_pngs)}")
    print(f"  Spectral reflectance bands (*_rhorc_*.tif):   {len(rhorc_bands)}")
    print(f"  Turbidity product files:                       {len(turbidity)}")

    if cl_masks_10:
        print(f"\nExample patch path:\n  {os.path.relpath(cl_masks_10[0], DATA_ROOT)}")


# ============================================================
# 2. PATCH & PIXEL LEVEL STATS & CONFIDENCE/REPORT
# ============================================================
def analyze_masks_and_labels():
    section("2, 3, 4 & 5. PIXEL AND PATCH LEVEL STATS (MASKS ANALYSIS)")

    if not rasterio:
        print("[!] rasterio not installed. Cannot perform mask analysis.")
        return None

    # We will locate all 10m class mask files
    cl_files = glob.glob(os.path.join(DATA_ROOT, "Scene_*", "10", "*_cl_*.tif"))
    if not cl_files:
        print(f"[!] No class mask files found in {DATA_ROOT}/Scene_*/10/")
        return None

    print(f"Found {len(cl_files)} class mask files. Scanning pixel values...")
    print("Reading class, confidence, and report masks (optimized single loop)...")

    # Metrics collections
    patch_class_presence = {}
    pixel_counts = Counter()
    total_pixels = 0
    labeled_pixels = 0

    conf_counts = Counter()
    rep_counts = Counter()

    # Progress reporting interval
    report_interval = max(1, len(cl_files) // 5)

    for idx, cl_path in enumerate(cl_files):
        # Extract Scene and Patch IDs
        # e.g., C:/.../Scene_0/10/Scene_0_L2R_cl_1.tif -> Scene_0_1
        parts = os.path.basename(cl_path).split("_")
        scene_num = parts[1]
        patch_num = parts[-1].replace(".tif", "")
        patch_key = f"Scene_{scene_num}_{patch_num}"

        # Read class mask
        with rasterio.open(cl_path) as src:
            cl_arr = src.read(1)

        # Read confidence and report masks (in 10m folder as well)
        conf_path = cl_path.replace("_cl_", "_conf_")
        rep_path = cl_path.replace("_cl_", "_rep_")

        conf_arr = None
        if os.path.isfile(conf_path):
            with rasterio.open(conf_path) as src:
                conf_arr = src.read(1)
                
        rep_arr = None
        if os.path.isfile(rep_path):
            with rasterio.open(rep_path) as src:
                rep_arr = src.read(1)

        # Process class presence
        unique_classes = np.unique(cl_arr)
        # Class presence: 1 if class in unique_classes (excluding 0)
        presence = [1 if c in unique_classes else 0 for c in range(1, 16)]
        patch_class_presence[patch_key] = presence

        # Accumulate pixel counts
        vals, cnts = np.unique(cl_arr, return_counts=True)
        for v, c in zip(vals, cnts):
            pixel_counts[int(v)] += int(c)
            total_pixels += int(c)
            if v != 0:
                labeled_pixels += int(c)

        # Accumulate confidence counts
        if conf_arr is not None:
            c_vals, c_cnts = np.unique(conf_arr, return_counts=True)
            for v, c in zip(c_vals, c_cnts):
                conf_counts[int(v)] += int(c)

        # Accumulate report counts
        if rep_arr is not None:
            r_vals, r_cnts = np.unique(rep_arr, return_counts=True)
            for v, c in zip(r_vals, r_cnts):
                rep_counts[int(v)] += int(c)

        if (idx + 1) % report_interval == 0 or (idx + 1) == len(cl_files):
            print(f"  ... processed {idx + 1}/{len(cl_files)} patches")

    # Save the dynamically constructed labels mapping to JSON (like labels_mapping.txt)
    labels_mapping_out = os.path.join(OUTPUT_DIR, "mados_labels_mapping.json")
    with open(labels_mapping_out, "w") as f:
        json.dump(patch_class_presence, f, indent=4)
    print(f"\n[saved] Generated patch-level labels mapping saved to {labels_mapping_out}")

    total_patches = len(cl_files)
    print(f"\nTotal patches scanned: {total_patches}")
    print(f"Total pixels read across all masks: {total_pixels:,}")
    print(f"Total labeled (non-zero) pixels: {labeled_pixels:,} ({100*labeled_pixels/total_pixels:.2f}% of dataset)")

    # ------------------ PRINT STATS ------------------
    # 2. Patch-level class distribution
    print(f"\n{'Class':<28}{'Patches':>10}{'% of patches':>15}")
    print("-" * 53)
    patch_counts = Counter()
    for presence in patch_class_presence.values():
        for i, val in enumerate(presence):
            if val:
                patch_counts[CLASS_NAMES[i]] += 1

    for cls in CLASS_NAMES:
        count = patch_counts[cls]
        print(f"{cls:<28}{count:>10}{100*count/total_patches:>14.2f}%")

    # Plot Patch-level class distribution
    plt.figure(figsize=(10, 6))
    counts = [patch_counts[c] for c in CLASS_NAMES]
    colors = MADOS_COLORS[1:]
    plt.barh(CLASS_NAMES, counts, color=colors, edgecolor="black", alpha=0.85)
    plt.xlabel("Number of patches containing class")
    plt.title("MADOS: Patch-Level Class Distribution")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_patch_class_distribution.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/01_patch_class_distribution.png")

    # 3. Pixel-level class distribution
    print(f"\n{'Class':<28}{'Pixel Count':>15}{'% of labeled pixels':>22}")
    print("-" * 65)
    for dn in sorted(CLASS_DN_MAP.keys()):
        name = CLASS_DN_MAP[dn]
        count = pixel_counts.get(dn, 0)
        pct = 100 * count / labeled_pixels if labeled_pixels else 0
        print(f"{name:<28}{count:>15,}{pct:>21.3f}%")

    # Plot Pixel-level class distribution (log scale)
    plt.figure(figsize=(10, 6))
    vals = [pixel_counts.get(dn, 0) for dn in sorted(CLASS_DN_MAP.keys())]
    plt.barh(CLASS_NAMES, vals, color=colors, edgecolor="black", alpha=0.85)
    plt.xscale("log")
    plt.xlabel("Pixel count (log scale — classes span orders of magnitude)")
    plt.title("MADOS: Pixel-Level Class Distribution")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_pixel_class_distribution.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/05_pixel_class_distribution.png")

    # 4. Confidence-level distribution
    print(f"\nConfidence levels distribution:")
    conf_labels = {0: "Unlabeled/NoData", 1: "High Confidence", 2: "Moderate Confidence", 3: "Low Confidence"}
    print(f"  {'Confidence Level':<25}{'Pixel Count':>15}{'% of Total':>15}")
    print("-" * 55)
    for v in sorted(conf_labels.keys()):
        count = conf_counts.get(v, 0)
        print(f"  {conf_labels[v]:<25}{count:>15,}{100*count/total_pixels:>14.2f}%")

    # Plot Confidence distribution (excluding unlabeled)
    plt.figure(figsize=(7, 5))
    c_labels = ["High", "Moderate", "Low"]
    c_vals = [conf_counts.get(1, 0), conf_counts.get(2, 0), conf_counts.get(3, 0)]
    plt.bar(c_labels, c_vals, color=["#2ca02c", "#ff7f0e", "#d62728"], edgecolor="black", alpha=0.8)
    plt.ylabel("Number of pixels")
    plt.title("MADOS: Confidence-Level Distribution (labeled pixels)")
    plt.ticklabel_format(style="scientific", axis="y", scilimits=(0,0))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_confidence_distribution.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/08_confidence_distribution.png")

    # 5. Report existence distribution
    print(f"\nReport existence distribution:")
    rep_labels = {0: "Unlabeled/NoData", 1: "Very close", 2: "Away", 3: "No"}
    print(f"  {'Report Status':<25}{'Pixel Count':>15}{'% of Total':>15}")
    print("-" * 55)
    for v in sorted(rep_labels.keys()):
        count = rep_counts.get(v, 0)
        print(f"  {rep_labels[v]:<25}{count:>15,}{100*count/total_pixels:>14.2f}%")

    # Plot Report existence distribution (excluding unlabeled)
    plt.figure(figsize=(7, 5))
    r_labels = ["Very Close", "Away", "No"]
    r_vals = [rep_counts.get(1, 0), rep_counts.get(2, 0), rep_counts.get(3, 0)]
    plt.bar(r_labels, r_vals, color=["#1f77b4", "#9467bd", "#7f7f7f"], edgecolor="black", alpha=0.8)
    plt.ylabel("Number of pixels")
    plt.title("MADOS: Report Existence Distribution (labeled pixels)")
    plt.ticklabel_format(style="scientific", axis="y", scilimits=(0,0))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "09_report_distribution.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/09_report_distribution.png")

    # --- Class co-occurrence heatmap ---
    print("\nComputing class co-occurrence matrix...")
    cooc = np.zeros((15, 15), dtype=int)
    for presence in patch_class_presence.values():
        present_idx = [i for i, v in enumerate(presence) if v]
        for i in present_idx:
            for j in present_idx:
                cooc[i, j] += 1

    plt.figure(figsize=(11, 9))
    sns.heatmap(cooc, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="YlOrRd", annot=False, fmt="d")
    plt.title("MADOS: Class Co-occurrence Matrix (patch-level)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_class_cooccurrence.png"), dpi=150)
    plt.close()
    print(f"[saved] {OUTPUT_DIR}/04_class_cooccurrence.png")

    return patch_class_presence


# ============================================================
# 6. BAND STATISTICS (spectral values per band)
# ============================================================
def band_statistics(sample_size=100):
    section(f"6. BAND STATISTICS (sampling {sample_size} patches at native resolution)")

    if not rasterio:
        print("[!] rasterio not installed — skipping band statistics.")
        return

    cl_files = glob.glob(os.path.join(DATA_ROOT, "Scene_*", "10", "*_cl_*.tif"))
    if not cl_files:
        print("[!] No patches found to compute band statistics.")
        return

    # Sample patches
    np.random.seed(42)
    sample_cl_files = np.random.choice(cl_files, min(sample_size, len(cl_files)), replace=False)
    print(f"Reading spectral files for {len(sample_cl_files)} patches...")

    band_values = defaultdict(list)

    for idx, cl_path in enumerate(sample_cl_files):
        # Extract Scene and Patch ID
        parts = os.path.basename(cl_path).split("_")
        scene_num = parts[1]
        patch_num = parts[-1].replace(".tif", "")

        for wavelength in BAND_WAVELENGTHS:
            res = BAND_RESOLUTIONS[wavelength]
            # Construct path to band file
            # e.g., MADOS/Scene_0/10/Scene_0_L2R_rhorc_492_1.tif
            band_filename = f"Scene_{scene_num}_L2R_rhorc_{wavelength}_{patch_num}.tif"
            band_path = os.path.join(DATA_ROOT, f"Scene_{scene_num}", res, band_filename)

            if os.path.isfile(band_path):
                with rasterio.open(band_path) as src:
                    arr = src.read(1).astype(np.float32)
                    arr = arr[arr > 0]  # Drop nodata / zero pixels
                    if arr.size:
                        band_values[wavelength].append(arr)
            else:
                pass # Some bands might be missing for specific scenes/crops, ignore

    print(f"\n{'Band':<8}{'Wavelength':<12}{'Resolution':<12}{'Min':>10}{'Max':>10}{'Mean':>10}{'Std':>10}")
    print("-" * 76)
    for b_idx, wavelength in enumerate(BAND_WAVELENGTHS):
        label = BAND_NAMES[b_idx]
        res = BAND_RESOLUTIONS[wavelength]
        if wavelength in band_values and len(band_values[wavelength]) > 0:
            all_vals = np.concatenate(band_values[wavelength])
            print(f"{label:<8}{wavelength + ' nm':<12}{res + ' m':<12}"
                  f"{all_vals.min():>10.4f}{all_vals.max():>10.4f}"
                  f"{all_vals.mean():>10.4f}{all_vals.std():>10.4f}")
        else:
            print(f"{label:<8}{wavelength + ' nm':<12}{res + ' m':<12}{'N/A':>10}{'N/A':>10}{'N/A':>10}{'N/A':>10}")


# ============================================================
# 7. SCENE-LEVEL DISTRIBUTION
# ============================================================
def scene_distribution(patch_presence):
    section("7. SCENE-LEVEL PATCH DISTRIBUTION")

    if not patch_presence:
        print("[!] No patch presence data loaded.")
        return

    scene_counts = defaultdict(int)
    for patch_key in patch_presence.keys():
        # patch_key: Scene_X_P -> Scene_X
        parts = patch_key.split("_")
        scene_id = f"Scene_{parts[1]}"
        scene_counts[scene_id] += 1

    total_scenes = len(scene_counts)
    print(f"Total unique Sentinel-2 scenes in dataset: {total_scenes}")
    print(f"Average patches per scene: {len(patch_presence) / total_scenes:.1f}")
    
    sorted_scenes = sorted(scene_counts.items(), key=lambda x: -x[1])
    print("\nTop 10 scenes contributing the most patches:")
    for scene, count in sorted_scenes[:10]:
        print(f"  {scene:<15} {count:>5} patches ({100*count/len(patch_presence):.2f}%)")

    # Plot scene size distribution histogram
    plt.figure(figsize=(8, 5))
    plt.hist(list(scene_counts.values()), bins=25, color="seagreen", edgecolor="black", alpha=0.8)
    plt.xlabel("Number of patches per scene")
    plt.ylabel("Number of scenes")
    plt.title("MADOS: Distribution of Patches per Scene")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_scene_size_distribution.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/03_scene_size_distribution.png")


# ============================================================
# 8. TRAIN / VAL / TEST SPLIT COMPOSITION
# ============================================================
def split_composition(patch_presence):
    section("8. TRAIN / VAL / TEST SPLIT COMPOSITION")

    if not patch_presence:
        print("[!] Skipping — no patch label data available.")
        return

    split_files = {
        "train": glob.glob(os.path.join(SPLITS_DIR, "*train*")),
        "val": glob.glob(os.path.join(SPLITS_DIR, "*val*")),
        "test": glob.glob(os.path.join(SPLITS_DIR, "*test*")),
    }

    if not any(split_files.values()):
        print(f"[!] No split files found under {SPLITS_DIR}")
        return

    split_stats = {}
    for split_name, files in split_files.items():
        if not files:
            print(f"[!] No file found for split: {split_name}")
            continue
        with open(files[0]) as f:
            patch_names = [line.strip() for line in f if line.strip()]

        print(f"\n{split_name.upper()} split: {len(patch_names)} patches")
        class_counts = Counter()
        for name in patch_names:
            # Name in split files: Scene_X_P
            # Standardize key
            key = name
            presence = patch_presence.get(key)
            if presence:
                for idx, present in enumerate(presence):
                    if present:
                        class_counts[CLASS_NAMES[idx]] += 1
            else:
                pass # Patch listed in split but not found/scanned

        split_stats[split_name] = class_counts
        for cls in CLASS_NAMES:
            print(f"  {cls:<28}{class_counts[cls]:>6}")

    # Plot split composition comparison
    df_list = []
    for split_name, class_counts in split_stats.items():
        for cls in CLASS_NAMES:
            df_list.append({"Split": split_name.capitalize(), "Class": cls, "Patches": class_counts[cls]})
    df = pd.DataFrame(df_list)

    plt.figure(figsize=(12, 7))
    sns.barplot(data=df, x="Class", y="Patches", hue="Split", palette="Set2", edgecolor="black")
    plt.xticks(rotation=90)
    plt.xlabel("Class Name")
    plt.ylabel("Number of patches containing class")
    plt.title("MADOS: Train / Val / Test Split Composition per Class")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_split_composition.png"), dpi=150)
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/07_split_composition.png")


# ============================================================
# 10. SAMPLE PATCH VISUALIZATION (RGB + mask side by side)
# ============================================================
def visualize_samples(patch_presence, n_samples=4):
    section(f"10. SAMPLE PATCH VISUALIZATION ({n_samples} examples)")

    if not rasterio:
        print("[!] rasterio not installed — skipping sample visualization.")
        return

    if not patch_presence:
        print("[!] Skipping — no patch labels available.")
        return

    # Pick patches that contain Marine Debris (index 0)
    debris_patches = [name for name, labels in patch_presence.items() if labels[0] == 1]
    if not debris_patches:
        print("[!] No Marine Debris patches found for visualization. Picking random patches...")
        debris_patches = list(patch_presence.keys())

    # Sort or select representative samples
    np.random.seed(10)
    sample_names = np.random.choice(debris_patches, min(n_samples, len(debris_patches)), replace=False)
    print(f"Visualizing patches: {sample_names}")

    fig, axes = plt.subplots(len(sample_names), 2, figsize=(10, 4 * len(sample_names)))
    if len(sample_names) == 1:
        axes = [axes]

    import matplotlib.colors as mcolors
    cmap_mados = mcolors.ListedColormap(MADOS_COLORS)
    bounds = np.arange(-0.5, 16.5, 1)
    norm_mados = mcolors.BoundaryNorm(bounds, cmap_mados.N)

    for row, name in enumerate(sample_names):
        # Extract Scene and Patch IDs
        parts = name.split("_")
        scene_num = parts[1]
        patch_num = parts[-1]

        # Construct paths
        rgb_path = os.path.join(DATA_ROOT, f"Scene_{scene_num}", "10", f"Scene_{scene_num}_L2R_rgb_{patch_num}.png")
        cl_path = os.path.join(DATA_ROOT, f"Scene_{scene_num}", "10", f"Scene_{scene_num}_L2R_cl_{patch_num}.tif")

        if not os.path.isfile(rgb_path) or not os.path.isfile(cl_path):
            print(f"  [!] Missing files for {name}, skipping")
            continue

        # Load RGB PNG
        rgb = plt.imread(rgb_path)

        # Load class mask
        with rasterio.open(cl_path) as src:
            mask = src.read(1)

        # Plot RGB
        axes[row][0].imshow(rgb)
        axes[row][0].set_title(f"{name} — RGB Quicklook")
        axes[row][0].axis("off")

        # Plot Class Mask
        im = axes[row][1].imshow(mask, cmap=cmap_mados, norm=norm_mados)
        axes[row][1].set_title(f"{name} — Class Mask (10m)")
        axes[row][1].axis("off")

    # Add a global legend at the bottom of the figure
    plt.tight_layout()

    # Create dummy patches for legend handles
    import matplotlib.patches as mpatches
    legend_handles = []
    legend_handles.append(mpatches.Patch(color=MADOS_COLORS[0], label="0: Unlabeled / Nodata"))
    for i, cls in enumerate(CLASS_NAMES):
        legend_handles.append(mpatches.Patch(color=MADOS_COLORS[i+1], label=f"{i+1}: {cls}"))

    # Adjust layout to place legend nicely
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=8)
    plt.savefig(os.path.join(OUTPUT_DIR, "06_sample_patches.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[saved] {OUTPUT_DIR}/06_sample_patches.png")


# ============================================================
# DATASET COMPARISON REPORT
# ============================================================
def dataset_comparison_report():
    section("DATASET COMPARISON: MADOS VS MARIDA")
    comparison = """
--------------------------------------------------------------------------------
FEATURE                  MARIDA DATASET                        MADOS DATASET
--------------------------------------------------------------------------------
Global Scenes            20+ Sentinel-2 scenes                 174 Sentinel-2 scenes
Temporal Coverage        2015 - 2021                           2015 - 2022
Sentinel-2 Tiles         Multiple global coastal zones         47 different MGRS tiles
Image Resolution Layers  Resampled single stacked GeoTIFF      Native bands separated in
                         (all 11 bands resized to 10m)         10m, 20m, 60m folders

Thematic Classes         15 classes                            15 classes
Unique Classes           Clouds, Cloud Shadows, Waves,         Oil Spill, Jellyfish, Sea snot,
                         Wakes, Mixed Water                    Waves & Wakes, Oil Platform

Auxiliary Layers         Class Mask, Confidence                Class Mask, Confidence,
                                                               Report Existence (_rep.tif),
                                                               Turbidity indices (ACOLITE)

Metadata Structure       labels_mapping.txt & CSV logs         Splits train/val/test lists,
                         with explicit dates/tiles in files    anonymized scene numbers,
                                                               pixel-level labels
--------------------------------------------------------------------------------
"""
    print(comparison)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("MADOS DATASET — FULL EXPLORATORY DATA ANALYSIS")
    print(f"Data root: {os.path.abspath(DATA_ROOT)}")
    print(f"Outputs will be saved to: {os.path.abspath(OUTPUT_DIR)}")

    discover_structure()
    patch_presence = analyze_masks_and_labels()
    band_statistics(sample_size=100)
    scene_distribution(patch_presence)
    split_composition(patch_presence)
    visualize_samples(patch_presence, n_samples=4)
    dataset_comparison_report()

    section("DONE")
    print(f"All plots saved in: {os.path.abspath(OUTPUT_DIR)}")
    print("MADOS vs MARIDA comparison has been completed.")
