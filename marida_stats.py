"""
Compute class-wise tabulation stats from MARIDA's labels_mapping.txt

Usage:
    python marida_class_stats.py path/to/labels_mapping.txt

Produces:
    - Patch-level class distribution (how many patches contain each class)
    - Class co-occurrence context (patches often contain multiple classes)
    - Per-scene (per S2 tile+date) patch counts
"""

import json
import sys
from collections import Counter, defaultdict

CLASS_NAMES = [
    "Marine Debris",
    "Dense Sargassum",
    "Sparse Sargassum",
    "Natural Organic Material",
    "Ship",
    "Clouds",
    "Marine Water",
    "Sediment-Laden Water",
    "Foam",
    "Turbid Water",
    "Shallow Water",
    "Waves",
    "Cloud Shadows",
    "Wakes",
    "Mixed Water",
]

def main(path):
    with open(path, "r") as f:
        data = json.load(f)

    total_patches = len(data)
    class_patch_counts = Counter()
    scene_patch_counts = defaultdict(int)
    classes_per_patch = Counter()

    for filename, labels in data.items():
        # filename format: S2_dd-mm-yy_ttt_n.tif -> scene id is everything before the last _n
        scene_id = "_".join(filename.replace(".tif", "").split("_")[:-1])
        scene_patch_counts[scene_id] += 1

        n_classes_present = sum(labels)
        classes_per_patch[n_classes_present] += 1

        for idx, present in enumerate(labels):
            if present:
                class_patch_counts[CLASS_NAMES[idx]] += 1

    print(f"Total patches: {total_patches}")
    print(f"Total unique scenes (date+tile): {len(scene_patch_counts)}")
    print()
    print(f"{'Class':<28}{'Patches containing class':>28}{'% of patches':>15}")
    print("-" * 71)
    for cls in CLASS_NAMES:
        count = class_patch_counts[cls]
        pct = 100 * count / total_patches
        print(f"{cls:<28}{count:>28}{pct:>14.2f}%")

    print()
    print("Patches per scene (top 10 largest scenes):")
    for scene, count in sorted(scene_patch_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {scene}: {count} patches")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python marida_class_stats.py path/to/labels_mapping.txt")
        sys.exit(1)
    main(sys.argv[1])
