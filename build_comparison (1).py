"""
MARIDA vs MADOS comparative analysis builder.

Reads ONLY existing files of this repository (nothing is modified):
  - mados_full_eda.py / marida_full_eda.py    -> CLASS_NAMES (class IDs = list position + 1)
  - walkthrough_mados.md / walkthrough_marida.md -> pixel counts, confidence, splits
  - unified_taxonomy.csv                       -> independent cross-check of pixel counts
  - mados_eda_outputs/mados_labels_mapping.json, marida_eda_outputs/labels_mapping.txt
                                               -> patches, scenes, per-class patch counts
and writes into this folder:
  - comparison_dashboard.html        (self-contained, editable class grouping)
  - original_class_comparison.csv
  - consolidated_distribution.csv

Each dataset is analysed independently; pixel totals are never pooled. Percentages use
labelled pixels (class != 0) as denominator. Unlabelled pixels are never counted as
background.

Usage:  python -I build_comparison.py [repo_root]
"""
import ast
import csv
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(HERE)


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def class_names_from_script(rel):
    """Read the CLASS_NAMES list literal without executing the script."""
    tree = ast.parse(read(rel))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CLASS_NAMES" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("CLASS_NAMES not found in " + rel)


def table_rows(section_text):
    for line in section_text.splitlines():
        if line.strip().startswith("|"):
            yield [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]


def num(s):
    return int(s.replace(",", ""))


# ---------------------------------------------------------------- class IDs
MADOS_NAMES = class_names_from_script("mados_full_eda.py")
MARIDA_NAMES = class_names_from_script("marida_full_eda.py")
assert len(MADOS_NAMES) == 15 and len(MARIDA_NAMES) == 15

# ------------------------------------------------------------ pixel counts
md_mados = read("walkthrough_mados.md")
md_marida = read("walkthrough_marida.md")

mados_px, mados_patch_wt = {}, {}
sec3 = md_mados.split("## Section 3")[1].split("## Section 4")[0]
for c in table_rows(sec3):
    if len(c) == 3 and re.fullmatch(r"[\d,]+", c[1]):
        mados_px[c[0]] = num(c[1])
sec2 = md_mados.split("## Section 2")[1].split("## Section 3")[0]
for c in table_rows(sec2):
    if len(c) == 3 and re.fullmatch(r"[\d,]+", c[1]) and c[2].endswith("%"):
        mados_patch_wt[c[0]] = num(c[1])

marida_px, marida_patch_wt = {}, {}
secA = md_marida.split("### A.")[1].split("### B.")[0]
for c in table_rows(secA):
    if len(c) == 5 and re.fullmatch(r"[\d,]+", c[3]):
        marida_patch_wt[c[0]] = num(c[1])
        marida_px[c[0]] = num(c[3])

assert set(mados_px) == set(MADOS_NAMES), set(MADOS_NAMES) ^ set(mados_px)
assert set(marida_px) == set(MARIDA_NAMES), set(MARIDA_NAMES) ^ set(marida_px)

# ------------------------------------- cross-check 1: unified_taxonomy.csv
def norm(s):
    return s.replace(" and ", " & ").lower()


with open(os.path.join(ROOT, "unified_taxonomy.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        for ds, src_col, px_col, table in (
            ("MARIDA", "marida_source", "marida_pixels", marida_px),
            ("MADOS", "mados_source", "mados_pixels", mados_px),
        ):
            src = r[src_col]
            if src == "-":
                assert int(r[px_col]) == 0
                continue
            lookup = {norm(k): v for k, v in table.items()}
            total = sum(lookup[norm(n.strip())] for n in src.split(","))
            assert total == int(r[px_col]), (ds, src, total, r[px_col])

# --------------------------- cross-check 2: patch counts vs label JSON files
with open(os.path.join(ROOT, "mados_eda_outputs", "mados_labels_mapping.json")) as f:
    mados_presence = json.load(f)
with open(os.path.join(ROOT, "marida_eda_outputs", "labels_mapping.txt")) as f:
    marida_presence = json.load(f)


def patch_counts(presence, names):
    return {n: sum(v[i] for v in presence.values()) for i, n in enumerate(names)}


mados_patches = patch_counts(mados_presence, MADOS_NAMES)
marida_patches = patch_counts(marida_presence, MARIDA_NAMES)
assert mados_patches == mados_patch_wt, "MADOS patch counts differ from walkthrough"
assert marida_patches == marida_patch_wt, "MARIDA patch counts differ from walkthrough"

# ------------------------------------------------------------ derived facts
n_mados, n_marida = len(mados_presence), len(marida_presence)
mados_scenes = {k.rsplit("_", 1)[0] for k in mados_presence}
marida_scene_keys = {"_".join(k.split("_")[:3]) for k in marida_presence}
marida_tiles = {k.split("_")[2] for k in marida_presence}
dates = []
for s in marida_scene_keys:
    d, m, y = s.split("_")[1].split("-")
    dates.append(datetime.date(2000 + int(y), int(m), int(d)))

mados_labelled = sum(mados_px.values())
marida_labelled = sum(marida_px.values())

# Constants quoted from the walkthroughs (not recomputable without the rasters)
MADOS_PATCH = 240            # walkthrough_mados.md; consistent with total pixels below
MADOS_TOTAL_PX = 161_452_800  # walkthrough_mados.md Section 3
MARIDA_PATCH = 256           # stated only in walkthrough_mados.md comparison table
MADOS_CONF = {"High": 1_506_042, "Moderate": 36_598, "Low": 1_547}
MARIDA_CONF = {"High": 833_808, "Moderate": 2_022, "Low": 1_547}
MADOS_SPLIT = (1433, 642, 728)
MARIDA_SPLIT = (694, 328, 359)
MADOS_HEADLINE_LABELLED = 1_544_187  # walkthrough_mados.md headline (= confidence-layer total)

assert n_mados * MADOS_PATCH ** 2 == MADOS_TOTAL_PX
assert sum(MADOS_SPLIT) == n_mados and sum(MARIDA_SPLIT) == n_marida
assert sum(MARIDA_CONF.values()) == marida_labelled
assert sum(MADOS_CONF.values()) == MADOS_HEADLINE_LABELLED
mados_gap = mados_labelled - MADOS_HEADLINE_LABELLED  # 6,723 px


def pct(a, b, nd=2):
    return f"{100 * a / b:.{nd}f}%"


def conf_str(c):
    t = sum(c.values())
    return " · ".join(f"{k} {pct(v, t)}" for k, v in c.items())


TAG = '<span class="tag">derived</span>'
overview = [
    ["Sensor", "Sentinel-2 multispectral", "Sentinel-2 multispectral"],
    ["Original classes", "15 (IDs 1–15; 0 = unlabelled)", "15 (IDs 1–15; 0 = unlabelled)"],
    ["Class overlap",
     "10 shared by name · 1 partial (Waves + Wakes) · 3 MARIDA-only",
     "10 shared by name · 1 partial (Waves &amp; Wakes) · 4 MADOS-only"],
    ["Scenes",
     f"{len(marida_scene_keys)} scenes (date × tile), {len(marida_tiles)} MGRS tiles, "
     f"{min(dates)} to {max(dates)} {TAG}",
     f"{len(mados_scenes)} scenes, 47 MGRS tiles, 2015–2022 (scene dates anonymised)"],
    ["Patches", f"{n_marida:,}", f"{n_mados:,}"],
    ["Patch size", f"{MARIDA_PATCH} × {MARIDA_PATCH} px (quoted in walkthrough, not measured)",
     f"{MADOS_PATCH} × {MADOS_PATCH} px (matches {MADOS_TOTAL_PX:,} px read)"],
    ["Train / val / test patches", " / ".join(f"{x:,}" for x in MARIDA_SPLIT),
     " / ".join(f"{x:,}" for x in MADOS_SPLIT)],
    ["Labelled pixels (class ≠ 0)", f"{marida_labelled:,}", f"{mados_labelled:,}"],
    ["Share of all pixels labelled",
     f"≈{pct(marida_labelled, n_marida * MARIDA_PATCH ** 2)} (assumes {MARIDA_PATCH}² patches) {TAG}",
     f"{pct(mados_labelled, MADOS_TOTAL_PX)} of {MADOS_TOTAL_PX:,} px"],
    ["Avg labelled pixels per patch", f"≈{marida_labelled / n_marida:,.0f} {TAG}",
     f"≈{mados_labelled / n_mados:,.0f} {TAG}"],
    ["Annotation style",
     "Sparse pixel labels; 0 = no-data",
     "Sparse pixel labels; 0 = unlabelled (never counted as background)"],
    ["Annotator confidence (share of labelled px)", conf_str(MARIDA_CONF), conf_str(MADOS_CONF)],
    ["Auxiliary layers", "Confidence mask",
     "Confidence mask · report-proximity mask · RGB quicklook · turbidity products"],
    ["Spectral bands", "11: B1–B8, B8A, B11, B12", "11: B1–B8, B8A, B11, B12"],
    ["Spatial resolution", "All bands resampled to 10 m in one stacked GeoTIFF",
     "Native, separate files: 10 m (B2, B3, B4, B8) · 20 m (B5, B6, B7, B8A, B11, B12) · 60 m (B1)"],
]

VERDICT = {
    "Sensor": "Same", "Original classes": "Same", "Class overlap": "Similar",
    "Scenes": "Different", "Patches": "Different", "Patch size": "Different",
    "Train / val / test patches": "Different", "Labelled pixels (class ≠ 0)": "Different",
    "Share of all pixels labelled": "Similar", "Avg labelled pixels per patch": "Similar",
    "Annotation style": "Same", "Annotator confidence (share of labelled px)": "Similar",
    "Auxiliary layers": "Different", "Spectral bands": "Same", "Spatial resolution": "Different",
}
for r in overview:
    r.append(VERDICT[r[0]])

# ------------------------------------------------------------ class tables
grouping = json.load(open(os.path.join(HERE, "class_grouping.json"), encoding="utf-8"))
types = grouping["type_of_original_class"]


def build_classes(names, px, patches, ds):
    out = []
    for i, n in enumerate(names):
        cid = i + 1
        out.append({
            "id": cid, "name": n, "pixels": px[n], "patches": patches[n],
            "type": types[n], "proposed": grouping["mapping"][ds][str(cid)],
        })
    return out


def idof(names, n):
    return names.index(n) + 1


def row(status, label, ma, mo, span=None, skip=False):
    r = {"status": status, "label": label,
         "marida": idof(MARIDA_NAMES, ma) if ma else None,
         "mados": idof(MADOS_NAMES, mo) if mo else None}
    if span:
        r["madosSpan"] = span
    if skip:
        r["madosSkip"] = True
    return r


alignment = [
    row("common", "Marine Debris", "Marine Debris", "Marine Debris"),
    row("common", "Dense Sargassum", "Dense Sargassum", "Dense Sargassum"),
    row("common", "Sparse Sargassum / Floating Algae", "Sparse Sargassum", "Sparse Floating Algae"),
    row("common", "Natural Organic Material", "Natural Organic Material", "Natural Organic Material"),
    row("common", "Ship", "Ship", "Ship"),
    row("common", "Marine Water", "Marine Water", "Marine Water"),
    row("common", "Sediment-Laden Water", "Sediment-Laden Water", "Sediment-Laden Water"),
    row("common", "Foam", "Foam", "Foam"),
    row("common", "Turbid Water", "Turbid Water", "Turbid Water"),
    row("common", "Shallow Water", "Shallow Water", "Shallow Water"),
    row("partial", "Waves  (MARIDA) ↔ Waves &amp; Wakes (MADOS)", "Waves", "Waves & Wakes", span=2),
    row("partial", "Wakes  (MARIDA) ↔ Waves &amp; Wakes (MADOS)", "Wakes", "Waves & Wakes", skip=True),
    row("marida", "Clouds", "Clouds", None),
    row("marida", "Cloud Shadows", "Cloud Shadows", None),
    row("marida", "Mixed Water", "Mixed Water", None),
    row("mados", "Oil Spill", None, "Oil Spill"),
    row("mados", "Oil Platform", None, "Oil Platform"),
    row("mados", "Jellyfish", None, "Jellyfish"),
    row("mados", "Sea snot", None, "Sea snot"),
]
assert sum(1 for a in alignment if a["marida"]) == 15
assert len({a["mados"] for a in alignment if a["mados"]}) == 15

data = {
    "finals": grouping["final_classes"],
    "finalKeys": {"Water": "water", "Marine Debris": "debris", "Algae": "algae",
                  "Oil Spill": "oil", "Non-Pollutants": "non"},
    "datasets": {
        "MARIDA": {"classes": build_classes(MARIDA_NAMES, marida_px, marida_patches, "MARIDA"),
                   "labelled": marida_labelled},
        "MADOS": {"classes": build_classes(MADOS_NAMES, mados_px, mados_patches, "MADOS"),
                  "labelled": mados_labelled,
                  "totalPixels": MADOS_TOTAL_PX,
                  "unlabelled": MADOS_TOTAL_PX - mados_labelled},
    },
    "alignment": alignment,
    "overview": overview,
    "labelledGap": {"classSum": mados_labelled, "headline": MADOS_HEADLINE_LABELLED, "diff": mados_gap},
}

# ---------------------------------------------------------------- CSV output
def cls(ds, cid):
    return data["datasets"][ds]["classes"][cid - 1]


with open(os.path.join(HERE, "original_class_comparison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["status", "aligned_class", "marida_id", "marida_class", "marida_pixels",
                "marida_pct_of_labelled", "mados_id", "mados_class", "mados_pixels",
                "mados_pct_of_labelled"])
    for a in alignment:
        m = cls("MARIDA", a["marida"]) if a["marida"] else None
        d = cls("MADOS", a["mados"]) if a["mados"] else None
        w.writerow([
            a["status"], a["label"].replace("&amp;", "&"),
            m["id"] if m else "", m["name"] if m else "", m["pixels"] if m else "",
            f'{100 * m["pixels"] / marida_labelled:.3f}' if m else "",
            d["id"] if d else "", d["name"] if d else "", d["pixels"] if d else "",
            f'{100 * d["pixels"] / mados_labelled:.3f}' if d else "",
        ])

with open(os.path.join(HERE, "consolidated_distribution.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "final_class", "pixels", "pct_of_labelled_pixels", "original_ids", "original_classes"])
    for ds in ("MARIDA", "MADOS"):
        tot = data["datasets"][ds]["labelled"]
        for fin in data["finals"][ds]:
            mem = [c for c in data["datasets"][ds]["classes"] if c["proposed"] == fin]
            px = sum(c["pixels"] for c in mem)
            w.writerow([ds, fin, px, f"{100 * px / tot:.3f}",
                        " ".join(str(c["id"]) for c in mem), "; ".join(c["name"] for c in mem)])

# ----------------------------------------------------------------- HTML
with open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8") as f:
    tpl = f.read()
payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
html = tpl.replace("/*__DATA__*/null", payload)
with open(os.path.join(HERE, "comparison_dashboard.html"), "w", encoding="utf-8") as f:
    f.write(html)

print("OK  MARIDA", n_marida, "patches,", f"{marida_labelled:,}", "labelled px")
print("OK  MADOS ", n_mados, "patches,", f"{mados_labelled:,}", "labelled px")
print("NOTE MADOS class-sum vs walkthrough headline differ by", f"{mados_gap:,}", "px")
print("Wrote comparison_dashboard.html, original_class_comparison.csv, consolidated_distribution.csv")
