"""
Validation: compare pipeline detections (01_04) against USDA canopy ground truth.

Outputs a 6-panel figure saved to the visualizations folder.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import reproject, Resampling
from scipy.ndimage import label as ndlabel
from shapely.geometry import Point, box
from shapely.ops import unary_union

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent.parent  # treeProjectDavis root
DETECTIONS    = BASE / "01_04_tree_detection/results/data/detections/trees.geojson"
CANOPY_RASTER = BASE / "Davis_USDA_Tree_Map_Data/urbancanopy2022/Davis_canopy2022.tif"
BOUNDARY_SHP  = BASE / "Davis_USDA_Tree_Map_Data/urbanboundary/Davis.shp"
OUTPUT_DIR    = BASE / "09_usda_validation/results/data/visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD    = 0.05   # keep all detections (model already low confidence)
CANOPY_VAL        = 1      # pixel value = canopy in USDA raster
CROWN_AREA_M2     = 38.5   # ~7 m diameter crown → used for FN estimation
RASTER_SUBSAMPLE  = 8      # downsample factor for map rendering

# ── 1. Load detections ─────────────────────────────────────────────────────────
print("Loading detections …")
with open(DETECTIONS) as f:
    geojson = json.load(f)

feats = geojson["features"]
lons  = [ft["geometry"]["coordinates"][0] for ft in feats]
lats  = [ft["geometry"]["coordinates"][1] for ft in feats]
confs = [ft["properties"]["confidence"]   for ft in feats]

det_gdf = gpd.GeoDataFrame(
    {"confidence": confs},
    geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)],
    crs="EPSG:4326",
)

# Keep only detections above threshold
det_gdf = det_gdf[det_gdf["confidence"] >= CONF_THRESHOLD].copy()
print(f"  {len(det_gdf)} detections (conf ≥ {CONF_THRESHOLD})")

# ── 2. Reproject to raster CRS (EPSG:3310) ────────────────────────────────────
print("Reprojecting detections to EPSG:3310 …")
det_proj = det_gdf.to_crs("EPSG:3310")

# ── 3. Sample USDA canopy raster at each detection ────────────────────────────
print("Sampling canopy raster …")
with rasterio.open(CANOPY_RASTER) as src:
    transform    = src.transform
    canopy_full  = src.read(1)          # uint8; 1=canopy, 255=no-canopy
    raster_shape = canopy_full.shape
    raster_crs   = src.crs
    bounds       = src.bounds
    px_w, px_h   = abs(transform.a), abs(transform.e)

coords = [(g.x, g.y) for g in det_proj.geometry]
xs = [c[0] for c in coords]
ys = [c[1] for c in coords]

rows_arr, cols_arr = rowcol(transform, xs, ys)
rows_arr = np.asarray(rows_arr, dtype=int)
cols_arr = np.asarray(cols_arr, dtype=int)

valid = (
    (rows_arr >= 0) & (rows_arr < raster_shape[0]) &
    (cols_arr >= 0) & (cols_arr < raster_shape[1])
)

sampled = np.full(len(coords), 255, dtype=np.uint8)
sampled[valid] = canopy_full[rows_arr[valid], cols_arr[valid]]

# ── 4. Classify TP / FP ───────────────────────────────────────────────────────
det_proj = det_proj.copy()
det_proj["canopy_val"] = sampled
det_proj["in_bounds"]  = valid
det_proj["label"]      = np.where(sampled == CANOPY_VAL, "TP", "FP")

tp_gdf = det_proj[det_proj["label"] == "TP"]
fp_gdf = det_proj[det_proj["label"] == "FP"]
tp_n   = len(tp_gdf)
fp_n   = len(fp_gdf)

# ── 5. Estimate FN via connected-component canopy blobs ───────────────────────
print("Estimating false negatives (canopy clusters) …")
canopy_mask = (canopy_full == CANOPY_VAL)

# Downsample for labelling speed (8× → ~4.8 m pixels)
ds = RASTER_SUBSAMPLE
canopy_ds = canopy_mask[::ds, ::ds]

labeled_ds, n_components = ndlabel(canopy_ds)
print(f"  {n_components:,} canopy blobs at {ds}× downscale")

# For each blob, find its centroid and check if any TP is within ~1 crown radius
blob_centroids = []
for lbl in range(1, n_components + 1):
    ys_b, xs_b = np.where(labeled_ds == lbl)
    cy = ys_b.mean() * ds  # back to full-res pixel
    cx = xs_b.mean() * ds
    # Convert to EPSG:3310 coordinates
    geo_x = bounds.left + cx * px_w
    geo_y = bounds.top  - cy * px_h
    blob_centroids.append((geo_x, geo_y))

blobs_gdf = gpd.GeoDataFrame(
    {"blob_id": range(n_components)},
    geometry=[Point(x, y) for x, y in blob_centroids],
    crs="EPSG:3310",
)

# Spatial join: blobs within 5 m of a TP → covered
tp_buf = tp_gdf.copy()
tp_buf["geometry"] = tp_buf.geometry.buffer(5.0)
covered = gpd.sjoin(blobs_gdf, tp_buf[["geometry"]], how="left", predicate="intersects")
fn_blobs = covered[covered.index_right.isna()]
fn_n = len(fn_blobs)

print(f"  TP={tp_n}  FP={fp_n}  FN-blobs={fn_n}")

# ── 6. Metrics ────────────────────────────────────────────────────────────────
precision = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else 0
recall    = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
canopy_area_ha  = canopy_mask.sum() * px_w * px_h / 1e4

print(f"\n{'─'*40}")
print(f"  Total detections : {len(det_proj):>6,}")
print(f"  True  Positives  : {tp_n:>6,}  ({tp_n/len(det_proj)*100:.1f}%)")
print(f"  False Positives  : {fp_n:>6,}  ({fp_n/len(det_proj)*100:.1f}%)")
print(f"  False Negatives  : {fn_n:>6,}  (undetected canopy blobs)")
print(f"  Precision        : {precision:.3f}")
print(f"  Recall           : {recall:.3f}")
print(f"  F1               : {f1:.3f}")
print(f"  USDA canopy area : {canopy_area_ha:.1f} ha")
print(f"{'─'*40}\n")

# ── 7. Prepare downsampled raster for plotting ─────────────────────────────────
print("Preparing map data …")
ds_plot = 16
canopy_plot = canopy_full[::ds_plot, ::ds_plot].astype(float)
canopy_plot[canopy_plot == 255] = np.nan   # mask non-canopy
canopy_plot[canopy_plot == CANOPY_VAL] = 1.0

# Extent in WGS84 for map axes (reproject boundary for display)
boundary = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:3310")
bx = boundary.total_bounds  # [minx, miny, maxx, maxy]

# Build pixel extent for imshow
extent_3310 = [bounds.left, bounds.right, bounds.bottom, bounds.top]

# ── 8. Plot ────────────────────────────────────────────────────────────────────
print("Building figure …")
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#0d1117")

gs = gridspec.GridSpec(
    3, 3,
    figure=fig,
    hspace=0.42,
    wspace=0.35,
    left=0.06, right=0.97,
    top=0.92, bottom=0.06,
)

# Colour palette
C_TP = "#2ecc71"    # green
C_FP = "#e74c3c"    # red
C_FN = "#3498db"    # blue
C_CANOPY = "#27ae60"
DARK_BG = "#161b22"
TEXT_COL = "#e6edf3"

def _ax(gs_slice, title=""):
    ax = fig.add_subplot(gs_slice)
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    if title:
        ax.set_title(title, color=TEXT_COL, fontsize=10, fontweight="bold", pad=6)
    return ax

# ── Panel 1 (large): Geographic overlay map ──────────────────────────────────
ax_map = _ax(gs[0:2, 0:2], "Overlay: TP / FP / FN  |  Pipeline vs USDA Canopy 2022")

# Canopy raster background
cmap_canopy = LinearSegmentedColormap.from_list("canopy", ["#0d1117", C_CANOPY], N=2)
ax_map.imshow(
    canopy_plot, cmap=cmap_canopy, alpha=0.55, aspect="auto",
    extent=extent_3310, origin="upper", vmin=0, vmax=1,
)

# Boundary outline
boundary.boundary.plot(ax=ax_map, color="#f0f6fc", linewidth=1.0, zorder=3)

# FN blobs (blue)
if len(fn_blobs) > 0:
    fn_xs = [g.x for g in fn_blobs.geometry]
    fn_ys = [g.y for g in fn_blobs.geometry]
    ax_map.scatter(fn_xs, fn_ys, c=C_FN, s=6, alpha=0.35, linewidths=0, zorder=4, label="FN (missed canopy)")

# FP points (red)
fp_xs = [g.x for g in fp_gdf.geometry]
fp_ys = [g.y for g in fp_gdf.geometry]
ax_map.scatter(fp_xs, fp_ys, c=C_FP, s=10, alpha=0.65, linewidths=0, zorder=5, label="FP (wrong detection)")

# TP points (green)
tp_xs = [g.x for g in tp_gdf.geometry]
tp_ys = [g.y for g in tp_gdf.geometry]
ax_map.scatter(tp_xs, tp_ys, c=C_TP, s=10, alpha=0.75, linewidths=0, zorder=6, label="TP (correct detection)")

ax_map.set_xlim(bx[0] - 200, bx[2] + 200)
ax_map.set_ylim(bx[1] - 200, bx[3] + 200)
ax_map.set_xlabel("Easting (m, EPSG:3310)", color=TEXT_COL, fontsize=8)
ax_map.set_ylabel("Northing (m, EPSG:3310)", color=TEXT_COL, fontsize=8)
ax_map.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e3:.1f}k"))
ax_map.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e3:.1f}k"))

leg = ax_map.legend(loc="upper right", fontsize=8, framealpha=0.3,
                    facecolor="#21262d", edgecolor="#30363d", labelcolor=TEXT_COL,
                    markerscale=1.6)

# ── Panel 2: TP / FP / FN bar chart ──────────────────────────────────────────
ax_bar = _ax(gs[0, 2], "Detection Classification")
counts = [tp_n, fp_n, fn_n]
labels = ["True\nPositives", "False\nPositives", "False\nNegatives"]
colors = [C_TP, C_FP, C_FN]
bars   = ax_bar.bar(labels, counts, color=colors, edgecolor="#21262d", linewidth=0.8)
for bar, cnt in zip(bars, counts):
    ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
                f"{cnt:,}", ha="center", va="bottom", color=TEXT_COL, fontsize=9, fontweight="bold")
ax_bar.set_ylabel("Count", color=TEXT_COL, fontsize=8)
ax_bar.yaxis.label.set_color(TEXT_COL)
ax_bar.tick_params(axis="x", colors=TEXT_COL)
ax_bar.tick_params(axis="y", colors=TEXT_COL)
ax_bar.set_ylim(0, max(counts) * 1.18)
ax_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))

# ── Panel 3: Precision / Recall / F1 gauge bars ──────────────────────────────
ax_met = _ax(gs[1, 2], "Performance Metrics")
metric_names  = ["Precision", "Recall", "F1 Score"]
metric_values = [precision, recall, f1]
metric_colors = ["#f39c12", "#9b59b6", "#1abc9c"]
y_pos = np.arange(len(metric_names))
hbars = ax_met.barh(y_pos, metric_values, color=metric_colors, edgecolor="#21262d", height=0.55)
for i, (val, bar) in enumerate(zip(metric_values, hbars)):
    ax_met.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", color=TEXT_COL, fontsize=9, fontweight="bold")
ax_met.set_yticks(y_pos)
ax_met.set_yticklabels(metric_names, color=TEXT_COL, fontsize=9)
ax_met.set_xlim(0, 1.15)
ax_met.set_xlabel("Score", color=TEXT_COL, fontsize=8)
ax_met.axvline(1.0, color="#30363d", linewidth=0.8, linestyle="--")

# ── Panel 4: Confidence histogram TP vs FP ───────────────────────────────────
ax_hist = _ax(gs[2, 0], "Detection Confidence: TP vs FP")
tp_conf = tp_gdf["confidence"].values
fp_conf = fp_gdf["confidence"].values
bins = np.linspace(0, 1, 31)
ax_hist.hist(tp_conf, bins=bins, color=C_TP, alpha=0.7, label=f"TP (n={tp_n:,})", edgecolor="#0d1117", linewidth=0.4)
ax_hist.hist(fp_conf, bins=bins, color=C_FP, alpha=0.7, label=f"FP (n={fp_n:,})", edgecolor="#0d1117", linewidth=0.4)
ax_hist.set_xlabel("Confidence Score", color=TEXT_COL, fontsize=8)
ax_hist.set_ylabel("Count", color=TEXT_COL, fontsize=8)
ax_hist.legend(fontsize=8, framealpha=0.3, facecolor="#21262d",
               edgecolor="#30363d", labelcolor=TEXT_COL)
ax_hist.axvline(tp_conf.mean(), color=C_TP, linewidth=1.3, linestyle="--", alpha=0.9)
ax_hist.axvline(fp_conf.mean(), color=C_FP, linewidth=1.3, linestyle="--", alpha=0.9)

# ── Panel 5: Cumulative precision vs confidence threshold ─────────────────────
ax_cum = _ax(gs[2, 1], "Precision vs Confidence Threshold")
thresholds = np.linspace(0.05, 0.85, 60)
prec_curve = []
recall_curve = []
for t in thresholds:
    subset = det_proj[det_proj["confidence"] >= t]
    n_tp = (subset["label"] == "TP").sum()
    n_fp = (subset["label"] == "FP").sum()
    p = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0
    r = n_tp / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0
    prec_curve.append(p)
    recall_curve.append(r)

ax_cum.plot(thresholds, prec_curve,  color="#f39c12", linewidth=2.0, label="Precision")
ax_cum.plot(thresholds, recall_curve, color="#9b59b6", linewidth=2.0, label="Recall")
ax_cum.axvline(CONF_THRESHOLD, color="#e6edf3", linewidth=1, linestyle=":", alpha=0.7,
               label=f"Current threshold ({CONF_THRESHOLD})")
ax_cum.set_xlabel("Confidence Threshold", color=TEXT_COL, fontsize=8)
ax_cum.set_ylabel("Score", color=TEXT_COL, fontsize=8)
ax_cum.set_ylim(0, 1.05)
ax_cum.legend(fontsize=8, framealpha=0.3, facecolor="#21262d",
              edgecolor="#30363d", labelcolor=TEXT_COL)

# ── Panel 6: Summary text stats ───────────────────────────────────────────────
ax_txt = _ax(gs[2, 2], "Summary Statistics")
ax_txt.axis("off")
stats_lines = [
    ("Total Detections",        f"{len(det_proj):,}"),
    ("True Positives (TP)",     f"{tp_n:,}  ({tp_n/len(det_proj)*100:.1f}%)"),
    ("False Positives (FP)",    f"{fp_n:,}  ({fp_n/len(det_proj)*100:.1f}%)"),
    ("False Negatives (FN)",    f"{fn_n:,}  blobs"),
    ("Precision",               f"{precision:.3f}"),
    ("Recall",                  f"{recall:.3f}"),
    ("F1 Score",                f"{f1:.3f}"),
    ("USDA Canopy Area",        f"{canopy_area_ha:.1f} ha"),
    ("USDA Canopy Blobs",       f"{n_components:,}"),
    ("Avg TP Confidence",       f"{tp_conf.mean():.3f}"),
    ("Avg FP Confidence",       f"{fp_conf.mean():.3f}"),
]
y0 = 0.96
for label, val in stats_lines:
    ax_txt.text(0.04, y0, label + ":", color="#8b949e", fontsize=8.5, transform=ax_txt.transAxes, va="top")
    ax_txt.text(0.96, y0, val,          color=TEXT_COL,   fontsize=8.5, transform=ax_txt.transAxes, va="top", ha="right", fontweight="bold")
    ax_txt.plot([0, 1], [y0 - 0.01, y0 - 0.01], color="#21262d", linewidth=0.5, transform=ax_txt.transAxes, clip_on=False)
    y0 -= 0.085

# ── Global title ──────────────────────────────────────────────────────────────
fig.text(0.5, 0.965, "Davis Urban Tree Detection Validation  |  Pipeline vs USDA Canopy 2022",
         ha="center", va="top", color=TEXT_COL, fontsize=14, fontweight="bold")
fig.text(0.5, 0.945, "Ground truth: USDA 0.6 m canopy raster (EPSG:3310)  ·  Detections: DeepForest+SAM pipeline",
         ha="center", va="top", color="#8b949e", fontsize=9)

out_path = OUTPUT_DIR / "12_tp_fp_fn_validation.png"
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"\nSaved → {out_path}")
plt.close(fig)
