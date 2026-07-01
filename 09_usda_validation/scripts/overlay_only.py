"""
Generates a single overlay map: TP / FP / FN detections vs USDA canopy 2022.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import rasterio
from rasterio.transform import rowcol
from rasterio.features import geometry_mask
from scipy.ndimage import label as ndlabel
from shapely.geometry import Point

warnings.filterwarnings("ignore")

BASE          = Path(__file__).parent.parent.parent
DETECTIONS    = BASE / "01_04_tree_detection/results/data/detections/trees.geojson"
CANOPY_RASTER = BASE / "Davis_USDA_Tree_Map_Data/urbancanopy2022/Davis_canopy2022.tif"
BOUNDARY_SHP  = BASE / "Davis_USDA_Tree_Map_Data/urbanboundary/Davis.shp"
OUTPUT_DIR    = BASE / "09_usda_validation/results/data/visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

C_TP     = "#2ecc71"
C_FP     = "#e74c3c"
C_FN     = "#3498db"
C_CANOPY = "#27ae60"
DARK_BG  = "#0d1117"
TEXT_COL = "#e6edf3"

# ── load detections ────────────────────────────────────────────────────────────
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
).to_crs("EPSG:3310")

# ── sample canopy raster → TP / FP ────────────────────────────────────────────
print("Classifying detections …")
with rasterio.open(CANOPY_RASTER) as src:
    transform   = src.transform
    canopy_full = src.read(1)
    bounds      = src.bounds
    px_w, px_h  = abs(transform.a), abs(transform.e)

xs = [g.x for g in det_gdf.geometry]
ys = [g.y for g in det_gdf.geometry]
r_arr, c_arr = rowcol(transform, xs, ys)
r_arr = np.clip(np.asarray(r_arr, int), 0, canopy_full.shape[0] - 1)
c_arr = np.clip(np.asarray(c_arr, int), 0, canopy_full.shape[1] - 1)
sampled = canopy_full[r_arr, c_arr]
is_tp   = sampled == 1

tp_gdf = det_gdf[is_tp].copy()
fp_gdf = det_gdf[~is_tp].copy()
tp_n, fp_n = int(is_tp.sum()), int((~is_tp).sum())

# ── FN blobs clipped to model hull ∩ USDA boundary ───────────────────────────
print("Computing FN blobs (fair region) …")
det_hull  = det_gdf.geometry.unary_union.convex_hull
usda_geom = gpd.read_file(BOUNDARY_SHP).geometry.unary_union

ds = 8
full_h, full_w = canopy_full.shape
h2, w2 = full_h // ds, full_w // ds
from rasterio.transform import Affine
transform_ds = Affine(px_w * ds, 0, bounds.left, 0, -px_h * ds, bounds.top)

hull_mask    = ~geometry_mask([det_hull],  out_shape=(h2, w2), transform=transform_ds, invert=False)
usda_mask    = ~geometry_mask([usda_geom], out_shape=(h2, w2), transform=transform_ds, invert=False)
overlap_mask = hull_mask & usda_mask

canopy_ds      = (canopy_full[:h2*ds, :w2*ds] == 1).reshape(h2, ds, w2, ds).any(axis=(1, 3))
canopy_overlap = canopy_ds & overlap_mask

# stamp TP coverage
tp_covered = np.zeros((h2, w2), dtype=bool)
tp_xs = [g.x for g in tp_gdf.geometry]
tp_ys = [g.y for g in tp_gdf.geometry]
tp_r, tp_c = rowcol(transform_ds, tp_xs, tp_ys)
tp_r = np.clip(np.asarray(tp_r, int), 0, h2 - 1)
tp_c = np.clip(np.asarray(tp_c, int), 0, w2 - 1)
for r, c in zip(tp_r, tp_c):
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if 0 <= r + dr < h2 and 0 <= c + dc < w2:
                tp_covered[r + dr, c + dc] = True

fn_mask = canopy_overlap & ~tp_covered
labeled_fn, fn_n = ndlabel(fn_mask)

# centroids of FN blobs for plotting
fn_xs, fn_ys = [], []
for lbl in range(1, fn_n + 1):
    ys_b, xs_b = np.where(labeled_fn == lbl)
    cy = ys_b.mean() * ds
    cx = xs_b.mean() * ds
    fn_xs.append(bounds.left + cx * px_w)
    fn_ys.append(bounds.top  - cy * px_h)

fn_gdf = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in zip(fn_xs, fn_ys)], crs="EPSG:3310")

precision = tp_n / (tp_n + fp_n)
recall    = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"TP={tp_n:,}  FP={fp_n}  FN={fn_n:,}  P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}")

# ── canopy raster for background display ──────────────────────────────────────
ds_plot = 16
canopy_plot = canopy_full[::ds_plot, ::ds_plot].astype(float)
canopy_plot[canopy_plot == 255] = np.nan
canopy_plot[canopy_plot == 1]   = 1.0
extent_3310 = [bounds.left, bounds.right, bounds.bottom, bounds.top]

boundary = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:3310")
bx = boundary.total_bounds

# ── plot ───────────────────────────────────────────────────────────────────────
print("Plotting …")
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor("#161b22")
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")

# canopy background
cmap_c = LinearSegmentedColormap.from_list("canopy", [DARK_BG, C_CANOPY], N=2)
ax.imshow(canopy_plot, cmap=cmap_c, alpha=0.50, aspect="auto",
          extent=extent_3310, origin="upper", vmin=0, vmax=1)

# city boundary
boundary.boundary.plot(ax=ax, color="#f0f6fc", linewidth=1.2, zorder=3)

# FN blobs
ax.scatter(fn_xs, fn_ys, c=C_FN, s=5, alpha=0.30, linewidths=0, zorder=4)

# FP
fp_xs_plot = [g.x for g in fp_gdf.geometry]
fp_ys_plot = [g.y for g in fp_gdf.geometry]
ax.scatter(fp_xs_plot, fp_ys_plot, c=C_FP, s=12, alpha=0.80, linewidths=0, zorder=5)

# TP
tp_xs_plot = [g.x for g in tp_gdf.geometry]
tp_ys_plot = [g.y for g in tp_gdf.geometry]
ax.scatter(tp_xs_plot, tp_ys_plot, c=C_TP, s=10, alpha=0.70, linewidths=0, zorder=6)

ax.set_xlim(bx[0] - 300, bx[2] + 300)
ax.set_ylim(bx[1] - 300, bx[3] + 300)
ax.set_xlabel("Easting (m, EPSG:3310)", color=TEXT_COL, fontsize=10)
ax.set_ylabel("Northing (m, EPSG:3310)", color=TEXT_COL, fontsize=10)
ax.tick_params(colors=TEXT_COL, labelsize=9)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e3:.1f}k"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e3:.1f}k"))

# legend
legend_elements = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_TP,
           markersize=8, label=f"True Positive — {tp_n:,}  (P = {precision:.3f})"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_FP,
           markersize=8, label=f"False Positive — {fp_n}"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_FN,
           markersize=8, alpha=0.6, label=f"False Negative blobs — {fn_n:,}  (R = {recall:.3f})"),
    Line2D([0], [0], color=C_CANOPY, linewidth=4, alpha=0.5, label="USDA Canopy 2022"),
    Line2D([0], [0], color="#f0f6fc", linewidth=1.5, label="Davis City Boundary"),
]
leg = ax.legend(handles=legend_elements, loc="upper right", fontsize=9,
                framealpha=0.35, facecolor="#21262d", edgecolor="#30363d",
                labelcolor=TEXT_COL, handlelength=1.6)

ax.set_title("TP / FP / FN Overlay  |  Pipeline Detections vs USDA Canopy 2022\n"
             f"(clipped to model hull ∩ USDA boundary — {det_hull.intersection(usda_geom).area/1e6:.1f} km²  |  F1 = {f1:.3f})",
             color=TEXT_COL, fontsize=12, fontweight="bold", pad=10)

fig.tight_layout()
out_path = OUTPUT_DIR / "13_overlay_only.png"
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved → {out_path}")
plt.close(fig)
