"""
Script 08 — Cross-Domain Statistical Analysis (publication-level)
=================================================================
Fuses every product from the pipeline onto one common 100 m analysis grid and
runs descriptive + inferential statistics across domains:

  Trees / canopy (scripts 01–04):  trees.geojson, tree_crowns.geojson,
                                    canopy_mask.tif, analysis/summary.csv
  Climate        (script 06):       climate/davis_temperature.tif
  Infrastructure (script 07):       infrastructure/davis_roads.tif,
                                    davis_sidewalks.tif

Per 100 m cell it derives: tree_count, canopy_pct, mean temperature (°C),
road cover (%), sidewalk cover (%). It then quantifies the relationships an
urban-forestry paper cares about — canopy↔temperature cooling, tree/canopy↔
road proximity (street trees), and the full correlation structure — plus crown
size and detection-confidence distributions.

This is a CPU-only analysis of existing outputs; runs locally or on Kaggle.
Dependencies: numpy pandas geopandas rasterio scipy matplotlib.

Outputs → OUTPUT_DIR:
  cell_level_dataset.csv              merged analysis-ready table (one row / cell)
  summary_statistics.csv              describe() of every variable
  15_summary_statistics_table.png
  16_variable_distributions.png
  17_crown_area_distribution.png
  18_detection_confidence.png
  19_correlation_matrix.png
  20_canopy_vs_temperature.png        cooling effect (regression)
  21_canopy_cooling_binned.png
  22_trees_vs_roads.png               street-tree clustering
  23_distance_to_nearest_road.png
  24_spatial_small_multiples.png
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.mask
import rasterio.transform
import rasterio.windows
from rasterio.features import geometry_mask
from scipy import stats
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box as shapely_box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# Paths resolve relative to the project root (this file lives in 08_statistics/),
# so the script runs correctly from anywhere. Runs locally against the by-stage
# result folders; needs: numpy pandas geopandas rasterio scipy matplotlib.
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

R_TREES    = os.path.join(BASE, "01_04_tree_detection/results/data")
R_CLIMATE  = os.path.join(BASE, "06_07_climate_roads/results/data")
R_INFRA    = os.path.join(BASE, "06_07_climate_roads/results/data")
BOUNDARY   = os.path.join(BASE, "boundary/davis_city_boundary.geojson")  # falls back to .shp
OUTPUT_DIR = os.path.join(BASE, "08_statistics/results")

TREES_GEOJSON  = f"{R_TREES}/detections/trees.geojson"
CROWNS_GEOJSON = f"{R_TREES}/segments/tree_crowns.geojson"
CANOPY_MASK    = f"{R_TREES}/segments/canopy_mask.tif"
TEMP_TIF       = f"{R_CLIMATE}/climate/davis_temperature.tif"
ROADS_TIF      = f"{R_INFRA}/infrastructure/davis_roads.tif"
SIDEWALKS_TIF  = f"{R_INFRA}/infrastructure/davis_sidewalks.tif"

GRID_SIZE_M = 100
METRIC_CRS  = "EPSG:32610"
PUB_DPI     = 300

plt.rcParams.update({
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "figure.facecolor": "white",
})
# ---------------------------------------------------------------------------


# ── Loading ──────────────────────────────────────────────────────────────────

def load_boundary():
    os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")
    path = BOUNDARY if os.path.exists(BOUNDARY) else BOUNDARY.replace(".geojson", ".shp")
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def build_grid(boundary_4326):
    b = boundary_4326.to_crs(METRIC_CRS)
    west, south, east, north = b.total_bounds
    rows, cid = [], 0
    y = south
    while y < north:
        x = west
        while x < east:
            rows.append({"cell_id": cid,
                         "geometry": shapely_box(x, y, min(x + GRID_SIZE_M, east),
                                                 min(y + GRID_SIZE_M, north))})
            cid += 1
            x += GRID_SIZE_M
        y += GRID_SIZE_M
    grid = gpd.GeoDataFrame(rows, crs=METRIC_CRS)
    grid = gpd.clip(grid, b).reset_index(drop=True)
    grid = grid[~grid.geometry.is_empty].reset_index(drop=True)
    return grid


# ── Zonal statistics ─────────────────────────────────────────────────────────

def zonal_fraction(tif_path, grid, target_value=1):
    """Fraction of each cell whose pixels == target_value.
    Denominator is ALL pixels inside the cell polygon (via geometry_mask), counted
    from the RAW band — independent of the file's nodata. This matters because the
    road/sidewalk masks store background as 0 with nodata=0; relying on nodata would
    drop all background and report ~100% cover for any cell touching a road."""
    out = []
    full_box = None
    with rasterio.open(tif_path) as src:
        full_box = rasterio.windows.Window(0, 0, src.width, src.height)
        g = grid.to_crs(src.crs)
        for i, (_, cell) in enumerate(g.iterrows()):
            if i % 500 == 0:
                print(f"    {os.path.basename(tif_path)}: {i}/{len(g)}", end="\r")
            try:
                minx, miny, maxx, maxy = cell.geometry.bounds
                win = rasterio.windows.from_bounds(minx, miny, maxx, maxy, src.transform)
                win = win.round_offsets().round_lengths().intersection(full_box)
                if win.width <= 0 or win.height <= 0:
                    out.append(0.0); continue
                arr = src.read(1, window=win)                       # raw values, keeps 0s
                wt  = src.window_transform(win)
                gm  = geometry_mask([cell.geometry.__geo_interface__],
                                    out_shape=arr.shape, transform=wt, invert=True)
                tot = int(gm.sum())
                hit = int(((arr == target_value) & gm).sum())
                out.append(hit / tot if tot else 0.0)
            except Exception:
                out.append(0.0)
    print()
    return np.array(out)


def zonal_mean(tif_path, grid, nodata=None):
    """Mean of valid pixels per cell (for continuous rasters like temperature)."""
    out = []
    with rasterio.open(tif_path) as src:
        nd = src.nodata if nodata is None else nodata
        g = grid.to_crs(src.crs)
        for i, (_, cell) in enumerate(g.iterrows()):
            if i % 500 == 0:
                print(f"    {os.path.basename(tif_path)}: {i}/{len(g)}", end="\r")
            try:
                arr, _ = rasterio.mask.mask(src, [cell.geometry.__geo_interface__],
                                            crop=True, filled=False)
                band = arr[0]
                valid = band.compressed()
                if nd is not None:
                    valid = valid[valid != nd]
                out.append(float(valid.mean()) if valid.size else np.nan)
            except Exception:
                out.append(np.nan)
    print()
    return np.array(out)


def count_points(grid, points_4326):
    pts = points_4326.to_crs(grid.crs)
    j = gpd.sjoin(pts, grid, how="inner", predicate="within")
    counts = j.groupby("cell_id").size()
    return grid["cell_id"].map(counts).fillna(0).astype(int).values


# ── Build the merged per-cell dataset ────────────────────────────────────────

def build_dataset():
    print("Loading boundary + building 100 m grid ...")
    boundary = load_boundary()
    grid = build_grid(boundary)
    print(f"  {len(grid):,} cells within Davis boundary")

    print("Counting trees per cell ...")
    trees = gpd.read_file(TREES_GEOJSON).to_crs("EPSG:4326")
    grid["tree_count"] = count_points(grid, trees)

    print("Canopy cover per cell ...")
    grid["canopy_pct"] = zonal_fraction(CANOPY_MASK, grid, 1) * 100

    print("Mean temperature per cell ...")
    grid["temp_c"] = zonal_mean(TEMP_TIF, grid)

    print("Road cover per cell ...")
    grid["road_pct"] = zonal_fraction(ROADS_TIF, grid, 1) * 100

    print("Sidewalk cover per cell ...")
    grid["sidewalk_pct"] = zonal_fraction(SIDEWALKS_TIF, grid, 1) * 100

    # tree density per hectare (cell ≈ 1 ha but edge cells are smaller)
    grid["area_ha"] = grid.geometry.area / 1e4
    grid["trees_per_ha"] = grid["tree_count"] / grid["area_ha"].replace(0, np.nan)

    cen = grid.to_crs("EPSG:4326").geometry.centroid
    grid["lon"] = cen.x
    grid["lat"] = cen.y
    return boundary, grid, trees


# ── Statistics + figures ─────────────────────────────────────────────────────

ANALYSIS_VARS = ["tree_count", "trees_per_ha", "canopy_pct", "temp_c",
                 "road_pct", "sidewalk_pct"]
VAR_LABELS = {
    "tree_count": "Trees / cell", "trees_per_ha": "Trees / ha",
    "canopy_pct": "Canopy cover (%)", "temp_c": "Temperature (°C)",
    "road_pct": "Road cover (%)", "sidewalk_pct": "Sidewalk cover (%)",
}


def save_summary_table(df, out_png, out_csv):
    desc = df[ANALYSIS_VARS].describe().T[["count", "mean", "std", "min", "25%",
                                           "50%", "75%", "max"]]
    desc.to_csv(out_csv)
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(desc) + 1.5), dpi=PUB_DPI)
    ax.axis("off")
    tbl = ax.table(
        cellText=[[f"{v:.2f}" for v in desc.loc[r]] for r in desc.index],
        rowLabels=[VAR_LABELS[r] for r in desc.index],
        colLabels=desc.columns, cellLoc="center", rowLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.6)
    for j in range(len(desc.columns)):
        tbl[(0, j)].set_facecolor("#2c3e50"); tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    ax.set_title("Descriptive Statistics — Per 100 m Cell (City of Davis)",
                 fontsize=15, pad=18)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}\n  {out_csv}")


def save_distributions(df, out_png):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=PUB_DPI)
    for ax, var in zip(axes.flat, ANALYSIS_VARS):
        d = df[var].dropna()
        ax.hist(d, bins=40, color="#2e86de", alpha=0.8, edgecolor="white", linewidth=0.4)
        ax.axvline(d.mean(), color="crimson", ls="--", lw=1.6, label=f"mean {d.mean():.1f}")
        ax.axvline(d.median(), color="darkorange", ls=":", lw=1.6, label=f"median {d.median():.1f}")
        ax.set_xlabel(VAR_LABELS[var]); ax.set_ylabel("Cells"); ax.legend(fontsize=9)
        ax.set_title(VAR_LABELS[var])
    fig.suptitle("Per-Cell Variable Distributions — City of Davis", fontsize=17, y=1.01)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_crown_distribution(out_png):
    try:
        crowns = gpd.read_file(CROWNS_GEOJSON)
    except Exception as e:
        print(f"  (skip crown distribution: {e})"); return
    a = crowns["area_m2"].dropna()
    a = a[a > 0]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=PUB_DPI)
    axes[0].hist(a, bins=60, color="#27ae60", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].axvline(a.median(), color="crimson", ls="--", lw=1.6, label=f"median {a.median():.1f} m²")
    axes[0].set_xlabel("Crown area (m²)"); axes[0].set_ylabel("Crowns")
    axes[0].set_xlim(0, np.percentile(a, 99)); axes[0].legend()
    axes[0].set_title("Crown Area Distribution")
    axes[1].hist(np.log10(a), bins=60, color="#16a085", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("log₁₀ crown area (m²)"); axes[1].set_ylabel("Crowns")
    axes[1].set_title("Crown Area (log scale)")
    fig.suptitle(f"Segmented Tree Crowns  (n={len(a):,}, total {a.sum()/1e4:.1f} ha)",
                 fontsize=16, y=1.02)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_confidence(trees, out_png):
    if "confidence" not in trees.columns:
        print("  (skip confidence: no 'confidence' column)"); return
    c = trees["confidence"].dropna()
    fig, ax = plt.subplots(figsize=(10, 6), dpi=PUB_DPI)
    ax.hist(c, bins=40, color="#8e44ad", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(c.mean(), color="crimson", ls="--", lw=1.6, label=f"mean {c.mean():.2f}")
    ax.set_xlabel("DeepForest detection confidence"); ax.set_ylabel("Trees")
    ax.set_title(f"Detection Confidence Distribution  (n={len(c):,})"); ax.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_correlation(df, out_png):
    corr = df[ANALYSIS_VARS].corr()
    fig, ax = plt.subplots(figsize=(9, 8), dpi=PUB_DPI)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ANALYSIS_VARS))); ax.set_yticks(range(len(ANALYSIS_VARS)))
    labs = [VAR_LABELS[v] for v in ANALYSIS_VARS]
    ax.set_xticklabels(labs, rotation=40, ha="right"); ax.set_yticklabels(labs)
    for i in range(len(ANALYSIS_VARS)):
        for j in range(len(ANALYSIS_VARS)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.5 else "black", fontsize=10, fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation Matrix — Per-Cell Variables", pad=14)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def _regression_panel(ax, x, y, xlabel, ylabel, color):
    m = (~x.isna()) & (~y.isna())
    x, y = x[m], y[m]
    ax.scatter(x, y, s=10, c=color, alpha=0.35, linewidths=0)
    lr = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, lr.intercept + lr.slope * xs, color="black", lw=2.2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    txt = (f"r = {lr.rvalue:.3f}\n"
           f"p = {lr.pvalue:.1e}\n"
           f"slope = {lr.slope:.3f}\n"
           f"n = {len(x):,}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    return lr


def save_canopy_temperature(df, out_png):
    """Honest framing: ERA5 temperature is ~9 km, so within-Davis ΔT is below sensor
    resolution and no canopy-cooling signal is physically resolvable here."""
    trange = df["temp_c"].max() - df["temp_c"].min()
    fig, ax = plt.subplots(figsize=(10, 8), dpi=PUB_DPI)
    _regression_panel(ax, df["canopy_pct"], df["temp_c"],
                      "Canopy cover (%)", "Mean temperature (°C)", "#7f8c8d")
    ax.set_title(f"Canopy vs Temperature — no resolvable gradient\n"
                 f"(within-city ΔT = {trange:.2f} °C, below ERA5 ~9 km resolution)")
    ax.text(0.5, -0.16, "Temperature from Open-Meteo/ERA5 reanalysis; within-city variation is "
            "interpolation-scale, NOT a measured micro-climate. No cooling effect is inferred.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#666",
            wrap=True)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_cooling_binned(df, out_png):
    d = df[["canopy_pct", "temp_c"]].dropna()
    trange = d["temp_c"].max() - d["temp_c"].min()
    bins = np.linspace(0, max(1, d["canopy_pct"].max()), 11)
    d = d.assign(bin=pd.cut(d["canopy_pct"], bins))
    g = d.groupby("bin", observed=True)["temp_c"].agg(["mean", "sem", "count"]).reset_index()
    centers = [iv.mid for iv in g["bin"]]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=PUB_DPI)
    ax.errorbar(centers, g["mean"], yerr=g["sem"], fmt="o-", color="#2e86de",
                ecolor="gray", capsize=4, lw=2, ms=7)
    for x, n in zip(centers, g["count"]):
        ax.annotate(f"n={n}", (x, g["mean"].iloc[centers.index(x)]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color="gray")
    ax.set_xlabel("Canopy cover (%)"); ax.set_ylabel("Mean temperature (°C)")
    ax.set_title(f"Mean Temperature by Canopy Bin\n(total spread {trange:.2f} °C — flat at ERA5 resolution)")
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_trees_vs_roads(df, out_png):
    # Density (trees/ha) only on near-full cells; edge slivers inflate per-area rates.
    full = df[df["area_ha"] >= 0.5]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), dpi=PUB_DPI)
    _regression_panel(axes[0], full["road_pct"], full["trees_per_ha"],
                      "Road cover (%)", "Trees / ha", "#e67e22")
    axes[0].set_title(f"Tree Density vs Road Cover  (full cells, n={len(full):,})")
    _regression_panel(axes[1], df["road_pct"], df["canopy_pct"],
                      "Road cover (%)", "Canopy cover (%)", "#c0392b")
    axes[1].set_title("Canopy vs Road Cover")
    fig.suptitle("Street-Tree Relationship — Vegetation vs Road Infrastructure",
                 fontsize=16, y=1.02)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


def save_distance_to_road(trees, out_png):
    with rasterio.open(ROADS_TIF) as src:
        roads = src.read(1)
        tr = src.transform
        res_lat = abs(tr.e) * 111320.0
        res_lon = abs(tr.a) * 111320.0 * np.cos(np.radians((src.bounds.top + src.bounds.bottom) / 2))
        dist_px = distance_transform_edt(roads != 1, sampling=(res_lat, res_lon))
        inv = ~tr
        dvals = []
        for geom in trees.to_crs(src.crs).geometry:
            col, row = inv * (geom.x, geom.y)
            r, c = int(row), int(col)
            if 0 <= r < roads.shape[0] and 0 <= c < roads.shape[1]:
                dvals.append(dist_px[r, c])
    dvals = np.array(dvals)
    med = np.median(dvals); within15 = 100 * (dvals <= 15).mean(); within30 = 100 * (dvals <= 30).mean()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=PUB_DPI)
    axes[0].hist(dvals, bins=60, color="#2980b9", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].axvline(med, color="crimson", ls="--", lw=1.6, label=f"median {med:.0f} m")
    axes[0].set_xlabel("Distance to nearest road (m)"); axes[0].set_ylabel("Trees")
    axes[0].set_xlim(0, np.percentile(dvals, 99)); axes[0].legend()
    axes[0].set_title("Tree Distance to Nearest Road")
    xs = np.sort(dvals); ys = 100 * np.arange(1, len(xs) + 1) / len(xs)
    axes[1].plot(xs, ys, color="#2980b9", lw=2)
    axes[1].axhline(within15, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("Distance to nearest road (m)"); axes[1].set_ylabel("Cumulative % of trees")
    axes[1].set_xlim(0, np.percentile(dvals, 99))
    axes[1].set_title(f"{within15:.0f}% within 15 m · {within30:.0f}% within 30 m")
    fig.suptitle(f"Street-Tree Proximity  (n={len(dvals):,})", fontsize=16, y=1.02)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")
    return dict(median_m=float(med), pct_within_15m=float(within15), pct_within_30m=float(within30))


def save_spatial_small_multiples(grid_4326, out_png):
    specs = [("tree_count", "YlGn", "Trees / cell"),
             ("canopy_pct", "Greens", "Canopy cover (%)"),
             ("temp_c", "RdYlBu_r", "Temperature (°C)"),
             ("road_pct", "Oranges", "Road cover (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(20, 14), dpi=PUB_DPI)
    for ax, (col, cmap, label) in zip(axes.flat, specs):
        grid_4326.plot(column=col, ax=ax, cmap=cmap, legend=True, edgecolor="none",
                       legend_kwds={"label": label, "shrink": 0.6})
        ax.set_title(label); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.tick_params(labelsize=9)
    fig.suptitle("Spatial Distribution of Urban Forest & Environmental Variables — Davis, CA",
                 fontsize=18, y=1.01)
    plt.tight_layout(); plt.savefig(out_png, dpi=PUB_DPI, bbox_inches="tight"); plt.close()
    print(f"  {out_png}")


# ── Main ─────────────────────────────────────────────────────────────────────

def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    boundary, grid, trees = build_dataset()

    df = pd.DataFrame(grid.drop(columns="geometry"))
    csv_path = os.path.join(OUTPUT_DIR, "cell_level_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nMerged dataset → {csv_path}  ({len(df):,} cells)")

    print("\nGenerating figures ...")
    V = lambda n: os.path.join(OUTPUT_DIR, n)
    save_summary_table(df, V("15_summary_statistics_table.png"),
                       os.path.join(OUTPUT_DIR, "summary_statistics.csv"))
    save_distributions(df, V("16_variable_distributions.png"))
    save_crown_distribution(V("17_crown_area_distribution.png"))
    save_confidence(trees, V("18_detection_confidence.png"))
    save_correlation(df, V("19_correlation_matrix.png"))
    save_canopy_temperature(df, V("20_canopy_vs_temperature.png"))
    save_cooling_binned(df, V("21_canopy_cooling_binned.png"))
    save_trees_vs_roads(df, V("22_trees_vs_roads.png"))
    prox = save_distance_to_road(trees, V("23_distance_to_nearest_road.png"))
    save_spatial_small_multiples(grid.to_crs("EPSG:4326"), V("24_spatial_small_multiples.png"))

    # headline numbers
    full = df[df["area_ha"] >= 0.5]
    rd = stats.linregress(full["road_pct"], full["canopy_pct"])
    trange = df["temp_c"].max() - df["temp_c"].min()
    print("\n=== Headline statistics ===")
    print(f"Cells analysed:            {len(df):,}")
    print(f"Total trees:               {int(df['tree_count'].sum()):,}")
    print(f"Mean canopy cover:         {df['canopy_pct'].mean():.1f}%")
    print(f"Mean road cover / cell:    {df['road_pct'].mean():.1f}%")
    print(f"Mean temperature:          {df['temp_c'].mean():.1f} °C "
          f"(within-city ΔT only {trange:.2f} °C — flat at ERA5 resolution)")
    print(f"Canopy vs road cover r:    {rd.rvalue:.3f} (p={rd.pvalue:.1e})")
    print(f"Trees within 15 m of road: {prox['pct_within_15m']:.0f}%  "
          f"(median {prox['median_m']:.0f} m)")
    print(f"\nAll outputs in {OUTPUT_DIR}/")


run()
