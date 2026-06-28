"""
Script 07 — Roads & Sidewalks Mask for Davis (OpenStreetMap)
============================================================
Runs on the SAME separate Kaggle notebook as script 06 (only the
`davis_boundary_2` dataset is available). Downloads the road and pedestrian
network for Davis from OpenStreetMap, rasterizes it to a classified mask,
and saves GeoTIFFs aligned to EPSG:4326 (same CRS as the NAIP imagery).

Classes in the combined raster:
  0 = background   1 = road (drivable)   2 = sidewalk / footway / path

Line features are buffered in a metric CRS (UTM 10N) so widths are real
metres, then reprojected to EPSG:4326 for rasterization.

Kaggle setup: Settings → Internet → On.

Outputs:
  /kaggle/working/data/infrastructure/davis_roads.tif            (uint8 0/1)
  /kaggle/working/data/infrastructure/davis_sidewalks.tif        (uint8 0/1)
  /kaggle/working/data/infrastructure/davis_roads_sidewalks.tif  (uint8 0/1/2)
  /kaggle/working/data/visualizations/14_roads_sidewalks_mask.png
"""

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "osmnx>=1.3", "-q"])

import os
import numpy as np
import rasterio
import rasterio.features
import rasterio.transform
import geopandas as gpd
import osmnx as ox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BOUNDARY_SHP   = "/kaggle/input/datasets/shreyanmitra5/davis-boundary-2/davis_city_boundary.geojson"
OUTPUT_DIR     = "/kaggle/working/data/infrastructure"
VIZ_DIR        = "/kaggle/working/data/visualizations"

METRIC_CRS     = "EPSG:32610"   # UTM zone 10N — for metre-accurate buffering
GRID_RES_DEG   = 0.000018       # ~2 m output pixels
ROAD_BUFFER_M  = 4.0            # half-width applied to road centrelines
WALK_BUFFER_M  = 1.5            # half-width applied to footways/paths
PUB_DPI        = 300

# OSM highway tags treated as pedestrian ways
WALK_TAGS = ["footway", "path", "pedestrian", "cycleway", "steps", "living_street"]
# ---------------------------------------------------------------------------


def load_boundary():
    gdf = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:4326")
    return gdf, gdf.geometry.union_all()


# ── OSM download ─────────────────────────────────────────────────────────────

def _lines_only(gdf):
    """Keep just (Multi)LineString geometries from an OSM features GeoDataFrame."""
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    keep = gdf[gdf.geometry.type.isin(["LineString", "MultiLineString"])]
    return keep[["geometry"]].reset_index(drop=True)


def fetch_roads(boundary_geom):
    """Drivable road centrelines as a GeoDataFrame (EPSG:4326)."""
    G = ox.graph_from_polygon(boundary_geom, network_type="drive", simplify=True,
                              retain_all=True, truncate_by_edge=True)
    edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
    return edges[["geometry"]].to_crs("EPSG:4326").reset_index(drop=True)


def fetch_sidewalks(boundary_geom):
    """Pedestrian footways / paths / cycleways as a GeoDataFrame (EPSG:4326)."""
    try:
        feats = ox.features_from_polygon(boundary_geom, tags={"highway": WALK_TAGS})
    except Exception as e:
        print(f"  features_from_polygon failed ({e}); trying walk network instead.")
        G = ox.graph_from_polygon(boundary_geom, network_type="walk", simplify=True,
                                  retain_all=True, truncate_by_edge=True)
        return ox.graph_to_gdfs(G, nodes=False, edges=True)[["geometry"]] \
                 .to_crs("EPSG:4326").reset_index(drop=True)
    return _lines_only(feats).to_crs("EPSG:4326")


# ── Rasterization ────────────────────────────────────────────────────────────

def buffer_lines(gdf_4326, buffer_m, boundary_geom):
    """Buffer line features by buffer_m metres and clip to the boundary."""
    if len(gdf_4326) == 0:
        return gpd.GeoSeries([], crs="EPSG:4326")
    metric = gdf_4326.to_crs(METRIC_CRS)
    buffered = metric.buffer(buffer_m)
    back = gpd.GeoSeries(buffered, crs=METRIC_CRS).to_crs("EPSG:4326")
    clipped = back.intersection(boundary_geom)
    return clipped[~clipped.is_empty]


def build_grid_transform(west, south, east, north, res):
    width  = max(1, int(np.ceil((east - west) / res)))
    height = max(1, int(np.ceil((north - south) / res)))
    transform = rasterio.transform.from_bounds(west, south, east, north, width, height)
    return transform, width, height


def rasterize(geoms, transform, width, height, value):
    if len(geoms) == 0:
        return np.zeros((height, width), dtype=np.uint8)
    shapes = [(g, value) for g in geoms if not g.is_empty]
    if not shapes:
        return np.zeros((height, width), dtype=np.uint8)
    return rasterio.features.rasterize(
        shapes, out_shape=(height, width), transform=transform,
        fill=0, dtype=np.uint8).astype(np.uint8)


def write_tif(array, transform, path, nodata=0):
    profile = dict(driver="GTiff", height=array.shape[0], width=array.shape[1],
                   count=1, dtype="uint8", crs="EPSG:4326", transform=transform,
                   nodata=nodata, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
    print(f"  {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def run_infrastructure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

    boundary_gdf, boundary_geom = load_boundary()
    west, south, east, north = boundary_geom.bounds
    transform, width, height = build_grid_transform(west, south, east, north, GRID_RES_DEG)
    print(f"Output grid: {width}×{height} px @ ~2 m | EPSG:4326")

    print("Downloading roads from OpenStreetMap ...")
    roads_gdf = fetch_roads(boundary_geom)
    print(f"  {len(roads_gdf):,} road segments")

    print("Downloading sidewalks / footways from OpenStreetMap ...")
    walks_gdf = fetch_sidewalks(boundary_geom)
    print(f"  {len(walks_gdf):,} pedestrian segments")

    print("Buffering and rasterizing ...")
    road_geoms = buffer_lines(roads_gdf, ROAD_BUFFER_M, boundary_geom)
    walk_geoms = buffer_lines(walks_gdf, WALK_BUFFER_M, boundary_geom)

    road_mask = rasterize(list(road_geoms), transform, width, height, 1)
    walk_mask = rasterize(list(walk_geoms), transform, width, height, 1)

    # Combined classified mask: roads take precedence where they overlap footways
    combined = np.zeros((height, width), dtype=np.uint8)
    combined[walk_mask == 1] = 2
    combined[road_mask == 1] = 1

    write_tif(road_mask, transform, os.path.join(OUTPUT_DIR, "davis_roads.tif"))
    write_tif(walk_mask, transform, os.path.join(OUTPUT_DIR, "davis_sidewalks.tif"))
    write_tif(combined,  transform, os.path.join(OUTPUT_DIR, "davis_roads_sidewalks.tif"))

    road_pct = 100 * (combined == 1).sum() / (width * height)
    walk_pct = 100 * (combined == 2).sum() / (width * height)
    print(f"Coverage of bbox: roads {road_pct:.1f}%, sidewalks {walk_pct:.1f}%")

    save_mask_viz(combined, transform, boundary_gdf,
                  os.path.join(VIZ_DIR, "14_roads_sidewalks_mask.png"))
    print("Done. Infrastructure outputs written.")


# ── Visualization ────────────────────────────────────────────────────────────

def save_mask_viz(combined, transform, boundary_gdf, out_path):
    west, north = transform * (0, 0)
    east, south = transform * (combined.shape[1], combined.shape[0])
    extent = [west, east, south, north]

    # 0 = background (light), 1 = road (red), 2 = sidewalk (cyan)
    cmap = ListedColormap(["#f5f5f5", "#D7263D", "#0FB5C9"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=(15, 12), dpi=PUB_DPI)
    ax.imshow(combined, extent=extent, cmap=cmap, norm=norm, aspect="equal", zorder=2)
    boundary_gdf.boundary.plot(ax=ax, edgecolor="black", linewidth=2.5, zorder=3)

    legend = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#D7263D",
                   markersize=14, label="Roads"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#0FB5C9",
                   markersize=14, label="Sidewalks / footways"),
        plt.Line2D([0], [0], color="black", linewidth=2.5, label="Davis city boundary"),
    ]
    ax.legend(handles=legend, fontsize=12, loc="lower right", framealpha=0.9)
    ax.set_title("Roads & Sidewalks — City of Davis, CA  (OpenStreetMap)",
                 fontsize=17, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude", fontsize=12)
    ax.set_ylabel("Latitude", fontsize=12)
    ax.tick_params(labelsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=PUB_DPI, bbox_inches="tight")
    plt.close()
    print(f"  {out_path}")


run_infrastructure()
