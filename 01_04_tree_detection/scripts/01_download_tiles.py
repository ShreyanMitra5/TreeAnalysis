"""
Script 01 — Download NAIP 2022 Imagery via Google Earth Engine
==============================================================
Downloads USDA NAIP 2022 imagery for Davis, CA clipped to the exact city
boundary. Produces a 4-band (R/G/B/NIR) GeoTIFF at 60 cm/pixel.

Kaggle setup (one-time):
  1. Create a GEE service account and download its JSON key.
  2. Add the JSON content as a Kaggle Secret named "GEE_CREDENTIALS".
  3. Enable internet in the notebook: Settings → Internet → On.

No API key beyond the GEE service account is required.
Run with internet enabled. Next step: 02_detect_trees.py.
"""

import json
import os

import ee
import requests
import rasterio
from rasterio.merge import merge as rasterio_merge
import geopandas as gpd
from kaggle_secrets import UserSecretsClient

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BOUNDARY_SHP = "/kaggle/input/datasets/shreyanmitra5/davis-boundary-2/davis_city_boundary.geojson"
OUTPUT_PATH  = "/kaggle/working/data/raw/davis_naip_2022.tif"
DATE_START   = "2022-01-01"
DATE_END     = "2022-12-31"
SCALE        = 0.6    # NAIP native resolution in metres
CRS          = "EPSG:4326"
TILE_DEG     = 0.01   # ~1 km tiles; each tile ≈ 14 MB at 0.6 m/px (well under 50 MB GEE limit)
# ---------------------------------------------------------------------------


def authenticate_gee():
    creds_json = UserSecretsClient().get_secret("GEE_CREDENTIALS")
    creds_dict = json.loads(creds_json)
    credentials = ee.ServiceAccountCredentials(
        email=creds_dict["client_email"],
        key_data=creds_json,
    )
    ee.Initialize(credentials=credentials)
    print("GEE authenticated.")


def shapefile_to_ee_geometry(shp_path):
    gdf  = gpd.read_file(shp_path).to_crs("EPSG:4326")
    geom = gdf.geometry.union_all()          # union handles multi-part boundaries
    return ee.Geometry(geom.__geo_interface__)


def download_tile(image, tile_roi, tile_path, scale, crs):
    """Download one tile via getDownloadURL and save as GeoTIFF."""
    url = image.getDownloadURL({
        "scale": scale,
        "crs": crs,
        "region": tile_roi,
        "format": "GEO_TIFF",
    })
    r = requests.get(url, stream=True, timeout=300)
    r.raise_for_status()
    with open(tile_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)


def download_naip():
    authenticate_gee()
    roi = shapefile_to_ee_geometry(BOUNDARY_SHP)

    collection = (
        ee.ImageCollection("USDA/NAIP/DOQQ")
        .filterBounds(roi)
        .filterDate(DATE_START, DATE_END)
        .select(["R", "G", "B", "N"])        # N = Near-Infrared
    )
    count = collection.size().getInfo()
    print(f"Found {count} NAIP scene(s) within Davis boundary for 2022.")

    image = collection.mosaic().clip(roi)

    out_dir = os.path.dirname(OUTPUT_PATH)
    os.makedirs(out_dir, exist_ok=True)

    # Get ROI bounding box for tiling
    coords  = roi.bounds().getInfo()["coordinates"][0]
    west    = min(c[0] for c in coords)
    east    = max(c[0] for c in coords)
    south   = min(c[1] for c in coords)
    north   = max(c[1] for c in coords)

    # Build tile grid (each tile ≈ 1 km, well under the 50 MB per-request limit)
    tile_paths = []
    tile_idx   = 0
    lat = south
    while lat < north:
        lon = west
        while lon < east:
            t_roi = ee.Geometry.Rectangle([
                lon, lat,
                min(lon + TILE_DEG, east),
                min(lat + TILE_DEG, north),
            ])
            tile_path = os.path.join(out_dir, f"_tile_{tile_idx:04d}.tif")
            try:
                download_tile(image, t_roi, tile_path, SCALE, CRS)
                tile_paths.append(tile_path)
                if tile_idx % 10 == 0:
                    print(f"  Tile {tile_idx}: [{lon:.3f},{lat:.3f}] ✓")
            except Exception as e:
                print(f"  Tile {tile_idx}: skipped ({e})")
            tile_idx += 1
            lon += TILE_DEG
        lat += TILE_DEG

    if not tile_paths:
        raise RuntimeError("No tiles downloaded — check GEE quota and ROI.")

    print(f"\nDownloaded {len(tile_paths)}/{tile_idx} tiles. Mosaicking ...")
    datasets = [rasterio.open(p) for p in tile_paths]
    mosaic, transform = rasterio_merge(datasets)

    profile = datasets[0].profile.copy()
    profile.update(
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        transform=transform,
        compress="lzw",
    )
    with rasterio.open(OUTPUT_PATH, "w", **profile) as dst:
        dst.write(mosaic)

    for ds in datasets:
        ds.close()
    for p in tile_paths:
        os.remove(p)

    size_mb = os.path.getsize(OUTPUT_PATH) / 1e6
    print(f"Saved: {OUTPUT_PATH}  ({size_mb:.0f} MB)")
    print("Done. Run 02_detect_trees.py next.")


download_naip()
