"""
Script 06 — Climate / Temperature Heatmap for Davis (NAIP acquisition season)
=============================================================================
Runs on a SEPARATE Kaggle notebook from scripts 01–04. The only dataset
available there is `davis_boundary_2` (the city boundary), so this script is
self-contained: it pulls the NAIP acquisition date from Google Earth Engine
and temperature data from the Open-Meteo historical archive.

Pipeline:
  1. Authenticate GEE and read the actual acquisition date(s) of the NAIP
     tiles covering Davis in 2022  →  determine the exact day & season.
     (Falls back to NAIP_DATE_FALLBACK if GEE creds aren't on this notebook.)
  2. Query Open-Meteo archive for daily-mean 2 m temperature on that date
     across a grid of points spanning Davis (+ margin for a real gradient).
  3. Interpolate to a raster, clip to the Davis boundary, save as GeoTIFF.
  4. Render a publication heatmap (Davis highlighted) + a full-year context
     chart marking the NAIP date.

Kaggle setup (one-time, this notebook):
  - Add the Kaggle Secret "GEE_CREDENTIALS" (service-account JSON) — same as
    script 01. Optional: if absent, set NAIP_DATE_FALLBACK below by hand.
  - Settings → Internet → On.

Outputs:
  /kaggle/working/data/climate/davis_temperature.tif      (float32 °C, EPSG:4326)
  /kaggle/working/data/visualizations/12_temperature_heatmap.png
  /kaggle/working/data/visualizations/13_temperature_year_context.png
"""

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "earthengine-api", "-q"])

import json
import os
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import requests
import rasterio
import rasterio.features
import rasterio.transform
import geopandas as gpd
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BOUNDARY_SHP       = "/kaggle/input/datasets/shreyanmitra5/davis-boundary-2/davis_city_boundary.geojson"
OUTPUT_DIR         = "/kaggle/working/data/climate"
VIZ_DIR            = "/kaggle/working/data/visualizations"

DATE_START         = "2022-01-01"
DATE_END           = "2022-12-31"
NAIP_DATE_FALLBACK = "2022-06-15"   # used only if GEE is unavailable on this notebook

GRID_RES_DEG       = 0.0003         # ~30 m output pixels (temperature is smooth, this is plenty)
QUERY_MARGIN_DEG   = 0.18           # query a wider region so a real spatial gradient appears
QUERY_STEP_DEG     = 0.04           # spacing of Open-Meteo sample points (~4.4 km — near ERA5 res)
PUB_DPI            = 300

SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}
# ---------------------------------------------------------------------------


# ── NAIP acquisition date (via GEE) ──────────────────────────────────────────

def load_boundary():
    gdf = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:4326")
    return gdf, gdf.geometry.union_all()


def get_naip_date(boundary_geom):
    """Return (date_str 'YYYY-MM-DD', season, all_unique_dates) for NAIP over Davis.
    Falls back to NAIP_DATE_FALLBACK if GEE auth/query fails."""
    try:
        import ee
        from kaggle_secrets import UserSecretsClient

        creds_json = UserSecretsClient().get_secret("GEE_CREDENTIALS")
        creds_dict = json.loads(creds_json)
        ee.Initialize(credentials=ee.ServiceAccountCredentials(
            email=creds_dict["client_email"], key_data=creds_json))
        print("GEE authenticated.")

        roi = ee.Geometry(boundary_geom.__geo_interface__)
        coll = (ee.ImageCollection("USDA/NAIP/DOQQ")
                .filterBounds(roi)
                .filterDate(DATE_START, DATE_END))
        millis = coll.aggregate_array("system:time_start").getInfo()
        if not millis:
            raise RuntimeError("No NAIP tiles returned for Davis in 2022.")

        dates = sorted({datetime.fromtimestamp(m / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
                        for m in millis})
        # Most common acquisition date drives the temperature query
        mode_date = Counter(
            datetime.fromtimestamp(m / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            for m in millis
        ).most_common(1)[0][0]
        season = SEASON_BY_MONTH[datetime.strptime(mode_date, "%Y-%m-%d").month]
        print(f"NAIP tiles span {len(dates)} acquisition date(s): {dates}")
        print(f"Representative (mode) date: {mode_date}  →  {season}")
        return mode_date, season, dates
    except Exception as e:
        print(f"GEE date lookup failed ({e}). Using fallback {NAIP_DATE_FALLBACK}.")
        season = SEASON_BY_MONTH[datetime.strptime(NAIP_DATE_FALLBACK, "%Y-%m-%d").month]
        return NAIP_DATE_FALLBACK, season, [NAIP_DATE_FALLBACK]


# ── Open-Meteo temperature ───────────────────────────────────────────────────

def fetch_daily_temps(points, date):
    """points: list of (lon, lat). Returns parallel list of daily-mean °C."""
    temps, BATCH = [], 50
    for i in range(0, len(points), BATCH):
        chunk = points[i:i + BATCH]
        lats = ",".join(f"{lat:.4f}" for _, lat in chunk)
        lons = ",".join(f"{lon:.4f}" for lon, _ in chunk)
        url = ("https://archive-api.open-meteo.com/v1/archive"
               f"?latitude={lats}&longitude={lons}"
               f"&start_date={date}&end_date={date}"
               "&daily=temperature_2m_mean&timezone=America%2FLos_Angeles")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):     # single-location responses are a dict, not a list
            data = [data]
        for d in data:
            vals = d.get("daily", {}).get("temperature_2m_mean", [None])
            temps.append(vals[0] if vals else None)
    return temps


def fetch_year_context(lon, lat, start, end):
    """Daily-mean temperature time series at the city centre for the whole year."""
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat:.4f}&longitude={lon:.4f}"
           f"&start_date={start}&end_date={end}"
           "&daily=temperature_2m_mean&timezone=America%2FLos_Angeles")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    daily = r.json()["daily"]
    return daily["time"], daily["temperature_2m_mean"]


# ── Raster build + clip ──────────────────────────────────────────────────────

def build_grid_transform(west, south, east, north, res):
    width  = max(1, int(np.ceil((east - west) / res)))
    height = max(1, int(np.ceil((north - south) / res)))
    transform = rasterio.transform.from_bounds(west, south, east, north, width, height)
    return transform, width, height


def interpolate_to_grid(points, values, transform, width, height):
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    grid_xy = np.column_stack([np.array(xs).ravel(), np.array(ys).ravel()])
    pts = np.array(points)
    vals = np.array(values, dtype=float)

    interp = griddata(pts, vals, grid_xy, method="cubic")
    nan_mask = np.isnan(interp)
    if nan_mask.any():   # fill edges/extrapolation with nearest-neighbour
        interp[nan_mask] = griddata(pts, vals, grid_xy[nan_mask], method="nearest")
    return interp.reshape(height, width).astype(np.float32)


def clip_to_boundary(grid, transform, width, height, boundary_geom, nodata):
    inside = rasterio.features.geometry_mask(
        [boundary_geom.__geo_interface__],
        out_shape=(height, width), transform=transform, invert=True)
    out = grid.copy()
    out[~inside] = nodata
    return out, inside


# ── Main ─────────────────────────────────────────────────────────────────────

def run_climate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

    boundary_gdf, boundary_geom = load_boundary()
    west, south, east, north = boundary_geom.bounds
    cen_lon, cen_lat = (west + east) / 2, (south + north) / 2

    naip_date, season, all_dates = get_naip_date(boundary_geom)

    # Sample points over a margin-expanded region so interpolation has gradient
    qw, qs = west - QUERY_MARGIN_DEG, south - QUERY_MARGIN_DEG
    qe, qn = east + QUERY_MARGIN_DEG, north + QUERY_MARGIN_DEG
    lon_pts = np.arange(qw, qe + QUERY_STEP_DEG, QUERY_STEP_DEG)
    lat_pts = np.arange(qs, qn + QUERY_STEP_DEG, QUERY_STEP_DEG)
    points = [(float(lo), float(la)) for la in lat_pts for lo in lon_pts]
    print(f"Querying Open-Meteo for {len(points)} points on {naip_date} ...")

    temps = fetch_daily_temps(points, naip_date)
    valid = [(p, t) for p, t in zip(points, temps) if t is not None]
    if not valid:
        raise RuntimeError("Open-Meteo returned no temperature values.")
    vpoints, vtemps = zip(*valid)
    print(f"  Got {len(vtemps)} values | range {min(vtemps):.1f}–{max(vtemps):.1f} °C")

    transform, width, height = build_grid_transform(west, south, east, north, GRID_RES_DEG)
    grid = interpolate_to_grid(list(vpoints), list(vtemps), transform, width, height)

    NODATA = -9999.0
    clipped, inside = clip_to_boundary(grid, transform, width, height, boundary_geom, NODATA)

    tif_path = os.path.join(OUTPUT_DIR, "davis_temperature.tif")
    profile = dict(driver="GTiff", height=height, width=width, count=1,
                   dtype="float32", crs="EPSG:4326", transform=transform,
                   nodata=NODATA, compress="lzw")
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(clipped, 1)
        dst.update_tags(naip_date=naip_date, season=season,
                        naip_dates=",".join(all_dates),
                        variable="temperature_2m_mean_celsius")
    davis_vals = clipped[inside]
    print(f"Saved {tif_path}")
    print(f"  Davis mean temp {davis_vals.mean():.1f} °C on {naip_date} ({season})")

    save_heatmap(clipped, inside, transform, boundary_gdf,
                 naip_date, season, NODATA,
                 os.path.join(VIZ_DIR, "12_temperature_heatmap.png"))
    save_year_context(cen_lon, cen_lat, naip_date, season,
                      os.path.join(VIZ_DIR, "13_temperature_year_context.png"))
    print("Done. Climate outputs written.")


# ── Visualization ────────────────────────────────────────────────────────────

def save_heatmap(grid, inside, transform, boundary_gdf, naip_date, season, nodata, out_path):
    masked = np.ma.masked_where((grid == nodata) | (~inside), grid)
    west, north = transform * (0, 0)
    east, south = transform * (grid.shape[1], grid.shape[0])
    extent = [west, east, south, north]

    fig, ax = plt.subplots(figsize=(15, 12), dpi=PUB_DPI)
    vmin, vmax = masked.min(), masked.max()
    im = ax.imshow(masked, extent=extent, cmap="RdYlBu_r",
                   norm=Normalize(vmin=vmin, vmax=vmax), aspect="equal", zorder=2)
    # Highlight Davis: bold city outline over the colored field
    boundary_gdf.boundary.plot(ax=ax, edgecolor="black", linewidth=2.5, zorder=3)

    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Daily-mean air temperature (°C)", fontsize=12)
    ax.set_title(f"Air Temperature — City of Davis, CA\n"
                 f"NAIP acquisition: {naip_date}  ({season})",
                 fontsize=17, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude", fontsize=12)
    ax.set_ylabel("Latitude", fontsize=12)
    ax.tick_params(labelsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=PUB_DPI, bbox_inches="tight")
    plt.close()
    print(f"  {out_path}")


def save_year_context(lon, lat, naip_date, season, out_path):
    times, temps = fetch_year_context(lon, lat, DATE_START, DATE_END)
    dts = [datetime.strptime(t, "%Y-%m-%d") for t in times]
    naip_dt = datetime.strptime(naip_date, "%Y-%m-%d")
    naip_temp = temps[times.index(naip_date)] if naip_date in times else None

    fig, ax = plt.subplots(figsize=(15, 6), dpi=PUB_DPI)
    ax.plot(dts, temps, color="#1f77b4", linewidth=1.3, label="Daily-mean temp (2022)")
    ax.axvline(naip_dt, color="crimson", linewidth=2, linestyle="--",
               label=f"NAIP acquisition ({season})")
    if naip_temp is not None:
        ax.scatter([naip_dt], [naip_temp], color="crimson", s=70, zorder=5)
        ax.annotate(f"{naip_temp:.1f} °C", (naip_dt, naip_temp),
                    textcoords="offset points", xytext=(8, 8),
                    color="crimson", fontweight="bold")
    ax.set_title("Davis 2022 Daily-Mean Temperature — NAIP Acquisition in Context",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Temperature (°C)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=PUB_DPI, bbox_inches="tight")
    plt.close()
    print(f"  {out_path}")


run_climate()
