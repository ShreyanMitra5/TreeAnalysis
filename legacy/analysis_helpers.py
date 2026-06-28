import numpy as np
import geopandas as gpd
from shapely.geometry import box as shapely_box


def build_grid(west, south, east, north, cell_size_m, crs="EPSG:32610"):
    """Build a GeoDataFrame of square grid cells covering the given projected extent.

    Args:
        west, south, east, north: bounding box in the target CRS (metres for UTM).
        cell_size_m: cell width/height in the same units as the CRS.
        crs: projected CRS string (default UTM Zone 10N for Davis, CA).

    Returns:
        GeoDataFrame with columns [cell_id, geometry].
    """
    rows = []
    cell_id = 0
    y = south
    while y < north:
        x = west
        while x < east:
            rows.append({
                "cell_id": cell_id,
                "geometry": shapely_box(
                    x, y,
                    min(x + cell_size_m, east),
                    min(y + cell_size_m, north),
                ),
            })
            cell_id += 1
            x += cell_size_m
        y += cell_size_m
    return gpd.GeoDataFrame(rows, crs=crs)


def count_points_in_cells(grid, points_gdf):
    """Spatial join: count trees per grid cell.

    Returns grid with an added 'tree_count' integer column.
    """
    pts = points_gdf.to_crs(grid.crs)
    joined = gpd.sjoin(grid, pts, how="left", predicate="contains")
    counts = joined.groupby("cell_id").size().reset_index(name="tree_count")
    result = grid.merge(counts, on="cell_id", how="left")
    result["tree_count"] = result["tree_count"].fillna(0).astype(int)
    return result


def compute_canopy_fraction_per_cell(grid, mask_tif_path):
    """For each grid cell, compute fraction of valid pixels that are canopy (value=1).

    Returns grid with an added 'canopy_frac' float column (0.0–1.0).
    """
    import rasterio
    import rasterio.mask

    fractions = []
    with rasterio.open(mask_tif_path) as src:
        grid_src = grid.to_crs(src.crs)
        for _, cell in grid_src.iterrows():
            geom = [cell.geometry.__geo_interface__]
            try:
                out, _ = rasterio.mask.mask(src, geom, crop=True, nodata=255)
                valid = out[0][out[0] != 255]
                frac = float(valid.sum()) / len(valid) if len(valid) > 0 else 0.0
            except Exception:
                frac = 0.0
            fractions.append(frac)

    result = grid.copy()
    result["canopy_frac"] = fractions
    return result
