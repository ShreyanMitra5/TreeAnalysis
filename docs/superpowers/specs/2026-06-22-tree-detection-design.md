# Tree Detection Pipeline — Davis, CA
**Date:** 2026-06-22  
**Status:** Approved

## Goal
Detect and map trees across Davis, CA using Google Maps satellite imagery and zero-shot CV models. Produce three outputs: individual tree GPS locations, pixel-level canopy segmentation masks, and density/coverage analysis maps.

## Architecture

Four sequential Python scripts, each runnable independently on Kaggle. All share a `data/` directory.

```
01_download_tiles.py   → data/raw/davis_satellite.tif
02_detect_trees.py     → data/detections/trees.geojson, trees_boxes.geojson
03_segment_trees.py    → data/segments/canopy_mask.tif, tree_crowns.geojson
04_analyze.py          → data/analysis/density_map.tif, canopy_coverage.tif, summary.csv, visualizations/
```

## Script Details

### 01_download_tiles.py
- Uses `leafmap.map_tiles_to_geotiff()` with Google satellite source (no API key)
- Bounding box: Davis, CA — W: -121.862, S: 38.506, E: -121.637, N: 38.572
- Zoom level: 18 (configurable via `ZOOM` constant at top of file)
- Output: single merged GeoTIFF at `data/raw/davis_satellite.tif`

### 02_detect_trees.py
- Loads GeoTIFF with rasterio
- Splits into 400×400 px patches with 50 px overlap to avoid edge misses
- Runs DeepForest (pretrained `weecology/deepforest-tree` checkpoint) on each patch
- Applies NMS across overlapping patches to deduplicate detections
- Uses rasterio affine transform to convert pixel bbox → GPS (lat/lon)
- Outputs:
  - `trees.geojson`: one Point feature per tree with confidence score
  - `trees_boxes.geojson`: one Polygon feature per tree (crown bounding box in GPS coords)

### 03_segment_trees.py
- Loads `trees_boxes.geojson` and the source GeoTIFF
- Initializes SAM (ViT-B checkpoint) — auto-downloads on first run
- For each patch, prompts SAM with DeepForest bounding boxes
- Merges per-patch masks into a full-coverage GeoTIFF mask
- Vectorizes mask → polygon GeoJSON
- Outputs:
  - `canopy_mask.tif`: binary GeoTIFF (1 = tree canopy, 0 = other)
  - `tree_crowns.geojson`: polygon per detected crown with area_m2 attribute

### 04_analyze.py
- Grid resolution: 100m × 100m cells (configurable via `GRID_SIZE_M`)
- Density map: count trees whose centroid falls in each cell → GeoTIFF + CSV
- Canopy coverage: % of cell pixels masked as canopy → GeoTIFF + CSV
- Visualizations: matplotlib figures saved as PNG (density heatmap, coverage heatmap, detection overlay)
- `summary.csv`: per-cell stats (cell_id, lat, lon, tree_count, canopy_pct)

## Dependencies
```
leafmap>=0.30
deepforest>=1.3
segment-anything  # Meta SAM
rasterio>=1.3
geopandas>=0.14
shapely>=2.0
Pillow>=10
torch>=2.0  # GPU on Kaggle
torchvision
numpy
pandas
matplotlib
  # NMS handled by torchvision.ops.nms (no scipy needed)
```

## Data Flow
```
Google Maps tiles (zoom 18)
    ↓ leafmap
davis_satellite.tif  (georeferenced, ~0.6m/px)
    ↓ rasterio patch split
400×400px patches + affine transforms
    ↓ DeepForest
bounding boxes (pixel coords) per patch
    ↓ NMS + coord transform
trees.geojson, trees_boxes.geojson  (GPS coords)
    ↓ SAM (box-prompted)
per-crown masks
    ↓ merge + vectorize
canopy_mask.tif, tree_crowns.geojson
    ↓ grid analysis
density_map.tif, canopy_coverage.tif, summary.csv
```

## Outputs Summary
| File | Format | Content |
|------|--------|---------|
| `data/raw/davis_satellite.tif` | GeoTIFF | Source imagery |
| `data/detections/trees.geojson` | GeoJSON | Tree centroids + confidence |
| `data/detections/trees_boxes.geojson` | GeoJSON | Crown bounding boxes |
| `data/segments/canopy_mask.tif` | GeoTIFF | Binary canopy mask |
| `data/segments/tree_crowns.geojson` | GeoJSON | Crown polygons + area_m2 |
| `data/analysis/density_map.tif` | GeoTIFF | Trees per 100m cell |
| `data/analysis/canopy_coverage.tif` | GeoTIFF | Canopy % per 100m cell |
| `data/analysis/summary.csv` | CSV | Per-cell statistics |
| `data/analysis/visualizations/` | PNG | Heatmaps + overlays |

## Kaggle Notes
- Run scripts in order: 01 → 02 → 03 → 04
- Script 01 requires internet (Settings → Internet → On)
- Scripts 02–04 are GPU-accelerated (T4/P100 recommended)
- SAM ViT-B checkpoint (~375 MB) auto-downloads on first run of script 03
- Total disk usage estimate: ~2–5 GB for full Davis coverage at zoom 18
