# Tree Detection Pipeline — NAIP 2022 Redesign
**Date:** 2026-06-24
**Status:** Approved

## What Changed from v1

| Aspect | v1 (ArcGIS) | v2 (NAIP) |
|--------|-------------|-----------|
| Data source | ESRI World Imagery tiles (zoom 18) | USDA NAIP 2022 via Google Earth Engine |
| Bands | RGB (3-band) | R / G / B / NIR (4-band) |
| Detection | ExG + watershed | DeepForest (pretrained on NAIP) + NDVI ≥ 0.3 post-filter |
| Boundary clip | OSMnx geocode | `davis_city_boundary.shp` shapefile |
| Script 05 | Health scoring (VARI/ExG) | Deleted |

## Architecture

```
01_download_tiles.py  → data/raw/davis_naip_2022.tif   (4-band R/G/B/NIR, 0.6 m/px)
02_detect_trees.py    → data/detections/trees.geojson, trees_boxes.geojson
03_segment_trees.py   → data/segments/canopy_mask.tif, tree_crowns.geojson
04_analyze.py         → data/analysis/density_map.tif, canopy_coverage.tif, summary.csv, visualizations/
```

## Script 01: NAIP Download

- **Auth**: GEE service-account JSON stored as Kaggle Secret `GEE_CREDENTIALS`
- **ROI**: `davis_city_boundary.shp` loaded with geopandas, unioned, converted to `ee.Geometry`
- **Collection**: `USDA/NAIP/DOQQ` filtered to 2022-01-01 → 2022-12-31 and ROI, mosaicked
- **Bands**: `["R", "G", "B", "N"]` (N = NIR)
- **Download**: `geemap.ee_export_image()` at scale=0.6 m/px, EPSG:4326
- **Output**: `data/raw/davis_naip_2022.tif` (4-band uint8 GeoTIFF, clipped to city boundary)

## Script 02: DeepForest + NDVI Detection

- Load 4-band GeoTIFF; read bands [1,2,3,4] = [R,G,B,NIR]
- Patch loop: PATCH_SIZE=512, OVERLAP=64 (same stride as v1)
- Per patch:
  1. DeepForest `predict_image(image=rgb_array)` → DataFrame of bounding boxes
  2. For each box: compute mean NDVI = (NIR−R)/(NIR+R+ε) over the box pixels
  3. Discard if mean NDVI < 0.3
- Global NMS across all patches (torchvision, IOU=0.3) to deduplicate border detections
- Convert pixel bboxes → GPS coords via rasterio affine transform
- Clip to `davis_city_boundary.shp` (replaces OSMnx)
- Outputs: `trees.geojson` (centroids), `trees_boxes.geojson` (crown polygons)

## Script 03: SAM Segmentation — minimal changes

- Update `INPUT_TIF` path to `data/raw/davis_naip_2022.tif`
- Read only bands 1–3 (R/G/B) for SAM input — NIR not used
- All segmentation logic unchanged

## Script 04: Analysis — minimal changes

- Update `SOURCE_TIF` path to `data/raw/davis_naip_2022.tif`
- Grid/density/canopy logic unchanged

## Dependencies

```
geemap>=0.27.0          # added: GEE download wrapper
earthengine-api>=0.1.370  # added: GEE Python client
# osmnx removed (shapefile used instead)
```

## Kaggle Setup Notes

1. Add GEE service-account JSON as Secret named `GEE_CREDENTIALS`
2. Internet must be enabled (Settings → Internet → On)
3. Upload `davis_city_boundary.shp` (+ .dbf/.shx/.prj companions) as a dataset input
4. Run scripts in order: 01 → 02 → 03 → 04
5. Script 02 downloads DeepForest weights on first run (~200 MB)
