# Urban Forest Analysis — Davis, CA

Detects, segments, and analyzes the urban tree canopy of Davis, CA from **USDA NAIP 2022**
(0.6 m, 4-band) imagery, and relates it to climate and road/sidewalk infrastructure.

Pipeline: NAIP download (Google Earth Engine) → DeepForest crown detection + NDVI filter →
SAM + NDVI canopy segmentation → 100 m grid analysis → climate (Open-Meteo) and roads
(OpenStreetMap) layers → cross-domain statistics.

## Project structure (by stage)

```
treeProjectDavis/
├── 01_04_tree_detection/        # trees + canopy  (run on Kaggle, GPU)
│   ├── scripts/  01_download_tiles · 02_detect_trees · 03_segment_trees · 04_analyze
│   └── results/  data/{raw,detections,segments,analysis,visualizations}
├── 06_07_climate_roads/         # climate + infrastructure  (run on Kaggle, CPU)
│   ├── scripts/  06_climate_heatmap · 07_roads_sidewalks
│   └── results/  data/{climate,infrastructure,visualizations}
├── 08_statistics/               # cross-domain statistics  (run locally, CPU)
│   ├── 08_statistical_analysis.py
│   └── results/  figures 15–24 + cell_level_dataset.csv + summary_statistics.csv
├── boundary/                    # davis_city_boundary.shp/.shx (EPSG:4326)
├── legacy/                      # orphaned early helper modules + their unit tests
├── docs/        requirements.txt   README.md
```

Each stage's scripts and results live together. Scripts 01–07 use absolute `/kaggle/...`
paths (they run in Kaggle notebooks); script 08 resolves paths relative to the repo root
and runs locally against the result folders above.

## Stages

### 01–04 · Tree detection & canopy  (Kaggle, GPU)
1. `01_download_tiles.py` — NAIP 2022 for Davis via Earth Engine, tiled to bypass the 50 MB
   `getDownloadURL` limit, mosaicked to a 4-band (R/G/B/NIR) GeoTIFF. Needs the
   `GEE_CREDENTIALS` Kaggle secret + internet.
2. `02_detect_trees.py` — DeepForest crown boxes, kept only where mean NDVI ≥ 0.2; NMS;
   clipped to the city boundary. Weights pulled from Hugging Face (`weecology/deepforest-tree`).
3. `03_segment_trees.py` — SAM (ViT-B) box-prompted crowns, unioned with NDVI≥0.2 inside each
   box for fuller canopy. Writes `canopy_mask.tif` (1 = canopy, nodata 255).
4. `04_analyze.py` — 100 m grid clipped to boundary: tree counts, canopy %, density/coverage
   GeoTIFFs, `summary.csv`, and publication figures (incl. full-city combined + zoom insets).

### 06–07 · Climate & infrastructure  (Kaggle, CPU)
6. `06_climate_heatmap.py` — reads the NAIP acquisition date from GEE (→ season) and builds a
   temperature heatmap for that date from the Open-Meteo archive. Needs `GEE_CREDENTIALS`.
7. `07_roads_sidewalks.py` — OSM roads + sidewalks, buffered in UTM, rasterized to masks.

### 08 · Cross-domain statistics  (local, CPU)
`08_statistical_analysis.py` fuses every product onto one 100 m grid (tree_count, canopy_pct,
temperature, road/sidewalk cover) and produces descriptive stats, distributions, a correlation
matrix, the trees↔roads (street-tree) relationship, distance-to-road analysis, crown-size and
detection-confidence distributions, and spatial small-multiples.

```bash
pip install numpy pandas geopandas rasterio scipy matplotlib
python 08_statistics/08_statistical_analysis.py
```

## Kaggle notes
- **Scripts 01 & 06** need the `GEE_CREDENTIALS` secret (service-account JSON) and internet.
  Secrets are per-notebook — enable it in each notebook that needs it.
- **Scripts 02 & 03** want a GPU (Accelerator → GPU T4/P100). Script 03 downloads the SAM
  ViT-B checkpoint (~375 MB) on first run.

## Key findings (current run)
- **11,741 trees** detected; **~9.3 %** mean canopy cover (≈2.45 km² in the city).
- Validated against CAL FIRE's LiDAR-assisted *CA Urban Tree Canopy 2022*: the pipeline
  recovers ~34 % of that reference's canopy — expected, since we lack the height data that
  separates trees from grass.
- **~49 %** of trees fall within 15 m of a road (median 16 m) — a clear street-tree signature.
- Temperature is **spatially flat** across Davis (ΔT ≈ 0.25 °C) at ERA5 (~9 km) resolution, so
  **no canopy-cooling effect is inferred** — temperature is reported descriptively only.
```
