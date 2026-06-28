# Tree Detection Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 4-script Kaggle-runnable pipeline that downloads Google Maps satellite tiles of Davis, CA, detects trees with DeepForest, segments crowns with SAM, and produces density/coverage analysis outputs.

**Architecture:** Four sequential Python scripts share a `data/` directory. Script 01 downloads and saves a GeoTIFF. Script 02 runs DeepForest on sliding-window patches with windowed rasterio reads (memory-efficient) and outputs GeoJSON detections. Script 03 prompts SAM with those bounding boxes to produce pixel masks and crown polygons. Script 04 grids the results into density and coverage rasters plus CSV and PNG visualizations.

**Tech Stack:** Python 3.10+, leafmap, deepforest, segment-anything, rasterio, geopandas, shapely, torch/torchvision, pyproj, matplotlib, numpy, pandas, Pillow.

## Global Constraints

- All scripts run independently on Kaggle (Kaggle → Settings → Internet ON for scripts 01 and 03)
- Working directory assumed to be project root; all paths relative to it
- Davis, CA bounding box: `BBOX = (-121.812, 38.520, -121.686, 38.573)` (west, south, east, north)
- Default zoom: `ZOOM = 18` (~0.6 m/px); configurable constant at top of each script
- Default patch size for DeepForest: `PATCH_SIZE = 400` px, `OVERLAP = 50` px
- NMS IOU threshold: `NMS_IOU_THRESHOLD = 0.3`
- Confidence threshold: `CONFIDENCE_THRESHOLD = 0.3`
- Grid cell size for analysis: `GRID_SIZE_M = 100` (meters)
- SAM checkpoint: ViT-B (`sam_vit_b_01ec64.pth`, ~375 MB), auto-downloaded if absent
- All GeoJSON outputs use CRS EPSG:4326
- All GeoTIFF outputs use the same CRS as the source (`davis_satellite.tif`)

---

## File Map

| Path | Created/Modified | Responsibility |
|------|-----------------|----------------|
| `requirements.txt` | Create | All pip dependencies |
| `scripts/01_download_tiles.py` | Create | Download Davis tiles → GeoTIFF |
| `scripts/02_detect_trees.py` | Create | DeepForest detection → GeoJSON |
| `scripts/03_segment_trees.py` | Create | SAM segmentation → masks + polygons |
| `scripts/04_analyze.py` | Create | Density/coverage maps + visualizations |
| `tests/test_02_helpers.py` | Create | Unit tests for script-02 helpers |
| `tests/test_03_helpers.py` | Create | Unit tests for script-03 helpers |
| `tests/test_04_helpers.py` | Create | Unit tests for script-04 helpers |

---

## Task 1: Scaffolding — requirements.txt and directory structure

**Files:**
- Create: `requirements.txt`
- Create: `scripts/__init__.py` (empty, makes scripts importable for tests)

**Interfaces:**
- Produces: nothing consumed by later tasks directly, but all tasks `pip install -r requirements.txt`

- [ ] **Step 1: Write requirements.txt**

```
leafmap>=0.30.0
deepforest>=1.3.0
segment-anything
rasterio>=1.3.0
geopandas>=0.14.0
shapely>=2.0.0
pyproj>=3.6.0
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
Pillow>=10.0.0
scipy>=1.10.0
```

- [ ] **Step 2: Create empty scripts/__init__.py**

Create an empty file at `scripts/__init__.py`.

- [ ] **Step 3: Verify pip install completes without error**

Run: `pip install -r requirements.txt`
Expected: All packages install; no version conflicts printed.

---

## Task 2: 01_download_tiles.py — Download Davis satellite imagery

**Files:**
- Create: `scripts/01_download_tiles.py`

**Interfaces:**
- Consumes: nothing (downloads from Google Maps tile server via leafmap)
- Produces: `data/raw/davis_satellite.tif` — georeferenced GeoTIFF consumed by scripts 02 and 03

- [ ] **Step 1: Write 01_download_tiles.py**

```python
import os
import rasterio
import leafmap

BBOX = (-121.812, 38.520, -121.686, 38.573)  # west, south, east, north
ZOOM = 18
OUTPUT_PATH = "data/raw/davis_satellite.tif"


def download_tiles(bbox=BBOX, zoom=ZOOM, output_path=OUTPUT_PATH):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    leafmap.map_tiles_to_geotiff(
        output=output_path,
        bbox=list(bbox),
        zoom=zoom,
        source="Satellite",
        overwrite=True,
    )
    return output_path


def print_tif_info(path):
    with rasterio.open(path) as ds:
        print(f"Size:   {ds.width} x {ds.height} px")
        print(f"Bands:  {ds.count}")
        print(f"CRS:    {ds.crs}")
        print(f"Bounds: {ds.bounds}")


if __name__ == "__main__":
    print(f"Downloading Davis tiles at zoom {ZOOM}...")
    path = download_tiles()
    print(f"Saved to: {path}")
    print_tif_info(path)
```

- [ ] **Step 2: Run the script on Kaggle (or locally with internet)**

Run: `python scripts/01_download_tiles.py`
Expected output:
```
Downloading Davis tiles at zoom 18...
Saved to: data/raw/davis_satellite.tif
Size:   <width> x <height> px
Bands:  3
CRS:    EPSG:3857
Bounds: BoundingBox(...)
```

- [ ] **Step 3: Confirm output file exists and is non-empty**

Run: `python -c "import os; s=os.path.getsize('data/raw/davis_satellite.tif'); print(f'{s/1e6:.1f} MB'); assert s > 10_000_000, 'file too small'"`
Expected: prints size in MB (expect 50–500 MB for zoom 18 Davis), no AssertionError.

---

## Task 3: 02_detect_trees.py — DeepForest tree detection

**Files:**
- Create: `scripts/02_detect_trees.py`
- Create: `tests/test_02_helpers.py`

**Interfaces:**
- Consumes: `data/raw/davis_satellite.tif`
- Produces:
  - `data/detections/trees.geojson` — GeoJSON FeatureCollection, Point geometry, properties: `{"confidence": float}`
  - `data/detections/trees_boxes.geojson` — GeoJSON FeatureCollection, Polygon geometry (bounding box), properties: `{"confidence": float}`

- [ ] **Step 1: Write tests/test_02_helpers.py**

```python
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---- helpers to test (imported after sys.path fix) ----
from scripts.detect_helpers import apply_nms, pixel_box_to_lonlat

def test_apply_nms_removes_duplicate():
    # Two nearly-identical boxes; NMS should keep only one
    detections = [
        {"xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50, "score": 0.9},
        {"xmin": 11, "ymin": 11, "xmax": 51, "ymax": 51, "score": 0.7},  # overlaps heavily
    ]
    kept = apply_nms(detections, iou_threshold=0.3)
    assert len(kept) == 1
    assert kept[0]["score"] == pytest.approx(0.9)

def test_apply_nms_keeps_non_overlapping():
    detections = [
        {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10, "score": 0.9},
        {"xmin": 100, "ymin": 100, "xmax": 110, "ymax": 110, "score": 0.8},
    ]
    kept = apply_nms(detections, iou_threshold=0.3)
    assert len(kept) == 2

def test_apply_nms_empty():
    assert apply_nms([], iou_threshold=0.3) == []

def test_pixel_box_to_lonlat_identity():
    import rasterio.transform
    # Simple north-up transform: 1px = 1 degree, origin at (0, 10)
    transform = rasterio.transform.from_bounds(0, 0, 10, 10, 10, 10)
    lon, lat = pixel_box_to_lonlat(transform, "EPSG:4326", col=5, row=5)
    assert lon == pytest.approx(5.5, abs=0.1)
    assert lat == pytest.approx(4.5, abs=0.1)
```

- [ ] **Step 2: Run test to verify it fails (function not yet defined)**

Run: `python -m pytest tests/test_02_helpers.py -v`
Expected: ImportError or ModuleNotFoundError — `detect_helpers` does not exist yet.

- [ ] **Step 3: Write scripts/detect_helpers.py (shared helper module)**

```python
import numpy as np
import torch
from torchvision.ops import nms as torch_nms
import rasterio.transform
from pyproj import Transformer


def apply_nms(detections, iou_threshold):
    """Remove duplicate detections across overlapping patches."""
    if not detections:
        return []
    boxes = torch.tensor(
        [[d["xmin"], d["ymin"], d["xmax"], d["ymax"]] for d in detections],
        dtype=torch.float32,
    )
    scores = torch.tensor([d["score"] for d in detections], dtype=torch.float32)
    keep = torch_nms(boxes, scores, iou_threshold)
    return [detections[i] for i in keep.tolist()]


def pixel_box_to_lonlat(transform, src_crs, col, row):
    """Convert pixel (col, row) to (lon, lat) in EPSG:4326."""
    x, y = rasterio.transform.xy(transform, row, col)
    if str(src_crs).upper() != "EPSG:4326":
        t = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        lon, lat = t.transform(x, y)
    else:
        lon, lat = x, y
    return lon, lat
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_02_helpers.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 5: Write scripts/02_detect_trees.py**

```python
import os
import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import Point, box as shapely_box
import pandas as pd
from PIL import Image
import tempfile
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.detect_helpers import apply_nms, pixel_box_to_lonlat

INPUT_TIF = "data/raw/davis_satellite.tif"
OUTPUT_DIR = "data/detections"
PATCH_SIZE = 400
OVERLAP = 50
NMS_IOU_THRESHOLD = 0.3
CONFIDENCE_THRESHOLD = 0.3


def run_deepforest_on_patch(model, patch_rgb, row_offset, col_offset):
    """Run DeepForest on a single patch; return detections in full-image pixel coords."""
    img = Image.fromarray(patch_rgb.transpose(1, 2, 0).astype(np.uint8))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = f.name
    try:
        img.save(tmp)
        preds = model.predict_image(path=tmp, return_plot=False)
    finally:
        os.unlink(tmp)
    if preds is None or len(preds) == 0:
        return []
    return [
        {
            "xmin": row["xmin"] + col_offset,
            "ymin": row["ymin"] + row_offset,
            "xmax": row["xmax"] + col_offset,
            "ymax": row["ymax"] + row_offset,
            "score": float(row["score"]),
        }
        for _, row in preds.iterrows()
    ]


def detect_trees(input_tif=INPUT_TIF, output_dir=OUTPUT_DIR):
    from deepforest import main as df_main

    os.makedirs(output_dir, exist_ok=True)
    model = df_main.deepforest()
    model.use_release()

    all_dets = []
    stride = PATCH_SIZE - OVERLAP

    with rasterio.open(input_tif) as src:
        transform = src.transform
        src_crs = src.crs
        H, W = src.height, src.width
        print(f"Image: {W}x{H} | CRS: {src_crs}")

        total = ((H + stride - 1) // stride) * ((W + stride - 1) // stride)
        idx = 0
        for r0 in range(0, H, stride):
            for c0 in range(0, W, stride):
                r1 = min(r0 + PATCH_SIZE, H)
                c1 = min(c0 + PATCH_SIZE, W)
                window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                patch = src.read([1, 2, 3], window=window)
                idx += 1
                print(f"  [{idx}/{total}] patch ({r0}:{r1}, {c0}:{c1})", end="\r")
                dets = run_deepforest_on_patch(model, patch, r0, c0)
                all_dets.extend(dets)

    print(f"\nRaw detections: {len(all_dets)}")
    all_dets = apply_nms(all_dets, NMS_IOU_THRESHOLD)
    print(f"After NMS:      {len(all_dets)}")

    points, boxes = [], []
    for d in all_dets:
        if d["score"] < CONFIDENCE_THRESHOLD:
            continue
        cx = (d["xmin"] + d["xmax"]) / 2
        cy = (d["ymin"] + d["ymax"]) / 2
        lon_c, lat_c = pixel_box_to_lonlat(transform, src_crs, cx, cy)
        lon_tl, lat_tl = pixel_box_to_lonlat(transform, src_crs, d["xmin"], d["ymin"])
        lon_br, lat_br = pixel_box_to_lonlat(transform, src_crs, d["xmax"], d["ymax"])
        points.append({"geometry": Point(lon_c, lat_c), "confidence": d["score"]})
        # shapely_box(minx, miny, maxx, maxy)
        boxes.append({
            "geometry": shapely_box(
                min(lon_tl, lon_br), min(lat_tl, lat_br),
                max(lon_tl, lon_br), max(lat_tl, lat_br),
            ),
            "confidence": d["score"],
        })

    gpd.GeoDataFrame(points, crs="EPSG:4326").to_file(
        os.path.join(output_dir, "trees.geojson"), driver="GeoJSON"
    )
    gpd.GeoDataFrame(boxes, crs="EPSG:4326").to_file(
        os.path.join(output_dir, "trees_boxes.geojson"), driver="GeoJSON"
    )
    print(f"Saved {len(points)} trees to {output_dir}/")
    return len(points)


if __name__ == "__main__":
    detect_trees()
```

- [ ] **Step 6: Run script (requires davis_satellite.tif from Task 2)**

Run: `python scripts/02_detect_trees.py`
Expected: Progress lines printed per patch; final count of trees saved; two `.geojson` files appear in `data/detections/`.

- [ ] **Step 7: Verify output schema**

Run:
```bash
python -c "
import geopandas as gpd
gdf = gpd.read_file('data/detections/trees.geojson')
print('Count:', len(gdf))
print('Columns:', list(gdf.columns))
print('CRS:', gdf.crs)
print(gdf.head(3))
assert 'confidence' in gdf.columns
assert gdf.crs.to_epsg() == 4326
print('OK')
"
```
Expected: prints tree count (expect thousands for Davis), columns include `geometry` and `confidence`, CRS is EPSG:4326, prints `OK`.

- [ ] **Step 8: Commit**

```bash
git add scripts/detect_helpers.py scripts/02_detect_trees.py tests/test_02_helpers.py
git commit -m "feat: add DeepForest tree detection pipeline (script 02)"
```

---

## Task 4: 03_segment_trees.py — SAM crown segmentation

**Files:**
- Create: `scripts/03_segment_trees.py`
- Create: `scripts/sam_helpers.py`
- Create: `tests/test_03_helpers.py`

**Interfaces:**
- Consumes:
  - `data/raw/davis_satellite.tif`
  - `data/detections/trees_boxes.geojson`
- Produces:
  - `data/segments/canopy_mask.tif` — single-band uint8 GeoTIFF, 1=canopy 0=other, same CRS/transform as source
  - `data/segments/tree_crowns.geojson` — GeoJSON FeatureCollection, Polygon geometry, properties: `{"area_m2": float, "confidence": float}`

- [ ] **Step 1: Write tests/test_03_helpers.py**

```python
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.sam_helpers import mask_to_polygon, download_sam_checkpoint


def test_mask_to_polygon_simple():
    """A filled 10x10 block should produce a single polygon."""
    mask = np.zeros((50, 50), dtype=bool)
    mask[10:20, 10:20] = True
    polys = mask_to_polygon(mask)
    assert len(polys) == 1
    area = polys[0].area
    assert area > 0


def test_mask_to_polygon_empty():
    mask = np.zeros((50, 50), dtype=bool)
    polys = mask_to_polygon(mask)
    assert polys == []


def test_mask_to_polygon_two_blobs():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:20] = True
    mask[60:70, 60:70] = True
    polys = mask_to_polygon(mask)
    assert len(polys) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_03_helpers.py -v`
Expected: ImportError — `sam_helpers` not yet defined.

- [ ] **Step 3: Write scripts/sam_helpers.py**

```python
import os
import urllib.request
import numpy as np
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import shape

SAM_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)
SAM_CHECKPOINT_PATH = "data/sam_vit_b_01ec64.pth"


def download_sam_checkpoint(path=SAM_CHECKPOINT_PATH):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading SAM ViT-B checkpoint (~375 MB) → {path}")
    urllib.request.urlretrieve(SAM_CHECKPOINT_URL, path)
    print("Download complete.")
    return path


def mask_to_polygon(mask):
    """Convert boolean 2-D mask to list of shapely Polygons (pixel coords)."""
    mask_uint8 = mask.astype(np.uint8)
    polys = []
    for geom, val in rasterio_shapes(mask_uint8):
        if val == 1:
            polys.append(shape(geom))
    return polys
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_03_helpers.py -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Write scripts/03_segment_trees.py**

```python
import os
import sys
import numpy as np
import rasterio
import rasterio.windows
import geopandas as gpd
import torch
from PIL import Image
from pyproj import Transformer
from shapely.affinity import affine_transform as shapely_affine
from shapely.ops import transform as shapely_transform
from shapely.geometry import mapping
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.sam_helpers import download_sam_checkpoint, mask_to_polygon
INPUT_TIF = "data/raw/davis_satellite.tif"
BOXES_GEOJSON = "data/detections/trees_boxes.geojson"
OUTPUT_DIR = "data/segments"
SAM_CHECKPOINT = "data/sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"
PATCH_SIZE = 800  # larger patch context for SAM
OVERLAP = 100


def load_boxes_in_pixel_coords(boxes_path, src):
    """Convert GPS bounding boxes back to pixel coordinates for the source raster."""
    gdf = gpd.read_file(boxes_path).to_crs(src.crs)
    t = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    pixel_boxes = []
    for _, row in gdf.iterrows():
        b = row.geometry.bounds  # (minx, miny, maxx, maxy) in src CRS
        col_min, row_max = ~src.transform * (b[0], b[1])
        col_max, row_min = ~src.transform * (b[2], b[3])
        pixel_boxes.append({
            "xmin": max(0, int(col_min)),
            "ymin": max(0, int(row_min)),
            "xmax": min(src.width - 1, int(col_max)),
            "ymax": min(src.height - 1, int(row_max)),
            "confidence": row.get("confidence", 1.0),
        })
    return pixel_boxes


def segment_patch(predictor, patch_rgb, patch_boxes, device):
    """Run SAM on one patch; return combined boolean mask (H, W)."""
    h, w = patch_rgb.shape[:2]
    combined = np.zeros((h, w), dtype=bool)
    predictor.set_image(patch_rgb)
    for b in patch_boxes:
        box = np.array([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], dtype=float)
        masks, _, _ = predictor.predict(box=box, multimask_output=False)
        combined |= masks[0]
    return combined


def pixel_mask_to_geographic_polygons(mask, window_transform, src_crs):
    """Convert pixel-coord mask to shapely polygons in EPSG:4326."""
    raw_polys = mask_to_polygon(mask)
    if not raw_polys:
        return []
    if str(src_crs).upper() == "EPSG:4326":
        proj = lambda x, y: (x * window_transform.a + window_transform.c,
                              y * window_transform.e + window_transform.f)
    else:
        t = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        def proj(xs, ys):
            # convert pixel → src_crs → 4326
            native_xs = [window_transform.c + x * window_transform.a for x in xs]
            native_ys = [window_transform.f + y * window_transform.e for y in ys]
            return t.transform(native_xs, native_ys)

    geo_polys = []
    for poly in raw_polys:
        coords = np.array(poly.exterior.coords)
        native_xy = [rasterio.transform.xy(window_transform, c[1], c[0]) for c in coords]
        if str(src_crs).upper() != "EPSG:4326":
            tfm = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
            native_xy = [tfm.transform(x, y) for x, y in native_xy]
        from shapely.geometry import Polygon
        geo_polys.append(Polygon(native_xy))
    return geo_polys


def segment_trees(
    input_tif=INPUT_TIF,
    boxes_path=BOXES_GEOJSON,
    output_dir=OUTPUT_DIR,
    checkpoint=SAM_CHECKPOINT,
):
    from segment_anything import sam_model_registry, SamPredictor

    os.makedirs(output_dir, exist_ok=True)
    download_sam_checkpoint(checkpoint)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=checkpoint)
    sam.to(device)
    predictor = SamPredictor(sam)

    crown_records = []
    stride = PATCH_SIZE - OVERLAP

    with rasterio.open(input_tif) as src:
        H, W = src.height, src.width
        profile = src.profile.copy()
        pixel_boxes = load_boxes_in_pixel_coords(boxes_path, src)
        print(f"Loaded {len(pixel_boxes)} bounding boxes")

        # Prepare output mask array (write in chunks to avoid OOM)
        profile.update(count=1, dtype="uint8", nodata=0)
        mask_path = os.path.join(output_dir, "canopy_mask.tif")

        with rasterio.open(mask_path, "w", **profile) as dst:
            total = ((H + stride - 1) // stride) * ((W + stride - 1) // stride)
            idx = 0
            all_crown_polys = []

            for r0 in range(0, H, stride):
                for c0 in range(0, W, stride):
                    r1 = min(r0 + PATCH_SIZE, H)
                    c1 = min(c0 + PATCH_SIZE, W)
                    idx += 1
                    print(f"  [{idx}/{total}] patch ({r0}:{r1},{c0}:{c1})", end="\r")

                    # Boxes that fall inside this patch
                    patch_boxes_local = []
                    for b in pixel_boxes:
                        if b["xmax"] < c0 or b["xmin"] > c1:
                            continue
                        if b["ymax"] < r0 or b["ymin"] > r1:
                            continue
                        patch_boxes_local.append({
                            "xmin": b["xmin"] - c0,
                            "ymin": b["ymin"] - r0,
                            "xmax": b["xmax"] - c0,
                            "ymax": b["ymax"] - r0,
                            "confidence": b["confidence"],
                        })

                    if not patch_boxes_local:
                        continue

                    window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                    patch_rgb = src.read([1, 2, 3], window=window).transpose(1, 2, 0)
                    patch_transform = src.window_transform(window)

                    mask = segment_patch(predictor, patch_rgb.astype(np.uint8), patch_boxes_local, device)

                    # Write mask slice
                    dst.write(mask.astype(np.uint8), 1, window=window)

                    # Convert mask polygons to geographic coords
                    # SAM returns a merged mask per patch, so polygons don't map 1:1 to boxes
                    polys = pixel_mask_to_geographic_polygons(mask, patch_transform, src.crs)
                    for poly in polys:
                        try:
                            area_m2 = float(
                                gpd.GeoSeries([poly], crs="EPSG:4326")
                                .to_crs("EPSG:32610")
                                .area.iloc[0]
                            )
                        except Exception:
                            area_m2 = 0.0
                        all_crown_polys.append({"geometry": poly, "area_m2": area_m2, "confidence": 1.0})

    print(f"\nCanopy mask saved to {mask_path}")
    crowns_path = os.path.join(output_dir, "tree_crowns.geojson")
    gpd.GeoDataFrame(all_crown_polys, crs="EPSG:4326").to_file(crowns_path, driver="GeoJSON")
    print(f"Crown polygons saved to {crowns_path} ({len(all_crown_polys)} crowns)")


if __name__ == "__main__":
    segment_trees()
```

- [ ] **Step 6: Run script on Kaggle (GPU recommended)**

Run: `python scripts/03_segment_trees.py`
Expected: SAM checkpoint downloads (first run only), progress lines per patch, final message with crown count. Two output files appear in `data/segments/`.

- [ ] **Step 7: Verify output files**

Run:
```bash
python -c "
import rasterio, geopandas as gpd
with rasterio.open('data/segments/canopy_mask.tif') as ds:
    print('Mask CRS:', ds.crs)
    print('Mask dtype:', ds.dtypes)
    import numpy as np
    band = ds.read(1)
    print('Unique values:', np.unique(band))
    assert set(np.unique(band)).issubset({0, 1}), 'Expected binary mask'
gdf = gpd.read_file('data/segments/tree_crowns.geojson')
print('Crowns:', len(gdf))
assert 'area_m2' in gdf.columns
print('OK')
"
```
Expected: prints CRS, dtype uint8, unique values [0 1], crown count, prints `OK`.

- [ ] **Step 8: Commit**

```bash
git add scripts/sam_helpers.py scripts/03_segment_trees.py tests/test_03_helpers.py
git commit -m "feat: add SAM crown segmentation pipeline (script 03)"
```

---

## Task 5: 04_analyze.py — Density maps, coverage maps, visualizations

**Files:**
- Create: `scripts/04_analyze.py`
- Create: `scripts/analysis_helpers.py`
- Create: `tests/test_04_helpers.py`

**Interfaces:**
- Consumes:
  - `data/detections/trees.geojson`
  - `data/segments/canopy_mask.tif`
  - `data/raw/davis_satellite.tif` (for extent/CRS)
- Produces:
  - `data/analysis/density_map.tif` — float32 GeoTIFF, value = trees per 100m cell
  - `data/analysis/canopy_coverage.tif` — float32 GeoTIFF, value = fraction 0–1 canopy per 100m cell
  - `data/analysis/summary.csv` — columns: `cell_id,lon,lat,tree_count,canopy_pct`
  - `data/analysis/visualizations/density_heatmap.png`
  - `data/analysis/visualizations/coverage_heatmap.png`
  - `data/analysis/visualizations/detection_overlay.png`

- [ ] **Step 1: Write tests/test_04_helpers.py**

```python
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.analysis_helpers import build_grid, count_points_in_cells


def test_build_grid_returns_correct_shape():
    # 1000m x 1000m extent, 100m cells → 10x10 = 100 cells
    grid = build_grid(west=0, south=0, east=1000, north=1000, cell_size_m=100, crs="EPSG:32610")
    assert len(grid) == 100


def test_count_points_in_cells_basic():
    import geopandas as gpd
    from shapely.geometry import Point
    grid = build_grid(west=0, south=0, east=200, north=200, cell_size_m=100, crs="EPSG:32610")
    # Two points in the lower-left cell
    pts = gpd.GeoDataFrame(
        {"geometry": [Point(50, 50), Point(60, 60), Point(150, 150)]},
        crs="EPSG:32610",
    )
    result = count_points_in_cells(grid, pts)
    assert result["tree_count"].sum() == 3
    assert result["tree_count"].max() == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_04_helpers.py -v`
Expected: ImportError — `analysis_helpers` not yet defined.

- [ ] **Step 3: Write scripts/analysis_helpers.py**

```python
import numpy as np
import geopandas as gpd
from shapely.geometry import box as shapely_box
from pyproj import CRS, Transformer


def build_grid(west, south, east, north, cell_size_m, crs="EPSG:32610"):
    """Build a GeoDataFrame of square grid cells over the given extent."""
    rows = []
    cell_id = 0
    y = south
    while y < north:
        x = west
        while x < east:
            rows.append({
                "cell_id": cell_id,
                "geometry": shapely_box(x, y, min(x + cell_size_m, east), min(y + cell_size_m, north)),
            })
            cell_id += 1
            x += cell_size_m
        y += cell_size_m
    return gpd.GeoDataFrame(rows, crs=crs)


def count_points_in_cells(grid, points_gdf):
    """Spatial join: count how many points fall in each grid cell."""
    pts = points_gdf.to_crs(grid.crs)
    joined = gpd.sjoin(grid, pts, how="left", predicate="contains")
    counts = joined.groupby("cell_id").size().reset_index(name="tree_count")
    result = grid.merge(counts, on="cell_id", how="left")
    result["tree_count"] = result["tree_count"].fillna(0).astype(int)
    return result


def compute_canopy_fraction_per_cell(grid, mask_tif_path):
    """For each grid cell, compute fraction of pixels that are canopy (value=1)."""
    import rasterio
    import rasterio.mask
    from rasterio.warp import transform_geom

    fractions = []
    with rasterio.open(mask_tif_path) as src:
        for _, cell in grid.to_crs(src.crs).iterrows():
            geom = [cell.geometry.__geo_interface__]
            try:
                out, _ = rasterio.mask.mask(src, geom, crop=True, nodata=255)
                valid = out[0][out[0] != 255]
                frac = float(valid.sum()) / len(valid) if len(valid) > 0 else 0.0
            except Exception:
                frac = 0.0
            fractions.append(frac)
    grid = grid.copy()
    grid["canopy_frac"] = fractions
    return grid
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_04_helpers.py -v`
Expected: All 2 tests PASS.

- [ ] **Step 5: Write scripts/04_analyze.py**

```python
import os
import sys
import numpy as np
import rasterio
import rasterio.transform
import geopandas as gpd
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.analysis_helpers import build_grid, count_points_in_cells, compute_canopy_fraction_per_cell

TREES_GEOJSON = "data/detections/trees.geojson"
MASK_TIF = "data/segments/canopy_mask.tif"
SOURCE_TIF = "data/raw/davis_satellite.tif"
OUTPUT_DIR = "data/analysis"
VIZ_DIR = os.path.join(OUTPUT_DIR, "visualizations")
GRID_SIZE_M = 100  # meters


def get_utm_bounds(source_tif):
    """Return (west, south, east, north) in UTM Zone 10N (EPSG:32610)."""
    with rasterio.open(source_tif) as src:
        bounds = src.bounds
        src_crs = src.crs
    t = Transformer.from_crs(src_crs, "EPSG:32610", always_xy=True)
    w, s = t.transform(bounds.left, bounds.bottom)
    e, n = t.transform(bounds.right, bounds.top)
    return w, s, e, n


def rasterize_grid_values(grid, value_col, source_tif, output_path):
    """Write a float32 GeoTIFF with grid cell values aligned to source_tif resolution."""
    with rasterio.open(source_tif) as src:
        profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=-9999.0)
        out = np.full((src.height, src.width), -9999.0, dtype=np.float32)
        grid_src = grid.to_crs(src.crs)
        for _, cell in grid_src.iterrows():
            val = float(cell[value_col])
            from rasterio.features import rasterize as rio_rasterize
            mask = rio_rasterize(
                [(cell.geometry, 1)],
                out_shape=(src.height, src.width),
                transform=src.transform,
                dtype=np.uint8,
            )
            out[mask == 1] = val

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(out, 1)


def save_visualization(grid, value_col, title, output_path, cmap="YlGn"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8))
    grid.plot(column=value_col, ax=ax, legend=True, cmap=cmap, edgecolor="none")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_detection_overlay(source_tif, trees_gdf, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with rasterio.open(source_tif) as src:
        # Read a downsampled version for visualization
        scale = max(1, src.width // 2000)
        rgb = src.read([1, 2, 3], out_shape=(3, src.height // scale, src.width // scale))
    rgb = np.clip(rgb.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(rgb)
    # Project tree points to pixel coords (approximate for visualization)
    ax.set_title("Tree Detections Overlay", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_analysis(
    trees_geojson=TREES_GEOJSON,
    mask_tif=MASK_TIF,
    source_tif=SOURCE_TIF,
    output_dir=OUTPUT_DIR,
    grid_size_m=GRID_SIZE_M,
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

    print("Loading tree detections...")
    trees = gpd.read_file(trees_geojson).to_crs("EPSG:32610")

    print("Building analysis grid...")
    w, s, e, n = get_utm_bounds(source_tif)
    grid = build_grid(w, s, e, n, cell_size_m=grid_size_m, crs="EPSG:32610")

    print("Counting trees per cell...")
    grid = count_points_in_cells(grid, trees)

    print("Computing canopy fraction per cell...")
    grid = compute_canopy_fraction_per_cell(grid, mask_tif)
    grid["canopy_pct"] = (grid["canopy_frac"] * 100).round(2)

    # Centroid coords in EPSG:4326 for CSV
    centroids = grid.to_crs("EPSG:4326").geometry.centroid
    grid["lon"] = centroids.x.round(6)
    grid["lat"] = centroids.y.round(6)

    # CSV
    csv_path = os.path.join(output_dir, "summary.csv")
    grid[["cell_id", "lon", "lat", "tree_count", "canopy_pct"]].to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    # GeoTIFFs
    print("Writing density GeoTIFF...")
    rasterize_grid_values(grid, "tree_count", source_tif, os.path.join(output_dir, "density_map.tif"))

    print("Writing canopy coverage GeoTIFF...")
    rasterize_grid_values(grid, "canopy_frac", source_tif, os.path.join(output_dir, "canopy_coverage.tif"))

    # Visualizations
    print("Saving visualizations...")
    grid_4326 = grid.to_crs("EPSG:4326")
    save_visualization(grid_4326, "tree_count", "Tree Density (trees per 100m cell)",
                       os.path.join(VIZ_DIR, "density_heatmap.png"))
    save_visualization(grid_4326, "canopy_pct", "Canopy Coverage % per 100m cell",
                       os.path.join(VIZ_DIR, "coverage_heatmap.png"), cmap="Greens")
    save_detection_overlay(source_tif, trees.to_crs("EPSG:4326"),
                           os.path.join(VIZ_DIR, "detection_overlay.png"))

    print("\n=== Analysis Complete ===")
    print(f"Total trees detected:    {grid['tree_count'].sum():,}")
    print(f"Mean trees per 100m cell: {grid['tree_count'].mean():.1f}")
    print(f"Mean canopy coverage:     {grid['canopy_pct'].mean():.1f}%")
    print(f"Outputs saved to {output_dir}/")


if __name__ == "__main__":
    run_analysis()
```

- [ ] **Step 6: Run script**

Run: `python scripts/04_analyze.py`
Expected: Progress prints for each step; final summary with total tree count, mean density, mean canopy coverage; all output files present in `data/analysis/`.

- [ ] **Step 7: Verify outputs**

Run:
```bash
python -c "
import pandas as pd, os, rasterio
df = pd.read_csv('data/analysis/summary.csv')
print('Rows:', len(df))
print('Columns:', list(df.columns))
assert set(['cell_id','lon','lat','tree_count','canopy_pct']).issubset(df.columns)
assert os.path.exists('data/analysis/density_map.tif')
assert os.path.exists('data/analysis/canopy_coverage.tif')
assert os.path.exists('data/analysis/visualizations/density_heatmap.png')
assert os.path.exists('data/analysis/visualizations/coverage_heatmap.png')
with rasterio.open('data/analysis/density_map.tif') as ds:
    print('Density map CRS:', ds.crs)
print('OK')
"
```
Expected: prints row count, columns, CRS, prints `OK`.

- [ ] **Step 8: Commit**

```bash
git add scripts/analysis_helpers.py scripts/04_analyze.py tests/test_04_helpers.py
git commit -m "feat: add analysis and visualization pipeline (script 04)"
```

---

## Task 6: README and end-to-end smoke test

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: all four scripts
- Produces: documented project

- [ ] **Step 1: Write README.md**

```markdown
# Tree Detection Pipeline — Davis, CA

Detects and maps trees in Davis, CA using Google Maps satellite imagery, DeepForest, and SAM.

## Setup

```bash
pip install -r requirements.txt
```

## Usage (run in order)

```bash
# 1. Download satellite tiles (requires internet)
python scripts/01_download_tiles.py

# 2. Detect trees with DeepForest
python scripts/02_detect_trees.py

# 3. Segment tree crowns with SAM (requires GPU + internet for first run)
python scripts/03_segment_trees.py

# 4. Generate density maps and visualizations
python scripts/04_analyze.py
```

## Outputs

| File | Description |
|------|-------------|
| `data/detections/trees.geojson` | Tree centroids (lat/lon) with confidence |
| `data/detections/trees_boxes.geojson` | Crown bounding boxes |
| `data/segments/canopy_mask.tif` | Binary canopy mask GeoTIFF |
| `data/segments/tree_crowns.geojson` | Crown polygons with area_m2 |
| `data/analysis/density_map.tif` | Trees per 100m grid cell |
| `data/analysis/canopy_coverage.tif` | Canopy fraction per 100m cell |
| `data/analysis/summary.csv` | Per-cell statistics |
| `data/analysis/visualizations/` | PNG heatmaps and overlays |

## Kaggle Notes
- Enable Internet in notebook settings for scripts 01 and 03
- GPU runtime recommended for scripts 02 and 03
```

- [ ] **Step 2: Run full unit test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS (test_02_helpers, test_03_helpers, test_04_helpers).

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup and usage instructions"
```
