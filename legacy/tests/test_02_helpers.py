import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.detect_helpers import apply_nms, pixel_box_to_lonlat


def test_apply_nms_removes_duplicate():
    # Two nearly-identical boxes; NMS should keep only the higher-scoring one
    detections = [
        {"xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50, "score": 0.9},
        {"xmin": 11, "ymin": 11, "xmax": 51, "ymax": 51, "score": 0.7},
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


def test_pixel_box_to_lonlat_epsg4326():
    import rasterio.transform
    # 10x10 raster covering lon 0–10, lat 0–10
    transform = rasterio.transform.from_bounds(0, 0, 10, 10, 10, 10)
    # Centre pixel (col=5, row=5) should map to approximately (5.5, 4.5)
    lon, lat = pixel_box_to_lonlat(transform, "EPSG:4326", col=5, row=5)
    assert lon == pytest.approx(5.5, abs=0.1)
    assert lat == pytest.approx(4.5, abs=0.1)
