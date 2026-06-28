import numpy as np
import torch
from torchvision.ops import nms as torch_nms
import rasterio.transform
from pyproj import Transformer


def apply_nms(detections, iou_threshold):
    """Remove duplicate detections across overlapping patches using torchvision NMS."""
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
    """Convert a pixel (col, row) coordinate to (lon, lat) in EPSG:4326.

    Args:
        transform: rasterio Affine transform of the source raster.
        src_crs: CRS of the source raster (e.g. rasterio DatasetReader.crs).
        col: pixel column (x).
        row: pixel row (y).

    Returns:
        (lon, lat) tuple in EPSG:4326 decimal degrees.
    """
    x, y = rasterio.transform.xy(transform, row, col)
    if str(src_crs).upper() != "EPSG:4326":
        t = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        lon, lat = t.transform(x, y)
    else:
        lon, lat = x, y
    return lon, lat
