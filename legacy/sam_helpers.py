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
    """Download SAM ViT-B checkpoint if not already present (~375 MB)."""
    if os.path.exists(path):
        print(f"SAM checkpoint found: {path}")
        return path
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    print(f"Downloading SAM ViT-B checkpoint (~375 MB) → {path}")
    urllib.request.urlretrieve(SAM_CHECKPOINT_URL, path)
    print("Download complete.")
    return path


def mask_to_polygon(mask):
    """Convert a boolean 2-D mask to a list of shapely Polygons in pixel coords.

    Uses rasterio.features.shapes which treats the mask as a raster and
    vectorises connected regions of value=1. Coordinates are in pixel space
    (col, row) since no transform is supplied.
    """
    mask_uint8 = mask.astype(np.uint8)
    polys = []
    for geom, val in rasterio_shapes(mask_uint8):
        if val == 1:
            polys.append(shape(geom))
    return polys
