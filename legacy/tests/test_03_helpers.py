import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.sam_helpers import mask_to_polygon


def test_mask_to_polygon_simple():
    """A filled 10x10 block inside a 50x50 canvas yields one polygon."""
    mask = np.zeros((50, 50), dtype=bool)
    mask[10:20, 10:20] = True
    polys = mask_to_polygon(mask)
    assert len(polys) == 1
    assert polys[0].area > 0


def test_mask_to_polygon_empty():
    mask = np.zeros((50, 50), dtype=bool)
    polys = mask_to_polygon(mask)
    assert polys == []


def test_mask_to_polygon_two_blobs():
    """Two separated blobs yield two polygons."""
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:20] = True
    mask[60:70, 60:70] = True
    polys = mask_to_polygon(mask)
    assert len(polys) == 2
