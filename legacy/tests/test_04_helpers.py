import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.analysis_helpers import build_grid, count_points_in_cells


def test_build_grid_returns_correct_shape():
    # 1000m × 1000m extent with 100m cells → 10×10 = 100 cells
    grid = build_grid(west=0, south=0, east=1000, north=1000, cell_size_m=100, crs="EPSG:32610")
    assert len(grid) == 100


def test_build_grid_cell_id_unique():
    grid = build_grid(west=0, south=0, east=300, north=300, cell_size_m=100, crs="EPSG:32610")
    assert grid["cell_id"].nunique() == len(grid)


def test_count_points_in_cells_basic():
    import geopandas as gpd
    from shapely.geometry import Point

    grid = build_grid(west=0, south=0, east=200, north=200, cell_size_m=100, crs="EPSG:32610")
    # Two points in the lower-left cell, one in the upper-right
    pts = gpd.GeoDataFrame(
        {"geometry": [Point(50, 50), Point(60, 60), Point(150, 150)]},
        crs="EPSG:32610",
    )
    result = count_points_in_cells(grid, pts)
    assert result["tree_count"].sum() == 3
    assert result["tree_count"].max() == 2


def test_count_points_all_zero_when_no_points():
    import geopandas as gpd

    grid = build_grid(west=0, south=0, east=200, north=200, cell_size_m=100, crs="EPSG:32610")
    pts = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:32610")
    result = count_points_in_cells(grid, pts)
    assert (result["tree_count"] == 0).all()
