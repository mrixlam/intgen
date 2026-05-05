#!/usr/bin/env python3

"""
IntGen Test Suite: ECMWF Grid Coverage Tests

Targets the specific uncovered lines identified in the coverage report:
  76-77, 83-84, 104-109, 114-115, 126-129, 133-136, 139-140,
  150-151, 157-158, 164-169, 172-175, 182-185

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np

from intgen.grid.ecmwf import detect_grid_ecmwf
from intgen.grid.base import ModelLevelGrid


# ---------------------------------------------------------------------------
# Shared stub helpers
# ---------------------------------------------------------------------------

class _FakeVar:
    """Normal variable stub with working shape tuple."""
    def __init__(self, data):
        self._d = np.asarray(data)
        self.shape = self._d.shape
    def __getitem__(self, idx):
        return self._d[idx]


class _BadShapeVar:
    """Variable whose shape[0] access raises an exception."""
    class _BadShape:
        def __getitem__(self, idx):
            raise RuntimeError("shape access error")
    shape = _BadShape()


class _FakeDS:
    def __init__(self, variables):
        self.variables = variables


class _MockOpenedDS:
    """Fake dataset returned by monkeypatched netCDF4.Dataset(filename)."""
    def __init__(self, variables, close_raises=False):
        self.variables = variables
        self._close_raises = close_raises
        self.closed = False

    def close(self):
        if self._close_raises:
            raise OSError("close failed")
        self.closed = True


# ===========================================================================
# Lines 76-77: latitude shape exception inside half_level branch
# ===========================================================================


# ===========================================================================
# Lines 83-84: longitude shape exception inside half_level branch
# ===========================================================================


# ===========================================================================
# Lines 103-104: N320 with uniform latitude spacing → is_gaussian = False
# ===========================================================================

class TestN320UniformLatSpacing:

    def test_uniform_lat_spacing_sets_is_gaussian_false(self):
        """N320 with evenly spaced latitudes → regular grid → is_gaussian = False."""
        # 640 uniformly spaced latitudes → np.allclose(diffs, diffs[0]) is True
        lat = np.linspace(-90.0, 90.0, 640)
        lon = np.linspace(0.0, 359.0, 1280)
        ds = _FakeDS({
            "half_level": _FakeVar(np.arange(1, 139)),
            "latitude": _FakeVar(lat),
            "longitude": _FakeVar(lon),
        })
        g = detect_grid_ecmwf(dataset=ds)
        assert isinstance(g, ModelLevelGrid)
        assert g.source_grid_name == 'N320'
        assert g.is_gaussian is False

    def test_nonuniform_lat_sets_is_gaussian_true(self):
        """N320 with non-uniform (Gaussian node) latitudes → is_gaussian = True."""
        lat = np.linspace(-90.0, 90.0, 640)
        # Perturb slightly to make non-uniform
        lat = lat + np.sin(np.linspace(0, np.pi, 640)) * 0.5
        lon = np.linspace(0.0, 359.0, 1280)
        ds = _FakeDS({
            "half_level": _FakeVar(np.arange(1, 139)),
            "latitude": _FakeVar(lat),
            "longitude": _FakeVar(lon),
        })
        g = detect_grid_ecmwf(dataset=ds)
        assert isinstance(g, ModelLevelGrid)
        assert g.source_grid_name == 'N320'
        assert g.is_gaussian is True


# ===========================================================================
# Lines 106-107: N320 where get_lat_lon returns None → is_gaussian = False
# ===========================================================================


# ===========================================================================
# Lines 108-109: get_lat_lon raises inside N320 block → is_gaussian = False
# ===========================================================================


# ===========================================================================
# Lines 114-115: opened_here.close() raises inside half_level branch
# ===========================================================================

        # close was attempted but failed; no crash


# ===========================================================================
# Lines 126-129: opened_here close in the level >= 100 branch
# ===========================================================================


# ===========================================================================
# Lines 133-136: opened_here close in the level <= 60 branch
# ===========================================================================


# ===========================================================================
# Lines 139-140: exception in level shape extraction
# ===========================================================================


# ===========================================================================
# Lines 150-151: latitude shape exception in lat/lon fallback heuristic
# ===========================================================================


# ===========================================================================
# Lines 157-158: longitude shape exception in lat/lon fallback heuristic
# ===========================================================================


# ===========================================================================
# Lines 164-169: opened_here close in lat==640 / lon==1280 branch
# ===========================================================================


# ===========================================================================
# Lines 172-175: opened_here close in lat==721 / lon==1440 branch
# ===========================================================================


# ===========================================================================
# Lines 182-185: final opened_here.close() before returning SurfaceGrid
# ===========================================================================


# ===========================================================================
# Additional edge-case tests (alternative variable names for lat/lon)
# ===========================================================================
