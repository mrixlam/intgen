#!/usr/bin/env python3
"""
Simple SciPy-based regridding helper used by plotting and diagnostics.

This module provides a thin wrapper around SciPy's
`RegularGridInterpolator` to regrid regularly gridded latitude/longitude
fields. It accepts 1-D or 2-D coordinate arrays and supports "linear"
and "nearest" interpolation. The wrapper is intentionally small so we
can swap implementations later (e.g., xESMF) without changing callers.

Note: SciPy must be available in the environment for this module to
work. If SciPy is missing an informative `ImportError` is raised.
"""

from typing import Optional

import numpy as np

try:
    from scipy.interpolate import RegularGridInterpolator
except Exception as e:  
    raise ImportError("scipy is required for SciPyRegridder; install scipy") from e


class SciPyRegridder:
    """
    Regrid data from a regular source lon/lat grid to a target lon/lat grid.

    Parameters
        - source_lons, source_lats: 1-D or 2-D arrays describing source grid longitudes
            and latitudes. If 1-D, the grid is treated as regular and a meshgrid is
            constructed. Longitudes may be in 0..360 or -180..180 convention.
        - method: 'linear' or 'nearest' interpolation.
    """

    def __init__(self, src_lons, src_lats, method: str = 'linear'):
        self.method = method

        self.source_lons = np.array(src_lons)
        self.source_lats = np.array(src_lats)

        if self.source_lons.ndim == 2 and self.source_lons.shape[0] == 1:
            self.source_lons = self.source_lons.ravel()

        if self.source_lats.ndim == 2 and self.source_lats.shape[1] == 1:
            self.source_lats = self.source_lats.ravel()

        if self.source_lons.ndim == 1 and self.source_lats.ndim == 1:
            self._is_regular_grid = True
        else:
            self._is_regular_grid = False

        if self._is_regular_grid:
            self._regular_grid_points = (self.source_lats, self.source_lons)
        else:
            self._regular_grid_points = None

    def regrid(self, data: np.ndarray, target_lons, target_lats) -> np.ndarray:
        """
        Regrid `data` (shape [ny_src, nx_src]) onto target lon/lat arrays.

        `target_lons` and `target_lats` should be 1-D arrays describing the
        requested output grid centers.
        """
        data = np.array(data)

        if data.ndim != 2:
            raise ValueError('SciPyRegridder expects 2-D data (lat, lon)')

        target_lons = np.array(target_lons)
        target_lats = np.array(target_lats)

        if self._is_regular_grid:
            interpolator = RegularGridInterpolator(self._regular_grid_points, data, method=self.method, bounds_error=False, fill_value=np.nan)
            target_lat_grid, target_lon_grid = np.meshgrid(target_lats, target_lons, indexing='ij')
            points = np.vstack([target_lat_grid.ravel(), target_lon_grid.ravel()]).T
            out = interpolator(points).reshape(target_lat_grid.shape)
            return out

        source_lon_arr = np.array(self.source_lons)
        source_lat_arr = np.array(self.source_lats)

        if source_lon_arr.ndim != 2 or source_lat_arr.ndim != 2:
            raise ValueError('Irregular source grids must supply 2-D lon/lat arrays')

        source_points = np.vstack([source_lat_arr.ravel(), source_lon_arr.ravel()]).T
        data_values = data.ravel()

        target_lat_grid, target_lon_grid = np.meshgrid(target_lats, target_lons, indexing='ij')

        from scipy.interpolate import griddata

        out = griddata(source_points, data_values, (target_lat_grid, target_lon_grid), method=self.method, fill_value=np.nan)
        return out


__all__ = ['SciPyRegridder']
