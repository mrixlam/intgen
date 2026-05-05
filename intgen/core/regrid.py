#!/usr/bin/env python3

"""
IntGen Core Module: SciPy-Based Regridding Utility for Meteorological Data 

This module provides a minimal wrapper around SciPy's interpolation capabilities to regrid data from a source longitude/latitude grid to a target grid. It supports both regular and irregular source grids, automatically choosing the appropriate interpolation method. The class is designed to be a lightweight utility for internal use within the IntGen project, and it can be easily replaced by more sophisticated regridders (e.g., xESMF) in the future if needed. The implementation focuses on simplicity and ease of use while ensuring that it can handle common regridding scenarios encountered in meteorological data processing. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from typing import Sequence

import numpy as np

try:
    from scipy.interpolate import RegularGridInterpolator
except Exception as e:  
    raise ImportError("scipy is required for SciPyRegridder; install scipy") from e


class SciPyRegridder:
    """ Regridder class that uses SciPy's interpolation functions to regrid data from a source lon/lat grid to a target grid."""

    def __init__(self: "SciPyRegridder", 
                 src_lons: Sequence[float] | np.ndarray, 
                 src_lats: Sequence[float] | np.ndarray, 
                 method: str = 'linear') -> None:
        """
        This initializer sets up the regridder with the source longitude and latitude arrays, as well as the interpolation method. It checks whether the source grid is regular (1-D lon and lat) or irregular (2-D lon and lat) and stores this information for use during regridding. The method parameter specifies the interpolation method to use, which can be 'linear', 'nearest', or 'cubic' for regular grids, and 'linear', 'nearest', or 'cubic' for irregular grids when using `griddata`. The source longitude and latitude arrays are converted to NumPy arrays for consistency, and any necessary reshaping is performed to ensure they are in the correct format for interpolation. 

        Parameters:
            src_lons (Sequence or np.ndarray): Source longitudes, either as a 1 D array for regular grids or a 2D array for irregular grids.
            src_lats (Sequence or np.ndarray): Source latitudes, either as a 1D array for regular grids or a 2D array for irregular grids.
            method (str): Interpolation method to use. For regular grids, options are 'linear', 'nearest', or 'cubic'. For irregular grids, options are 'linear', 'nearest', or 'cubic' when using `griddata`. Default is 'linear'.

        Returns:
            None
        """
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

    def regrid(self: "SciPyRegridder", 
               data: np.ndarray, 
               target_lons: Sequence[float] | np.ndarray, 
               target_lats: Sequence[float] | np.ndarray) -> np.ndarray:
        """
        This method performs the actual regridding of the input data from the source grid to the target grid defined by `target_lons` and `target_lats`. It first checks if the input data is 2-D, as expected for lat/lon grids. Depending on whether the source grid is regular or irregular, it uses either `RegularGridInterpolator` for regular grids or `scipy.interpolate.griddata` for irregular grids to perform the interpolation. The target longitude and latitude arrays are used to create a meshgrid of target coordinates, which are then passed to the interpolator to obtain the regridded output. The resulting regridded array has a shape corresponding to the lengths of the target latitude and longitude arrays. 

        Parameters:
            data (np.ndarray): 2-D array of data values on the source grid, with shape corresponding to the source lat/lon dimensions.
            target_lons (Sequence or np.ndarray): Target longitudes for the output grid, as a 1-D array.
            target_lats (Sequence or np.ndarray): Target latitudes for the output grid, as a 1-D array. 

        Returns:
            np.ndarray: 2-D array of regridded data values on the target grid, with shape (len(target_lats), len(target_lons)). 
        """
        data = np.array(data)

        if data.ndim != 2:
            raise ValueError('SciPyRegridder expects 2-D data (lat, lon)')

        target_lons = np.array(target_lons)
        target_lats = np.array(target_lats)

        if self._is_regular_grid:
            interpolator = RegularGridInterpolator(self._regular_grid_points, data, method=self.method, bounds_error=False, fill_value=np.nan)
            target_lat_grid, target_lon_grid = np.meshgrid(target_lats, target_lons, indexing='ij')
            target_coordinate_pairs = np.vstack([target_lat_grid.ravel(), target_lon_grid.ravel()]).T
            regridded_output = interpolator(target_coordinate_pairs).reshape(target_lat_grid.shape)
            return regridded_output

        source_lon_arr = np.array(self.source_lons)
        source_lat_arr = np.array(self.source_lats)

        if source_lon_arr.ndim != 2 or source_lat_arr.ndim != 2:
            raise ValueError('Irregular source grids must supply 2-D lon/lat arrays')

        source_coordinate_pairs = np.vstack([source_lat_arr.ravel(), source_lon_arr.ravel()]).T
        flattened_source_data = data.ravel()

        target_lat_grid, target_lon_grid = np.meshgrid(target_lats, target_lons, indexing='ij')

        from scipy.interpolate import griddata

        regridded_output = griddata(source_coordinate_pairs, flattened_source_data, (target_lat_grid, target_lon_grid), method=self.method, fill_value=np.nan)
        return regridded_output


__all__ = ['SciPyRegridder']
