#!/usr/bin/env python3

"""
IntGen Test Suite: ECMWF (ERA5/IFS) Grid Detection

This module contains unit tests for the ECMWF grid detection functionality provided by `detect_grid_ecmwf` in `intgen.grid.ecmwf`. The tests create temporary NetCDF files with minimal coordinate variables (latitude, longitude, and half-levels) that mimic ECMWF-style grids. The main test verifies that the detection function correctly identifies the grid as a Gaussian grid with the expected metadata (source name `N320`, `is_gaussian==True`) and native shape. Diagnostic print statements are included to help inspect the detection behavior and the properties of the latitude coordinate. The temporary files created during testing are cleaned up afterward. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
import netCDF4
import tempfile
import os

from intgen.grid.ecmwf import detect_grid_ecmwf
from intgen.grid.base import ModelLevelGrid


def make_temp_ecmwf_half_level(lat_n: int = 640, 
                               lon_n: int = 1280, 
                               nlevels: int = 137) -> str:
    """
    This helper function creates a temporary NetCDF file with minimal coordinate variables (latitude, longitude, and half-levels) that mimic the structure of an ECMWF grid. The latitude variable is created with values ranging from -90 to 90 degrees, the longitude variable ranges from 0 to 360 degrees, and the half-level variable contains a simple range of values corresponding to the number of levels. The function returns the path to the created temporary NetCDF file, which can be used for testing grid detection. 

    Parameters:
        lat_n (int): Number of latitude points (default: 640).
        lon_n (int): Number of longitude points (default: 1280).
        nlevels (int): Number of vertical levels (default: 137). 

    Returns:
        str: Path to the created temporary NetCDF file.
    """
    temp_file_handle = tempfile.NamedTemporaryFile(delete=False, suffix=".nc")
    temp_file_handle.close()
    netcdf_file_path = temp_file_handle.name
    nc_dataset = netCDF4.Dataset(netcdf_file_path, "w", format="NETCDF4")
    nc_dataset.createDimension("latitude", lat_n)
    nc_dataset.createDimension("longitude", lon_n)
    nc_dataset.createDimension("level", nlevels)

    latitude_variable = nc_dataset.createVariable("latitude", "f4", ("latitude",))
    longitude_variable = nc_dataset.createVariable("longitude", "f4", ("longitude",))
    half_level_variable = nc_dataset.createVariable("half_level", "f4", ("level",))

    latitude_variable[:] = np.linspace(-90, 90, lat_n)
    longitude_variable[:] = np.linspace(0, 360, lon_n)
    half_level_variable[:] = np.arange(nlevels)

    nc_dataset.close()
    return netcdf_file_path


def test_detect_ecmwf_sets_gaussian_metadata() -> None:
    """
    This test verifies that the `detect_grid_ecmwf` function correctly identifies an ECMWF-style grid as a Gaussian grid and sets the appropriate metadata. The test creates a temporary NetCDF file with latitude, longitude, and half-level variables that mimic the structure of an ECMWF grid. It then calls the detection function and asserts that the returned grid object is an instance of `ModelLevelGrid`, has `is_gaussian` set to `True`, has the expected `source_grid_name` of "N320", and has the correct `native_shape`. Diagnostic print statements are included to help inspect the detection behavior and the properties of the latitude coordinate. Finally, the temporary file is removed to clean up after the test. 

    Parameters:
        None

    Returns:
        None
    """
    netcdf_file_path = make_temp_ecmwf_half_level()
    try:
        detected_grid = detect_grid_ecmwf(netcdf_file_path)
        print(f"detected grid: {detected_grid}")
        print(f"is_gaussian: {getattr(detected_grid, 'is_gaussian', None)}")
        print(f"source_grid_name: {getattr(detected_grid, 'source_grid_name', None)}")
        print(f"native_shape: {getattr(detected_grid, 'native_shape', None)}")

        import netCDF4
        import numpy as np

        with netCDF4.Dataset(netcdf_file_path) as reopened_dataset:
            latitude_array = None
            for candidate_dim_name in ("latitude", "lat", "latitudes"):
                if candidate_dim_name in reopened_dataset.variables:
                    latitude_array = np.asarray(reopened_dataset.variables[candidate_dim_name][:])
                    break
            if latitude_array is not None:
                latitude_diffs = np.diff(latitude_array)
                print(f"lat[0:5]={latitude_array[:5]!r}")
                print(f"diffs[0:5]={latitude_diffs[:5]!r}")
                print(f"lat uniform spacing? {np.allclose(latitude_diffs, latitude_diffs[0], atol=1e-8)}")

        assert isinstance(detected_grid, ModelLevelGrid)
        assert getattr(detected_grid, "is_gaussian", False) is True
        assert getattr(detected_grid, "source_grid_name", None) == "N320"
        assert getattr(detected_grid, "native_shape", None) == (640, 1280)
    finally:
        os.remove(netcdf_file_path)
