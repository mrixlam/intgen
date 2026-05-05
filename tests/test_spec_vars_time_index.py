#!/usr/bin/env python3

"""
IntGen Test Suite: ERA5 Variable Time Index Tests

This module contains unit tests for the `find_time_index` method of the `ERA5Variable` class, which is responsible for determining the correct time index in a NetCDF dataset based on various time encoding conventions. The tests cover scenarios including CF-style time units, scalar UTC date values, and integer date formats. The tests create temporary NetCDF files with controlled time variable configurations to validate the functionality of `find_time_index` under different conditions. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from pathlib import Path
from typing import Optional

import numpy as np
from netCDF4 import Dataset

from intgen.core.spec_vars import ERA5Variable


def make_nc_file(path: str, 
                 varname: str, 
                 values: np.ndarray, 
                 units: Optional[str] = None, 
                 dtype: str = 'i4') -> None:
    """
    This helper function creates a NetCDF file with a single variable containing the specified values and optional units. It is used in the test cases to set up the necessary NetCDF datasets for testing the `find_time_index` method. 

    Parameters:
        path (str): Filesystem path where the NetCDF file will be created.
        varname (str): Name of the variable to create in the dataset.
        values (np.ndarray): 1-D array of values to store in the variable.
        units (Optional[str]): Optional units string to set on the variable.
        dtype (str): NumPy/netCDF4 dtype code for the created variable.

    Returns:
        None
    """
    with Dataset(path, 'w') as nc_dataset:
        nc_dataset.createDimension('time', len(values))
        nc_variable = nc_dataset.createVariable(varname, dtype, ('time',))
        nc_variable[:] = values
        if units is not None:
            nc_variable.units = units


def test_find_time_index_cf_units(tmp_path: 'Path') -> None:
    """
    This test verifies that `ERA5Variable.find_time_index` correctly identifies the time index when the dataset uses CF-style time units (e.g., "hours since 2025-01-01 00:00:00"). It creates a temporary NetCDF file with a time variable that follows this convention and checks that the method returns the expected index for a given timestamp. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory fixture.

    Returns:
        None
    """
    time_values = np.array([0, 6, 12], dtype='i4')
    netcdf_file_path = str(tmp_path / 'cf_time.nc')
    make_nc_file(netcdf_file_path, 'time', time_values, units='hours since 2025-01-01 00:00:00')

    era5_variable = ERA5Variable('VAR', 'VAR', 'tmpl', spec=None)
    time_index = era5_variable.find_time_index(netcdf_file_path, '2025-01-01_06')
    assert time_index == 1


def test_find_time_index_scalar_utc_date(tmp_path: 'Path') -> None:
    """
    This test checks that `ERA5Variable.find_time_index` can handle a dataset where the `utc_date` variable is stored as a scalar (single-element array) rather than a 1-D array. It creates a NetCDF file with a scalar `utc_date` variable containing an integer date value and verifies that the method correctly identifies the time index for a given date/time string. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory fixture.

    Returns:
        None
    """
    scalar_date_values = np.array([2025010106], dtype='i4')
    netcdf_file_path = str(tmp_path / 'scalar_utc.nc')
    make_nc_file(netcdf_file_path, 'utc_date', scalar_date_values, units=None)

    era5_variable = ERA5Variable('VAR', 'VAR', 'tmpl', spec=None)
    time_index = era5_variable.find_time_index(netcdf_file_path, '2025-01-01_06')
    assert time_index == 0


def test_find_time_index_integer_dates(tmp_path: 'Path') -> None:
    """
    This test validates that `ERA5Variable.find_time_index` can correctly identify the time index when the `utc_date` variable is stored as integer values in the format YYYYMMDD. It creates a NetCDF file with a `utc_date` variable containing integer date values and checks that the method returns the correct index for a specified date/time string. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory fixture.

    Returns:
        None
    """
    integer_date_values = np.array([20250101, 20250102], dtype='i4')
    netcdf_file_path = str(tmp_path / 'int_dates.nc')
    make_nc_file(netcdf_file_path, 'utc_date', integer_date_values, units=None)

    era5_variable = ERA5Variable('VAR', 'VAR', 'tmpl', spec=None)
    time_index = era5_variable.find_time_index(netcdf_file_path, '2025-01-02_00')
    assert time_index == 1
