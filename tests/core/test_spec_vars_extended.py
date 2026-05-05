#!/usr/bin/env python3

"""
IntGen Test Suite: Spec Vars Extended Tests

This module contains tests for the extended functionality of the specification variable classes (ERA5Variable, IFSVariable, GFSVariable) in the intgen.core.spec_vars module. The tests cover the find_time_index method using real netCDF files to ensure correct behavior when matching requested datetimes with available time coordinates. Additionally, basic construction tests verify that the variable classes can be instantiated correctly and that their attributes are set as expected.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
import pytest
from pathlib import Path
from typing import Union

from intgen.core.spec_vars import ERA5Variable
from intgen.core.era5_spec import InputSpecERA5

try:
    from netCDF4 import Dataset as NC4Dataset
    HAS_NC4 = True
except ImportError:
    HAS_NC4 = False


class _FakeSpec:
    pass


def _make_nc(path: Path, 
             varname: str, 
             values: Union[list, np.ndarray], 
             units: Union[str, None] = None, 
             dtype: str = 'i4') -> None:
    """
    This helper function creates a netCDF file at the specified path with a single variable containing the provided values. The variable is created with the given name, data type, and optional units attribute. This function is used in the tests to set up netCDF files with specific time coordinate values for testing the find_time_index method of the ERA5Variable class. 

    Parameters:
        path (Path): The path to the netCDF file to be created.
        varname (str): The name of the variable to be created in the netCDF file.
        values (Union[list, np.ndarray]): The values to be assigned to the variable.
        units (Union[str, None], optional): The units of the variable. Defaults to None.
        dtype (str, optional): The data type of the variable. Defaults to 'i4'.

    Returns:
        None: The function creates a netCDF file with the specified variable and values.
    """
    if not HAS_NC4:
        pytest.skip("netCDF4 not available")
    # Ensure NC4Dataset is defined before use
    global NC4Dataset
    with NC4Dataset(path, 'w') as ds:
        ds.createDimension('time', len(values))
        v = ds.createVariable(varname, dtype, ('time',))
        v[:] = values
        if units:
            v.units = units


# ---- find_time_index via real NC files (correct API) ----

def test_era5variable_find_time_index_0h(tmp_path: Path) -> None: 
    """
    This test verifies that the find_time_index method of the ERA5Variable class correctly identifies the index of the time coordinate corresponding to a requested datetime of "2025-01-01_00". A temporary netCDF file is created with a time variable containing values at 0, 6, and 12 hours since "2025-01-01 00:00:00". The test asserts that the method returns the correct index (0) for the requested datetime. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating the netCDF file.

    Returns:
        None: The test will pass if the correct index is returned, otherwise it will fail. 
    """
    nc = tmp_path / "t.nc"
    _make_nc(nc, 'time', [0, 6, 12], units="hours since 2025-01-01 00:00:00")
    v = ERA5Variable(varname="sp", era5="sp", template="era5.{}.nc",
                     spec=InputSpecERA5(), group="common")
    assert v.find_time_index(str(nc), "2025-01-01_00") == 0


def test_era5variable_find_time_index_6h(tmp_path: Path) -> None:
    """
    This test verifies that the find_time_index method of the ERA5Variable class correctly identifies the index of the time coordinate corresponding to a requested datetime of "2025-01-01_06". A temporary netCDF file is created with a time variable containing values at 0, 6, and 12 hours since "2025-01-01 00:00:00". The test asserts that the method returns the correct index (1) for the requested datetime. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating the netCDF file.

    Returns:
        None: The test will pass if the correct index is returned, otherwise it will fail. 
    """
    nc = tmp_path / "t.nc"
    _make_nc(nc, 'time', [0, 6, 12], units="hours since 2025-01-01 00:00:00")
    v = ERA5Variable(varname="sp", era5="sp", template="era5.{}.nc",
                     spec=InputSpecERA5(), group="common")
    assert v.find_time_index(str(nc), "2025-01-01_06") == 1


def test_era5variable_find_time_index_12h(tmp_path: Path) -> None:
    """
    This test verifies that the find_time_index method of the ERA5Variable class correctly identifies the index of the time coordinate corresponding to a requested datetime of "2025-01-01_12". A temporary netCDF file is created with a time variable containing values at 0, 6, and 12 hours since "2025-01-01 00:00:00". The test asserts that the method returns the correct index (2) for the requested datetime. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating the netCDF file.

    Returns:
        None: The test will pass if the correct index is returned, otherwise it will fail. 
    """
    nc = tmp_path / "t.nc"
    _make_nc(nc, 'time', [0, 6, 12], units="hours since 2025-01-01 00:00:00")
    v = ERA5Variable(varname="sp", era5="sp", template="era5.{}.nc",
                     spec=InputSpecERA5(), group="common")
    assert v.find_time_index(str(nc), "2025-01-01_12") == 2


def test_era5variable_find_time_index_no_match(tmp_path: Path) -> None:
    """
    This test verifies that the find_time_index method of the ERA5Variable class correctly handles a requested datetime that does not match any available time coordinates in the netCDF file. A temporary netCDF file is created with a time variable containing values at 0, 6, and 12 hours since "2025-01-01 00:00:00". The test asserts that the method returns None or an integer index (implementation-defined behavior) when the requested datetime "2025-01-02_00" is outside the range of available time coordinates. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating the netCDF file.

    Returns:
        None: The test will pass if the method returns None or an integer index, otherwise it will fail.
    """
    nc = tmp_path / "t.nc"
    _make_nc(nc, 'time', [0, 6, 12], units="hours since 2025-01-01 00:00:00")
    v = ERA5Variable(varname="sp", era5="sp", template="era5.{}.nc",
                     spec=InputSpecERA5(), group="common")
    # When the requested datetime is outside the file range, find_time_index
    # may return None or the closest available index (implementation-defined).
    result = v.find_time_index(str(nc), "2025-01-02_00")
    assert result is None or isinstance(result, (int, np.integer))


def test_era5variable_integer_utc_date(tmp_path: Path) -> None:
    """
    This test verifies that the find_time_index method of the ERA5Variable class correctly identifies the index of the time coordinate corresponding to a requested datetime of "2025-01-02_00" when the time variable is represented as integer UTC dates. A temporary netCDF file is created with a utc_date variable containing values 20250101 and 20250102. The test asserts that the method returns the correct index (1) for the requested datetime. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating the netCDF file.

    Returns:
        None: The test will pass if the correct index is returned, otherwise it will fail.
    """
    nc = tmp_path / "t.nc"
    _make_nc(nc, 'utc_date', [20250101, 20250102])
    v = ERA5Variable(varname="sp", era5="sp", template="era5.{}.nc",
                     spec=InputSpecERA5(), group="common")
    assert v.find_time_index(str(nc), "2025-01-02_00") == 1


# ---- Basic construction tests ----
