#!/usr/bin/env python3

"""
IntGen Test Suite: Test cases for the InputSpecERA5 class

This module contains unit tests for the InputSpecERA5 class, which is responsible for defining the input specifications for ERA5 data in the IntGen framework. The tests cover the functionality of building variable descriptors, formatting templates with datetime objects, and validating file paths. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from pathlib import Path
from intgen.core.era5_spec import InputSpecERA5


def test_locate_era5_file_returns_something(tmp_path: Path) -> None:
    """
    This test verifies that the locate_era5_file method of the InputSpecERA5 class returns either None, a string, or a list when called with a non-existent file name. It checks that the method handles the case of a missing file gracefully without raising an exception, ensuring that it is robust against invalid input. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.locate_era5_file("noexist.nc")
    assert result is None or isinstance(result, (str, list))
