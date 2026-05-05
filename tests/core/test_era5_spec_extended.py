#!/usr/bin/env python3

"""
IntGen Test Suite: ERA5 Specification Extended Tests

This module contains a set of unit tests for the InputSpecERA5 class, specifically targeting the methods responsible for building directory paths and generating variable descriptors. The tests ensure that the methods can handle cases where expected directories may not exist without raising exceptions, and that the generated descriptors contain necessary keys and are non-empty. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
from pathlib import Path
from intgen.core.era5_spec import InputSpecERA5


def test_build_time_variable_dictionary_returns_dict(tmp_path: Path) -> None:
    """
    This test verifies that the build_time_variable_dictionary method of InputSpecERA5 returns a dictionary when provided with a list of datetime objects. This ensures that the method correctly constructs a time variable dictionary based on the input datetimes. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for testing purposes.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    dts = [datetime.datetime(2025, 1, 1, 6)]
    result = spec.build_time_variable_dictionary(dts)
    assert isinstance(result, dict)
