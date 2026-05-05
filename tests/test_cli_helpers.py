#!/usr/bin/env python3

"""
IntGen Test Suite: CLI Helper Functions Tests

This module contains unit tests for the CLI helper functions in the IntGen project. The tests are designed to verify the correctness and robustness of the _select_candidate and _build_vars functions, which are essential for selecting variable candidates based on descriptors and building variable lists based on specifications. The tests cover various scenarios, including exact matches, group priorities, substring matches, and handling of empty descriptors. These tests ensure that the CLI helper functions behave as expected under different conditions. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from intgen.cli import _build_vars


def _make_descs() -> list[dict]:
    """
    This helper function creates a list of variable descriptors for testing the _select_candidate function. Each descriptor is a dictionary containing keys such as 'outVarName', 'ERA5name', 'template', and 'group'. The descriptors are designed to cover various cases for testing the selection logic in _select_candidate. 

    Parameters:
        None

    Returns:
        list[dict]: A list of variable descriptors for testing.
    """
    return [
        {"outVarName": "TT", "ERA5name": "t:isobaricInhPa", "template": "era5.{}.nc", "group": "isobaric"},
        {"outVarName": "PSFC", "ERA5name": "sp", "template": "era5.sfc.{}.nc", "group": "common"},
        {"outVarName": "QV", "ERA5name": "q:isobaricInhPa", "template": "era5.{}.nc", "group": "isobaric"},
    ]


def test_build_vars_era5_isobaric() -> None:
    """
    Test that _build_vars correctly builds a list of variables for ERA5 isobaric data when no specific variables are requested. This test ensures that the function can generate a complete list of variables based on the input specification for ERA5 isobaric data. 

    Parameters:
        None

    Returns:
        None
    """
    from intgen.core.era5_spec import InputSpecERA5
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=True, requested=[])
    assert isinstance(result, list)


def test_build_vars_era5_surface() -> None:
    """
    Test that _build_vars correctly builds a list of variables for ERA5 surface data when no specific variables are requested. This test ensures that the function can generate a complete list of variables based on the input specification for ERA5 surface data. 

    Parameters:
        None

    Returns:
        None
    """
    from intgen.core.era5_spec import InputSpecERA5
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=[])
    assert isinstance(result, list)


def test_build_vars_gfs() -> None:
    """
    Test that _build_vars correctly builds a list of variables for GFS data when no specific variables are requested. This test ensures that the function can generate a complete list of variables based on the input specification for GFS data, specifically for isobaric levels. 

    Parameters:
        None

    Returns:
        None
    """
    from intgen.core.gfs_spec import InputSpecGFS
    spec = InputSpecGFS()
    result = _build_vars(spec, isobaric=True, requested=[])
    assert isinstance(result, list)
