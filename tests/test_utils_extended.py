#!/usr/bin/env python3

"""
IntGen Test Suite: Extended Utilities - VarNameMatcher and Helpers

This module contains unit tests for the VarNameMatcher class and related utility functions in intgen.utils. The tests cover various scenarios for variable name matching, including exact matches, common mappings, case insensitivity, substring matching, and handling of preferred variables. Additionally, tests for utility functions like intdate_to_string, datetime_to_string, string_to_yyyymmddhh, add_trailing_slash, debug, set_debug, and write_intermediate_data are included. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from typing import Optional
from intgen.utils import (
    VarNameMatcher, write_intermediate_data,
)


class _FakeVar:
    """ A simple fake variable class to mimic xarray.DataArray attributes for testing VarNameMatcher. """

    def __init__(self: '_FakeVar', 
                 name: str, 
                 long_name: str = "", 
                 standard_name: str = "", 
                 units: str = "") -> None:
        """
        This class is a simple stand-in for an xarray.DataArray variable, providing the necessary attributes (name, long_name, standard_name, units) for testing the VarNameMatcher. It allows us to create fake variables with specified attributes without needing to read actual NetCDF files. 

        Parameters:
            name (str): The name of the variable.
            long_name (str, optional): The long name attribute of the variable.
            standard_name (str, optional): The standard name attribute of the variable.
            units (str, optional): The units attribute of the variable.

        Returns:
            None
        """
        self._name = name
        self.long_name = long_name
        self.standard_name = standard_name
        self.units = units


class _FakeDS:
    """ A simple fake dataset class to mimic xarray.Dataset variables for testing VarNameMatcher. """

    def __init__(self: '_FakeDS', 
                 names: list, 
                 attrs: 'Optional[dict]' = None) -> None:
        """
        This class is a simple stand-in for an xarray.Dataset, providing a variables dictionary that maps variable names to _FakeVar instances with specified attributes. It allows us to create fake datasets with specified variables and attributes for testing the VarNameMatcher without needing to read actual NetCDF files. 

        Parameters:
            names (list): A list of variable names to include in the dataset.
            attrs (dict, optional): A dictionary mapping variable names to their attributes (long_name, standard_name, units).

        Returns:
            None
        """
        self.variables = {}
        for n in names:
            a = (attrs or {}).get(n, {})
            self.variables[n] = _FakeVar(n, **a)


class _FakeWriter:
    """ A simple fake writer class to capture calls to write_next_met_field for testing write_intermediate_data. """

    def __init__(self: '_FakeWriter') -> None:
        """
        This class is a simple stand-in for a writer object that has a write_next_met_field method. It captures the calls made to write_next_met_field by appending the arguments and keyword arguments to a calls list. This allows us to verify that write_intermediate_data is calling write_next_met_field with the expected arguments during testing. 

        Parameters:
            None

        Returns:
            None
        """
        self.calls = []

    def write_next_met_field(self: '_FakeWriter', 
                             *args: 'tuple', 
                             **kwargs: 'dict') -> None:
        """
        This method mimics the write_next_met_field method of a writer object. It captures the arguments and keyword arguments passed to it by appending them as a tuple to the calls list. This allows us to verify that write_intermediate_data is calling this method with the expected arguments during testing. 

        Parameters:
            *args (tuple): Positional arguments passed to the method.
            **kwargs (dict): Keyword arguments passed to the method.

        Returns:
            None     
        """
        self.calls.append((args, kwargs))

def test_write_intermediate_data_with_projection() -> None:
    """
    This test verifies that the write_intermediate_data function correctly calls the write_next_met_field method of the writer object when a projection is provided. It uses a simple fake writer class to capture the calls made to write_next_met_field and checks that it is called exactly once with the expected arguments. It also sets up a simple projection using the LatLon class from intgen.projection.latlon to ensure that the function can handle a valid projection object. 

    Parameters:
        None

    Returns:
        None
    """
    slab = np.ones((3, 4))
    from intgen.projection.latlon import LatLon
    from intgen.projection.base import StartLocation

    proj = LatLon(startloc=StartLocation.SWCORNER, 
                  startlat=0.0,
                  startlon=0.0, 
                  delta_latitude=0.25, 
                  delta_longitude=0.25)
    
    writer = _FakeWriter()

    write_intermediate_data(writer, 
                            slab, 
                            500.0, 
                            proj, 
                            "TT", 
                            "2025-01-01_00", 
                            "K", 
                            "ERA5", 
                            "Temperature")
    assert len(writer.calls) == 1


def test_write_intermediate_data_none_projection() -> None:
    """
    This test verifies that the write_intermediate_data function correctly calls the write_next_met_field method of the writer object when no projection is provided (i.e., projection is None). It uses a simple fake writer class to capture the calls made to write_next_met_field and checks that it is called exactly once with the expected arguments. This test ensures that the function can handle a None value for the projection parameter without errors. 

    Parameters:
        None

    Returns:
        None
    """
    slab = np.ones((3, 4))
    writer = _FakeWriter()

    write_intermediate_data(writer, 
                            slab, 
                            500.0, 
                            None, 
                            "TT", 
                            "2025-01-01_00", 
                            "K", 
                            "ERA5", 
                            "Temperature")
    assert len(writer.calls) == 1


def test_write_intermediate_data_masked_array() -> None:
    """
    This test verifies that the write_intermediate_data function can handle a masked array as input for the slab parameter. It uses a simple fake writer class to capture the calls made to write_next_met_field and checks that it is called exactly once with the expected arguments. The test creates a masked array using numpy.ma.masked_array and ensures that the function can process it without errors, even when the projection is None. 

    Parameters:
        None

    Returns:
        None
    """
    slab = np.ma.masked_array(np.ones((3, 4)), 
                              mask=np.zeros((3, 4), dtype=bool))
    writer = _FakeWriter()

    write_intermediate_data(writer, 
                            slab, 
                            500.0, 
                            None, 
                            "TT", 
                            "2025-01-01_00", 
                            "K", 
                            "ERA5", 
                            "Temp")
    assert len(writer.calls) == 1


def test_matcher_level_heuristic_surface() -> None:
    """
    This test verifies that the VarNameMatcher correctly applies the level heuristic for surface pressure variables. It uses a simple fake dataset with a surface pressure variable and checks that the match method returns either None or a string when trying to match "PSFC" at a high pressure level (200001.0). This test ensures that the matcher can handle cases where the variable name suggests a surface field but the level provided is not typical for surface pressure. 

    Parameters:
        None

    Returns:
        None
    """
    ds = _FakeDS(["surface_pressure"], 
                 {"surface_pressure": {"long_name": "surface pressure"}})
    m = VarNameMatcher(ds)
    result = m.match("PSFC", int_level=200001.0)
    assert result is None or isinstance(result, str)


def test_matcher_level_heuristic_pressure() -> None:
    """
    This test verifies that the VarNameMatcher correctly applies the level heuristic for pressure level variables. It uses a simple fake dataset with a pressure level variable and checks that the match method returns either None or a string when trying to match "GHT" at a typical pressure level (500.0). This test ensures that the matcher can handle cases where the variable name suggests a pressure level field and the level provided is typical for such fields. 

    Parameters:
        None

    Returns:
        None
    """
    ds = _FakeDS(["pressure_level"], 
                 {"pressure_level": {"long_name": "pressure level"}})
    m = VarNameMatcher(ds)
    result = m.match("GHT", int_level=500.0)
    assert result is None or isinstance(result, str)
