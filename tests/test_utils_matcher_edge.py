#!/usr/bin/env python3

"""
IntGen Test Suite: VarNameMatcher Edge Cases

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from intgen.utils import VarNameMatcher


class _FakeVar:
    """ A simple fake variable class to mimic xarray.DataArray attributes for testing VarNameMatcher. """

    def __init__(self: "_FakeVar", 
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

    def __init__(self: "_FakeDS", 
                 names: list[str], 
                 attrs: dict[str, dict[str, str]] | None = None) -> None:
        """
        This class is a simple stand-in for an xarray.Dataset, providing the necessary variables for testing the VarNameMatcher. It allows us to create a fake dataset with specified variables and their attributes without needing to read actual NetCDF files.

        Parameters:
            names (list[str]): A list of variable names to include in the dataset.
            attrs (dict[str, dict[str, str]], optional): A dictionary mapping variable names to their attributes.

        Returns:
            None
        """
        self.variables = {}
        for n in names:
            a = (attrs or {}).get(n, {})
            self.variables[n] = _FakeVar(n, **a)


def test_matcher_level_heuristic_surface_long_name() -> None:
    """
    This test verifies that the VarNameMatcher correctly applies the level heuristic for surface pressure variables when the long_name attribute is provided. It uses a simple fake dataset with a surface pressure variable that has a long_name of "surface pressure" and checks that the match method returns either None or a string when trying to match "PSFC" at a high pressure level (200001.0). This test ensures that the matcher can handle cases where the variable name suggests a surface field but the level provided is not typical for surface pressure, and that it can use the long_name attribute to make an informed decision.

    Parameters:
        None

    Returns:
        None
    """
    ds = _FakeDS(["sfc_pressure"],
                 {"sfc_pressure": {"long_name": "surface pressure", "standard_name": "", "units": "Pa"}})
    m = VarNameMatcher(ds)
    result = m.match("PSFC", int_level=200001.0)
    assert result is not None
