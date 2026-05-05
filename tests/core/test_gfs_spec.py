#!/usr/bin/env python3

"""
IntGen Test Suite: GFS Input Specification Tests

This module contains unit tests for the InputSpecGFS class, which is responsible for building variable descriptors and locating GFS files based on initialization times. The tests verify that the class correctly constructs descriptors for both isobaric and surface variables, includes necessary keys in the descriptors, defines pressure levels, formats template strings with datetime information, and has a callable method for locating GFS files. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
from intgen.core.gfs_spec import InputSpecGFS


def test_build_descriptors_isobaric_nonempty() -> None:
    """
    This test verifies that the build_intvar_descriptors method of InputSpecGFS returns a non-empty list of descriptors when called with isobaric=True. It checks that the method correctly constructs variable descriptors for isobaric variables based on the provided initialization time. 

    Parameters:
        None: The test does not take any parameters, but it initializes an InputSpecGFS instance and a specific datetime for testing. 

    Returns:
        None: The test will pass if the method returns a list of descriptors that is not empty, indicating that it successfully built descriptors for isobaric variables.
    """
    spec = InputSpecGFS()
    dt = datetime.datetime(2025, 1, 1, 0)
    descs = spec.build_intvar_descriptors(isobaric=True, dt=dt)
    assert isinstance(descs, list) and len(descs) > 0


def test_build_descriptors_surface() -> None:
    """
    This test verifies that the build_intvar_descriptors method of InputSpecGFS returns a list of descriptors when called with isobaric=False. It checks that the method correctly constructs variable descriptors for surface variables based on the provided initialization time. 

    Parameters:
        None: The test does not take any parameters, but it initializes an InputSpecGFS instance and a specific datetime for testing.

    Returns:
        None: The test will pass if the method returns a list of descriptors, indicating that it successfully built descriptors for surface variables.
    """
    spec = InputSpecGFS()
    dt = datetime.datetime(2025, 1, 1, 0)
    descs = spec.build_intvar_descriptors(isobaric=False, dt=dt)
    assert isinstance(descs, list)


def test_all_descriptors_have_outvarname() -> None:
    """
    This test verifies that all descriptors returned by the build_intvar_descriptors method of InputSpecGFS contain the "outVarName" key. It checks that the method correctly includes the output variable name in each descriptor, which is essential for identifying the variables in the GFS data. 

    Parameters:
        None: The test does not take any parameters, but it initializes an InputSpecGFS instance and a specific datetime for testing.

    Returns:
        None: The test will pass if all descriptors contain the "outVarName" key, indicating that the method correctly includes the output variable name in each descriptor.
    """
    spec = InputSpecGFS()
    dt = datetime.datetime(2025, 1, 1, 0)
    for d in spec.build_intvar_descriptors(isobaric=True, dt=dt):
        assert "outVarName" in d
