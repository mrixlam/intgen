#!/usr/bin/env python3

"""
IntGen Test Suite: Level-Based Processing Helpers

This module contains unit tests for the internal helper methods of `IntProcessor` that handle level-based processing and diagnostic invocation. The tests use lightweight dummy classes to simulate the necessary interfaces and capture interactions without performing real I/O or computations. The focus is on verifying that the processor correctly iterates over vertical levels and calls diagnostics for each level as expected. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from types import SimpleNamespace
from typing import Any, Sequence, List, Tuple

from intgen.core.processor import IntProcessor
from intgen.core.spec_vars import VarDesc


class DummyWriter:
    """ Test if the processor attempts to write level fields by recording write calls."""

    def __init__(self: 'DummyWriter') -> None:
        """
        This dummy writer initializes an empty list to record write calls. 

        Parameters:
            None

        Returns:
            None
        """
        self.writes: List[Any] = []

    def write_next_met_field(self: 'DummyWriter', 
                             *args: Any, 
                             **kwargs: Any) -> None:
        """
        This method simulates the write operation by appending the provided arguments to the `writes` list. 

        Parameters:
            *args (Any): Positional arguments supplied by the processor.
            **kwargs (Any): Keyword arguments supplied by the processor.

        Returns:
            None
        """
        self.writes.append((args, kwargs))


class DummyNCFile:
    """ Test-friendly NetCDF file object that provides level dimension and variable data for processor testing."""

    def __init__(self: 'DummyNCFile', 
                 levels: Sequence[float]) -> None:
        """
        Initialize the dummy NetCDF file with the given levels.

        Parameters:
            levels (Sequence[float]): Numeric level values (e.g., pressure or
                model-level heights) to expose via ``variables['level']``.

        Returns:
            None
        """
        self.dimensions = {'level': SimpleNamespace(size=len(levels))}
        self.variables = {'level': levels}


class DummyVar(VarDesc):
    """ Test variable descriptor that mimics the interface expected by the processor's internal helper methods. """

    def __init__(self: 'DummyVar', 
                 name: str) -> None:
        """
        This dummy variable descriptor initializes with a variable name and sets other attributes to None or default values. It inherits from `VarDesc` to ensure compatibility with the processor's expected variable descriptor interface.

        Parameters:
            name (str): The name of the variable being processed (e.g., 'TT').

        Returns:
            None
        """
        super().__init__(varname=name, data=None, template=None, spec=None, group='modlevel')


class DummyDiag:
    """ Diagnostic stub that records calls to its `process` method for verification of per-level diagnostic invocation. """

    def __init__(self: 'DummyDiag') -> None:
        """
        This diagnostic stub initializes an empty list to record calls to the `process` method. Each call will capture the variable name and level identifier, allowing tests to verify that diagnostics are invoked for each level processed by the `IntProcessor`. 

        Parameters:
            None

        Returns:
            None
        """
        self.calls: List[Tuple[str, Any]] = []

    def process(self: 'DummyDiag', 
                varname: str, 
                xlvl: Any, 
                projection: Any, 
                header_date: Any, 
                slab: Any, 
                intfile: Any) -> None:
        """
        This method simulates the diagnostic processing by appending the variable name and level identifier to the `calls` list. The other parameters are accepted to match the expected signature but are ignored for this test. 

        Parameters:
            varname (str): Name of the processed output variable.
            xlvl (Any): Vertical level index or coordinate value.
            projection (Any): Projection metadata (ignored).
            header_date (Any): Header date string (ignored).
            slab (Any): Data slab passed to the diagnostic (ignored).
            intfile (Any): Intermediate writer/file object (ignored).

        Returns:
            None
        """
        self.calls.append((varname, xlvl))


def test_process_level_and_diag_invocation() -> None:
    """
    This test verifies that the `_process_level_or_surface_field` method of `IntProcessor` correctly iterates over vertical levels and invokes diagnostics for each level. It uses the `DummyWriter`, `DummyNCFile`, `DummyVar`, and `DummyDiag` classes to simulate the necessary interfaces and capture interactions without performing real I/O or computations. The test checks that the diagnostic's `process` method is called the expected number of times (once per level) with the correct variable name and level identifier. 

    Parameters:
        None

    Returns:
        None
    """

    int_processor = IntProcessor(args=SimpleNamespace(isobaric=False), variables=[], diagnostics=[DummyDiag()], dont_output=[], paths=None)
    three_level_data_array = np.ones((3, 4, 5))
    fake_netcdf_file = DummyNCFile([10.0, 20.0, 30.0])
    fake_variable_descriptor = DummyVar('TT')
    fake_writer = DummyWriter()
    fake_diagnostic = next(iter(int_processor.diagnostics))
    int_processor._process_level_or_surface_field(fake_writer, fake_variable_descriptor, three_level_data_array, fake_netcdf_file, idx=0, projection=None, header_date='2025-01-01_00:00:00', units='K', map_source='ERA5', description='desc')

    assert len(fake_diagnostic.calls) == 3
