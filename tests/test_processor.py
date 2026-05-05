#!/usr/bin/env python3

"""
IntGen Test Suite: Processor Tests 

This module contains unit tests for the `IntProcessor` class, focusing on the `process_time_record` method and its interactions with diagnostics and intermediate file writing. The tests use monkeypatching to replace the `netCDF4.Dataset` factory with a fake implementation that returns controlled data, allowing us to verify that the processor correctly invokes diagnostics and attempts to write output fields without relying on actual NetCDF files. The test ensures that the processor's control flow is exercised and that diagnostics are called as expected during the processing of a time record.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""

import sys
import types
import numpy as np
from typing import Any, Optional

from intgen.core.processor import IntProcessor


class FakeVar:
    """ Test helper class that mimics a netCDF4 variable with minimal attributes and indexing behavior. """

    def __init__(self: 'FakeVar', 
                 name: str, 
                 data: Any) -> None:
        """
        This constructor initializes a fake variable with a name and backing data. The `units` and `long_name` attributes are set to dummy values for compatibility with code that expects these attributes on netCDF4 variables. The `data` parameter is stored for later retrieval through the `__getitem__` method, which allows the fake variable to be indexed like a netCDF4 variable. 

        Parameters:
            name (str): Variable name (unused except for clarity in tests).
            data (Any): Backing array-like data returned on indexing.

        Returns:
            None
        """
        self.units = 'unit'
        self.long_name = 'long'
        self._data = data

    def __getitem__(self: 'FakeVar', 
                    key: Any) -> Any:
        """
        This method allows the fake variable to be indexed, returning the corresponding slice of the backing data. The `key` parameter can be any index or slice that would be used to access a netCDF4 variable, and the method simply returns the appropriate portion of the `_data` attribute. 

        Parameters:
            key (Any): Index or slice passed by callers.

        Returns:
            Any: The selected element(s) from the backing data.
        """
        return self._data[key]


class FakeDatasetObj:
    """ Test helper class that mimics a netCDF4 Dataset with a `variables` mapping and context manager protocol. """

    def __init__(self: 'FakeDatasetObj', 
                 varname: str, 
                 data: Any) -> None:
        """
        This constructor initializes a fake dataset object with a `variables` dictionary containing a single fake variable. The `varname` parameter specifies the name of the variable to be included in the `variables` mapping, and the `data` parameter provides the backing data for that variable. Additionally, a dummy `utc_date` variable is included to satisfy any code that expects this variable to be present in the dataset. The class also implements the context manager protocol, allowing it to be used in `with` statements without requiring actual file I/O. 

        Parameters:
            varname (str): Name of the variable to expose in `variables`.
            data (Any): Backing data to store in the fake variable.

        Returns:
            None
        """
        self.variables = {
            varname: FakeVar(varname, data),
            'utc_date': [2025010100],
        }

    def __enter__(self: 'FakeDatasetObj') -> "FakeDatasetObj":
        """
        This method allows the fake dataset to be used as a context manager. It simply returns `self`, enabling the use of `with` statements in the processor code without performing any actual resource management or file I/O. 

        Parameters:
            None

        Returns:
            FakeDatasetObj: Self to be used in `with` statements.
        """
        return self

    def __exit__(self: 'FakeDatasetObj', 
                 exc_type: Optional[type], 
                 exc: Optional[BaseException], 
                 tb: Optional[Any]) -> bool:
        """
        This method is part of the context manager protocol and is called when exiting a `with` block. In this fake implementation, it does not perform any cleanup or resource management, and simply returns `False` to indicate that any exceptions should propagate normally. This allows the processor code to use the fake dataset in a `with` statement without affecting the flow of exceptions or requiring special handling in the test. 

        Parameters:
            exc_type (Optional[type]): Exception type if raised.
            exc (Optional[BaseException]): Exception instance if raised.
            tb (Optional[Any]): Traceback object if an exception was raised.

        Returns:
            bool: Always `False` to indicate exceptions should propagate.
        """
        return False


class FakeIntFile:
    """ Test helper class that mimics an intermediate file writer with a method to record calls to `write_next_met_field`. """

    def __init__(self: 'FakeIntFile') -> None:
        """
        This constructor initializes a fake intermediate file object with an empty list `written` to record calls to the `write_next_met_field` method. Each call to `write_next_met_field` will append a tuple of the supplied arguments to this list, allowing tests to verify that the processor attempted to write output fields and to inspect the arguments used in those calls.

        Parameters:
            None

        Returns:
            None
        """
        self.written = []

    def write_next_met_field(self: 'FakeIntFile', 
                             *args: Any, 
                             **kwargs: Any) -> bool:
        """
        This method mimics the behavior of an intermediate file writer's `write_next_met_field` method. Instead of performing any actual writing, it records the supplied positional and keyword arguments in the `written` list as a tuple. This allows tests to assert that the processor attempted to write fields and to inspect the arguments used in those calls. The method returns `True` to indicate a successful write operation, consistent with what the processor might expect from a real intermediate file writer. 

        Parameters:
            *args: Positional arguments passed by the caller.
            **kwargs: Keyword arguments passed by the caller.

        Returns:
            bool: `True` to emulate a successful write operation.
        """
        self.written.append((args, kwargs))
        return True


class FakeDiag:
    """ Test helper class that mimics a diagnostic object with a `process` method to record invocations. """

    def __init__(self: 'FakeDiag') -> None:
        """
        This constructor initializes a fake diagnostic object with an empty list `called` to record calls to the `process` method. Each call to `process` will append a tuple of selected arguments (output variable name, level, and header date) to this list, allowing tests to verify that diagnostics were invoked during processing and to inspect the key arguments used in those calls.

        Parameters:
            None

        Returns:
            None
        """
        self.called = []

    def process(self: 'FakeDiag', 
                outVarName: str, 
                xlvl: Any, 
                proj: Any, 
                hdate: Any, 
                slab: Any, 
                intfile: Any) -> None:
        """
        This method mimics the behavior of a diagnostic's `process` method. Instead of performing any actual diagnostic calculations, it records the supplied arguments in the `called` list as a tuple. Specifically, it captures the output variable name, vertical level identifier, and header date, which are key pieces of information that the processor would use when invoking diagnostics. This allows tests to assert that diagnostics were called during processing and to inspect the arguments used in those calls without requiring any real diagnostic logic to be executed. 

        Parameters:
            outVarName (str): Output variable name being processed.
            xlvl (Any): Vertical level identifier.
            proj (Any): Projection metadata object (unused in this fake).
            hdate (Any): Header date string.
            slab (Any): Data slab passed to the diagnostic.
            intfile (Any): Intermediate file/writer object.

        Returns:
            None
        """
        self.called.append((outVarName, xlvl, hdate))


class FakeVarDescriptor:
    """ Test helper class that mimics a variable descriptor with methods to find ERA5 files and time indices, returning deterministic results for testing. """

    def __init__(self: 'FakeVarDescriptor', 
                 outVarName: str, 
                 ERA5name: str, 
                 mapProj: Optional[Any] = None) -> None:
        """
        This constructor initializes a fake variable descriptor with the specified output variable name, corresponding ERA5 variable name, and optional projection metadata. The `outVarName` and `data` attributes are set based on the provided arguments, while the `mapProj` attribute is stored for potential use in diagnostics or processing. This fake descriptor will be used in tests to provide controlled responses when the processor calls methods to find ERA5 files and time indices, allowing us to verify the processor's behavior without relying on actual file I/O or complex logic. 

        Parameters:
            outVarName (str): Output variable name used by the processor.
            ERA5name (str): Corresponding ERA5 variable name.
            mapProj (Optional[Any]): Optional minimal projection metadata.

        Returns:
            None
        """
        self.outVarName = outVarName
        self.data = ERA5name
        self.mapProj = mapProj

    def find_era5_file(self: 'FakeVarDescriptor', 
                       initdate: str, 
                       paths: Any) -> str:
        """
        This method mimics the behavior of a variable descriptor's `find_era5_file` method. Instead of performing any actual file searching, it returns a constant filename `'dummy.nc'` regardless of the input parameters. This allows tests to verify that the processor correctly calls this method and uses its return value without relying on actual file I/O or complex search logic. The `initdate` and `paths` parameters are accepted but ignored in this fake implementation, as the focus is on ensuring that the processor interacts with the descriptor as expected. 

        Parameters:
            initdate (str): Initialization date string requested by the caller.
            paths (Any): Search paths or patterns (ignored in this fake).

        Returns:
            str: The constant filename `'dummy.nc'`.
        """
        return 'dummy.nc'

    def find_time_index(self: 'FakeVarDescriptor', 
                        filename: str, 
                        initdate: str) -> int:
        """
        This method mimics the behavior of a variable descriptor's `find_time_index` method. Instead of performing any actual time index searching, it returns a constant index `0` regardless of the input parameters. This allows tests to verify that the processor correctly calls this method and uses its return value without relying on actual file I/O or complex search logic. The `filename` and `initdate` parameters are accepted but ignored in this fake implementation, as the focus is on ensuring that the processor interacts with the descriptor as expected. 

        Parameters:
            filename (str): Filename reported by `find_era5_file` (ignored).
            initdate (str): Initialization date string (ignored).

        Returns:
            int: Always returns `0` in the test stub.
        """
        return 0


def test_intprocessor_process_record_monkeypatch(monkeypatch: Any) -> None:
    """
    This test verifies that the `IntProcessor`'s `process_time_record` method correctly interacts with diagnostics and attempts to write output fields when processing a time record. The test uses monkeypatching to replace the `netCDF4.Dataset` factory with a fake implementation that returns controlled data, allowing us to verify that the processor correctly invokes diagnostics and attempts to write output fields without relying on actual NetCDF files. The test asserts that at least one call was made to the intermediate file writer and that at least one diagnostic was called during processing. 

    Parameters:
        monkeypatch (Any): Pytest monkeypatch fixture used to inject the fake Dataset.

    Returns:
        None
    """
    fake_netcdf_module = types.SimpleNamespace()

    def Dataset(path: str) -> 'FakeDatasetObj':
        fake_data_array = np.ones((1, 2, 3))
        return FakeDatasetObj('VAR', fake_data_array)

    fake_netcdf_module.Dataset = Dataset
    monkeypatch.setitem(sys.modules, 'netCDF4', fake_netcdf_module)

    processor_args = types.SimpleNamespace(isobaric=False)
    fake_variable_descriptor = FakeVarDescriptor('VAR', 'VAR')
    fake_diagnostic = FakeDiag()
    fake_intermediate_file = FakeIntFile()

    int_processor = IntProcessor(args=processor_args, 
                                 variables=[fake_variable_descriptor], 
                                 diagnostics=[fake_diagnostic], 
                                 dont_output=[], 
                                 paths=None)

    initialization_date_string = '2025-01-01_00'
    import intgen.core.processor as processor_module
    processor_module.intdate_to_string = lambda x: '2025-01-01_00'

    int_processor.process_time_record(initialization_date_string, fake_intermediate_file, writer=None)

    assert len(fake_intermediate_file.written) >= 1
    assert len(fake_diagnostic.called) >= 1
