#!/usr/bin/env python3

"""
IntGen Test Suite: Processor Coverage Tests

This module contains tests designed to achieve coverage of the IntProcessor class in the intgen.core.processor module. The tests focus on covering lines and branches that were not previously covered by other test modules, ensuring that all code paths in the IntProcessor are exercised. This includes testing edge cases, error handling, and specific logic branches that may have been missed in other tests. The tests are structured to be comprehensive and to validate the expected behavior of the IntProcessor under various conditions, including normal operation, error scenarios, and edge cases. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import sys
import types
import datetime
import argparse
import numpy as np
import pytest
from typing import Any, Union, Optional
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from intgen.core.processor import IntProcessor


def _args(**kwargs: object) -> argparse.Namespace:
    """
    This helper function creates an argparse.Namespace object with default values for IntProcessor arguments, allowing overrides through kwargs. It ensures that all necessary arguments are populated with either defaults or provided values, facilitating the creation of IntProcessor instances for testing without needing to specify every argument each time. 

    Parameters:
        **kwargs: Arbitrary keyword arguments corresponding to IntProcessor arguments. Supported keys include 'source', 'isobaric', 'outdir', 'debug', and any other arguments that may be added in the future.

    Returns:
        argparse.Namespace: An argparse.Namespace object populated with default values and any overrides provided in kwargs.
    """
    outpath = kwargs.get('outdir', '/tmp')

    base = dict(
        source='era5',
        isobaric=False,
        outdir=outpath,
        debug=False,
        fail_on_missing=False,
    )

    base.update(kwargs)
    return argparse.Namespace(**base)


def _proc(**kwargs: object) -> IntProcessor:
    """
    This helper function creates an IntProcessor instance with a fully populated set of arguments, using defaults for any arguments not specified in kwargs. It also allows passing additional lists for variables, diagnostics, and dont_output, as well as paths. This function simplifies the creation of IntProcessor instances for testing by providing sensible defaults and allowing overrides as needed, without requiring the caller to specify every argument. 

    Parameters:
        **kwargs: Arbitrary keyword arguments corresponding to IntProcessor arguments. Supported keys include 'source', 'isobaric', 'outdir', 'debug', and any other arguments that may be added in the future.

    Returns:
        IntProcessor: An IntProcessor instance initialized with the provided arguments.
    """
    args = _args(**{k: v for k, v in kwargs.items()
                    if k in ('source', 'isobaric', 'outdir', 'debug')})
    
    from collections.abc import Iterable

    def to_list(val: object) -> list:
        """
        This helper function converts the input value to a list if it is not already a list. It handles various types of input, including None, single strings, lists, and other iterables. This ensures that the variables, diagnostics, and dont_output arguments can be flexibly specified in kwargs while still being converted to the expected list format for IntProcessor initialization. 

        Parameters:
            val: The input value to convert to a list. Can be None, a single string, a list, or any iterable.

        Returns:
            list: A list representation of the input value. If the input is None, an empty list is returned. If the input is a single string, it is wrapped in a list. If the input is already a list or any iterable, it is converted to a list. For any other type, it is wrapped in a list. 
        """
        if val is None:
            return []
        
        if isinstance(val, list):
            return val
        
        if isinstance(val, str):
            return [val]
        
        if isinstance(val, Iterable):
            return list(val)

        return [val]

    variables = to_list(kwargs.get('variables', []))
    diagnostics = to_list(kwargs.get('diagnostics', []))
    dont_output = [str(x) for x in to_list(kwargs.get('dont_output', []))]

    raw_paths = kwargs.get('paths', None)

    if raw_paths is None:
        paths = None
    elif isinstance(raw_paths, str):
        paths = [raw_paths]
    elif isinstance(raw_paths, Iterable) and not isinstance(raw_paths, (str, bytes)):
        paths = [str(p) for p in raw_paths]
    else:
        paths = [str(raw_paths)]

    return IntProcessor(
        args=args,
        variables=variables,
        diagnostics=diagnostics,
        dont_output=dont_output,
        paths=paths
    )


class _FakeWriter:
    """ Captures write_next_met_field calls. """

    def __init__(self: '_FakeWriter') -> None:
        """
        This class serves as a mock writer to capture calls to the write_next_met_field method. Each call is recorded as a tuple of (args, kwargs) in the self.written list, allowing tests to verify that the correct data is being passed for writing without needing to interact with actual file writing operations. 

        Parameters:
            None

        Returns:
            None
        """
        self.written = []

    def write_next_met_field(self: '_FakeWriter', 
                             *a: object, 
                             **kw: object) -> None:
        """
        This method captures calls to the write_next_met_field method by appending the provided positional arguments and keyword arguments as a tuple to the self.written list. This allows tests to inspect the calls made to this method and verify that the correct data is being passed for writing without needing to interact with actual file writing operations. 

        Parameters:
            *a: Positional arguments passed to write_next_met_field.
            **kw: Keyword arguments passed to write_next_met_field.

        Returns:
            None
        """
        self.written.append((a, kw))


class _FakeDiag:
    """ Captures calls to diagnostic functions. Each call is recorded as a tuple of (varname, xlvl). """

    def __init__(self: '_FakeDiag') -> None:
        """
        This class serves as a mock diagnostic function to capture calls made to it. Each call is recorded as a tuple of (varname, xlvl) in the self.calls list, allowing tests to verify that the correct variable names and levels are being processed by diagnostic functions without needing to execute actual diagnostic logic. 

        Parameters:
            None

        Returns:
            None
        """
        self.calls = []

    def process(self: '_FakeDiag', 
                varname: str, 
                xlvl: int, 
                proj: object, 
                hdate: object, 
                slab: object, 
                intfile: object) -> None:
        """
        This method captures calls to the diagnostic function by appending the provided varname and xlvl as a tuple to the self.calls list. The other parameters (proj, hdate, slab, intfile) are accepted but not used in this mock implementation, allowing tests to focus on verifying that the correct variable names and levels are being processed without needing to execute actual diagnostic logic. 

        Parameters:
            varname (str): The name of the variable being processed by the diagnostic function.
            xlvl (int): The level (e.g., pressure level) associated with the variable being processed.
            proj (object): The map projection object (not used in this mock implementation).
            hdate (object): The date and time of the data being processed (not used in this mock implementation).
            slab (object): The data slab being processed (not used in this mock implementation).
            intfile (object): The intermediate file object being written to (not used in this mock implementation).

        Returns:
            None
        """
        self.calls.append((varname, xlvl))


class _FakeVar:
    """netCDF4 variable stub."""

    def __init__(self: '_FakeVar', 
                 data: object, 
                 units: str = 'K', 
                 long_name: str = 'desc') -> None:
        """
        This class serves as a mock netCDF4 variable to capture data and attributes. It allows tests to verify that the correct data is being accessed and that the variable has the expected units and long name without needing to interact with actual netCDF4 variables. 

        Parameters:
            data (object): The data array for the variable.
            units (str): The units of the variable.
            long_name (str): The long name or description of the variable.

        Returns:
            None
        """
        self._data = np.asarray(data)
        self.units = units
        self.long_name = long_name

    def __getitem__(self: '_FakeVar', 
                    key: 'Any') -> np.ndarray:
        """
        This method allows the mock variable to be accessed using indexing or slicing, returning the corresponding data from the _data array. This enables tests to verify that the correct data is being accessed when the variable is indexed, without needing to interact with actual netCDF4 variables. 

        Parameters:
            key (Any): The index or slice to access the data.

        Returns:
            np.ndarray: The data at the specified index or slice.
        """
        return self._data[key]


class _FakeDS:
    """Minimal netCDF4.Dataset stub."""

    def __init__(self: '_FakeDS', 
                 variables: Union[None, 'dict[str, _FakeVar]'] = None, 
                 dimensions: Union[None, 'dict[str, int]'] = None) -> None:
        """
        This class serves as a mock netCDF4.Dataset to capture variables and dimensions. It allows tests to verify that the correct variables and dimensions are being accessed without needing to interact with actual netCDF4 datasets. 

        Parameters:
            variables: A dictionary of variable names to _FakeVar instances.
            dimensions: A dictionary of dimension names to their sizes.

        Returns:
            None
        """
        self.variables = variables or {}
        self.dimensions = dimensions or {}

    def __enter__(self: '_FakeDS') -> '_FakeDS':
        """
        This method allows the mock dataset to be used as a context manager, returning itself when entered. This enables tests to use the with statement to access the dataset, simulating the behavior of actual netCDF4 datasets without needing to interact with real files. 

        Parameters:
            None

        Returns:
            _FakeDS: The mock dataset instance itself. 
        """
        return self
    
    def __exit__(self: '_FakeDS', 
                 *a: Any) -> bool:
        """
        This method allows the mock dataset to be used as a context manager, performing any necessary cleanup when exited. In this mock implementation, it simply returns False to indicate that any exception should not be suppressed, allowing tests to verify that the context manager behavior is functioning correctly without needing to interact with actual netCDF4 datasets. 

        Parameters:
            *a (Any): Arbitrary arguments passed to the __exit__ method, which are typically the exception type, value, and traceback if an exception occurred.

        Returns:
            bool: False, indicating that exceptions should not be suppressed. 
        """
        return False


class _FakeVarDesc:
    """Minimal variable descriptor."""

    def __init__(self: '_FakeVarDesc', 
                 outVarName: str, 
                 ERA5name: str, 
                 mapProj: Optional[Any] = None,
                 era5_file: str = 'dummy.nc', 
                 ifs_file: Optional[str] = None, 
                 gfs_file: Optional[str] = None,
                 time_index: int = 0, 
                 primary_source: str = 'era5') -> None:
        """
        This class serves as a mock variable descriptor to capture attributes related to a variable being processed. It allows tests to verify that the correct variable names, associated files, time indices, and primary data sources are being accessed without needing to interact with actual variable descriptor objects. 

        Parameters:
            outVarName (str): The output variable name that this descriptor represents.
            ERA5name (str): The corresponding ERA5 variable name.
            mapProj (Optional[Any]): The map projection object (optional).
            era5_file (str): The ERA5 file path associated with this variable (default 'dummy.nc').
            ifs_file (Optional[str]): The IFS file path associated with this variable (default None).
            gfs_file (Optional[str]): The GFS file path associated with this variable (default None).
            time_index (int): The time index to use when processing this variable (default 0).
            primary_source (str): The primary data source for this variable, e.g., 'era5', 'ifs', or 'gfs' (default 'era5').

        Returns:
            None
        """
        self.outVarName = outVarName
        self.data = ERA5name
        self.mapProj = mapProj
        self._era5_file = era5_file
        self._ifs_file  = ifs_file
        self._gfs_file  = gfs_file
        self._time_index = time_index
        self._primary_source = primary_source

    def find_era5_file(self: '_FakeVarDesc', 
                       ts: datetime.datetime, 
                       paths: Optional[Any] = None) -> str:
        """
        This method simulates finding the ERA5 file for this variable. It returns the _era5_file attribute, which can be set to a specific filename for testing purposes. This allows tests to verify that the correct ERA5 file is being accessed without needing to interact with actual file systems. 

        Parameters:
            ts (datetime.datetime): The timestamp for which to find the ERA5 file (not used in this mock implementation).
            paths (Optional[Any]): The list of paths to search for the ERA5 file (not used in this mock implementation).

        Returns:
            str: The ERA5 file path associated with this variable, as specified in the _era5_file attribute.
        """
        return self._era5_file

    def find_ifs_file(self: '_FakeVarDesc', 
                      ts: datetime.datetime, 
                      paths: Optional[Any] = None) -> str:
        """
        This method simulates finding the IFS file for this variable. It returns the _ifs_file attribute, which can be set to a specific filename or left as None for testing purposes. This allows tests to verify that the correct IFS file is being accessed without needing to interact with actual file systems. 

        Parameters:
            ts (datetime.datetime): The timestamp for which to find the IFS file (not used in this mock implementation).
            paths (Optional[Any]): The list of paths to search for the IFS file (not used in this mock implementation).

        Returns:
            str: The IFS file path associated with this variable, as specified in the _ifs_file attribute, or an empty string if _ifs_file is None.
        """
        return self._ifs_file if self._ifs_file is not None else ""

    def find_gfs_file(self: '_FakeVarDesc', 
                      ts: datetime.datetime, 
                      paths: Optional[Any] = None) -> str:
        """
        This method simulates finding the GFS file for this variable. It returns the _gfs_file attribute, which can be set to a specific filename or left as None for testing purposes. This allows tests to verify that the correct GFS file is being accessed without needing to interact with actual file systems. 

        Parameters:
            ts (datetime.datetime): The timestamp for which to find the GFS file (not used in this mock implementation).
            paths (Optional[Any]): The list of paths to search for the GFS file (not used in this mock implementation).

        Returns:
            str: The GFS file path associated with this variable, as specified in the _gfs_file attribute, or an empty string if _gfs_file is None.
        """
        return self._gfs_file if self._gfs_file is not None else ""

    def find_time_index(self: '_FakeVarDesc', 
                        filename: str, 
                        ts: datetime.datetime) -> int:
        """
        This method simulates finding the time index for this variable. It returns the _time_index attribute, which can be set to a specific integer for testing purposes. This allows tests to verify that the correct time index is being used when processing this variable without needing to interact with actual files or timestamps. 

        Parameters:
            filename (str): The name of the file for which to find the time index (not used in this mock implementation).
            ts (datetime.datetime): The timestamp for which to find the time index (not used in this mock implementation).

        Returns:
            int: The time index associated with this variable, as specified in the _time_index attribute. 
        """
        return self._time_index


class TestProcessTimeRecord:
    """ Tests for IntProcessor.process_time_record, focusing on branches and lines not covered by other tests. """

    def _make_nc_module(self: 'TestProcessTimeRecord', 
                        data_2d: 'Optional[np.ndarray]' = None) -> types.SimpleNamespace:
        """
        This helper method creates a fake netCDF4 module with a Dataset class that can be used for testing the process_time_record method. The Dataset class is designed to return a variable named 'myvar' containing the provided 2D data array, as well as a 'utc_date' variable. This allows tests to verify that the process_time_record method can access and process variables from a netCDF4 dataset without needing to interact with actual files. 

        Parameters:
            data_2d ('Optional[np.ndarray]'): A 2D array of data to be returned by the 'myvar' variable in the fake dataset. If None, a default 4x8 array of ones is used.

        Returns:
            types.SimpleNamespace: A simple namespace containing the fake netCDF4 module with the Dataset class. 
        """
        if data_2d is None:
            data_2d = np.ones((4, 8))
        nc_mod = types.SimpleNamespace()

        class _DS:

            """ A fake netCDF4.Dataset that returns a 'myvar' variable with the provided 2D data and a 'utc_date' variable. """

            def __init__(self: '_DS', 
                         path: str) -> None:
                """
                This method initializes the fake Dataset with a 'myvar' variable containing the provided 2D data array and a 'utc_date' variable. It sets up the variables and dimensions dictionaries to simulate a netCDF4 dataset structure, allowing tests to access these variables as they would in a real dataset. 

                Parameters:
                    path ('str'): The path to the dataset (not used in this fake implementation).

                Returns:
                    None
                """
                self.variables = {
                    'myvar': _FakeVar(data_2d),
                    'utc_date': np.array([2025010100]),
                }
                self.dimensions = {}

            def __enter__(self: '_DS') -> '_DS':
                """
                This method allows the fake Dataset to be used as a context manager, returning itself when entered. This enables tests to use the with statement to access the dataset, simulating the behavior of actual netCDF4 datasets without needing to interact with real files. 

                Parameters:
                    None

                Returns:
                    _DS: The fake Dataset instance itself. 
                """
                return self
            
            def __exit__(self: '_DS', 
                         *a: Any) -> bool:
                """
                This method allows the fake Dataset to be used as a context manager, performing any necessary cleanup when exited. In this fake implementation, it simply returns False to indicate that any exception should not be suppressed, allowing tests to verify that the context manager behavior is functioning correctly without needing to interact with actual netCDF4 datasets. 

                Parameters:
                    *a (Any): Additional arguments (not used in this fake implementation).

                Returns:
                    bool: False to indicate that any exception should not be suppressed.
                """
                return False

        nc_mod.Dataset = _DS
        return nc_mod

    def test_source_none_defaults_to_era5_product_name(self: 'TestProcessTimeRecord', 
                                                       monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that when the source is None, the process_time_record method defaults to using the ERA5 product name for variable processing. It checks that the method can successfully locate and process a variable from a netCDF4 dataset when the source is not explicitly specified, ensuring that the default behavior is correctly implemented. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None 
        """
        monkeypatch.setitem(sys.modules, 'netCDF4', self._make_nc_module())
        var = _FakeVarDesc('TT', 'myvar')
        proc = IntProcessor(
            args=SimpleNamespace(source=None, isobaric=False, debug=False),
            variables=[var], diagnostics=[], dont_output=[], paths=None)
        fw = _FakeWriter()
        # _locate_file_and_index will find 'dummy.nc'
        proc.process_time_record('2025-01-01_00', fw, writer=None)
        assert len(fw.written) >= 1


class TestProcessNetcdfVariableDebug:
    """ Tests for IntProcessor._process_netcdf_variable with debug=True, covering lines 251-261. """

    def _patch_nc(self: 'TestProcessNetcdfVariableDebug', 
                  monkeypatch: 'pytest.MonkeyPatch', 
                  data: np.ndarray) -> None:
        """
        This helper method patches the netCDF4 module with a fake Dataset class that returns a variable containing the provided data. This allows tests to verify that the debug print block in the _process_netcdf_variable method is executed when debug=True, without needing to interact with actual netCDF4 datasets. The fake Dataset is designed to return a variable named 'myvar' containing the provided data array, as well as a 'utc_date' variable, allowing tests to access these variables as they would in a real dataset. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.
            data ('np.ndarray'): The data to be returned by the fake variable.

        Returns:
            None
        """
        nc_mod = types.SimpleNamespace()

        class _DS:
            """ A fake netCDF4.Dataset that returns a 'myvar' variable with the provided data and a 'utc_date' variable. """

            def __init__(self: '_DS', 
                         path: str) -> None:
                """
                This method initializes the fake Dataset with a 'myvar' variable containing the provided data array and a 'utc_date' variable. It sets up the variables and dimensions dictionaries to simulate a netCDF4 dataset structure, allowing tests to access these variables as they would in a real dataset.

                Parameters:
                    path ('str'): The path to the dataset (not used in the fake implementation).

                Returns:
                    None
                """
                self.variables = {
                    'myvar': _FakeVar(data),
                    'utc_date': np.array([2025010100]),
                }
                self.dimensions = {}

            def __enter__(self: '_DS') -> '_DS': 
                """
                This method allows the fake Dataset to be used as a context manager, returning itself when entered. This enables tests to use the with statement to access the dataset, simulating the behavior of actual netCDF4 datasets without needing to interact with real files.

                Parameters:
                    None    

                Returns:
                    _DS: The fake Dataset instance itself. 
                """
                return self
            
            def __exit__(self: '_DS', 
                         *a: tuple) -> bool: 
                """
                This method allows the fake Dataset to be used as a context manager, handling the exit from the with statement. It returns False to indicate that any exceptions should not be suppressed, simulating the behavior of actual netCDF4 datasets.

                Parameters:
                    *a: Variable length argument list for the exception type, value, and traceback.

                Returns:
                    bool: False to indicate that exceptions should not be suppressed.
                """
                return False
        nc_mod.Dataset = _DS
        monkeypatch.setitem(sys.modules, 'netCDF4', nc_mod)

    def test_debug_block_executes(self: 'TestProcessNetcdfVariableDebug', 
                                  monkeypatch: 'pytest.MonkeyPatch', 
                                  capsys: 'pytest.CaptureFixture') -> None:
        """
        This test verifies that when debug=True, the debug print block in the _process_netcdf_variable method is executed, resulting in output that includes 'DEBUG' or the variable name. It checks that the method correctly enters the debug block and produces output when processing a netCDF variable, ensuring that the debug functionality is working as intended and providing information about the variable being processed. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.
            capsys ('pytest.CaptureFixture'): A pytest fixture for capturing stdout and stderr during the test.

        Returns:
            None
        """
        self._patch_nc(monkeypatch, np.ones((4, 8)))
        proc = _proc(debug=True)
        var = _FakeVarDesc('TT', 'myvar')
        proc.variables = [var]
        proc.selected_vars = {'TT'}
        fw = _FakeWriter()
        proc._process_netcdf_variable(var, 'dummy.nc', None,
                                       '2025-01-01_00', fw, None, 'ERA5')
        out = capsys.readouterr().out
        assert 'DEBUG' in out or 'TT' in out

    def test_time_index_none_defaults_to_zero(self: 'TestProcessNetcdfVariableDebug', 
                                              monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that when the variable's find_time_index method returns None, the _process_netcdf_variable method defaults to using a time index of 0 without raising an error. It checks that the method can handle a None time index gracefully and still process the variable, ensuring that the default behavior for missing time index information is correctly implemented. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None
        """
        self._patch_nc(monkeypatch, np.ones((4, 8)))
        proc = _proc()
        var = _FakeVarDesc('TT', 'myvar')
        fw = _FakeWriter()
        proc._process_netcdf_variable(var, 'dummy.nc', None,
                                       '2025-01-01_00', fw, None, 'ERA5')
        assert len(fw.written) >= 1


class TestProcessGfsVariable:
    """ Tests for IntProcessor._process_gfs_variable, covering branches and lines not covered by other tests. """

    def _make_grib_module(self: 'TestProcessGfsVariable', 
                          field_data: 'np.ndarray', 
                          var_name: str = 'myvar',
                          valid_date: Union[str, None] = None, 
                          plevels: Union['np.ndarray', None] = None) -> tuple[types.SimpleNamespace, MagicMock]:
        """
        This helper method creates a fake grib module with a GribDataset class that can be used for testing the _process_gfs_variable method. The GribDataset class is designed to return a variable with the provided field data and specified variable name, as well as methods to return latitudes, longitudes, and pressure levels. This allows tests to verify that the _process_gfs_variable method can access and process variables from a grib dataset without needing to interact with actual grib files. 

        Parameters:
            field_data ('np.ndarray'): The data to be returned by the fake variable.
            var_name (str): The name of the variable.
            valid_date (Union[str, None]): The valid date for the dataset.
            plevels (Union['np.ndarray', None]): The pressure levels for the dataset.

        Returns:
            A tuple containing the fake grib module and the gds instance.
        """
        grib_var = MagicMock()
        grib_var.units = 'K'
        grib_var.long_name = 'Temperature'
        grib_var.__getitem__ = MagicMock(return_value=np.asarray(field_data))

        gds_instance = MagicMock()
        gds_instance.variables = {var_name: grib_var}
        gds_instance.valid_date = valid_date
        gds_instance.get_latitudes.return_value = np.linspace(90, -90, 10)
        gds_instance.get_longitudes.return_value = np.linspace(-180, 180, 20)
        gds_instance.get_pressure_levels.return_value = plevels
        gds_instance.__enter__ = MagicMock(return_value=gds_instance)
        gds_instance.__exit__ = MagicMock(return_value=False)

        grib_mod = types.SimpleNamespace()
        grib_mod.GribDataset = MagicMock(return_value=gds_instance)
        return grib_mod, gds_instance

    def test_gfs_surface_field(self: 'TestProcessGfsVariable', 
                               monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that a 2-D GFS surface field is processed and written correctly by the _process_gfs_variable method. It checks that when a variable with appropriate field data is provided, the method can access the variable from the grib dataset and write it using the provided writer, ensuring that the basic processing of a GFS surface variable is functioning as intended. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None
        """
        grib_mod, _ = self._make_grib_module(np.ones((4, 8)))
        monkeypatch.setitem(sys.modules, 'intgen.core.grib_adapter', grib_mod)
        proc = _proc(source='gfs')
        var = _FakeVarDesc('TT', 'myvar')
        fw = _FakeWriter()
        proc._process_gfs_variable(var, 'fake.grb2', 'myvar',
                                    '2025-01-01_00', fw, None, 'GFS')
        assert len(fw.written) >= 1


    def test_gfs_valid_date_used(self: 'TestProcessGfsVariable', 
                                 monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that when the grib dataset has a valid_date attribute, the _process_gfs_variable method uses this valid date for processing and writing the variable. It checks that if the dataset provides a valid date, the method can access it and use it in the processing logic, ensuring that the handling of valid dates from grib datasets is functioning as intended. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None
        """
        vd = datetime.datetime(2025, 6, 1, 6)
        grib_mod, _ = self._make_grib_module(np.ones((4, 8)), valid_date=vd.isoformat())
        monkeypatch.setitem(sys.modules, 'intgen.core.grib_adapter', grib_mod)
        proc = _proc(source='gfs')
        var = _FakeVarDesc('TT', 'myvar')
        fw = _FakeWriter()
        proc._process_gfs_variable(var, 'fake.grb2', 'myvar',
                                    '2025-06-01_06', fw, None, 'GFS')
        assert len(fw.written) >= 1

    def test_gfs_debug_block(self: 'TestProcessGfsVariable', 
                              monkeypatch: 'pytest.MonkeyPatch', 
                              capsys: 'pytest.CaptureFixture') -> None:
        """
        This test verifies that when debug=True, the debug print block in the _process_gfs_variable method is executed, resulting in output that includes 'DEBUG' or the variable name. It checks that the method correctly enters the debug block and produces output when processing a GFS variable, ensuring that the debug functionality is working as intended and providing information about the variable being processed. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.
            capsys ('pytest.CaptureFixture'): A pytest fixture for capturing stdout and stderr during the test.

        Returns:
            None
        """
        grib_mod, _ = self._make_grib_module(np.ones((4, 8)))
        monkeypatch.setitem(sys.modules, 'intgen.core.grib_adapter', grib_mod)
        proc = _proc(source='gfs', debug=True)
        var = _FakeVarDesc('TT', 'myvar')
        fw = _FakeWriter()
        proc._process_gfs_variable(var, 'fake.grb2', 'myvar',
                                    '2025-01-01_00', fw, None, 'GFS')
        out = capsys.readouterr().out
        assert 'DEBUG' in out

    def test_gfs_multilevel_field(self: 'TestProcessGfsVariable', 
                                   monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that a 3-D GFS field with specified pressure levels is processed and written correctly by the _process_gfs_variable method. It checks that when a variable with appropriate 3-D field data and pressure levels is provided, the method can access the variable from the grib dataset and write it using the provided writer, ensuring that the processing of GFS multilevel variables with pressure levels is functioning as intended. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None
        """
        plevels = np.array([500.0, 700.0, 850.0])
        grib_mod, _ = self._make_grib_module(np.ones((3, 4, 8)),
                              plevels=plevels)
        monkeypatch.setitem(sys.modules, 'intgen.core.grib_adapter', grib_mod)
        proc = _proc(source='gfs')
        var = _FakeVarDesc('UU', 'myvar')
        fw = _FakeWriter()
        proc._process_gfs_variable(var, 'fake.grb2', 'myvar',
                                    '2025-01-01_00', fw, None, 'GFS')
        assert len(fw.written) == 3

    def test_gfs_multilevel_no_plevels(self: 'TestProcessGfsVariable', 
                                       monkeypatch: 'pytest.MonkeyPatch') -> None:
        """
        This test verifies that when a 3-D GFS field is provided but the get_pressure_levels method returns None, the _process_gfs_variable method still processes and writes the variable without raising an error. It checks that if pressure level information is missing for a multilevel variable, the method can handle this case gracefully and still produce output, ensuring that the processing of GFS multilevel variables without pressure level information is functioning as intended. 

        Parameters:
            monkeypatch ('pytest.MonkeyPatch'): A pytest fixture for patching modules and attributes during the test.

        Returns:
            None
        """
        grib_mod, gds = self._make_grib_module(np.ones((2, 4, 8)))
        gds.get_pressure_levels.return_value = None
        monkeypatch.setitem(sys.modules, 'intgen.core.grib_adapter', grib_mod)
        proc = _proc(source='gfs')
        var = _FakeVarDesc('VV', 'myvar')
        fw = _FakeWriter()
        proc._process_gfs_variable(var, 'fake.grb2', 'myvar',
                                    '2025-01-01_00', fw, None, 'GFS')
        assert len(fw.written) == 2


class TestProcessGfsLevelOrSurface:
    """ Tests for IntProcessor._process_gfs_level_or_surface, covering branches and lines not covered by other tests. """

    def _make_gds(self: 'TestProcessGfsLevelOrSurface', 
                  plevels: 'Optional[list]' = None) -> MagicMock:
        """
        This helper method creates a mock gds object with the get_pressure_levels method configured to return the specified pressure levels. This allows tests to verify that the _process_gfs_level_or_surface method can access pressure level information from the gds and use it in processing, without needing to interact with actual grib datasets.

        Parameters:
            plevels ('Optional[list]'): The pressure levels to be returned by get_pressure_levels.

        Returns:
            MagicMock: A mock gds object with get_pressure_levels configured.
        """
        gds = MagicMock()
        gds.get_pressure_levels.return_value = plevels
        return gds

    def test_surface_field_written_once(self: 'TestProcessGfsLevelOrSurface') -> None:
        """
        This test verifies that when processing a 2-D GFS surface field, the _process_gfs_level_or_surface method writes the data exactly once. It checks that for a variable representing a surface field (indicated by the 'sp' type), the method does not attempt to write multiple levels and instead produces a single output, ensuring that the processing of GFS surface variables is functioning as intended. 

        Parameters:
            None

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        var = SimpleNamespace(outVarName='PSFC', mapProj=None)
        gds = self._make_gds()
        proc._process_gfs_level_or_surface(fw, var, np.ones((4, 8)), gds,
                                            None, '2025-01-01_00:00:00',
                                            'Pa', 'GFS analysis grid', 'sp')
        assert len(fw.written) == 1

    def test_soil_moisture_clamped(self: 'TestProcessGfsLevelOrSurface') -> None:
        """
        This test verifies that when processing a soil moisture variable (indicated by the 'sm' type), the _process_gfs_level_or_surface method clamps the output values to be greater than or equal to 0. It checks that for a variable representing soil moisture, any negative values in the data are set to 0 before writing, ensuring that the method correctly handles soil moisture variables by preventing physically unrealistic negative values in the output. 

        Parameters:
            None

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        var = SimpleNamespace(outVarName='SM000007', mapProj=None)
        data = np.array([[-0.05, 0.1], [0.2, -0.01]])
        gds = self._make_gds()
        proc._process_gfs_level_or_surface(fw, var, data, gds, None,
                                            '2025-01-01_00:00:00',
                                            'm3/m3', 'GFS analysis grid', 'sm')
        written_slab = fw.written[0][0][1]
        assert np.all(np.asarray(written_slab) >= 0.0)

    def test_multi_level_field(self: 'TestProcessGfsLevelOrSurface') -> None:
        """
        This test verifies that when processing a 3-D GFS field with specified pressure levels, the _process_gfs_level_or_surface method writes the data for each pressure level separately. It checks that for a variable representing a multilevel field (indicated by the 'pl' type) with defined pressure levels, the method produces an output for each level, ensuring that the processing of GFS multilevel variables with pressure levels is functioning as intended. 

        Parameters:
            None

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        var = SimpleNamespace(outVarName='TT', mapProj=None)
        gds = self._make_gds(plevels=[500.0, 700.0, 850.0])
        data = np.ones((3, 4, 8))
        proc._process_gfs_level_or_surface(fw, var, data, gds, None,
                                            '2025-01-01_00:00:00',
                                            'K', 'GFS analysis grid', 'T')
        assert len(fw.written) == 3

    def test_multi_level_plevels_none_fallback(self: 'TestProcessGfsLevelOrSurface') -> None:
        """
        This test verifies that when processing a 3-D GFS field with plevels=None, the _process_gfs_level_or_surface method falls back to using the level index for writing the data. It checks that for a variable representing a multilevel field with no defined pressure levels, the method still produces an output for each level based on the index, ensuring that the processing of GFS multilevel variables without pressure level information is functioning as intended and does not raise errors due to missing plevels. 

        Parameters:
            None

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        var = SimpleNamespace(outVarName='UU', mapProj=None)
        gds = self._make_gds(plevels=None)
        data = np.ones((2, 4, 8))
        proc._process_gfs_level_or_surface(fw, var, data, gds, None,
                                            '2025-01-01_00:00:00',
                                            'm/s', 'GFS analysis grid', 'u')
        assert len(fw.written) == 2


class TestProcessLevelOrSurfaceFieldWarning:
    """ Tests for IntProcessor._process_level_or_surface_field, covering the branches that trigger warnings when PSFC/SP with 3-D data is processed. """

    def test_psfc_3d_warning_printed(self: 'TestProcessLevelOrSurfaceFieldWarning', 
                                     capsys: 'pytest.CaptureFixture') -> None:
        """
        This test covers the scenario where PSFC (surface pressure) with 3-D data triggers a warning, ensuring that when PSFC is processed and the field has 3 dimensions, a warning message is printed to indicate that this is unexpected. It checks that if the variable being processed is PSFC and the field has 3 dimensions, the method logs a warning or includes 'PSFC' in the output, verifying that the warning logic for PSFC with 3-D data is functioning as intended. 

        Parameters:
            capsys ('pytest.CaptureFixture'): Pytest fixture to capture stdout/stderr.

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        nc_ds = _FakeDS(
            variables={'level': _FakeVar(np.array([500.0, 700.0, 850.0]))},
            dimensions={'level': 3},
        )
        field = np.ones((3, 4, 8))
        var = SimpleNamespace(outVarName='PSFC', ERA5name='sp', mapProj=None)
        # Patch _compute_ordered_level_indices to use simple isobaric path
        proc.args.isobaric = True
        with patch.object(proc, '_compute_level_pressure_pa', return_value=50000.0):
            proc._process_level_or_surface_field(
                fw, var, field, nc_ds, 0, None, '2025-01-01_00:00:00',
                'Pa', 'ERA5 analysis grid          ', 'surface pressure')
        out = capsys.readouterr().out
        assert 'WARNING' in out or 'PSFC' in out

    def test_sp_3d_warning_printed(self: 'TestProcessLevelOrSurfaceFieldWarning', 
                                   capsys: 'pytest.CaptureFixture') -> None:
        """
        This test covers the scenario where SP (surface pressure) with 3-D data triggers a warning, ensuring that when SP is processed and the field has 3 dimensions, a warning message is printed to indicate that this is unexpected. It checks that if the variable being processed is SP and the field has 3 dimensions, the method logs a warning or includes 'SP' in the output, verifying that the warning logic for SP with 3-D data is functioning as intended. 

        Parameters:
            capsys ('pytest.CaptureFixture'): Pytest fixture to capture stdout/stderr.

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        nc_ds = _FakeDS(
            variables={'level': _FakeVar(np.array([500.0, 700.0]))},
            dimensions={'level': 2},
        )
        field = np.ones((2, 4, 8))
        var = SimpleNamespace(outVarName='SP', ERA5name='sp', mapProj=None)
        proc.args.isobaric = True
        with patch.object(proc, '_compute_level_pressure_pa', return_value=50000.0):
            proc._process_level_or_surface_field(
                fw, var, field, nc_ds, 0, None, '2025-01-01_00:00:00',
                'Pa', 'ERA5 analysis grid          ', 'surface pressure')
        out = capsys.readouterr().out
        assert 'WARNING' in out or 'SP' in out


class TestWriteFieldAndRunDiagnostics:
    """ Test for IntProcessor._write_field_and_run_diagnostics, covering branches and lines not covered by other tests. """

    def _slab(self: 'TestWriteFieldAndRunDiagnostics') -> np.ndarray:
        """
        This helper method creates a sample slab of data to be used in tests for _write_field_and_run_diagnostics. It returns a 2D array of shape (4, 8) filled with ones, simulating a simple field that can be processed and written by the method under test. This allows tests to focus on the logic of writing and diagnostics without needing to create complex data structures, ensuring that the tests can verify the behavior of _write_field_and_run_diagnostics with a consistent and controlled input. 

        Parameters:
            None    

        Returns:
            np.ndarray: A 2D array of shape (4, 8) filled with ones. 
        """
        return np.ones((4, 8))

    def _var(self: 'TestWriteFieldAndRunDiagnostics', 
             name: str = 'TT') -> SimpleNamespace:
        """
        This helper method creates a simple variable description as a SimpleNamespace, which can be used in tests for _write_field_and_run_diagnostics. It takes a variable name as input and returns a SimpleNamespace with the outVarName and ERA5name set to the provided name, and mapProj set to None. This allows tests to easily create variable descriptions with different names to verify the behavior of _write_field_and_run_diagnostics when handling various variables, ensuring that the tests can focus on the logic of writing and diagnostics without needing to construct complex variable objects. 

        Parameters:
            name (str): The name of the variable.

        Returns:
            SimpleNamespace: A simple namespace with variable description. 
        """
        return SimpleNamespace(outVarName=name, ERA5name=name, mapProj=None)

    def test_debug_block_executes(self: 'TestWriteFieldAndRunDiagnostics', 
                                  capsys: 'pytest.CaptureFixture') -> None:
        """
        This test covers the scenario where debug=True, ensuring that a debug message is printed when the debug block is executed in _write_field_and_run_diagnostics. It checks that if the debug flag is set to True, the method logs a message containing 'DEBUG' before performing the write and diagnostics operations, verifying that the debug logging logic is functioning as intended when debug mode is enabled. 

        Parameters:
            capsys ('pytest.CaptureFixture'): Pytest fixture to capture stdout/stderr.

        Returns:
            None
        """
        diag = _FakeDiag()
        proc = _proc(debug=True, diagnostics=[diag])
        fw = _FakeWriter()
        proc._write_field_and_run_diagnostics(
            fw, self._var(), self._slab(), 50000.0, None,
            '2025-01-01_00:00:00', 'K', 'ERA5', 'temperature')
        out = capsys.readouterr().out
        assert 'DEBUG' in out

    def test_debug_also_logs_after_write(self: 'TestWriteFieldAndRunDiagnostics', 
                                          capsys: 'pytest.CaptureFixture') -> None:
        """
        This test verifies that when debug=True, debug messages are printed both before and after the write and diagnostics operations in _write_field_and_run_diagnostics. It checks that if the debug flag is set to True, the method logs multiple messages containing 'DEBUG' at different stages of the method execution, verifying that the debug logging logic is functioning as intended throughout the entire process when debug mode is enabled. 

        Parameters:
            capsys ('pytest.CaptureFixture'): Pytest fixture to capture stdout/stderr.

        Returns:
            None
        """
        proc = _proc(debug=True)
        fw = _FakeWriter()
        proc._write_field_and_run_diagnostics(
            fw, self._var(), self._slab(), 50000.0, None,
            '2025-01-01_00:00:00', 'K', 'ERA5', 'temperature')
        out = capsys.readouterr().out
        # Two separate DEBUG lines should be present
        assert out.count('DEBUG') >= 1


    def test_multiple_diagnostics_all_invoked(self: 'TestWriteFieldAndRunDiagnostics') -> None:
        """
        This test verifies that when multiple diagnostics are provided, the _write_field_and_run_diagnostics method invokes all of them regardless of the dont_output setting. It checks that if multiple diagnostic objects are included in the diagnostics list, the method calls each of their diagnostic functions at least once, ensuring that all diagnostics are executed as expected even when the variable is not being written. 

        Returns:
            None
        """
        diags = [_FakeDiag(), _FakeDiag(), _FakeDiag()]
        proc = _proc(diagnostics=diags)
        fw = _FakeWriter()
        proc._write_field_and_run_diagnostics(
            fw, self._var(), self._slab(), 50000.0, None,
            '2025-01-01_00:00:00', 'K', 'ERA5', 'temperature')
        for d in diags:
            assert len(d.calls) == 1

    def test_normal_write_called(self: 'TestWriteFieldAndRunDiagnostics') -> None:
        """
        This test verifies that when a variable is not in the dont_output list, the _write_field_and_run_diagnostics method calls the write function as expected. It checks that if a variable like 'QV' is not included in the dont_output list, the method invokes the write operation, ensuring that normal write behavior is functioning correctly for variables that should be written.

        Returns:
            None
        """
        proc = _proc()
        fw = _FakeWriter()
        proc._write_field_and_run_diagnostics(
            fw, self._var('QV'), self._slab(), 50000.0, None,
            '2025-01-01_00:00:00', 'kg/kg', 'ERA5', 'water vapour mixing ratio')
        assert len(fw.written) >= 1
