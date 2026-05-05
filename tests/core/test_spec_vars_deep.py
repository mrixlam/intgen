#!/usr/bin/env python3

"""
IntGen Test Suite: Spec Vars Deep Coverage Tests

This module contains tests to achieve deep coverage of the VarDesc class and related variable classes (ERA5Variable, IFSVariable, GFSVariable) in the intgen.core.spec_vars module. The tests focus on specific branches and error handling paths that were not covered in the basic coverage tests. This includes testing the internal logic of template formatting, candidate path generation, locator usage, and datetime parsing. The tests utilize the pytest framework and include helper functions to create mock specifications for testing. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from intgen.core.spec_vars import VarDesc, ERA5Variable, IFSVariable


def _mock_era5_spec(base_dir: str = '/fake') -> MagicMock:
    """
    This function creates a mock specification object for ERA5 variables. The mock spec includes methods to locate files, format templates, and build variable descriptors. It is designed to provide the necessary attributes and return values for testing the VarDesc class and its related variable classes without relying on actual file system interactions or complex spec logic. The mock spec can be customized by changing the return values of the methods or the structure of the variable descriptors as needed for specific test cases. 

    Parameters:
        base_dir (str): The base directory to use for file paths in the mock spec. Default is '/fake'.

    Returns:
        MagicMock: A mock specification object with the necessary methods and attributes for testing.
    """
    spec = MagicMock()
    spec.locate_era5_file = MagicMock(return_value=None)
    spec.locate_ifs_file = MagicMock(return_value=None)
    spec.locate_gfs_file = MagicMock(return_value=None)
    spec.format_template = MagicMock(return_value='era5.oper.an.sfc.sp.20250615T00.nc')

    spec.build_intvar_descriptors = MagicMock(return_value=[
        {'outVarName': 'TT', 'ERA5name': 't', 'template': 'era5.{}.nc', 'group': 'isobaric',
         'ERA5file': '20250615/00z/era5.t.nc'},
        {'outVarName': 'PSFC', 'ERA5name': 'sp', 'template': 'era5.sfc.{}.nc', 'group': 'common',
         'ERA5file': '20250615/00z/era5.sp.nc'},
    ])

    spec.default_intvar_templates = {
        'isobaric': [('TT', 't:isobaricInhPa', 'era5.oper.an.pl.{}.{}.nc')],
        'modlevel': [('TT', 't:hybrid', 'era5.oper.an.ml.{}.{}.nc')],
        'common':   [('PSFC', 'sp:surface', 'era5.oper.an.sfc.{}.nc')],
    }

    return spec


DT = datetime.datetime(2025, 6, 15, 0)


def test_locate_input_file_fail_on_missing_raises() -> None:
    """
    This test verifies the behavior of the _locate_input_file method in VarDesc when fail_on_missing is True and no file is found. According to the implementation, this should raise a FileNotFoundError when the method fails to locate any file for the given input. The test checks that a FileNotFoundError is raised when both the era5 and ifs locators return None, ensuring that the method correctly raises an exception in cases where it is configured to fail on missing files. 

    Parameters:
        None

    Returns:
        None
    """
    spec = _mock_era5_spec()
    spec.locate_era5_file.return_value = None
    spec.locate_ifs_file.return_value = None
    var = VarDesc('TT', 't', 'era5.sfc.{}.nc', spec, fail_on_missing=True)
    with pytest.raises(FileNotFoundError):
        var.find_era5_file('2025061500')


def test_locate_input_file_no_fail_returns_none() -> None:
    """
    This test verifies the behavior of the _locate_input_file method in VarDesc when fail_on_missing is False and no file is found. According to the implementation, this should return None when the method fails to locate any file for the given input, instead of raising an exception. The test checks that the result is None when both the era5 and ifs locators return None, ensuring that the method correctly returns None in cases where it is configured not to fail on missing files. 

    Parameters:
        None

    Returns:
        None
    """
    spec = _mock_era5_spec()
    spec.locate_era5_file.return_value = None
    spec.locate_ifs_file.return_value = None
    var = VarDesc('TT', 't', 'era5.sfc.{}.nc', spec, fail_on_missing=False)
    result = var.find_era5_file('2025061500')
    assert result is None


def test_find_era5_file_delegates(tmp_path: Path) -> None:
    """
    This test verifies the behavior of the find_era5_file method in VarDesc. According to the implementation, find_era5_file should call _locate_input_file with primary='era5'. The test creates a temporary file to simulate an existing ERA5 file and patches the _first_existing_path method to return the path of this temporary file when called. It then checks that find_era5_file returns the expected path, ensuring that the method correctly delegates to _locate_input_file and ultimately returns the path of the existing file when it is found. 

    Parameters:
        tmp_path: Temporary path fixture provided by pytest.

    Returns:
        None
    """
    f = tmp_path / 'era5.t.nc'
    f.write_text('data')
    spec = _mock_era5_spec()
    var = VarDesc('TT', 't', 'era5.{}.nc', spec)
    with patch.object(var, '_first_existing_path', return_value=str(f)):
        result = var.find_era5_file('2025061500')
    assert result == str(f)


def test_find_ifs_file_delegates(tmp_path: Path) -> None:
    """
    This test verifies the behavior of the find_ifs_file method in VarDesc. According to the implementation, find_ifs_file should call _locate_input_file with primary='ifs'. The test creates a temporary file to simulate an existing IFS file and patches the _first_existing_path method to return the path of this temporary file when called. It then checks that find_ifs_file returns the expected path, ensuring that the method correctly delegates to _locate_input_file and ultimately returns the path of the existing file when it is found. 

    Parameters:
        tmp_path: Temporary path fixture provided by pytest.

    Returns:
        None
    """
    f = tmp_path / 'ec.t.nc'
    f.write_text('data')
    spec = _mock_era5_spec()
    var = VarDesc('TT', 't', 'ec.{}.nc', spec, primary_source='ifs')
    with patch.object(var, '_first_existing_path', return_value=str(f)):
        result = var.find_ifs_file('2025061500')
    assert result == str(f)


def test_era5_variable_find_era5_file_no_file() -> None:
    """
    This test verifies the behavior of the find_era5_file method in ERA5Variable. According to the implementation, the method should return None when the file is not found. The test checks that the result is None when the era5 locator returns None, ensuring that the method correctly returns None when no ERA5 file can be located for the given input. 

    Parameters:
        None

    Returns:
        None
    """
    spec = _mock_era5_spec()
    spec.locate_era5_file.return_value = None
    var = ERA5Variable('TT', 't', 'era5.{}.nc', spec)
    result = var.find_era5_file('2025061500')
    assert result is None


def test_ifs_variable_find_ifs_file_no_file() -> None:
    """
    This test verifies the behavior of the find_ifs_file method in IFSVariable. According to the implementation, the method should return None when the file is not found. The test checks that the result is None when the ifs locator returns None, ensuring that the method correctly returns None when no IFS file can be located for the given input. 

    Parameters:
        None

    Returns:
        None
    """
    spec = _mock_era5_spec()
    spec.locate_ifs_file.return_value = None
    var = IFSVariable('TT', 't', 'ec.{}.nc', spec)
    result = var.find_ifs_file('2025061500')
    assert result is None
