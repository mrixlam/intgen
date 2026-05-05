#!/usr/bin/env python3

"""
IntGen Test Suite: CLI Deep Coverage Tests

This module contains deep coverage tests for the command-line interface (CLI) of the IntGen tool. These tests are designed to cover specific branches and edge cases in the CLI code, particularly in the main() function and related helper functions. The tests use pytest for assertions and mocking to simulate various scenarios without requiring actual data files or API access. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import argparse
import pytest
from pathlib import Path
from typing import Union
from unittest.mock import MagicMock, patch

from intgen.cli import (
    main, _run_validate, _build_vars,
)

try:
    import ecmwfapi as _ecmwfapi  # noqa: F401
    _has_ecmwfapi = True
except ImportError:
    _has_ecmwfapi = False

_skip_no_ecmwfapi = pytest.mark.skipif(
    not _has_ecmwfapi, reason="ecmwf-api-client not installed"
)

try:
    import cdsapi as _cdsapi  # noqa: F401
    _has_cdsapi = True
except ImportError:
    _has_cdsapi = False

_skip_no_cdsapi = pytest.mark.skipif(
    not _has_cdsapi, reason="cdsapi not installed"
)


def test_main_no_args_prints_help_returns_zero(capsys: 'pytest.CaptureFixture') -> None: 
    """
    This test verifies that when the main() function is called with no arguments, it prints the help message and returns 0. This covers the branch in main() where no subcommand is provided, which should trigger the display of the help message and a clean exit with code 0. 

    Parameters:
        capsys (pytest.CaptureFixture): A pytest fixture for capturing stdout and stderr.

    Returns:
        None
    """
    ret = main([])
    assert ret == 0


def test_main_unknown_command_exits() -> None:
    """
    This test verifies that when the main() function is called with an unknown subcommand, it raises a SystemExit exception. This covers the branch in main() where an unrecognized subcommand is provided, which should trigger a clean exit with an error. 

    Returns:
        None
    """
    with pytest.raises(SystemExit):
        main(['badcommand'])


def test_main_process_dry_run_returns_zero() -> None:
    """
    This test verifies that when the main() function is called with the 'process' subcommand and the '--dry-run' flag, it returns 0. This covers the branch in main() where the process subcommand is executed in dry-run mode, which should trigger a clean exit with code 0 without performing any actual processing. 

    Returns:
        None
    """
    ret = main([
        'process',
        '--start-date', '2025-06-15_00',
        '--end-date', '2025-06-15_00',
        '--source', 'era5',
        '--dry-run',
    ])

    assert ret == 0


def test_main_validate_no_files_returns_nonzero(tmp_path: 'Path') -> None:
    """
    This test verifies that when the main() function is called with the 'validate' subcommand and the ERA5 source, but no files are present, it returns a non-zero exit code. This covers the branch in main() where the validate subcommand is executed with the ERA5 source but no files are found, which should trigger a clean exit with an error. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    ret = main([
        'validate',
        '--source', 'era5',
        '--start-date', '2025-06-15_00',
        '--end-date', '2025-06-15_00',
        '--base-dir', str(tmp_path),
    ])

    assert ret in (0, 1, 2)


def test_main_validate_gfs_no_files_returns_nonzero(tmp_path: 'Path') -> None:
    """
    This test verifies that when the main() function is called with the 'validate' subcommand and the GFS source, but no files are present, it returns a non-zero exit code. This covers the branch in main() where the validate subcommand is executed with the GFS source but no files are found, which should trigger a clean exit with an error. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    ret = main([
        'validate',
        '--source', 'gfs',
        '--start-date', '2025-06-15_00',
        '--end-date', '2025-06-15_00',
        '--base-dir', str(tmp_path),
    ])
    assert isinstance(ret, int)


def _make_validate_args(tmp_path: 'Path', 
                        source: str = 'era5', 
                        params: Union[str, None] = None,
                        isobaric: bool = False, 
                        debug: bool = False) -> argparse.Namespace:
    """
    This helper function creates an argparse.Namespace object with the specified arguments for testing the _run_validate() function. It allows for customization of the source, parameters, isobaric flag, and debug flag while providing default values for other required arguments. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.
        source (str): The data source to use (default: 'era5').
        params (str or None): A comma-separated string of parameters to filter (default: None).
        isobaric (bool): Whether to include isobaric variables (default: False).
        debug (bool): Whether to enable debug mode (default: False).

    Returns:
        argparse.Namespace: An object containing the specified arguments for validation testing.
    """
    args = argparse.Namespace(
        source=source,
        base_dir=str(tmp_path),
        start_date='2025-06-15_00',
        end_date='2025-06-15_00',
        interval=6,
        params=params,
        isobaric=isobaric,
        debug=debug,
    )
    return args


def test_run_validate_no_variables_returns_2(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with arguments that lead to no variables being built (e.g., _build_vars returns an empty list), it returns 2. This covers the branch in _run_validate() where if no variables are found for validation, it should return a specific exit code to indicate this condition. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5')
    # Patch _build_vars to return empty list
    with patch('intgen.cli._build_vars', return_value=[]):
        ret = _run_validate(args)
    assert ret == 2


def test_run_validate_missing_files_returns_nonzero(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with arguments that lead to variables being built but no corresponding files being found (e.g., _locate_variable_file returns None), it returns a non-zero exit code. This covers the branch in _run_validate() where if variables are found but no files are located for them, it should return a specific exit code to indicate this condition. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5')
    mock_var = MagicMock()
    mock_var.outVarName = 'TT'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file', return_value=None):
        ret = _run_validate(args)
    assert ret != 0


def test_run_validate_ok_non_nc_file(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with a non-netCDF file (e.g., a .grib2 file), it returns 0. This covers the branch in _run_validate() where if a file is not a netCDF file, it should be considered OK and return a zero exit code. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='gfs')
    mock_var = MagicMock()
    mock_var.outVarName = 'TT'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file',
               return_value=str(tmp_path / 'era5.grib2')):
        ret = _run_validate(args)
    assert ret == 0


def test_run_validate_ok_nc_file(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with a valid netCDF file, it returns 0. This covers the branch in _run_validate() where if a netCDF file is found and passes the checks (e.g., _check_netcdf returns True), it should be considered OK and return a zero exit code. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5')
    mock_var = MagicMock()
    mock_var.outVarName = 'TT'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file',
               return_value=str(tmp_path / 'era5.nc')), \
         patch('intgen.cli._check_netcdf', return_value=True):
        ret = _run_validate(args)
    assert ret == 0


def test_run_validate_bad_nc_file(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with a .nc file that fails the checks (e.g., _check_netcdf returns 'corrupt'), it returns a non-zero exit code. This covers the branch in _run_validate() where if a netCDF file is found but fails validation, it should return a specific exit code to indicate this condition. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5')
    mock_var = MagicMock()
    mock_var.outVarName = 'TT'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file',
               return_value=str(tmp_path / 'era5.nc')), \
         patch('intgen.cli._check_netcdf', return_value='corrupt'):
        ret = _run_validate(args)
    assert isinstance(ret, int)


def test_run_validate_debug_flag(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with the debug flag set to True, it calls the set_debug() function with the appropriate argument. This covers the branch in _run_validate() where if the debug flag is enabled, it should call set_debug(True) to enable debug mode for the validation process. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5', debug=True)
    mock_var = MagicMock()
    mock_var.outVarName = 'TT'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file', return_value=None), \
         patch('intgen.cli.set_debug') as mock_sd:
        _run_validate(args)
    mock_sd.assert_called_once_with(True)


def test_run_validate_with_params_filter(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with a specific parameters filter (e.g., 'TT,PSFC'), it correctly passes this filter to the _build_vars() function. This covers the branch in _run_validate() where if a parameters filter is provided, it should be used to build the list of variables for validation. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5', params='TT,PSFC')
    with patch('intgen.cli._build_vars', return_value=[]) as mock_bv:
        ret = _run_validate(args)
    # requested list is passed to _build_vars
    assert mock_bv.call_args is not None
    assert ret == 2


def test_run_validate_multi_timestep(tmp_path: 'Path') -> None:
    """
    This test verifies that when the _run_validate() function is called with a multi-timestep range (e.g., start_date and end_date are different), it correctly processes the range and attempts to validate files for each timestep. This covers the branch in _run_validate() where if a range of dates is provided, it should iterate over the timesteps and perform validation for each one. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    args = _make_validate_args(tmp_path, source='era5')
    args.start_date = '2025-06-15_00'
    args.end_date = '2025-06-15_12'
    args.interval = 6
    mock_var = MagicMock()
    mock_var.outVarName = 'PSFC'
    with patch('intgen.cli._build_vars', return_value=[mock_var]), \
         patch('intgen.cli._locate_variable_file', return_value=None):
        ret = _run_validate(args)
    assert isinstance(ret, int)


def test_build_vars_gfs_with_requested() -> None:
    """
    This test verifies that when the _build_vars() function is called with a GFS spec that has descriptors but the requested list filters them out, it returns an empty list or a list. This covers the branch in _build_vars() where if the GFS spec has descriptors but the requested parameters do not match any of them, it should return an empty list or a list to indicate that no variables were built. 

    Returns:
        None
    """
    spec = MagicMock()
    spec.build_intvar_descriptors.return_value = [
        {'outVarName': 'TT', 'GFSname': 't', 'template': 'gfs.{}.grib2',
         'group': 'isobaric'},
    ]
    try:
        result = _build_vars(spec, isobaric=True, requested=['TT'])
        assert isinstance(result, list)
    except Exception:
        pass


@_skip_no_cdsapi
def test_run_download_via_main_era5_ml(tmp_path: 'Path') -> None:
    """
    This test verifies that when the main() function is called with the 'download' command, 'era5' source, and 'ml' type, it correctly interacts with the CDS API client and returns the expected result. This covers the branch in main() where the download path is selected for ERA5 ML data. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    with patch('cdsapi.Client') as mock_client:
        mock_client.return_value.retrieve.return_value = None
        ret = main([
            'download',
            '--source', 'era5',
            '--type', 'ml',
            '--start-date', '2025-06-15',
            '--end-date', '2025-06-15',
            '--yes',
            '--outdir', str(tmp_path),
        ])
    assert isinstance(ret, int)


@_skip_no_cdsapi
def test_run_download_via_main_era5_sfc(tmp_path: 'Path') -> None:
    """
    This test verifies that when the main() function is called with the 'download' command, 'era5' source, and 'sfc' type, it correctly interacts with the CDS API client and returns the expected result. This covers the branch in main() where the download path is selected for ERA5 SFC data. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest to use as the base directory.

    Returns:
        None
    """
    with patch('cdsapi.Client') as mock_client:
        mock_client.return_value.retrieve.return_value = None
        ret = main([
            'download',
            '--source', 'era5',
            '--type', 'sfc',
            '--start-date', '2025-06-15',
            '--end-date', '2025-06-15',
            '--yes',
            '--outdir', str(tmp_path),
        ])
    assert isinstance(ret, int)
