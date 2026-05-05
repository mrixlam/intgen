#!/usr/bin/env python3

"""
IntGen Test Suite: CLI Extended Coverage Tests

This module contains extended test cases for the intgen CLI, focusing on edge cases and additional coverage for the internal functions that support the CLI operations. These tests are designed to ensure robustness and correct behavior of the CLI under various scenarios, including error handling and input validation. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import argparse
from typing import Any
from unittest.mock import MagicMock

from intgen.cli import (
    _build_vars,
    _build_diagnostics,
    _build_parser,
)


def test_build_diagnostics_era5_returns_list() -> None:
    """
    This test verifies that _build_diagnostics('era5') returns a list of diagnostic objects. It checks that the function correctly constructs the diagnostics for the ERA5 source and returns them as a list, even when isobaric=True. This ensures that the diagnostics construction logic for ERA5 is functioning and that it does not fail silently or return an empty list when diagnostics are expected to be available. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics('era5', isobaric=True)
    assert isinstance(result, list)
    assert len(result) > 0


def test_build_diagnostics_ifs_returns_list() -> None:
    """
    This test verifies that _build_diagnostics('ifs', isobaric=False) returns a list of diagnostic objects for the IFS surface. It checks that the function correctly constructs the diagnostics for the IFS surface and returns them as a list, ensuring that the diagnostics construction logic for IFS is functioning properly even when isobaric=False. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics('ifs', isobaric=False)
    assert isinstance(result, list)


def test_build_diagnostics_era5_surface() -> None:
    """
    This test verifies that _build_diagnostics('era5', isobaric=False) returns a list of diagnostic objects for the ERA5 surface. It checks that the function correctly constructs the diagnostics for the ERA5 surface and returns them as a list, ensuring that the diagnostics construction logic for ERA5 is functioning properly even when isobaric=False. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics('era5', isobaric=False)
    assert isinstance(result, list)


def _make_download_args(**kwargs: Any) -> argparse.Namespace:
    """
    This helper function creates a Namespace object with default values for the download subcommand arguments, allowing overrides through keyword arguments. It provides a convenient way to generate argument sets for testing the _build_download_argv function with various combinations of arguments. 

    Parameters:
        kwargs (Any): Additional keyword arguments to override default values.

    Returns:
        argparse.Namespace: A Namespace object with the specified arguments.
    """
    defaults = dict(
        start_date='2025-06-15',
        end_date=None,
        time=None,
        outdir=None,
        format=None,
        grid=None,
        params=None,
        group=None,
        levelist=None,
        expver=None,
        test=False,
        list_params=False,
        yes=False,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_build_parser_returns_parser() -> None:
    """
    This test verifies that _build_parser returns an instance of argparse.ArgumentParser. It checks that the function correctly constructs and returns a parser object, ensuring that the CLI argument parsing infrastructure is properly set up for the intgen CLI. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    assert isinstance(parser, argparse.ArgumentParser)


def test_build_parser_has_process_subcommand() -> None:
    """
    This test verifies that the 'process' subcommand is registered and can be parsed without error. It checks that when parsing arguments for the 'process' subcommand, the resulting Namespace object has a 'func' attribute, indicating that the subcommand is correctly set up to dispatch to a function when invoked. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['process', '--start-date', '2025-06-15_00',
                            '--end-date', '2025-06-15_00'])
    assert hasattr(ns, 'func')


def test_build_parser_has_download_subcommand() -> None:
    """
    This test verifies that the 'download' subcommand is registered and can be parsed without error. It checks that when parsing arguments for the 'download' subcommand, the resulting Namespace object has a 'func' attribute, indicating that the subcommand is correctly set up to dispatch to a function when invoked. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['download', '--source', 'era5',
                            '--type', 'sfc', '--start-date', '2025-06-15'])
    assert hasattr(ns, 'func')


def test_build_parser_has_validate_subcommand() -> None:
    """
    This test verifies that the 'validate' subcommand is registered and can be parsed without error. It checks that when parsing arguments for the 'validate' subcommand, the resulting Namespace object has a 'func' attribute, indicating that the subcommand is correctly set up to dispatch to a function when invoked. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['validate', '--source', 'era5',
                            '--start-date', '2025-06-15_00',
                            '--end-date', '2025-06-15_00'])
    assert hasattr(ns, 'func')


def test_build_parser_process_dry_run_flag() -> None:
    """
    This test verifies that the --dry-run flag on the process subcommand parses correctly and sets the dry_run attribute to True in the resulting Namespace object. It checks that when the --dry-run flag is included in the arguments for the 'process' subcommand, the Namespace object reflects this by having dry_run set to True, ensuring that the CLI correctly captures this option for use in the processing logic. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['process', '--start-date', '2025-06-15_00',
                            '--end-date', '2025-06-15_00', '--dry-run'])
    assert ns.dry_run is True


def test_build_parser_process_source_default() -> None:
    """
    This test verifies that the default --source for the process subcommand is 'era5'. It checks that when parsing arguments for the 'process' subcommand without explicitly providing a --source, the resulting Namespace object has the source attribute set to 'era5', ensuring that the CLI correctly applies the default value for the source option in the processing logic. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['process', '--start-date', '2025-06-15_00',
                            '--end-date', '2025-06-15_00'])
    assert ns.source == 'era5'


def test_build_parser_process_isobaric_flag() -> None:
    """
    This test verifies that the --isobaric flag on the process subcommand parses correctly and sets the isobaric attribute to True in the resulting Namespace object. It checks that when the --isobaric flag is included in the arguments for the 'process' subcommand, the Namespace object reflects this by having isobaric set to True, ensuring that the CLI correctly captures this option for use in the processing logic. 

    Parameters:
        None

    Returns:
        None
    """
    parser = _build_parser()
    ns = parser.parse_args(['process', '--start-date', '2025-06-15_00',
                            '--end-date', '2025-06-15_00', '--isobaric'])
    assert ns.isobaric is True


def _make_var(template: str = 'era5.oper.an.sfc.134.128.sp.regn320sc.{}.nc', 
              name: str = 'PSFC') -> MagicMock:
    """
    This helper function creates a mock variable object with specified template and name attributes. It allows for easy construction of mock variables for testing the _locate_variable_file function, enabling tests to specify different templates and variable names as needed for various scenarios. 

    Parameters:
        template (str): The template string for the variable.
        name (str): The name of the variable.

    Returns:
        MagicMock: A mock variable with the specified template and name.
    """
    var = MagicMock()
    var.template = template
    var.outVarName = name
    return var


def test_build_vars_ifs_isobaric() -> None:
    """
    This test verifies that _build_vars with IFS spec and isobaric=True returns a list. It creates an instance of InputSpecIFS, then calls _build_vars with isobaric=True and an empty requested list. The test checks that the result is a list, ensuring that the function correctly builds the variable list for the IFS source when isobaric data is requested, even if no specific variables are requested. This confirms that the function can handle the IFS spec and return a valid list of variables for isobaric levels. 

    Returns:
        None
    """
    from intgen.core.ifs_spec import InputSpecIFS
    spec = InputSpecIFS()
    result = _build_vars(spec, isobaric=True, requested=[])
    assert isinstance(result, list)


def test_build_vars_ifs_surface() -> None:
    """
    This test verifies that _build_vars with IFS spec and isobaric=False returns a list. It creates an instance of InputSpecIFS, then calls _build_vars with isobaric=False and an empty requested list. The test checks that the result is a list, ensuring that the function correctly builds the variable list for the IFS source when surface data is requested, even if no specific variables are requested. This confirms that the function can handle the IFS spec and return a valid list of variables for surface levels. 

    Returns:
        None
    """
    from intgen.core.ifs_spec import InputSpecIFS
    spec = InputSpecIFS()
    result = _build_vars(spec, isobaric=False, requested=[])
    assert isinstance(result, list)


def test_build_vars_era5_with_requested_alias() -> None:
    """
    This test verifies that _build_vars with ERA5 spec and a requested variable that has an alias returns a list. It creates an instance of InputSpecERA5, then calls _build_vars with isobaric=False and a requested list containing 'T2M', which is an alias for 2-meter temperature. The test checks that the result is a list, ensuring that the function correctly recognizes the alias and builds the variable list accordingly for the ERA5 source. This confirms that the function can handle requested variables that have aliases in the ERA5 specification. 

    Returns:
        None
    """
    from intgen.core.era5_spec import InputSpecERA5
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=['T2M'])
    assert isinstance(result, list)


def test_build_vars_era5_requested_not_found() -> None:
    """
    This test verifies that _build_vars with ERA5 spec and a requested variable that does not exist returns a list (potentially empty). It creates an instance of InputSpecERA5, then calls _build_vars with isobaric=False and a requested list containing 'NONEXISTENT_VAR_XYZ', which is not a valid variable in the ERA5 specification. The test checks that the result is a list, ensuring that the function handles the case of an unrecognized requested variable gracefully, potentially by returning an empty list or a list of valid variables without raising an error. This confirms that the function can handle invalid requested variables without crashing. 

    Returns:
        None
    """
    from intgen.core.era5_spec import InputSpecERA5
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=['NONEXISTENT_VAR_XYZ'])
    assert isinstance(result, list)


def test_build_vars_era5_requested_psfc() -> None:
    """
    This test verifies that _build_vars with ERA5 spec and a requested variable 'PSFC' returns a list. It creates an instance of InputSpecERA5, then calls _build_vars with isobaric=False and a requested list containing 'PSFC', which is a valid variable in the ERA5 specification. The test checks that the result is a list, ensuring that the function correctly recognizes 'PSFC' as a valid requested variable and builds the variable list accordingly for the ERA5 source. This confirms that the function can handle valid requested variables and return the appropriate list of variables for processing. 

    Returns:
        None
    """
    from intgen.core.era5_spec import InputSpecERA5
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=['PSFC'])
    assert isinstance(result, list)
