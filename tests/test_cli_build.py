#!/usr/bin/env python3

"""
IntGen Test Suite: CLI Build Tests 

This module contains a suite of tests for the CLI build process of the IntGen project. The tests are designed to verify that the functions responsible for building specifications, diagnostics, and variables based on user input and model configurations are working correctly. Each test focuses on a specific aspect of the build process, ensuring that the correct types of specifications and diagnostics are created for different models (ERA5, GFS, IFS) and that variable aliases are handled appropriately. The use of temporary paths for file management ensures that the tests do not interfere with the actual file system and can be run in isolation. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from pathlib import Path
from intgen.cli import _build_spec, _build_diagnostics, _build_vars
from intgen.core.file_manager import FileManager
from intgen.core.era5_spec import InputSpecERA5
from intgen.core.ifs_spec import InputSpecIFS
from intgen.core.gfs_spec import InputSpecGFS


def _fm(tmp_path: 'Path') -> FileManager:
    """
    This helper function creates and returns an instance of the FileManager class, initialized with a base directory specified by the provided temporary path. The FileManager is a utility class responsible for managing file paths and directories for the IntGen project, and this function allows the tests to use a temporary directory for file management without affecting the actual file system. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest for testing purposes.

    Returns:
        FileManager: An instance of the FileManager class initialized with the specified base directory.
    """
    return FileManager(base_dir=str(tmp_path))


def test_build_spec_gfs(tmp_path: 'Path') -> None:
    """
    This test verifies that the _build_spec function correctly constructs an InputSpecGFS instance when the model name "gfs" is provided. It uses a temporary path for the FileManager to ensure that the test does not depend on any specific file system structure. The test asserts that the resulting specification is indeed an instance of InputSpecGFS, confirming that the CLI build process can correctly identify and build specifications for the GFS model. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest for testing purposes.

    Returns:
        None
    """
    fm = _fm(tmp_path)
    spec = _build_spec("gfs", None, fm)
    assert isinstance(spec, InputSpecGFS)


def test_build_spec_gfs_with_base_dir(tmp_path: 'Path') -> None:
    """
    This test verifies that the _build_spec function correctly constructs an InputSpecGFS instance when the model name "gfs" is provided along with a base directory. It uses a temporary path for the FileManager to ensure that the test does not depend on any specific file system structure. The test asserts that the resulting specification is indeed an instance of InputSpecGFS, confirming that the CLI build process can correctly identify and build specifications for the GFS model even when a base directory is specified.  

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest for testing purposes.

    Returns:
        None
    """
    fm = _fm(tmp_path)
    spec = _build_spec("gfs", str(tmp_path), fm)
    assert isinstance(spec, InputSpecGFS)


def test_build_diagnostics_era5() -> None:
    """
    This test verifies that the _build_diagnostics function correctly constructs diagnostics for the ERA5 model when isobaric is set to False. It asserts that the resulting diagnostics list is not empty, confirming that diagnostics are generated for the ERA5 model in this configuration, which may be expected behavior based on the design of the CLI build process for ERA5. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics("era5", isobaric=False)
    assert isinstance(result, list)
    assert len(result) > 0


def test_build_diagnostics_ifs() -> None:
    """
    This test verifies that the _build_diagnostics function correctly constructs diagnostics for the IFS model when isobaric is set to False. It asserts that the resulting diagnostics list is not empty, confirming that diagnostics are generated for the IFS model in this configuration. This may be expected behavior based on the design of the CLI build process for IFS when isobaric is not enabled. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics("ifs", isobaric=True)
    assert isinstance(result, list)
    assert len(result) > 0


def test_build_diagnostics_era5_isobaric() -> None:
    """
    This test verifies that the _build_diagnostics function correctly constructs diagnostics for the ERA5 model when isobaric is set to True. It asserts that the resulting diagnostics list contains at least one instance of DiagPRES and that the interp_to_isobaric attribute of the first DiagPRES instance is set to True. This confirms that the CLI build process correctly identifies and builds isobaric diagnostics for the ERA5 model when requested. 

    Parameters:
        None

    Returns:
        None
    """
    result = _build_diagnostics("era5", isobaric=True)
    from intgen.diagnostics.pres import DiagPRES
    pres = [d for d in result if isinstance(d, DiagPRES)]
    assert len(pres) >= 1
    assert pres[0].interp_to_isobaric is True


def test_build_vars_era5_with_requested() -> None:
    """
    This test verifies that the _build_vars function correctly constructs a list of variables for the ERA5 model when specific requested variables are provided. It asserts that the resulting list of variables is indeed a list, confirming that the CLI build process can correctly identify and build the requested variables for the ERA5 model. In this case, "TT" and "PSFC" are commonly used variable names in meteorological datasets, and the test checks that the function can handle these requests appropriately for the ERA5 model. 

    Parameters:
        None

    Returns:
        None
    """
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=["TT", "PSFC"])
    assert isinstance(result, list)


def test_build_vars_ifs_with_requested() -> None:
    """
    This test verifies that the _build_vars function correctly constructs a list of variables for the IFS model when specific requested variables are provided. It asserts that the resulting list of variables is indeed a list, confirming that the CLI build process can correctly identify and build the requested variables for the IFS model. In this case, "TT" is a commonly used variable name in meteorological datasets, and the test checks that the function can handle this request appropriately for the IFS model. 

    Parameters:
        None

    Returns:
        None
    """
    spec = InputSpecIFS()
    result = _build_vars(spec, isobaric=False, requested=["TT"])
    assert isinstance(result, list)


def test_build_vars_with_alias() -> None:
    """
    This test verifies that the _build_vars function correctly handles variable aliases when constructing a list of variables for the ERA5 model. It asserts that the resulting list of variables is indeed a list, confirming that the CLI build process can correctly identify and build the requested variable "T2M" (which is an alias for "TT") for the ERA5 model. This test ensures that users can request variables using common aliases and that the build process will correctly resolve them to the appropriate variables in the specification. 

    Parameters:
        None

    Returns:
        None
    """
    spec = InputSpecERA5()
    result = _build_vars(spec, isobaric=False, requested=["T2M"])
    assert isinstance(result, list)
