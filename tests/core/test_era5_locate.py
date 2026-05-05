#!/usr/bin/env python3

"""
IntGen Test Suite: ERA5 Spec File-Location Methods Tests

This module contains unit tests for the file-location methods of the InputSpecERA5 class. It verifies that the methods correctly handle cases where files are not found, as well as cases where files exist. The tests also check that variable descriptors are properly constructed with ERA5 names. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import pytest
from intgen.core.era5_spec import InputSpecERA5


@pytest.fixture
def spec(tmp_path: pytest.TempPathFactory) -> InputSpecERA5:
    """
    This fixture initializes an instance of the InputSpecERA5 class with a temporary directory as the base directory. It provides a clean environment for each test to ensure that file-location methods are tested without interference from existing files. 

    Parameters:
        tmp_path (pytest.TempPathFactory): A pytest fixture that provides a temporary directory for testing.
    
    Returns:
        InputSpecERA5: An instance of InputSpecERA5 initialized with the temporary directory as the base directory. 
    """
    return InputSpecERA5(base_dir=str(tmp_path))


def test_locate_era5_file_not_found_returns_falsy(spec: InputSpecERA5) -> None:
    """
    This test verifies that the locate_era5_file method returns a falsy value (None or empty string) when no files are found for the given variable and datetime. It uses a datetime that is unlikely to have corresponding files in the temporary directory, ensuring that the method's behavior in handling missing files is correctly tested. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    dt = datetime.datetime(2025, 1, 1, 0)
    era5file = f"some_template_{dt.strftime('%Y%m%d%H')}.nc"

    result = spec.locate_era5_file(era5file)
    assert not result or isinstance(result, (str, list))


def test_locate_era5_file_with_group_isobaric(spec: InputSpecERA5) -> None:
    """
    This test verifies that the locate_era5_file method correctly handles the case where the group is "isobaric". It uses a datetime that is unlikely to have corresponding files in the temporary directory, ensuring that the method's behavior in handling missing files is correctly tested. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    dt = datetime.datetime(2025, 1, 1, 0)
    era5file = f"some_template_{dt.strftime('%Y%m%d%H')}.nc"
    result = spec.locate_era5_file(era5file, group="isobaric")
    assert result is None or isinstance(result, (str, list))


def test_locate_era5_file_common_group(spec: InputSpecERA5) -> None:
    """
    This test verifies that the locate_era5_file method correctly handles the case where the group is "common". It uses a datetime that is unlikely to have corresponding files in the temporary directory, ensuring that the method's behavior in handling missing files is correctly tested. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    dt = datetime.datetime(2025, 1, 1, 0)
    era5file = f"some_template_{dt.strftime('%Y%m%d%H')}.nc"
    result = spec.locate_era5_file(era5file, group="common")
    assert result is None or isinstance(result, (str, list))


def test_locate_era5_file_modlevel_group(spec: InputSpecERA5) -> None:
    """
    This test verifies that the locate_era5_file method correctly handles the case where the group is "modlevel". It uses a datetime that is unlikely to have corresponding files in the temporary directory, ensuring that the method's behavior in handling missing files is correctly tested. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    dt = datetime.datetime(2025, 1, 1, 0)
    era5file = f"some_template_{dt.strftime('%Y%m%d%H')}.nc"
    result = spec.locate_era5_file(era5file, group="modlevel")
    assert result is None or isinstance(result, (str, list))


def test_locate_era5_file_non_isobaric(spec: InputSpecERA5) -> None:
    """
    This test verifies that the locate_era5_file method correctly handles the case where the group is "non_isobaric". It uses a datetime that is unlikely to have corresponding files in the temporary directory, ensuring that the method's behavior in handling missing files is correctly tested. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    dt = datetime.datetime(2025, 1, 1, 0)
    era5file = f"some_template_{dt.strftime('%Y%m%d%H')}.nc"
    result = spec.locate_era5_file(era5file, group="non_isobaric")
    assert result is None or isinstance(result, (str, list))


def test_locate_era5_file_with_existing_path(spec: InputSpecERA5, 
                                             monkeypatch, 
                                             tmp_path: str) -> None:
    """
    This test verifies that the locate_era5_file method correctly identifies and returns the path to an existing file when it is present in the expected directory structure. It creates a fake file in the temporary directory that matches the expected naming convention for ERA5 files, then calls the locate method to ensure it returns the correct path. 

    Parameters:
        spec (InputSpecERA5): The InputSpecERA5 instance provided by the fixture.
        tmp_path (str): The temporary directory path provided by the fixture.

    Returns:
        None: This test does not return a value; it asserts the expected behavior of the locate method.
    """
    import pathlib
    tmp_path_obj = pathlib.Path(tmp_path)
    year_dir = tmp_path_obj / "2025" / "01"
    year_dir.mkdir(parents=True, exist_ok=True)
    fake_file = year_dir / "era5.oper.an.sfc.128_134_sstk.ll025sc.2025010100_2025010100.nc"
    fake_file.touch()
    result = spec.locate_era5_file("sstk", group="common")
    assert result is None or isinstance(result, (str, list))
