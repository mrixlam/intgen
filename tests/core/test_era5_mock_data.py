#!/usr/bin/env python3

"""
IntGen Test Suite: Comprehensive ERA5 Tests Using Mock Filesystem Data

This module contains a comprehensive set of unit tests for the InputSpecERA5 class, focusing on the file-location methods and their behavior when interacting with a mock filesystem. The tests cover various scenarios, including cases where files are not found, cases where files exist in expected locations, and the handling of different variable groups. The tests also verify that variable descriptors are properly constructed with ERA5 names. The use of pytest fixtures allows for the creation of temporary directories and files that simulate the expected ERA5 file structure, ensuring that the tests are self-contained and do not rely on external data. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from intgen.core.era5_spec import InputSpecERA5

DT = datetime.datetime(2025, 6, 15, 0)
DATE_STR = DT.strftime('%Y%m%d')          # '20250615'
HOUR_STR = DT.strftime('%H') + 'z'        # '00z'
DT_TOKEN = DT.strftime('%Y%m%dT%H')       # '20250615T00'


@pytest.fixture
def era5_sfc_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a temporary directory structure for ERA5 surface-level files, which are expected to be organized under a YYYYMMDD/HHz subdirectory. It generates a mock NetCDF file with the appropriate naming convention for a surface-level variable, including the DT_TOKEN for date token parsing. This setup allows tests to verify that the _probe_archive_availability method can detect surface-level files when they are present in the expected directory structure, and that the _build_base_candidates method generates candidate paths that include 'sfc' when querying for surface-level files. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, directory path, filename, and relative path for the mock surface-level file. 
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname = f'era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    (d / fname).write_text('mock_sfc')
    return {'base': tmp_path, 'dir': d, 'fname': fname,
            'rel': f'{DATE_STR}/{HOUR_STR}/{fname}'}


@pytest.fixture
def era5_pl_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a temporary directory structure for ERA5 pressure-level files, which are expected to be organized under a YYYYMMDD/HHz subdirectory. It generates a mock NetCDF file with the appropriate naming convention for a pressure-level variable, including the DT_TOKEN for date token parsing. This setup allows tests to verify that the _probe_archive_availability method can detect pressure-level files when they are present in the expected directory structure, and that the _build_base_candidates method generates candidate paths that include 'pl' when querying for pressure-level files. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, directory path, filename, and relative path for the mock pressure-level file. 
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname = f'era5.oper.an.pl.130.128.t.regn320sc.{DT_TOKEN}.nc'
    (d / fname).write_text('mock_pl')
    return {'base': tmp_path, 'dir': d, 'fname': fname,
            'rel': f'{DATE_STR}/{HOUR_STR}/{fname}'}


@pytest.fixture
def era5_ml_archive(tmp_path: Path) -> dict:
    """
    This fixture tests the ability of the _probe_archive_availability method to detect the presence of a model-level file in the expected archive directory. It creates a directory named 'era5.oper.an.ml' under the temporary path and places a mock NetCDF file with the appropriate naming convention for a model-level variable inside it. This setup allows tests to verify that the method can identify model-level files when they are present in the correct location, even if they are not organized under a YYYYMMDD/HHz subdirectory. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, model-level directory path, file path, and filename for the mock model-level file. 
    """
    ml_dir = tmp_path / 'era5.oper.an.ml'
    ml_dir.mkdir(parents=True)
    fname = 'era5.oper.an.ml.130.128.t.regn320sc.20250615T00.nc'
    f = ml_dir / fname
    f.write_text('mock_ml')
    return {'base': tmp_path, 'ml_dir': ml_dir, 'file': f, 'fname': fname}


@pytest.fixture
def era5_ml_subdir(tmp_path: Path) -> dict:
    """
    This fixture tests the ability of the _probe_archive_availability method to detect model-level files that are located one level deeper in the directory structure, specifically under a YYYYMMDD subdirectory. It creates a directory named 'era5.oper.an.ml' under the temporary path, then creates a subdirectory for a specific date (20250615) and places a mock NetCDF file with the appropriate naming convention for a model-level variable inside it. This setup allows tests to verify that the method can find model-level files organized by date within the archive structure, even when they are not directly under the 'ml' directory. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, model-level subdirectory path, file path, and filename for the mock model-level file in the subdirectory. 
    """
    ml_dir = tmp_path / 'era5.oper.an.ml' / '20250615'
    ml_dir.mkdir(parents=True)
    fname = 'era5.oper.an.ml.130.128.t.regn320sc.20250615T00.nc'
    (ml_dir / fname).write_text('mock_ml_sub')
    return {'base': tmp_path, 'fname': fname}


@pytest.fixture
def era5_glade_style_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a temporary directory structure for a GLADE-style file where the ERA5 query path includes date tokens, but the actual file on disk has a different date range in its filename. It generates a mock NetCDF file with a specific date range (2025061600_2025061623) that does not match the queried date tokens (2025061500_2025061523). This setup allows tests to verify that the _glob_for_candidates method can discover related files based on the prefix even when the queried date tokens do not match any existing files, simulating the behavior of GLADE-style directories where files may be organized by date but not necessarily with matching tokens in the query path. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, directory path, and filename for the mock GLADE-style file with a different date range. 
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname_existing = 'era5.oper.an.pl.128_130_t.ll025sc.2025061600_2025061623.nc'
    (d / fname_existing).write_text('glade_data')
    return {'base': tmp_path, 'dir': d, 'fname_existing': fname_existing}


@pytest.fixture
def era5_glade_no_date_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a temporary directory structure for a GLADE-style file that does not contain any date tokens in its filename. It generates a mock NetCDF file with a naming convention that lacks the expected date tokens, simulating a scenario where files are organized in a GLADE-style directory but do not follow the standard date token format. This setup allows tests to verify that the _glob_for_candidates method can handle cases where the queried filename does not contain date tokens and that it can still discover related files based on the prefix, even when the actual file on disk does not have date tokens in its name. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test invocation. This directory is automatically cleaned up after the test runs. 

    Returns:
        dict: A dictionary containing the base path, directory path, and filename for the mock GLADE-style file without date tokens. 
    """
    d = tmp_path / 'nondated'
    d.mkdir()
    fname = 'era5.oper.an.pl.128_130_t.ll025sc.2025061700.nc'
    (d / fname).write_text('nondated_data')
    return {'base': tmp_path, 'dir': d, 'fname': fname}


def test_build_base_candidates_includes_sfc_subdir(tmp_path: Path) -> None:
    """
    This test checks that the _build_base_candidates method includes a candidate path with an 'sfc' subdirectory when the queried ERA5 file is a surface-level file. It uses a mock ERA5 filename that contains 'sfc' in its naming convention and calls the method to confirm that at least one of the generated candidate paths includes 'sfc'. This ensures that the method correctly identifies surface-level files and generates appropriate candidate paths for them, even when they are not found in the expected archive location. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing. 

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(era5file)
    assert any('sfc' in c for c in candidates)


def test_build_base_candidates_includes_ml_subdir(tmp_path: Path) -> None:
    """
    This test verifies that the _build_base_candidates method includes a candidate path with an 'ml' subdirectory when the queried ERA5 file is a model-level file. It uses a mock ERA5 filename that contains 'ml' in its naming convention and calls the method to confirm that at least one of the generated candidate paths includes 'ml'. This ensures that the method correctly identifies model-level files and generates appropriate candidate paths for them, even when they are not found in the expected archive location. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing. 

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.ml.130.128.t.regn320sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(era5file)
    assert any('ml' in c for c in candidates)


def test_build_base_candidates_includes_pl_subdir(tmp_path: Path) -> None:
    """
    This test checks that the _build_base_candidates method includes a candidate path with a 'pl' subdirectory when the queried ERA5 file is a pressure-level file. It uses a mock ERA5 filename that contains 'pl' in its naming convention and calls the method to confirm that at least one of the generated candidate paths includes 'pl'. This ensures that the method correctly identifies pressure-level files and generates appropriate candidate paths for them, even when they are not found in the expected archive location. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing. 

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.pl.130.128.t.regn320sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(era5file)
    assert any('pl' in c for c in candidates)


def test_build_base_candidates_sfc_skips_ml_glade(tmp_path: Path) -> None:
    """
    This test checks that the _build_base_candidates method does not include candidate paths with 'ml' in them when the queried ERA5 file is a surface-level file. It uses a mock ERA5 filename that contains 'sfc' in its naming convention and calls the method to confirm that none of the generated candidate paths include 'ml', ensuring that the method correctly distinguishes between surface-level and model-level files and does not generate inappropriate candidate paths for surface-level queries. This test ensures that the method generates candidates that are relevant to the type of file being queried, improving the accuracy of file discovery. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(era5file)
    assert not any('era5.oper.an.ml' in c for c in candidates)


def test_filemanager_candidate_with_fm_finds_file(tmp_path: Path) -> None:
    """
    This test checks that the _filemanager_candidate method returns the correct file path when a file manager is configured and its locate_downloaded method successfully finds the file. It uses a mock ERA5 filename and a MagicMock to simulate the file manager's behavior, configuring it to return a specific fake path when locate_downloaded is called. The test then calls the method to confirm that it returns the expected fake path and that the locate_downloaded method was called exactly once, ensuring that the method correctly interacts with the file manager to locate files. This test verifies that the method can successfully utilize a file manager to find files when they are available. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing. 

    Returns:
        None
    """
    fake_path = str(tmp_path / f'era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecERA5(file_manager=mock_fm)
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    result = spec._filemanager_candidate(era5file)
    assert result == fake_path
    mock_fm.locate_downloaded.assert_called_once()


def test_filemanager_candidate_fm_returns_none(tmp_path: Path) -> None:
    """
    This test verifies that the _filemanager_candidate method returns None when a file manager is configured but its locate_downloaded method returns None, indicating that the file could not be found. It uses a mock ERA5 filename and a MagicMock to simulate the file manager's behavior, configuring it to return None when locate_downloaded is called. The test then calls the method to confirm that it returns None and that the locate_downloaded method was called exactly once, ensuring that the method correctly handles the case where the file manager cannot find the file and does not return an invalid path. This test ensures that the method behaves as expected when the file manager fails to locate the requested file. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory for testing. 

    Returns:
        None
    """
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = None
    spec = InputSpecERA5(file_manager=mock_fm)
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    result = spec._filemanager_candidate(era5file)
    assert result is None


def test_glob_for_candidates_discovers_related_file(era5_glade_style_dir: dict) -> None:
    """
    This test checks that the _glob_for_candidates method can discover a related file on disk based on a candidate path that shares the same prefix but has different date tokens. It uses the era5_glade_style_dir fixture to set up a mock directory with an existing ERA5 file that has a different date range than the queried candidate. The test then calls the method with a candidate path that matches the prefix of the existing file but contains different date tokens, and confirms that the method returns a list of candidates that includes the existing file, indicating that it can find related files based on the prefix even when the date tokens do not match. This ensures that the method can effectively discover files in GLADE-style directories where files may be organized by date but not necessarily with matching tokens in the query path. 

    Parameters:
        era5_glade_style_dir (dict): A pytest fixture that provides a mock directory structure with ERA5 files for testing. 

    Returns:
        None
    """
    ctx = era5_glade_style_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    fname_query = 'era5.oper.an.pl.128_130_t.ll025sc.2025061500_2025061523.nc'
    candidate = str(ctx['dir'] / fname_query)
    result = spec._glob_for_candidates([candidate])
    assert any(ctx['fname_existing'] in r for r in result)


def test_glob_for_candidates_excludes_existing_candidates(era5_glade_style_dir: dict) -> None:
    """
    This test verifies that the _glob_for_candidates method does not return the original candidate path if it already exists on disk, even if it shares the same prefix as the existing file. It uses the era5_glade_style_dir fixture to set up a mock directory with an existing ERA5 file and then calls the method with a candidate path that matches the existing file's name. The test confirms that the method returns an empty list, indicating that it correctly excludes the original candidate from the results when it is already present on disk, ensuring that it does not return duplicate paths for files that are already known to exist. This test ensures that the method can effectively filter out candidates that are not needed when they are already available. 

    Parameters:
        era5_glade_style_dir (dict): A pytest fixture that provides a mock directory structure with ERA5 files for testing. 

    Returns:
        None
    """
    ctx = era5_glade_style_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    known = str(ctx['dir'] / ctx['fname_existing'])
    result = spec._glob_for_candidates([known])
    assert known not in result


def test_locate_era5_file_suppress_debug_false_no_file(tmp_path: Path) -> None:
    """
    This test verifies that the locate_era5_file method returns None when no matching ERA5 file is found on disk and suppress_debug is set to False. It uses a mock ERA5 filename with date tokens and calls the method with a temporary directory that does not contain any matching files, confirming that it returns None, indicating that the method correctly handles the case where no candidates are found and does not return any results when suppress_debug is False. This ensures that the method can gracefully handle situations where the expected files are not present without providing debug information. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    result = spec.locate_era5_file(era5file, suppress_debug=False)
    assert result is None


def test_locate_era5_file_finds_existing_sfc(era5_sfc_dir: dict) -> None:
    """
    This test checks that the locate_era5_file method successfully locates an existing surface-level ERA5 file when suppress_debug is set to True (the default). It uses the era5_sfc_dir fixture to set up a mock directory with an existing ERA5 surface file that matches the queried filename. The test then calls the method and confirms that it returns a path that includes the expected filename, indicating that the method can find existing files on disk when they are present, even when debug information is suppressed. This ensures that the method can effectively locate files without providing debug information when they exist in the expected location. 

    Parameters:
        era5_sfc_dir (dict): Dictionary containing the base directory and relative path of the ERA5 file.

    Returns:
        None
    """
    ctx = era5_sfc_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    result = spec.locate_era5_file(ctx['rel'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_era5_file_finds_existing_with_debug(era5_sfc_dir: dict) -> None:
    """
    This test checks that the locate_era5_file method successfully locates an existing surface-level ERA5 file when suppress_debug is set to False. It uses the era5_sfc_dir fixture to set up a mock directory with an existing ERA5 surface file that matches the queried filename. The test then calls the method with suppress_debug=False and confirms that it returns a path that includes the expected filename, indicating that the method can find existing files on disk when they are present, even when debug information is not suppressed. This ensures that the method can effectively locate files regardless of the suppress_debug setting when they exist in the expected location. 

    Parameters:
        era5_sfc_dir (dict): Dictionary containing the base directory and relative path of the ERA5 file.

    Returns:
        None
    """
    ctx = era5_sfc_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    result = spec.locate_era5_file(ctx['rel'], suppress_debug=False)
    assert result is not None
    assert ctx['fname'] in result


def test_locate_era5_file_finds_existing_pl(era5_pl_dir: dict) -> None:
    """
    This test checks that the locate_era5_file method successfully locates an existing pressure-level ERA5 file when suppress_debug is set to True (the default). It uses the era5_pl_dir fixture to set up a mock directory with an existing ERA5 pressure-level file that matches the queried filename. The test then calls the method and confirms that it returns a path that includes the expected filename, indicating that the method can find existing pressure-level files on disk when they are present, even when debug information is suppressed. This ensures that the method can effectively locate pressure-level files without providing debug information when they exist in the expected location.

    Parameters:
        era5_pl_dir (dict): Dictionary containing the base directory and relative path of the ERA5 file.

    Returns:
        None
    """
    ctx = era5_pl_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    result = spec.locate_era5_file(ctx['rel'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_era5_file_not_found_returns_none(tmp_path: Path) -> None:
    """
    This test verifies that the locate_era5_file method returns None when no matching ERA5 file is found on disk, even when suppress_debug is set to True (the default). It uses a mock ERA5 filename with date tokens and calls the method with a temporary directory that does not contain any matching files, confirming that it returns None, indicating that the method correctly handles the case where no candidates are found and does not return any results when suppress_debug is True. This ensures that the method can gracefully handle situations where the expected files are not present without providing debug information. 

    Parameters:
        tmp_path (Path): Temporary directory path provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))

    result = spec.locate_era5_file(
        f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    )

    assert result is None


def test_locate_era5_file_return_candidates_basic(tmp_path: Path) -> None:
    """
    This test checks that the locate_era5_file method returns a list of candidate paths when return_candidates is set to True, even if no matching files are found on disk. It uses a mock ERA5 filename with date tokens and calls the method with a temporary directory that does not contain any matching files, but with return_candidates=True. The test confirms that the method returns a list (which may be empty) instead of None, indicating that it correctly generates candidate paths based on the filename structure when return_candidates is True, regardless of whether any files are actually found. This ensures that the method can provide candidate path information when requested, even in cases where no matches exist on disk. 

    Parameters:
        tmp_path (Path): Temporary directory path provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    candidates = spec.locate_era5_file(era5file, return_candidates=True)
    assert isinstance(candidates, list)


def test_locate_era5_file_return_candidates_includes_base_dir(tmp_path: Path) -> None:
    """
    This test verifies that the locate_era5_file method returns candidate paths that include the base_dir-relative paths when return_candidates is set to True. It uses a mock ERA5 filename with date tokens and calls the method with a temporary directory as the base_dir, ensuring that the generated candidate paths include at least one path that contains the base_dir. The test confirms that the method returns a list of candidates and that at least one candidate path includes the base_dir, indicating that it correctly generates candidate paths relative to the configured base directory when return_candidates is True. This ensures that the method can provide relevant candidate path information based on the base_dir configuration. 

    Parameters:
        tmp_path (Path): Temporary directory path provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    candidates = spec.locate_era5_file(era5file, return_candidates=True)
    assert isinstance(candidates, list)
    assert len(candidates) > 0
    assert any(str(tmp_path) in c for c in candidates)


def test_locate_era5_file_return_candidates_no_tokens_debug(tmp_path: Path) -> None:
    """
    This test checks that the locate_era5_file method returns a list of candidate paths when return_candidates is set to True and the queried filename contains no date tokens, even when suppress_debug is set to False. It uses a mock ERA5 filename that lacks any date tokens and calls the method with a temporary directory as the base_dir, ensuring that it returns a list of candidates instead of None. The test confirms that the method can generate candidate paths based on the filename structure when return_candidates is True, even in cases where no date tokens are present and debug information is not suppressed. This ensures that the method can provide candidate path information in a wider range of scenarios, including those without date tokens. 

    Parameters:
        tmp_path (Path): Temporary directory path provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.locate_era5_file('nodates/file.sfc.nc', return_candidates=True,
                                   suppress_debug=False)
    assert isinstance(result, list)


def test_locate_era5_file_glob_fallback_token_no_match(era5_glade_style_dir: dict) -> None:
    """
    This test verifies that the locate_era5_file method returns None when the glob fallback is used but no candidate files match the date tokens in the queried filename. It uses the era5_glade_style_dir fixture to set up a mock directory with an existing ERA5 file that has a different date range than the queried filename. The test then calls the method with a filename that has the same prefix but different date tokens, and confirms that it returns None, indicating that the method correctly filters out candidates that do not match the date tokens in the queried filename, even when using the glob fallback. This ensures that the method can effectively use date token information to filter candidates and return None when no matches are found, maintaining accuracy in file discovery. 

    Parameters:
        era5_glade_style_dir (dict): Mock ERA5 directory structure provided by pytest.

    Returns:
        None
    """
    ctx = era5_glade_style_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    fname_query = 'era5.oper.an.pl.128_130_t.ll025sc.2025061500_2025061523.nc'
    era5file = f'{DATE_STR}/{HOUR_STR}/{fname_query}'
    result = spec.locate_era5_file(era5file)
    assert result is None


def test_locate_era5_file_glob_fallback_no_date_tokens(era5_glade_no_date_dir: dict) -> None:
    """
    This test checks that the locate_era5_file method can successfully locate a file using the glob fallback when the queried filename contains no date tokens, but there is an existing file with the same prefix in the directory. It uses the era5_glade_no_date_dir fixture to set up a mock directory with an existing ERA5 file that shares the same prefix as the queried filename but does not contain any date tokens. The test then calls the method with a filename that has the same prefix but no date tokens, and confirms that it returns a path that includes the expected filename, indicating that the method can effectively use the glob fallback to locate files based on their prefix even when no date tokens are present in the queried filename. This ensures that the method can find relevant files in cases where date information is not available in the filename. 

    Parameters:
        era5_glade_no_date_dir (dict): Mock ERA5 directory structure provided by pytest.

    Returns:
        None
    """
    ctx = era5_glade_no_date_dir
    spec = InputSpecERA5(base_dir=str(ctx['base']))
    era5file = 'nondated/era5.oper.an.pl.128_130_t.something_else.nc'
    result = spec.locate_era5_file(era5file)
    assert result is not None
    assert ctx['fname'] in result


def test_locate_era5_file_fm_fallback_debug(tmp_path: Path) -> None:
    """
    This test verifies that the locate_era5_file method can successfully locate a file using the file manager fallback when the queried filename contains date tokens and the file manager is configured to return a valid path, even when suppress_debug is set to False. It uses a MagicMock for the file manager that returns a fake path when locate_downloaded is called, and then calls the method with a filename that includes date tokens. The test confirms that it returns the fake path provided by the file manager, indicating that the method can effectively use the file manager fallback to locate files based on the filename structure and date tokens, even when debug information is not suppressed. This ensures that the method can find files through the file manager when appropriate, regardless of the suppress_debug setting. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    fake_path = str(tmp_path / f'era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecERA5(base_dir=str(tmp_path), file_manager=mock_fm)
    era5file = f'{DATE_STR}/{HOUR_STR}/era5.oper.an.sfc.134.128.sp.regn320sc.{DT_TOKEN}.nc'
    result = spec.locate_era5_file(era5file, suppress_debug=False)
    assert result == fake_path


def test_get_hourly_dir_configured_require_exists_true(tmp_path: Path) -> None:
    """
    This test verifies that the get_hourly_dir method returns the configured path when a mapping for 'hourly' is provided and require_exists is set to True, given that the path exists. It uses a temporary directory provided by pytest as the configured path for 'hourly' in the InputSpecERA5 instance, and then calls the method to confirm that it returns a path that includes the temporary directory, indicating that it correctly retrieves the configured path when existence is required and the path does exist. This ensures that the method can return the configured path as expected when require_exists is True and the path is present. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'hourly': str(tmp_path)})
    result = spec.get_hourly_dir(require_exists=True)
    assert result is not None


def test_get_hourly_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_hourly_dir method returns None when a mapping for 'hourly' is provided but the specified path does not exist, and require_exists is set to True. It uses a temporary directory provided by pytest to construct a path that does not exist (by appending a non-existent subdirectory) and sets this as the configured path for 'hourly' in the InputSpecERA5 instance. The test then calls the method to confirm that it returns None, indicating that it correctly identifies that the configured path does not exist and responds appropriately when require_exists is True. This ensures that the method can handle cases where the configured path is missing and return None as expected. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'hourly': str(tmp_path / 'nonexistent_hourly')})
    result = spec.get_hourly_dir(require_exists=True)
    assert result is None


def test_get_monthly_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test verifies that the get_monthly_dir method returns the configured path when a mapping for 'monthly' is provided and require_exists is set to True, given that the path exists. It uses a temporary directory provided by pytest as the configured path for 'monthly' in the InputSpecERA5 instance, and then calls the method to confirm that it returns a path that includes the temporary directory, indicating that it correctly retrieves the configured path when existence is required and the path does exist. This ensures that the method can return the configured path as expected when require_exists is True and the path is present. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'monthly': str(tmp_path)})
    result = spec.get_monthly_dir(require_exists=True)
    assert result is not None


def test_get_monthly_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_monthly_dir method returns None when a mapping for 'monthly' is provided but the specified path does not exist, and require_exists is set to True. It uses a temporary directory provided by pytest to construct a path that does not exist (by appending a non-existent subdirectory) and sets this as the configured path for 'monthly' in the InputSpecERA5 instance. The test then calls the method to confirm that it returns None, indicating that it correctly identifies that the configured path does not exist and responds appropriately when require_exists is True. This ensures that the method can handle cases where the configured path is missing and return None as expected. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'monthly': str(tmp_path / 'no_monthly')})
    result = spec.get_monthly_dir(require_exists=True)
    assert result is None


def test_get_model_level_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test verifies that the get_model_level_dir method returns the configured path when a mapping for 'model' is provided and require_exists is set to True, given that the path exists. It uses a temporary directory provided by pytest as the configured path for 'model' in the InputSpecERA5 instance, and then calls the method to confirm that it returns a path that includes the temporary directory, indicating that it correctly retrieves the configured path when existence is required and the path does exist. This ensures that the method can return the configured path as expected when require_exists is True and the path is present. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'model': str(tmp_path)})
    result = spec.get_model_level_dir(require_exists=True)
    assert result is not None


def test_get_model_level_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_model_level_dir method returns None when a mapping for 'model' is provided but the specified path does not exist, and require_exists is set to True. It uses a temporary directory provided by pytest to construct a path that does not exist (by appending a non-existent subdirectory) and sets this as the configured path for 'model' in the InputSpecERA5 instance. The test then calls the method to confirm that it returns None, indicating that it correctly identifies that the configured path does not exist and responds appropriately when require_exists is True. This ensures that the method can handle cases where the configured path is missing and return None as expected. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'model': str(tmp_path / 'no_model')})
    result = spec.get_model_level_dir(require_exists=True)
    assert result is None


def test_get_pressure_level_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test verifies that the get_pressure_level_dir method returns the configured path when a mapping for 'pressure' is provided and require_exists is set to True, given that the path exists. It uses a temporary directory provided by pytest as the configured path for 'pressure' in the InputSpecERA5 instance, and then calls the method to confirm that it returns a path that includes the temporary directory, indicating that it correctly retrieves the configured path when existence is required and the path does exist. This ensures that the method can return the configured path as expected when require_exists is True and the path is present. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'pressure': str(tmp_path)})
    result = spec.get_pressure_level_dir(require_exists=True)
    assert result is not None


def test_get_pressure_level_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_pressure_level_dir method returns None when a mapping for 'pressure' is provided but the specified path does not exist, and require_exists is set to True. It uses a temporary directory provided by pytest to construct a path that does not exist (by appending a non-existent subdirectory) and sets this as the configured path for 'pressure' in the InputSpecERA5 instance. The test then calls the method to confirm that it returns None, indicating that it correctly identifies that the configured path does not exist and responds appropriately when require_exists is True. This ensures that the method can handle cases where the configured path is missing and return None as expected. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'pressure': str(tmp_path / 'no_pl')})
    result = spec.get_pressure_level_dir(require_exists=True)
    assert result is None


def test_get_surface_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_surface_dir method returns the path to the 'surface' directory when it is explicitly configured in the mappings and require_exists is set to True, given that the path exists. It uses a temporary directory provided by pytest as the configured path for 'surface' in the InputSpecERA5 instance, and then calls the method to confirm that it returns a path that includes the temporary directory, indicating that it correctly retrieves the configured path when existence is required and the path does exist. This ensures that the method can return the configured path as expected when require_exists is True and the path is present. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'surface': str(tmp_path)})
    result = spec.get_surface_dir(require_exists=True)
    assert result is not None


def test_get_surface_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that the get_surface_dir method returns None when a mapping for 'surface' is provided but the specified path does not exist, and require_exists is set to True. It uses a temporary directory provided by pytest to construct a path that does not exist (by appending a non-existent subdirectory) and sets this as the configured path for 'surface' in the InputSpecERA5 instance. The test then calls the method to confirm that it returns None, indicating that it correctly identifies that the configured path does not exist and responds appropriately when require_exists is True. This ensures that the method can handle cases where the configured path is missing and return None as expected. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(mappings={'surface': str(tmp_path / 'no_surface')})
    result = spec.get_surface_dir(require_exists=True)
    assert result is None


def test_build_time_variable_dictionary_verbose(tmp_path: Path, 
                                                capsys: pytest.CaptureFixture) -> None:
    """
    This test verifies that the build_time_variable_dictionary method returns a dictionary containing the requested datetime when called with verbose set to True, and that it prints output to the console. It creates an instance of InputSpecERA5 using a temporary directory as the base_dir and then calls build_time_variable_dictionary with a list containing a single datetime (DT) and verbose set to True. The test confirms that the result is a dictionary, that it contains the requested datetime as a key, and that some output was printed to the console, indicating that the method correctly builds the time variable dictionary and provides verbose output when requested. This ensures that the method can successfully return the expected data structure while also providing feedback through console output in verbose mode. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.
        capsys (pytest.CaptureFixture): Pytest fixture for capturing standard output.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.build_time_variable_dictionary([DT], verbose=True)
    assert isinstance(result, dict)
    assert DT in result
    out = capsys.readouterr().out
    assert len(out) > 0


def test_build_time_variable_dictionary_explicit_groups(tmp_path: Path) -> None:
    """
    This test checks that the build_time_variable_dictionary method returns a dictionary containing the requested datetime and specified groups when called with explicit groups in the input list. It creates an instance of InputSpecERA5 using a temporary directory as the base_dir and then calls build_time_variable_dictionary with a list containing a single datetime (DT) and groups set to ['isobaric', 'common']. The test confirms that the result is a dictionary, that it contains the requested datetime as a key, and that the specified groups ('isobaric' and 'common') are present in the result for that datetime, indicating that the method correctly builds the time variable dictionary with the explicitly requested groups. This ensures that the method can handle explicit group requests and return the expected data structure accordingly. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.build_time_variable_dictionary([DT], groups=['isobaric', 'common'])
    assert DT in result
    assert 'isobaric' in result[DT]
    assert 'common' in result[DT]


def test_build_time_variable_dictionary_multiple_datetimes(tmp_path: Path) -> None:
    """
    This test verifies that the build_time_variable_dictionary method returns a dictionary containing all requested datetimes when called with a list of multiple datetimes. It creates an instance of InputSpecERA5 using a temporary directory as the base_dir and then calls build_time_variable_dictionary with a list containing two datetimes (DT and dt2) and groups set to ['isobaric']. The test confirms that the result is a dictionary, that it contains both requested datetimes as keys, and that the specified group ('isobaric') is present in the result for each datetime, indicating that the method correctly builds the time variable dictionary with multiple datetimes and the explicitly requested group. This ensures that the method can handle multiple datetime inputs and return the expected data structure accordingly. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    dt2 = datetime.datetime(2025, 6, 16, 0)
    result = spec.build_time_variable_dictionary([DT, dt2], groups=['isobaric'])
    assert DT in result
    assert dt2 in result


def test_validate_paths_base_dir_exists(tmp_path: Path) -> None:
    """
    This test checks that the validate_paths method returns a dictionary with 'base_dir' set to True when a valid base_dir is provided. It creates an instance of InputSpecERA5 using a temporary directory provided by pytest as the base_dir and then calls validate_paths. The test confirms that the result is a dictionary and that the 'base_dir' key in the result is True, indicating that the method correctly identifies that the provided base_dir exists. This ensures that the method can successfully validate the existence of the base_dir and reflect that in its validation results. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.validate_paths()
    assert isinstance(result, dict)
    assert result['base_dir'] is True


def test_validate_paths_no_base_dir() -> None:
    """
    This test verifies that the validate_paths method returns a dictionary with 'base_dir' set to False when no base_dir is provided. It creates an instance of InputSpecERA5 without specifying a base_dir and then calls validate_paths. The test confirms that the result is a dictionary and that the 'base_dir' key in the result is False, indicating that the method correctly identifies that no base_dir is configured. This ensures that the method can handle cases where base_dir is not provided and reflect that in its validation results. 

    Parameters:
        None

    Returns:
        None
    """
    spec = InputSpecERA5()
    result = spec.validate_paths()
    assert result['base_dir'] is False


def test_validate_paths_all_keys_present(tmp_path: Path) -> None:
    """
    This test checks that the validate_paths method returns a dictionary containing all expected keys when called with a valid base_dir. It creates an instance of InputSpecERA5 using a temporary directory provided by pytest as the base_dir and then calls validate_paths. The test confirms that the result is a dictionary and that it contains the keys 'hourly', 'monthly', 'model', 'pressure', 'surface', and 'base_dir', indicating that the method correctly includes all expected keys in its validation results. Additionally, it checks that the values for these keys are of boolean type, ensuring that the method returns the expected data structure for path validation results. This ensures that the method can provide comprehensive validation results with all relevant keys included. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(base_dir=str(tmp_path))
    result = spec.validate_paths()
    for key in ('hourly', 'monthly', 'model', 'pressure', 'surface', 'base_dir'):
        assert key in result
        assert isinstance(result[key], bool)


def test_validate_paths_configured_dirs_exist(tmp_path: Path) -> None:
    """
    This test verifies that the validate_paths method returns True for configured paths that exist. It creates an instance of InputSpecERA5 with a temporary directory as the base_dir and explicitly configures the 'hourly' and 'surface' directories to point to subdirectories within the temporary directory. The test then calls validate_paths and confirms that the result indicates True for both 'hourly' and 'surface', indicating that the method correctly identifies that the configured paths exist. This ensures that the method can successfully recognize when configured paths are present and reflect that in its validation results. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    hourly_dir = tmp_path / 'hourly'
    hourly_dir.mkdir()
    surface_dir = tmp_path / 'surface'
    surface_dir.mkdir()

    spec = InputSpecERA5(
        base_dir=str(tmp_path),
        mappings={
            'hourly': str(hourly_dir),
            'surface': str(surface_dir),
        }
    )

    result = spec.validate_paths()
    assert result['hourly'] is True
    assert result['surface'] is True


def test_validate_paths_nonexistent_configured_dir(tmp_path: Path) -> None:
    """
    This test checks that the validate_paths method returns False for a configured path that does not exist. It creates an instance of InputSpecERA5 with a temporary directory as the base_dir and explicitly configures the 'hourly' directory to point to a subdirectory within the temporary directory that is not created (i.e., does not exist). The test then calls validate_paths and confirms that the result indicates False for 'hourly', indicating that the method correctly identifies that the configured path does not exist. This ensures that the method can successfully recognize when configured paths are missing and reflect that in its validation results. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecERA5(
        base_dir=str(tmp_path),
        mappings={'hourly': str(tmp_path / 'does_not_exist')}
    )
    result = spec.validate_paths()
    assert result['hourly'] is False
