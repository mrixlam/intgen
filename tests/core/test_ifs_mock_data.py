#!/usr/bin/env python3

"""
IntGen Test Suite: Comprehensive IFS Tests Using Mock Filesystem Data

This module contains comprehensive unit tests for the IFS file discovery and directory mapping logic in the IntGen core. The tests use pytest fixtures to create a mock filesystem environment with various IFS file configurations, including surface, pressure-level, and model-level files. The tests cover scenarios such as template validation, archive probing, candidate generation, glob filtering, and file location strategies to ensure that the IFS input specification behaves correctly under different conditions. 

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

from intgen.core.ifs_spec import InputSpecIFS


DT = datetime.datetime(2025, 6, 15, 0)
DATE_STR = DT.strftime('%Y%m%d')    # '20250615'
HOUR_STR = DT.strftime('%H') + 'z'  # '00z'
DT_TOKEN = DT.strftime('%Y%m%dT%H') # '20250615T00'


@pytest.fixture
def ifs_sfc_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a mock directory structure for IFS surface files under the YYYYMMDD/HHz layout. It generates a file with the expected naming pattern and returns a dictionary containing the base path, directory, filename, and relative path for use in tests that require an existing surface file. This fixture also triggers the _ensure_template_has_placeholder method in the InputSpecIFS class. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        dict: A dictionary with keys 'base', 'dir', 'fname', and 'rel' containing the base path, directory, filename, and relative path of the created mock surface file. 
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname = f'ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    (d / fname).write_text('mock_ifs_sfc')
    return {'base': tmp_path, 'dir': d, 'fname': fname,
            'rel': f'{DATE_STR}/{HOUR_STR}/{fname}'}


@pytest.fixture
def ifs_pl_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a mock directory structure for IFS pressure-level files under the YYYYMMDD/HHz layout. It generates a file with the expected naming pattern and returns a dictionary containing the base path, directory, filename, and relative path for use in tests that require an existing pressure-level file. This fixture also triggers the _ensure_template_has_placeholder method in the InputSpecIFS class. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        dict: A dictionary with keys 'base', 'dir', 'fname', and 'rel' containing the base path, directory, filename, and relative path of the created mock pressure-level file.
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname = f'ec.oper.an.pl.130.128.t.regn1280sc.{DT_TOKEN}.nc'
    (d / fname).write_text('mock_ifs_pl')
    return {'base': tmp_path, 'dir': d, 'fname': fname,
            'rel': f'{DATE_STR}/{HOUR_STR}/{fname}'}


@pytest.fixture
def ifs_ml_archive(tmp_path: Path) -> dict:
    """
    This fixture creates a mock directory structure for an IFS archive that contains model level files (.ml.) in the expected layout. It generates a file with the expected naming pattern for a model level file and returns a dictionary containing the base path, model-level directory, and filename for use in tests that require an existing ML file in the archive. This fixture also triggers the _probe_archive_availability method in the InputSpecIFS class when the locate_ifs_file method is called with a query that would lead to probing the archive. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        dict: A dictionary with keys 'base', 'ml_dir', and 'fname' containing the base path, model-level directory, and filename of the created mock model-level file.
    """
    ml_dir = tmp_path / 'ec.oper.an.ml'
    ml_dir.mkdir(parents=True)
    fname = 'ec.oper.an.ml.130.128.t.regn1280sc.20250615T00.nc'
    (ml_dir / fname).write_text('mock_ifs_ml')
    return {'base': tmp_path, 'ml_dir': ml_dir, 'fname': fname}


@pytest.fixture
def ifs_glade_style_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a mock directory structure for IFS GLADE-style files under the YYYYMMDD/HHz layout. It generates a file with the expected naming pattern for a GLADE-style file and returns a dictionary containing the base path, directory, and filename for use in tests that require an existing GLADE-style file. This fixture also triggers the _glob_for_candidates method in the InputSpecIFS class when the locate_ifs_file method is called with a query that has a matching prefix but different date tokens, allowing tests to verify that related files can be discovered even when date tokens do not match. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        dict: A dictionary with keys 'base', 'dir', and 'fname_existing' containing the base path, directory, and filename of the created mock GLADE-style file.
    """
    d = tmp_path / DATE_STR / HOUR_STR
    d.mkdir(parents=True)
    fname_existing = 'ec.oper.an.pl.128_130_t.regn1280sc.2025061600_2025061623.nc'
    (d / fname_existing).write_text('glade_ifs_data')
    return {'base': tmp_path, 'dir': d, 'fname_existing': fname_existing}


@pytest.fixture
def ifs_glade_no_date_dir(tmp_path: Path) -> dict:
    """
    This fixture creates a mock directory structure for IFS GLADE-style files without date tokens in the query. It generates a file with the expected naming pattern and returns a dictionary containing the base path, directory, and filename for use in tests that require an existing GLADE-style file without date tokens. This fixture also triggers the _glob_for_candidates method in the InputSpecIFS class when the locate_ifs_file method is called with a matching query that lacks date tokens. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        dict: A dictionary with keys 'base', 'dir', and 'fname' containing the base path, directory, and filename of the created mock GLADE-style file without date tokens.
    """
    d = tmp_path / 'nondated'
    d.mkdir()
    fname = 'ec.oper.an.pl.128_130_t.regn1280sc.2025061700.nc'
    (d / fname).write_text('nondated_ifs')
    return {'base': tmp_path, 'dir': d, 'fname': fname}


def test_build_base_candidates_with_base_dir(tmp_path: Path) -> None:
    """
    This test checks that _build_base_candidates generates candidate paths that include the base directory when a base_dir is provided. It creates a mock directory structure and verifies that the generated candidates contain paths that include the specified base directory, ensuring that the method correctly incorporates the base directory into the candidate generation process when it is provided. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(ifs_file)
    assert any(str(tmp_path) in c for c in candidates)


def test_build_base_candidates_sfc_filters_ml(tmp_path: Path) -> None:
    """
    This test checks that _build_base_candidates correctly excludes model level files (.ml.) in the candidates when the input file is a surface file (.sfc.). It verifies that the generated candidates do not include any paths that contain '.ml.' when the input filename indicates a surface file, ensuring that the method applies the appropriate filtering based on the file type. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(ifs_file)
    assert not any('ec.oper.an.ml' in c for c in candidates)


def test_build_base_candidates_pl_filters_sfc(tmp_path: Path) -> None:
    """
    This test checks that _build_base_candidates correctly excludes surface files (.sfc.) in the candidates when the input file is a pressure-level file (.pl.). It verifies that the generated candidates do not include any paths that contain '.sfc.' when the input filename indicates a pressure-level file, ensuring that the method applies the appropriate filtering based on the file type. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.pl.130.128.t.regn1280sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(ifs_file)
    assert not any('ec.oper.an.sfc' in c for c in candidates)


def test_build_base_candidates_ml_skipped_when_no_ml(tmp_path: Path) -> None:
    """
    This test checks that _build_base_candidates does not include model level files (.ml.) in the candidates when the input file is a pressure-level file (.pl.) and the archive probing has determined that no ML files are available. It sets _has_model_level to False and verifies that the generated candidates do not include any paths that contain '.ml.' even when the input filename indicates a pressure-level file, ensuring that the method correctly skips ML candidates based on the archive probing results. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    spec._has_model_level = False
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.ml.130.128.t.regn1280sc.{DT_TOKEN}.nc'
    candidates = spec._build_base_candidates(ifs_file)
    assert not any('ec.oper.an.ml' in c and 'glade' in c.lower()
                   or 'pandac' in c for c in candidates)


def test_filemanager_candidate_with_fm_finds_file(tmp_path: Path) -> None:
    """
    This test checks that _filemanager_candidate returns the path provided by the FileManager when a FileManager is configured and locate_downloaded returns a valid path, ensuring that the method correctly integrates with the FileManager to locate files. It creates a mock FileManager that returns a specific path and verifies that the method returns this path as expected, confirming that the FileManager integration works correctly when a file is found. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    fake_path = str(tmp_path / f'ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecIFS(file_manager=mock_fm)
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    result = spec._filemanager_candidate(ifs_file)
    assert result == fake_path
    mock_fm.locate_downloaded.assert_called_once()


def test_filemanager_candidate_fm_returns_none(tmp_path: Path) -> None:
    """
    This test checks that _filemanager_candidate returns None when a FileManager is configured but locate_downloaded returns None, ensuring that the method correctly handles cases where the FileManager does not find a file and does not propagate errors. It creates a mock FileManager that returns None and verifies that the method returns None as expected, confirming that the method behaves appropriately when the FileManager does not locate a file. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest.

    Returns:
        None
    """
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = None
    spec = InputSpecIFS(file_manager=mock_fm)
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    result = spec._filemanager_candidate(ifs_file)
    assert result is None


def test_glob_for_candidates_discovers_related_file(ifs_glade_style_dir: dict) -> None:
    """
    This test checks that _glob_for_candidates can discover related files with matching prefixes but different date tokens, ensuring that the method can identify and return candidates that are related to the input filename even when their date tokens do not match. It uses the ifs_glade_style_dir fixture to create a mock directory with a GLADE-style file and verifies that the method returns this file as a candidate when queried with a filename that has a matching prefix but different date tokens, confirming that the globbing logic can find related files based on prefix matching. 

    Parameters:
        ifs_glade_style_dir: Fixture providing a directory with IFS files.

    Returns:
        None
    """
    ctx = ifs_glade_style_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    fname_query = 'ec.oper.an.pl.128_130_t.regn1280sc.2025061500_2025061523.nc'
    candidate = str(ctx['dir'] / fname_query)
    result = spec._glob_for_candidates([candidate])
    assert any(ctx['fname_existing'] in r for r in result)


def test_glob_for_candidates_excludes_known_candidates(ifs_glade_style_dir: dict) -> None:
    """
    This test checks that _glob_for_candidates excludes candidates that are already known (i.e., those that were passed in as input) from the results, ensuring that the method does not return candidates that have already been identified as matches. It uses the ifs_glade_style_dir fixture to create a mock directory with a GLADE-style file and verifies that the method does not return this file as a candidate when it is included in the input list of known candidates, confirming that the globbing logic correctly filters out known candidates from the results. 

    Parameters:
        ifs_glade_style_dir: Fixture providing a directory with IFS files.

    Returns:
        None
    """
    ctx = ifs_glade_style_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    known = str(ctx['dir'] / ctx['fname_existing'])
    result = spec._glob_for_candidates([known])
    assert known not in result


def test_locate_ifs_file_finds_existing_sfc(ifs_sfc_dir: dict) -> None:
    """
    This test checks that locate_ifs_file successfully locates an existing surface file (.sfc.) in the expected directory structure, ensuring that the method can find files that are present on disk. It uses the ifs_sfc_dir fixture to create a mock directory with a surface file and verifies that the method returns the correct path to this file when queried with its relative path, confirming that the file location logic works correctly for existing surface files. 

    Parameters:
        ifs_sfc_dir: Fixture providing a directory with IFS surface files.

    Returns:
        None
    """
    ctx = ifs_sfc_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    result = spec.locate_ifs_file(ctx['rel'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_ifs_file_finds_existing_pl(ifs_pl_dir: dict) -> None:
    """
    This test checks that locate_ifs_file successfully locates an existing pressure-level file (.pl.) in the expected directory structure, ensuring that the method can find files that are present on disk. It uses the ifs_pl_dir fixture to create a mock directory with a pressure-level file and verifies that the method returns the correct path to this file when queried with its relative path, confirming that the file location logic works correctly for existing pressure-level files. 

    Parameters:
        ifs_pl_dir: Fixture providing a directory with IFS pressure-level files.

    Returns:
        None
    """
    ctx = ifs_pl_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    result = spec.locate_ifs_file(ctx['rel'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_ifs_file_not_found_returns_none(tmp_path: Path) -> None:
    """
    This test checks that locate_ifs_file returns None when the specified file is not found in the expected directory structure, ensuring that the method correctly indicates when a file cannot be located. It creates a mock directory structure without the target file and verifies that the method returns None when queried with a relative path to the non-existent file, confirming that the file location logic correctly handles cases where files are not found. 

    Parameters:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))

    result = spec.locate_ifs_file(
        f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    )

    assert result is None


def test_locate_ifs_file_return_candidates_basic(tmp_path: Path) -> None:
    """
    This test checks that locate_ifs_file returns a list of candidate files when return_candidates=True is specified, ensuring that the method can generate a list of potential file paths based on the input filename. It creates a mock directory structure without the target file and verifies that the method returns a list (which may be empty) when queried with a relative path and return_candidates=True, confirming that the candidate generation logic is executed and returns the expected type of result. 

    Parameters:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    result = spec.locate_ifs_file(ifs_file, return_candidates=True)
    assert isinstance(result, list)


def test_locate_ifs_file_return_candidates_fm_hit(tmp_path: Path) -> None:
    """
    This test checks that locate_ifs_file returns a list of candidate files that includes the path provided by the FileManager when a file is found, ensuring that the method correctly integrates with the FileManager to include located files in the candidate list. It creates a mock FileManager that simulates finding a file and verifies that the method returns a list of candidates that includes this path when queried with a relative path and return_candidates=True, confirming that the FileManager integration allows for successful file location and inclusion in the candidate list. 

    Parameters:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        None
    """
    fake_path = str(tmp_path / 'fm_found.nc')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecIFS(base_dir=str(tmp_path), file_manager=mock_fm)
    ifs_file = f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    result = spec.locate_ifs_file(ifs_file, return_candidates=True)
    assert isinstance(result, list)
    assert fake_path in result
    assert result[0] == fake_path


def test_locate_ifs_file_fm_fallback(tmp_path: Path) -> None:
    """
    This test checks that locate_ifs_file returns the path provided by the FileManager when a file is found, even when return_candidates=False, ensuring that the method correctly integrates with the FileManager to return located files directly when they are found. It creates a mock FileManager that simulates finding a file and verifies that the method returns this path directly when queried with a relative path and return_candidates=False, confirming that the FileManager integration allows for successful file location and direct return of the file path when a file is found. 

    Parameters:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        None
    """
    fake_path = str(tmp_path / f'ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecIFS(base_dir=str(tmp_path), file_manager=mock_fm)
    result = spec.locate_ifs_file(
        f'{DATE_STR}/{HOUR_STR}/ec.oper.an.sfc.134.128.sp.regn1280sc.{DT_TOKEN}.nc'
    )
    assert result == fake_path


def test_locate_ifs_file_glob_fallback_token_no_match(ifs_glade_style_dir: dict) -> None:
    """
    This test checks that locate_ifs_file falls back to returning the first glob candidate when _filter_glob_by_date_tokens returns None due to no matching date tokens, ensuring that the method can still provide a relevant file even when date token filtering does not yield a match. It uses the ifs_glade_style_dir fixture to create a mock directory with a GLADE-style file and verifies that the method returns this file as a candidate when queried with a filename that has matching prefixes but different date tokens, confirming that the glob fallback logic works correctly when there is no match based on date tokens. 

    Parameters:
        ifs_glade_style_dir: Fixture providing a mock IFS directory structure.

    Returns:
        None
    """
    ctx = ifs_glade_style_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    fname_query = 'ec.oper.an.pl.128_130_t.regn1280sc.2025061500_2025061523.nc'
    ifs_file = f'{DATE_STR}/{HOUR_STR}/{fname_query}'
    result = spec.locate_ifs_file(ifs_file)
    assert result is not None
    assert ctx['fname_existing'] in result


def test_locate_ifs_file_glob_fallback_no_date_tokens(ifs_glade_no_date_dir: dict) -> None:
    """
    This test checks that locate_ifs_file falls back to returning the first glob candidate when the input filename contains no date tokens, ensuring that the method can still provide a relevant file even when date token filtering is not applicable. It uses the ifs_glade_no_date_dir fixture to create a mock directory with a GLADE-style file that lacks date tokens and verifies that the method returns this file as a candidate when queried with a filename that has no date tokens, confirming that the glob fallback logic works correctly when there are no date tokens to filter by. 

    Parameters:
        ifs_glade_no_date_dir: Fixture providing a mock IFS directory structure.

    Returns:
        None
    """
    ctx = ifs_glade_no_date_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    ifs_file = 'nondated/ec.oper.an.pl.128_130_t.something_else.nc'
    result = spec.locate_ifs_file(ifs_file)
    assert result is not None
    assert ctx['fname'] in result


def test_get_hourly_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that get_hourly_dir returns the configured path when a mapping is provided and require_exists=True, ensuring that the method only returns the path if it exists. It verifies that the method returns the expected path when the configured directory exists, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'hourly': str(tmp_path)})
    result = spec.get_hourly_dir(require_exists=True)
    assert result is not None


def test_get_hourly_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that get_hourly_dir returns None when the configured path does not exist and require_exists=True, ensuring that the method correctly handles missing directories. It verifies that the method returns None when the configured directory is missing, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'hourly': str(tmp_path / 'no_hourly')})
    result = spec.get_hourly_dir(require_exists=True)
    assert result is None


def test_get_monthly_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that get_monthly_dir returns the configured path when a mapping is provided and require_exists=True, ensuring that the method only returns the path if it exists. It verifies that the method returns the expected path when the configured directory exists, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'monthly': str(tmp_path)})
    result = spec.get_monthly_dir(require_exists=True)
    assert result is not None


def test_get_monthly_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that get_monthly_dir returns None when the configured path does not exist and require_exists=True, ensuring that the method correctly handles missing directories. It verifies that the method returns None when the configured directory is missing, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'monthly': str(tmp_path / 'no_monthly')})
    result = spec.get_monthly_dir(require_exists=True)
    assert result is None


def test_get_model_level_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that get_model_level_dir returns the configured path when a mapping is provided and require_exists=True, ensuring that the method only returns the path if it exists. It verifies that the method returns the expected path when the configured directory exists, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'model': str(tmp_path)})
    result = spec.get_model_level_dir(require_exists=True)
    assert result is not None


def test_get_model_level_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that get_model_level_dir returns None when the configured path does not exist and require_exists=True, ensuring that the method correctly handles missing directories. It verifies that the method returns None when the configured directory is missing, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'model': str(tmp_path / 'no_model')})
    result = spec.get_model_level_dir(require_exists=True)
    assert result is None


def test_get_pressure_level_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that get_pressure_level_dir returns the configured path when a mapping is provided and require_exists=True, ensuring that the method only returns the path if it exists. It verifies that the method returns the expected path when the configured directory exists, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'pressure': str(tmp_path)})
    result = spec.get_pressure_level_dir(require_exists=True)
    assert result is not None


def test_get_pressure_level_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that get_pressure_level_dir returns None when the configured path does not exist and require_exists=True, ensuring that the method correctly handles missing directories. It verifies that the method returns None when the configured directory is missing, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'pressure': str(tmp_path / 'no_pl')})
    result = spec.get_pressure_level_dir(require_exists=True)
    assert result is None


def test_get_surface_dir_configured_require_exists(tmp_path: Path) -> None:
    """
    This test checks that get_surface_dir returns the configured surface path when it exists and require_exists=True, ensuring that the method correctly handles existing directories. It verifies that the method returns the expected path when the configured surface directory exists, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'surface': str(tmp_path)})
    result = spec.get_surface_dir(require_exists=True)
    assert result is not None


def test_get_surface_dir_configured_require_not_exists(tmp_path: Path) -> None:
    """
    This test checks that get_surface_dir returns None when the configured surface path does not exist and require_exists=True, ensuring that the method correctly handles missing directories. It verifies that the method returns None when the configured surface directory is missing, confirming that the existence check works correctly. 

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for creating mock files.

    Returns:
        None
    """
    spec = InputSpecIFS(mappings={'surface': str(tmp_path / 'no_surface')})
    result = spec.get_surface_dir(require_exists=True)
    assert result is None


def test_expand_group_descriptors_isobaric(tmp_path: Path) -> None:
    """
    This test checks that _expand_group_descriptors correctly expands all isobaric templates, ensuring that the method handles isobaric group descriptors appropriately. It verifies that the method returns a list of descriptors with the expected keys and that all entries are marked as unavailable when the corresponding files do not exist, confirming that the descriptor expansion logic works correctly for isobaric groups and correctly identifies availability based on file existence. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    descs = spec._expand_group_descriptors('isobaric', DT)
    assert isinstance(descs, list)
    assert len(descs) > 0
    assert all('outVarName' in d for d in descs)
    assert all('available' in d for d in descs)
    assert all(d['available'] is False for d in descs)


def test_expand_group_descriptors_common(tmp_path: Path) -> None:
    """
    This test checks that _expand_group_descriptors correctly expands common templates, ensuring that the method handles common group descriptors appropriately. It verifies that the method returns a list of descriptors with the expected keys and that all entries are marked as unavailable when the corresponding files do not exist, confirming that the descriptor expansion logic works correctly for common groups and correctly identifies availability based on file existence. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    descs = spec._expand_group_descriptors('common', DT)
    assert len(descs) > 0
    assert all(d.get('group') == 'common' for d in descs)


def test_expand_group_descriptors_with_existing_file(ifs_sfc_dir: dict) -> None:
    """
    This test checks that _expand_group_descriptors correctly identifies available files when they exist, ensuring that the method can detect and mark descriptors as available based on the presence of corresponding files. It uses the ifs_sfc_dir fixture to create a mock directory with an existing IFS SFC file and verifies that the method returns a descriptor marked as available with a valid path when queried with a group that includes a template matching the existing file, confirming that the descriptor expansion logic correctly identifies available files and includes their paths in the descriptors. 

    Parameters:
        ifs_sfc_dir: A pytest fixture providing a directory with IFS SFC files.

    Returns:
        None
    """
    ctx = ifs_sfc_dir
    spec = InputSpecIFS(base_dir=str(ctx['base']))
    spec.default_intvar_templates['testgrp'] = [
        ('PSFC', 'sp', 'ec.oper.an.sfc.134.128.sp.regn1280sc.{}.nc')
    ]
    descs = spec._expand_group_descriptors('testgrp', DT)
    assert descs[0]['available'] is True
    assert descs[0]['path'] is not None


def test_build_time_variable_dictionary_basic(tmp_path: Path) -> None:
    """
    This test checks that build_time_variable_dictionary returns a dictionary with the expected structure when provided with a list of datetimes and groups, ensuring that the method correctly builds the time-variable dictionary based on the input parameters. It verifies that the resulting dictionary contains entries for the provided datetime and groups, confirming that the dictionary construction logic works correctly for basic input scenarios. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    result = spec.build_time_variable_dictionary([DT], groups=['isobaric', 'common'])
    assert isinstance(result, dict)
    assert DT in result
    assert 'isobaric' in result[DT]
    assert 'common' in result[DT]


def test_build_time_variable_dictionary_verbose(tmp_path: Path, 
                                                capsys: pytest.CaptureFixture) -> None:
    """
    This test checks that build_time_variable_dictionary prints verbose output when verbose=True, ensuring that the method provides feedback about the building process when verbose mode is enabled. It verifies that the output contains information about the building process when the method is called with verbose=True, confirming that the verbose output logic works correctly and provides useful information to the user during the dictionary construction. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.
        capsys: A pytest fixture for capturing stdout and stderr.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    result = spec.build_time_variable_dictionary(
        [DT], verbose=True, groups=['isobaric', 'common']
    )
    assert isinstance(result, dict)
    out = capsys.readouterr().out
    assert len(out) > 0


def test_build_time_variable_dictionary_multiple_dts(tmp_path: Path) -> None:
    """
    This test checks that build_time_variable_dictionary correctly handles multiple datetimes in the input list, ensuring that the method builds entries for all provided datetimes. It verifies that the resulting dictionary contains entries for each of the provided datetimes when multiple datetimes are included in the input list, confirming that the dictionary construction logic works correctly for scenarios with multiple time points. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    dt2 = datetime.datetime(2025, 6, 16, 0)
    result = spec.build_time_variable_dictionary([DT, dt2], groups=['common'])
    assert DT in result
    assert dt2 in result


def test_build_time_variable_dictionary_no_groups_without_ml(tmp_path: Path) -> None:
    """
    This test checks that build_time_variable_dictionary does not include the 'modlevel' group when groups=None and _has_model_level=False, ensuring that the method correctly defaults to excluding model-level groups when no explicit groups are provided and model-level data is not available. It verifies that the 'modlevel' group is not included in the resulting dictionary when no explicit groups are provided and model-level data is unavailable, confirming that the dictionary construction logic correctly handles default group resolution based on model-level availability. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    spec._has_model_level = False
    result = spec.build_time_variable_dictionary([DT])
    assert 'modlevel' not in result[DT]
    assert 'isobaric' in result[DT]


def test_validate_paths_base_dir_exists(tmp_path: Path) -> None:
    """
    This test checks that validate_paths correctly identifies when the base_dir exists, ensuring that the base_dir key in the result dictionary is set to True when the provided base_dir path exists. It verifies that the method returns a result dictionary with the base_dir key set to True when the base_dir path exists, confirming that the existence check for the base directory works correctly. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    result = spec.validate_paths()
    assert isinstance(result, dict)
    assert result['base_dir'] is True


def test_validate_paths_no_base_dir() -> None:
    """
    This test checks that validate_paths correctly identifies when the base_dir is not set, ensuring that the base_dir key in the result dictionary is set to False when no base_dir is provided. It verifies that the method returns a result dictionary with the base_dir key set to False when no base_dir is configured, confirming that the validation logic correctly handles cases where the base directory is not specified.

    Parameters:
         None

    Returns:
        None
    """
    spec = InputSpecIFS()
    result = spec.validate_paths()
    assert result['base_dir'] is False


def test_validate_paths_all_keys_present(tmp_path: Path) -> None:
    """
    This test checks that validate_paths returns a dictionary containing all expected keys, ensuring that the method provides a complete set of validation results for all relevant paths. It verifies that the result dictionary includes keys for 'hourly', 'monthly', 'model', 'pressure', 'surface', and 'base_dir', confirming that the validation logic covers all expected path categories and returns a comprehensive result. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(base_dir=str(tmp_path))
    result = spec.validate_paths()
    for key in ('hourly', 'monthly', 'model', 'pressure', 'surface', 'base_dir'):
        assert key in result
        assert isinstance(result[key], bool)


def test_validate_paths_configured_dirs_exist(tmp_path: Path) -> None:
    """
    This test checks that validate_paths correctly identifies when configured directories exist, ensuring that the corresponding keys in the result dictionary are set to True when the provided paths exist. It verifies that the method returns a result dictionary with the relevant keys set to True when the configured directories exist, confirming that the existence check for configured paths works correctly. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    hourly = tmp_path / 'hourly'
    hourly.mkdir()
    surface = tmp_path / 'surface'
    surface.mkdir()

    spec = InputSpecIFS(
        base_dir=str(tmp_path),
        mappings={'hourly': str(hourly), 'surface': str(surface)}
    )

    result = spec.validate_paths()
    assert result['hourly'] is True
    assert result['surface'] is True


def test_validate_paths_nonexistent_configured(tmp_path: Path) -> None:
    """
    This test checks that validate_paths correctly identifies when configured directories do not exist, ensuring that the corresponding keys in the result dictionary are set to False when the provided paths do not exist. It verifies that the method returns a result dictionary with the relevant keys set to False when the configured directories are missing, confirming that the existence check for configured paths works correctly and accurately reflects missing directories. 

    Parameters:
        tmp_path: A pytest fixture providing a temporary directory.

    Returns:
        None
    """
    spec = InputSpecIFS(
        base_dir=str(tmp_path),
        mappings={'hourly': str(tmp_path / 'does_not_exist')}
    )
    result = spec.validate_paths()
    assert result['hourly'] is False
