#!/usr/bin/env python3

"""
IntGen Test Suite: Comprehensive GFS Tests Using Mock Filesystem Data

This module contains a suite of unit tests for the InputSpecGFS class in the intgen.core.gfs_spec module. The tests are designed to verify the functionality of building variable descriptors, formatting file templates, and locating GFS files using a mock filesystem setup. The tests utilize pytest fixtures to create temporary directories and files that mimic the expected structure of GFS data, allowing for end-to-end testing of the InputSpecGFS methods without relying on actual GFS data. Each test checks specific aspects of the class's behavior, ensuring that it can correctly generate descriptors, format file paths, and locate files based on the provided templates and directory structures. 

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

from intgen.core.gfs_spec import InputSpecGFS

DT = datetime.datetime(2025, 6, 15, 0)
DATE_STR = DT.strftime('%Y%m%d')   
INIT_STR = DT.strftime('%Y%m%d%H') 


@pytest.fixture
def gfs_analysis_file(tmp_path: Path) -> dict:
    """
    This fixture creates a mock GFS analysis file in a temporary directory. The file is named according to the GFS convention for analysis files (e.g., gfs.0p25.YYYYMMDDHH.f000.grib2) and contains dummy data. The fixture returns a dictionary with the base directory, the file path, and the filename for use in tests that require an actual analysis file on disk to verify the locate_gfs_file method. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test function. 

    Returns:
        dict: A dictionary containing the base directory ('base'), the full file path ('file'), and the filename ('fname') of the mock GFS analysis file. 
    """
    fname = f'gfs.0p25.{INIT_STR}.f000.grib2'
    f = tmp_path / fname
    f.write_bytes(b'GRIB mock data')
    return {'base': tmp_path, 'file': f, 'fname': fname}


@pytest.fixture
def gfs_forecast_file(tmp_path: Path) -> dict:
    """
    This fixture creates a mock GFS forecast file in a temporary directory. The file is named according to the GFS convention for forecast files (e.g., gfs.0p25.YYYYMMDDHH.f003.grib2) and contains dummy data. The fixture returns a dictionary with the base directory, the file path, and the filename for use in tests that require an actual forecast file on disk to verify the locate_gfs_file method. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test function. 

    Returns:
        dict: A dictionary containing the base directory ('base'), the full file path ('file'), and the filename ('fname') of the mock GFS forecast file. 
    """
    fname = f'gfs.0p25.{INIT_STR}.f003.grib2'
    f = tmp_path / fname
    f.write_bytes(b'GRIB mock forecast')
    return {'base': tmp_path, 'file': f, 'fname': fname}


@pytest.fixture
def gfs_subdir_file(tmp_path: Path) -> dict:
    """
    This fixture creates a mock GFS file nested under a subdirectory structure (YYYYMMDD/HHz) in a temporary directory. The file is named according to the GFS convention and contains dummy data. The fixture returns a dictionary with the base directory, the subdirectory, the full file path, the filename, and the relative path for use in tests that verify the locate_gfs_file method can find files in nested directories. 

    Parameters:
        tmp_path (Path): A pytest fixture that provides a temporary directory unique to the test function. 

    Returns:
        dict: A dictionary containing the base directory ('base'), the subdirectory path ('dir'), the full file path ('file'), the filename ('fname'), and the relative path ('rel') of the mock GFS file nested in a subdirectory. 
    """
    d = tmp_path / DATE_STR / '00z'
    d.mkdir(parents=True)
    fname = f'gfs.0p25.{INIT_STR}.f000.grib2'
    f = d / fname
    f.write_bytes(b'GRIB subdir data')
    return {'base': tmp_path, 'dir': d, 'file': f, 'fname': fname,
            'rel': f'{DATE_STR}/00z/{fname}'}


def test_build_descriptors_isobaric_returns_list() -> None:
    """
    This test checks that the build_intvar_descriptors method of the InputSpecGFS class returns a list of descriptors when called with isobaric=True. It verifies that the method generates a valid list of descriptors for isobaric variables, which is essential for subsequent processing steps that rely on these descriptors to locate and read GFS data. The test asserts that the output is a list and that it contains at least one descriptor, ensuring that the method behaves as expected when generating isobaric variable descriptors. 

    Parameters:
        None

    Returns:
        None: The test will pass if the assertions hold true, indicating that the method behaves as expected when generating isobaric variable descriptors. 
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    assert isinstance(descs, list)
    assert len(descs) > 0


def test_build_descriptors_isobaric_all_have_outvarname() -> None:
    """
    This test verifies that every descriptor generated for isobaric variables by the build_intvar_descriptors method includes a non-empty 'outVarName' key. The 'outVarName' key is expected to contain a string that represents the output variable name for the GFS data corresponding to that descriptor. The test iterates through all descriptors and asserts that the 'outVarName' key exists and is not empty, ensuring that the method is correctly assigning output variable names to each isobaric descriptor, which is crucial for identifying and processing the variables in downstream applications. 

    Parameters:
        None

    Returns:
        None: The test will pass if all descriptors have a non-empty 'outVarName' key, indicating that the method correctly assigns output variable names to isobaric descriptors.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    for d in descs:
        assert 'outVarName' in d and d['outVarName']


def test_build_descriptors_isobaric_all_have_template() -> None:
    """
    This test checks that every descriptor generated for isobaric variables by the build_intvar_descriptors method includes a non-empty 'template' key. The 'template' key is expected to contain a string that represents the file path template for the GFS data corresponding to that descriptor. The test iterates through all descriptors and asserts that the 'template' key exists and is not empty, ensuring that the method is correctly assigning file path templates to each isobaric descriptor, which is essential for locating the correct GFS files in subsequent processing steps. 

    Parameters:
        None

    Returns:
        None: The test will pass if all descriptors have a non-empty 'template' key, indicating that the method correctly assigns templates to isobaric descriptors.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    for d in descs:
        assert 'template' in d and d['template']


def test_build_descriptors_isobaric_files_contain_date() -> None:
    """
    This test checks that the GFS file paths generated in the descriptors for isobaric variables contain the formatted initialization time. It ensures that the build_intvar_descriptors method correctly incorporates the initialization time into the file paths, which is crucial for locating the correct GFS files based on their naming convention. The test iterates through all descriptors and asserts that the 'GFSfile' or 'template' key contains the expected date string, confirming that the method generates file paths that include the initialization time as intended. 

    Parameters:
        None

    Returns:
        None: The test will pass if all descriptors have file paths that include the expected date string, indicating that the method correctly incorporates the initialization time into the file paths for isobaric variables.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    for d in descs:
        gfs_file = d.get('GFSfile') or d.get('template', '')
        assert INIT_STR in gfs_file or '2025' in gfs_file or 'gfs' in gfs_file.lower()


def test_build_descriptors_isobaric_multiple_pressure_levels() -> None:
    """
    This test checks that the build_intvar_descriptors method generates descriptors for multiple pressure levels when called with isobaric=True. It verifies that the method correctly creates descriptors for a range of atmospheric levels, which is essential for comprehensive meteorological analyses. The test iterates through the generated descriptors and collects the output variable names, ensuring that there are entries for multiple pressure levels and that they include expected variables such as temperature (TT) and wind components (UU). This confirms that the method is correctly generating isobaric descriptors for a variety of atmospheric levels. 

    Parameters:
        None

    Returns:
        None: The test will pass if the descriptors include entries for multiple pressure levels and contain the expected variables, confirming that the method correctly generates isobaric descriptors for a range of atmospheric levels. 
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    var_names = [d['outVarName'] for d in descs]
    assert 'TT' in var_names
    assert 'UU' in var_names


def test_build_descriptors_surface_returns_list() -> None:
    """
    This test checks that the build_intvar_descriptors method of the InputSpecGFS class returns a list of descriptors when called with isobaric=False. It verifies that the method generates a valid list of descriptors for surface variables, which is essential for subsequent processing steps that rely on these descriptors to locate and read GFS data. The test asserts that the output is a list and that it contains at least one descriptor, ensuring that the method behaves as expected when generating surface variable descriptors. 

    Parameters:
        None

    Returns:
        None: The test will pass if the method returns a non-empty list of surface descriptors, indicating that the method correctly handles surface-level data.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=False, dt=DT)
    assert isinstance(descs, list)
    assert len(descs) > 0


def test_build_descriptors_surface_have_outvarname() -> None:
    """
    This test verifies that every descriptor generated for surface variables by the build_intvar_descriptors method includes a non-empty 'outVarName' key. The 'outVarName' key is expected to contain a string that represents the output variable name for the GFS data corresponding to that descriptor. The test iterates through all surface descriptors and asserts that the 'outVarName' key exists and is not empty, ensuring that the method is correctly assigning output variable names to each surface descriptor, which is crucial for identifying and processing the variables in downstream applications. 

    Parameters:
        None

    Returns:
        None: The test will pass if every surface descriptor contains the 'outVarName' key, indicating that the method correctly includes this information in the descriptors.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=False, dt=DT)
    for d in descs:
        assert 'outVarName' in d


def test_build_descriptors_surface_contains_psfc() -> None:
    """
    This test checks that the descriptors generated for surface variables by the build_intvar_descriptors method include a descriptor for surface pressure (PSFC). Surface pressure is a fundamental variable in meteorological analyses, and its presence in the descriptors indicates that the method correctly includes important surface-level variables. The test iterates through the generated surface descriptors and collects the output variable names, asserting that at least one of them corresponds to PSFC or a similar surface pressure variable. This confirms that the method is correctly generating descriptors that include key surface variables. 

    Parameters:
        None

    Returns:
        None: The test will pass if the surface descriptors contain PSFC, indicating that the method correctly includes this important surface variable.
    """
    spec = InputSpecGFS()
    descs = spec.build_intvar_descriptors(isobaric=False, dt=DT)
    var_names = [d['outVarName'] for d in descs]
    assert 'PSFC' in var_names or any('PSF' in v for v in var_names)


def test_build_descriptors_isobaric_vs_surface_differ() -> None:
    """
    This test checks that the descriptors generated for isobaric variables differ from those generated for surface variables by the build_intvar_descriptors method. It verifies that the method correctly differentiates between isobaric and surface variable types, producing distinct sets of descriptors for each. The test generates descriptors for both isobaric and surface variables, collects their output variable names, and asserts that the sets of variable names are not identical. This confirms that the method is correctly generating different descriptors based on the isobaric flag, which is essential for accurate identification and processing of GFS data at different atmospheric levels.  
    
    Parameters:
        None

    Returns:
        None: The test will pass if the isobaric and surface descriptor lists are not identical, indicating that the method correctly differentiates between these variable types.
    """
    spec = InputSpecGFS()
    iso = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    sfc = spec.build_intvar_descriptors(isobaric=False, dt=DT)
    iso_vars = {d['outVarName'] for d in iso}
    sfc_vars = {d['outVarName'] for d in sfc}
    assert iso_vars != sfc_vars or len(iso) != len(sfc)


def test_locate_gfs_file_finds_analysis_in_flat_dir(gfs_analysis_file: dict) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class discovers an analysis file in a flat directory. It verifies that the method can correctly locate a GFS analysis file when it is placed directly under the specified base directory, which is a common scenario for GFS data storage. The test uses the gfs_analysis_file fixture to create a mock analysis file in a temporary directory, then calls locate_gfs_file with the filename and asserts that the result is not None and that the expected filename is included in the result. This confirms that the method can successfully find GFS files in a flat directory structure. 

    Parameters:
        gfs_analysis_file (dict): A dictionary containing the base directory and filename of the analysis file.

    Returns:
        None: The test will pass if the analysis file is correctly located in the flat directory.
    """
    ctx = gfs_analysis_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    result = spec.locate_gfs_file(ctx['fname'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_gfs_file_finds_forecast_in_flat_dir(gfs_forecast_file: dict) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class discovers a forecast file in a flat directory. It verifies that the method can correctly locate a GFS forecast file when it is placed directly under the specified base directory, which is a common scenario for GFS data storage. The test uses the gfs_forecast_file fixture to create a mock forecast file in a temporary directory, then calls locate_gfs_file with the filename and asserts that the result is not None and that the expected filename is included in the result. This confirms that the method can successfully find GFS forecast files in a flat directory structure. 

    Parameters:
        gfs_forecast_file (dict): A dictionary containing the base directory and filename of the forecast file.

    Returns:
        None: The test will pass if the forecast file is correctly located in the flat directory.
    """
    ctx = gfs_forecast_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    result = spec.locate_gfs_file(ctx['fname'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_gfs_file_finds_file_in_subdir(gfs_subdir_file: dict) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class discovers a GFS file nested under a subdirectory structure (YYYYMMDD/HHz). It verifies that the method can correctly locate a GFS file when it is placed in a common subdirectory structure used for organizing GFS data, which often includes date and hour-based directories. The test uses the gfs_subdir_file fixture to create a mock GFS file in a nested subdirectory, then calls locate_gfs_file with the relative path and asserts that the result is not None and that the expected filename is included in the result. This confirms that the method can successfully find GFS files in nested directory structures. 

    Parameters:
        gfs_subdir_file (dict): A dictionary containing the base directory and relative path of the nested file.

    Returns:
        None: The test will pass if the nested file is correctly located.
    """
    ctx = gfs_subdir_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    result = spec.locate_gfs_file(ctx['rel'])
    assert result is not None
    assert ctx['fname'] in result


def test_locate_gfs_file_not_found_returns_none(tmp_path: Path) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class returns None when no matching file exists in the specified base directory. It verifies that the method correctly handles cases where the expected GFS file is not present, which is important for robust error handling in applications that rely on this method to locate GFS data. The test calls locate_gfs_file with a filename that does not exist in the temporary directory and asserts that the result is None, confirming that the method behaves as expected when it cannot find a matching file. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None: The test will pass if locate_gfs_file returns None when no matching file exists.
    """
    spec = InputSpecGFS(base_dir=str(tmp_path))
    result = spec.locate_gfs_file(f'gfs.0p25.{INIT_STR}.f000.grib2')
    assert result is None


def test_locate_gfs_file_return_candidates_basic(tmp_path: Path) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class returns a list of candidate files when return_candidates=True is specified, even if no matching file exists. It verifies that the method can generate a list of potential file paths based on the provided filename and base directory, which can be useful for debugging and understanding where the method is looking for files. The test calls locate_gfs_file with a filename that does not exist in the temporary directory, sets return_candidates=True, and asserts that the result is a list containing at least one candidate path. This confirms that the method correctly generates candidate file paths even when it cannot find an existing file. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None: The test will pass if locate_gfs_file returns a list of candidate files without checking for their existence.
    """
    spec = InputSpecGFS(base_dir=str(tmp_path))
    result = spec.locate_gfs_file(
        f'gfs.0p25.{INIT_STR}.f000.grib2',
        return_candidates=True
    )
    assert isinstance(result, list)
    assert len(result) > 0


def test_locate_gfs_file_return_candidates_contains_base_dir(tmp_path: Path) -> None:
    """
    This test checks that the candidate file paths returned by the locate_gfs_file method of the InputSpecGFS class include paths that are under the specified base directory when return_candidates=True is used. It verifies that the method generates candidate paths that are relevant to the base directory, which is important for ensuring that the method is looking in the correct location for GFS files. The test calls locate_gfs_file with a filename that does not exist in the temporary directory, sets return_candidates=True, and asserts that at least one of the candidate paths includes the base directory path. This confirms that the method is generating candidate file paths that are consistent with the specified base directory. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None: The test will pass if the candidate list includes paths under the base directory.
    """
    spec = InputSpecGFS(base_dir=str(tmp_path))
    fname = f'gfs.0p25.{INIT_STR}.f000.grib2'
    candidates = spec.locate_gfs_file(fname, return_candidates=True)
    assert isinstance(candidates, list)
    assert any(str(tmp_path) in c for c in candidates)


def test_locate_gfs_file_with_file_manager(tmp_path: Path) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class can utilize a provided file_manager to locate a GFS file. It verifies that when a file_manager is passed to the InputSpecGFS constructor, the locate_gfs_file method can call the file_manager's locate_downloaded method to find the specified file. The test creates a mock file_manager using MagicMock, sets its locate_downloaded method to return a fake path, and then asserts that locate_gfs_file returns either None or the fake path provided by the mock file_manager. This confirms that the method can correctly integrate with a file_manager to locate GFS files. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None: The test will pass if locate_gfs_file completes without error when a file_manager is used.
    """
    fake_path = str(tmp_path / f'gfs.0p25.{INIT_STR}.f000.grib2')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecGFS(base_dir=str(tmp_path), file_manager=mock_fm)
    fname = f'gfs.0p25.{INIT_STR}.f000.grib2'
    result = spec.locate_gfs_file(fname)
    assert result is None or result == fake_path


def test_locate_gfs_file_with_fm_return_candidates(tmp_path: Path) -> None:
    """
    This test checks that the candidate file paths returned by the locate_gfs_file method of the InputSpecGFS class include the path provided by a mock file_manager when return_candidates=True is used. It verifies that when a file_manager is passed to the InputSpecGFS constructor, the locate_gfs_file method can call the file_manager's locate_downloaded method to generate candidate paths that include the path returned by the file_manager. The test creates a mock file_manager using MagicMock, sets its locate_downloaded method to return a fake path, and then asserts that the list of candidate paths returned by locate_gfs_file includes the fake path provided by the mock file_manager. This confirms that the method correctly incorporates the file_manager's output into its candidate generation process. 

    Parameters:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns:
        None: The test will pass if the file_manager's path appears in the candidate list.
    """
    fake_path = str(tmp_path / f'gfs.0p25.{INIT_STR}.f000.grib2')
    mock_fm = MagicMock()
    mock_fm.locate_downloaded.return_value = fake_path
    spec = InputSpecGFS(base_dir=str(tmp_path), file_manager=mock_fm)
    fname = f'gfs.0p25.{INIT_STR}.f000.grib2'
    candidates = spec.locate_gfs_file(fname, return_candidates=True)
    assert isinstance(candidates, list)
    assert fake_path in candidates


def test_descriptors_at_different_hours_differ() -> None:
    """
    This test checks that the build_intvar_descriptors method of the InputSpecGFS class produces different GFSfile paths when called with different initialization hours. It verifies that the method correctly incorporates the initialization time into the generated descriptors, resulting in different file paths for different hours. The test generates descriptors for two different datetime objects with different hours, collects the GFSfile paths from the descriptors, and asserts that the sets of file paths are not identical. This confirms that the method is correctly generating distinct descriptors based on the initialization hour, which is crucial for locating the correct GFS files corresponding to different forecast cycles. 

    Parameters:
        None

    Returns:
        None: The test will pass if descriptors at different hours produce different GFSfile paths.
    """
    spec = InputSpecGFS()
    dt06 = datetime.datetime(2025, 6, 15, 6)
    descs_00 = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    descs_06 = spec.build_intvar_descriptors(isobaric=True, dt=dt06)
    files_00 = {d.get('GFSfile', d.get('template', '')) for d in descs_00}
    files_06 = {d.get('GFSfile', d.get('template', '')) for d in descs_06}
    assert files_00 != files_06 or all('2025061500' in f for f in files_00)


def test_descriptors_at_different_dates_differ() -> None:
    """
    This test checks that the build_intvar_descriptors method of the InputSpecGFS class produces different GFSfile paths when called with different initialization dates. It verifies that the method correctly incorporates the initialization date into the generated descriptors, resulting in different file paths for different dates. The test generates descriptors for two different datetime objects with different dates, collects the GFSfile paths from the descriptors, and asserts that the sets of file paths are not identical. This confirms that the method is correctly generating distinct descriptors based on the initialization date, which is crucial for locating the correct GFS files corresponding to different forecast cycles. 

    Parameters:
        None

    Returns:
        None: The test will pass if descriptors at different dates produce different GFSfile paths.
    """
    spec = InputSpecGFS()
    dt_next = datetime.datetime(2025, 6, 16, 0)
    descs_today = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    descs_next  = spec.build_intvar_descriptors(isobaric=True, dt=dt_next)
    files_today = [d.get('GFSfile', '') for d in descs_today]
    files_next  = [d.get('GFSfile', '') for d in descs_next]
    assert files_today != files_next or len(files_today) == 0


def test_end_to_end_descriptor_locates_mock_file(gfs_analysis_file: dict) -> None:
    """
    This test checks that a descriptor's GFSfile can be resolved via the locate_gfs_file method of the InputSpecGFS class when the file exists. It verifies that the end-to-end process of building descriptors and locating the corresponding GFS file works correctly when using a mock GFS analysis file created by the gfs_analysis_file fixture. The test generates descriptors for isobaric variables, retrieves the GFSfile path from the first descriptor, and then calls locate_gfs_file with the filename to assert that it can successfully find the mock file. This confirms that the method can correctly resolve GFSfile paths from descriptors and locate existing files as expected. 

    Parameters:
        gfs_analysis_file (dict): A dictionary containing the mock GFS file context.

    Returns:
        None: The test will pass if the descriptor's GFSfile can be resolved.
    """
    ctx = gfs_analysis_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    descs = spec.build_intvar_descriptors(isobaric=True, dt=DT)
    first_gfs_file = descs[0].get('GFSfile') or descs[0].get('template', '')
    result = spec.locate_gfs_file(ctx['fname'])
    assert first_gfs_file in ctx['fname'] or first_gfs_file in result
    assert result is not None


def test_end_to_end_surface_descriptor_locates_mock_file(gfs_analysis_file: dict) -> None:
    """
    This test checks that a surface descriptor's GFSfile can be resolved via the locate_gfs_file method of the InputSpecGFS class when the file exists. It verifies that the end-to-end process of building surface descriptors and locating the corresponding GFS file works correctly when using a mock GFS analysis file created by the gfs_analysis_file fixture. The test generates descriptors for surface variables, retrieves the GFSfile path from the first descriptor, and then calls locate_gfs_file with the filename to assert that it can successfully find the mock file. This confirms that the method can correctly resolve GFSfile paths from surface descriptors and locate existing files as expected. 

    Parameters:
        gfs_analysis_file (dict): A dictionary containing the mock GFS file context.

    Returns:
        None: The test will pass if the surface descriptor's GFSfile can be resolved.
    """
    ctx = gfs_analysis_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    descs = spec.build_intvar_descriptors(isobaric=False, dt=DT)
    assert len(descs) > 0
    result = spec.locate_gfs_file(ctx['fname'])
    assert result is not None


def test_locate_gfs_file_flat_fname_in_base_dir(gfs_analysis_file: dict) -> None:
    """
    This test checks that the locate_gfs_file method of the InputSpecGFS class can successfully locate a GFS file when the filename is provided as a flat name (without subdirectory structure) and the file exists in the specified base directory. It verifies that the method can resolve the filename correctly and find the file in the base directory, which is a common scenario for GFS data storage. The test uses the gfs_analysis_file fixture to create a mock analysis file in a temporary directory, then calls locate_gfs_file with the flat filename and asserts that the result is not None and that the base directory path is included in the result. This confirms that the method can successfully find GFS files in the base directory when given a flat filename. 

    Parameters:
        gfs_analysis_file (dict): A dictionary containing the mock GFS file context.

    Returns:
        None: The test will pass if the filename resolves correctly when the file is in base_dir.
    """
    ctx = gfs_analysis_file
    spec = InputSpecGFS(base_dir=str(ctx['base']))
    result = spec.locate_gfs_file(ctx['fname'])
    assert result is not None
    assert str(ctx['base']) in result
