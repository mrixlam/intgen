#!/usr/bin/env python3

"""
IntGen Test Suite: Input Specification Builders

This module contains unit tests for the input specification builders of the IntGen project, specifically targeting the ERA5 and IFS variable descriptor construction and file locating logic. The tests ensure that the generated descriptors include the expected groupings and that file patterns are correctly resolved to candidate file paths within the specified base directory. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import os
from pathlib import Path

from intgen.core.era5_spec import InputSpecERA5
from intgen.core.ifs_spec import InputSpecIFS


def test_era5_descriptors_and_locator(tmp_path: 'Path') -> None:
    """
    This test verifies that the ERA5 input specification builder generates variable descriptors with the expected groupings and that the file locator can find candidate files based on the generated patterns. It checks for the presence of both 'common' and level-based groups in the descriptors and ensures that the file locator returns a list of candidate file paths that start with the specified temporary directory. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory fixture for filesystem isolation.

    Returns:
        None
    """

    era5_spec = InputSpecERA5(base_dir=str(tmp_path))
    initialization_datetime = datetime.datetime(2025, 1, 1)
    variable_descriptors = era5_spec.build_intvar_descriptors(False, initialization_datetime)

    assert any(descriptor['group'] == 'common' for descriptor in variable_descriptors)
    assert any(descriptor['group'] in ('isobaric', 'non_isobaric', 'modlevel') for descriptor in variable_descriptors)

    first_descriptor = variable_descriptors[0]
    era5_file_pattern = first_descriptor['ERA5file']
    candidate_file_paths = era5_spec.locate_era5_file(era5_file_pattern, return_candidates=True)

    assert isinstance(candidate_file_paths, list) and len(candidate_file_paths) >= 2
    assert candidate_file_paths[0].startswith(os.path.abspath(str(tmp_path)))


def test_ifs_descriptors_monthly(tmp_path: 'Path') -> None:
    """
    This test verifies that the IFS input specification builder generates variable descriptors with the expected groupings and that the file patterns for monthly data are correctly structured. It checks for the presence of both 'modlevel' and 'common' groups in the descriptors and ensures that the IFS file paths follow the new directory structure based on the initialization date and time. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory fixture.

    Returns:
        None
    """

    ifs_spec = InputSpecIFS(base_dir=str(tmp_path))
    initialization_datetime = datetime.datetime(2025, 1, 1, 0)
    variable_descriptors = ifs_spec.build_intvar_descriptors(False, initialization_datetime)
    assert all(descriptor['IFSfile'].startswith('20250101/00z/') for descriptor in variable_descriptors)
    assert any(descriptor['group'] == 'modlevel' for descriptor in variable_descriptors)
    assert any(descriptor['group'] == 'common' for descriptor in variable_descriptors)
