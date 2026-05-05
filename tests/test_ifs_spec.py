#!/usr/bin/env python3

"""
IntGen Test Suite: IFS Input Specification and Variable File Lookup

This test module verifies the functionality of the `InputSpecIFS` class in building variable descriptors and locating IFS files based on a specified directory layout and filename template. It creates a synthetic IFS surface file in a temporary directory structured as `YYYYMMDD/HHz/` and checks that the system can correctly identify and locate the file for a given initialization time. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""

import os
import datetime
from pathlib import Path

from intgen.core.ifs_spec import InputSpecIFS
from intgen.core.spec_vars import IFSVariable


def test_build_intvar_descriptors_and_locate(tmp_path: 'Path') -> None:
    """
    This test verifies that the `InputSpecIFS` class can build variable descriptors for surface variables and locate the corresponding IFS file based on a synthetic directory structure and filename template. It creates a temporary directory with the structure `YYYYMMDD/HHz/` and a synthetic IFS surface file named according to the template `ec.oper.an.sfc.34.128.sst.regn1280sc.{}.nc`. The test then checks that the system can find this file for a given initialization time. 

    Parameters:
        tmp_path ('Path'): Pytest temporary directory for creating the test layout.

    Returns:
        None
    """
    base_directory = tmp_path / "base"
    base_directory.mkdir()
    date_subdirectory = base_directory / "20250101"
    date_subdirectory.mkdir()
    hour_subdirectory = date_subdirectory / "00z"
    hour_subdirectory.mkdir()
    synthetic_sst_file = hour_subdirectory / "ec.oper.an.sfc.34.128.sst.regn1280sc.20250101T00.nc"
    synthetic_sst_file.write_text('x')

    ifs_spec = InputSpecIFS(base_dir=str(base_directory))
    initialization_datetime = datetime.datetime(2025, 1, 1, 0)
    variable_descriptors = ifs_spec.build_intvar_descriptors(isobaric=False, dt=initialization_datetime)
    sst_descriptor = next((descriptor for descriptor in variable_descriptors if descriptor.get('outVarName') == 'SST'), None)
    assert sst_descriptor is not None

    sst_variable = IFSVariable(varname=sst_descriptor.get('outVarName'), ifs=sst_descriptor.get('IFSname'), template=sst_descriptor.get('template'), spec=ifs_spec, group=sst_descriptor.get('group'))
    located_file_path = sst_variable.find_ifs_file('2025010100')
    assert located_file_path is not None and os.path.exists(located_file_path)
