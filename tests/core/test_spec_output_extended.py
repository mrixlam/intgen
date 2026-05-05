#!/usr/bin/env python3

"""
IntGen Test Suite: Extended BinaryWriter Tests

This module contains extended test cases for the BinaryWriter class in the intgen.core.spec_output module. The tests cover various scenarios to ensure that the BinaryWriter can handle different projection types, multiple records, and proper file naming conventions. The tests utilize pytest for creating temporary directories and managing test execution. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from pathlib import Path
from intgen.core.spec_output import BinaryWriter
from intgen.projection.lc import LambertConformal
from intgen.projection.latlon import LatLon
from intgen.projection.base import StartLocation


def _lc_proj() -> LambertConformal:
    """
    This function creates a Lambert Conformal projection with specific parameters for testing purposes. The projection is defined with a starting location at the southwest corner, a grid spacing of 3000 meters in both x and y directions, a central longitude of -97.0 degrees, and standard parallels at 30.0 and 60.0 degrees. This setup is commonly used for meteorological data and allows us to test the BinaryWriter's ability to handle different projection types correctly.

    Parameters:
        None

    Returns:
        LambertConformal: An instance of the LambertConformal projection with the specified parameters. 
    """
    return LambertConformal(
        startloc=StartLocation.SWCORNER,
        startlat=30.0, startlon=-100.0,
        grid_spacing_x=3000.0, grid_spacing_y=3000.0,
        central_longitude=-97.0,
        standard_parallel_1=30.0, standard_parallel_2=60.0,
    )


def _latlon() -> LatLon:
    """
    This function creates a LatLon projection with specific parameters for testing purposes. The projection is defined with a starting location at the southwest corner, a grid spacing of 0.25 degrees in both latitude and longitude directions, and a starting latitude of -90.0 degrees and longitude of 0.0 degrees. This setup is commonly used for global meteorological data and allows us to test the BinaryWriter's ability to handle different projection types correctly. 

    Parameters:
        None

    Returns:
        LatLon: An instance of the LatLon projection with the specified parameters. 
    """
    return LatLon(startloc=StartLocation.SWCORNER, startlat=-90.0,
                  startlon=0.0, delta_latitude=0.25, delta_longitude=0.25)


def _write(writer: BinaryWriter, 
           proj: LambertConformal | LatLon, 
           field: str ="TT", 
           nx: int =5, 
           ny: int =4) -> None:
    """
    This function writes a meteorological field to a binary file using the BinaryWriter class. It takes in a BinaryWriter instance, a projection object (either LambertConformal or LatLon), a field name, and the dimensions of the grid (nx and ny). The function calls the write_next_met_field method of the BinaryWriter with appropriate parameters based on the provided projection and field information. The data slab is filled with ones for testing purposes. 

    Parameters:
        writer (BinaryWriter): An instance of the BinaryWriter class used to write the data.
        proj (LambertConformal | LatLon): A projection object that defines the grid and coordinate system for the data.
        field (str): The name of the meteorological field being written (default is "TT" for temperature).
        nx (int): The number of grid points in the x-direction (default is 5).
        ny (int): The number of grid points in the y-direction (default is 4).

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file using the BinaryWriter instance. 
    """
    writer.write_next_met_field(
        version=5, nx=nx, ny=ny,
        projection_input=proj,
        forecast_lead=0.0, level_value=500.0,
        start_latitude=-90.0, start_longitude=0.0,
        start_i_index=1.0, start_j_index=1.0,
        delta_latitude=0.25, delta_longitude=0.25,
        grid_dx=0.0, grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0, true_latitude2=0.0,
        earth_radius=6371229.0,
        wind_grid_relative_flag=0,
        field_code=field,
        header_date="2025-01-01_00",
        units="K", map_source="ERA5",
        description="Temperature",
        data_slab=np.ones((ny, nx), dtype="f4"),
    )


def test_writer_lc_projection(tmp_path: Path) -> None:
    """
    This test function verifies that the BinaryWriter can successfully write a meteorological field using a Lambert Conformal projection. It creates a BinaryWriter instance with a specified prefix, date string, and output directory. The function then calls the _write helper function to write a field using the Lambert Conformal projection defined in the _lc_proj function. After writing, it closes the writer and checks that at least one file has been created in the output directory. This test ensures that the BinaryWriter can handle different projection types correctly and that it produces output files as expected.

    Parameters:
        tmp_path: A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output directory for created files.
    """
    writer = BinaryWriter(prefix="TEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    _write(writer, _lc_proj())
    writer.close()
    assert any(tmp_path.iterdir())


def test_writer_multiple_records(tmp_path: Path) -> None:
    """
    This test function verifies that the BinaryWriter can successfully write multiple meteorological fields using a LatLon projection. It creates a BinaryWriter instance with a specified prefix, date string, and output directory. The function then calls the _write helper function to write multiple fields using the LatLon projection defined in the _latlon function. After writing, it closes the writer and checks that at least one file has been created in the output directory. This test ensures that the BinaryWriter can handle multiple records correctly and that it produces output files as expected.

    Parameters:
        tmp_path: A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output directory for created files.
    """
    writer = BinaryWriter(prefix="TEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    for field in ["TT", "UU", "VV"]:
        _write(writer, _latlon(), field=field)
    writer.close()
    files = list(tmp_path.iterdir())
    assert len(files) >= 1
    total_size = sum(f.stat().st_size for f in files)
    assert total_size > 0


def test_writer_prefix_in_filename(tmp_path: Path) -> None:
    """
    This test function verifies that the prefix specified when creating a BinaryWriter instance is correctly included in the output file names. It creates a BinaryWriter instance with a specific prefix, date string, and output directory, and then writes a field using the _write helper function with a LatLon projection. After writing, it closes the writer and checks that at least one of the created files in the output directory contains the specified prefix in its name. This test ensures that the BinaryWriter correctly incorporates the prefix into the file naming convention as expected.

    Parameters:
        tmp_path: A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output directory for files that contain the specified prefix in their names. 
    """
    writer = BinaryWriter(prefix="MYTEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    _write(writer, _latlon())
    writer.close()
    files = list(tmp_path.iterdir())
    assert any("MYTEST" in f.name for f in files)
