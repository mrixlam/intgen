#!/usr/bin/env python3

"""
IntGen Test Suite: BinaryWriter Tests (Correct API)

This module contains test cases for the BinaryWriter class in the intgen.core.spec_output module, focusing on verifying that the BinaryWriter can successfully create files, write data, and produce output files with the correct format. The tests utilize pytest for creating temporary directories and managing test execution. The tests include checking that files are created, that they contain data, and that the output files start with a Fortran record length header, which is a common format for binary files written in Fortran. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import struct
import numpy as np
from pathlib import Path
from intgen.core.spec_output import BinaryWriter
from intgen.projection.latlon import LatLon
from intgen.projection.base import StartLocation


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


def _write_one(writer: BinaryWriter, 
               nx: int = 5, 
               ny: int = 4) -> None:
    """
    This helper function writes a single meteorological field to the BinaryWriter instance using a LatLon projection. It specifies various parameters such as version, grid dimensions, projection details, forecast lead time, level value, starting latitude and longitude, grid spacing, and field metadata. The function creates a data slab filled with ones and writes it to the BinaryWriter. This function is used in multiple test cases to verify the correct functionality of the BinaryWriter when writing data with a LatLon projection. 

    Parameters:
        writer (BinaryWriter): An instance of the BinaryWriter class to which the field will be written.
        nx (int): The number of grid points in the x-direction (default is 5).
        ny (int): The number of grid points in the y-direction (default is 4).

    Returns:
        None: This function does not return any value. It performs the action of writing a meteorological field to the BinaryWriter instance using the specified parameters and a LatLon projection.  
    """
    writer.write_next_met_field(
        version=5,
        nx=nx, ny=ny,
        projection_input=_latlon(),
        forecast_lead=0.0,
        level_value=500.0,
        start_latitude=-90.0, start_longitude=0.0,
        start_i_index=1.0, start_j_index=1.0,
        delta_latitude=0.25, delta_longitude=0.25,
        grid_dx=0.0, grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0, true_latitude2=0.0,
        earth_radius=6371229.0,
        wind_grid_relative_flag=0,
        field_code="TT",
        header_date="2025-01-01_00",
        units="K",
        map_source="ERA5",
        description="Temperature",
        data_slab=np.ones((ny, nx), dtype="f4"),
    )


def test_writer_creates_file(tmp_path: Path) -> None:
    """
    This test function verifies that the BinaryWriter successfully creates a file in the specified output directory when writing a meteorological field. It creates a BinaryWriter instance with a given prefix, date string, and output directory, and then calls the _write_one helper function to write a field using a LatLon projection. After writing, it closes the writer and checks that at least one file has been created in the output directory. This test ensures that the BinaryWriter is functioning correctly in terms of file creation when data is written to it.

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output directory for the presence of created files.  
    """
    writer = BinaryWriter(prefix="TEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    _write_one(writer)
    writer.close()
    files = list(tmp_path.iterdir())
    assert len(files) >= 1


def test_writer_file_has_content(tmp_path: Path) -> None:
    """
    This test function verifies that the file created by the BinaryWriter contains data after writing a meteorological field. It creates a BinaryWriter instance with a specified prefix, date string, and output directory, and then calls the _write_one helper function to write a field using a LatLon projection. After writing, it closes the writer and checks that at least one of the created files in the output directory has a size greater than zero, indicating that it contains data. This test ensures that the BinaryWriter is not only creating files but also successfully writing data to them.

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output directory for files that contain data (i.e., files with a size greater than zero).   
    """
    writer = BinaryWriter(prefix="TEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    _write_one(writer)
    writer.close()
    files = list(tmp_path.iterdir())
    assert any(f.stat().st_size > 0 for f in files)


def test_writer_output_starts_with_fortran_record(tmp_path: Path) -> None:
    """
    This test function verifies that the output file created by the BinaryWriter starts with a Fortran record length, which is a common format for binary files written in Fortran. It creates a BinaryWriter instance with a specified prefix, date string, and output directory, and then calls the _write_one helper function to write a field using a LatLon projection. After writing, it closes the writer and checks that at least one of the created files in the output directory starts with a 4-byte Fortran record length header. This test ensures that the BinaryWriter is correctly formatting the output file according to Fortran binary conventions.

    Parameters:
        tmp_path (Path): A temporary directory provided by pytest for storing output files during the test.

    Returns:
        None: This function does not return any value. It performs the action of writing data to a binary file and checking the output file for the presence of a Fortran record length header at the beginning of the file.   
    """
    writer = BinaryWriter(prefix="TEST", datestr="2025-01-01_00", outdir=str(tmp_path))
    _write_one(writer)
    writer.close()
    files = sorted(tmp_path.iterdir())
    assert len(files) >= 1
    with open(files[0], "rb") as fh:
        header = fh.read(4)
    assert len(header) == 4
    length = struct.unpack(">I", header)[0]
    assert length > 0
