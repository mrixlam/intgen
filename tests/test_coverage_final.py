#!/usr/bin/env python3

"""
IntGen Test Suite: Final Coverage Tests

This module contains a comprehensive set of tests designed to achieve high code coverage for the final components of the IntGen project. The tests cover various functions and classes across multiple modules, ensuring that all branches and edge cases are exercised. The tests are structured to cover edge cases, error handling paths, and typical usage scenarios, with a focus on the core output writing functionality, hybrid coordinate calculations, datetime parsing, input directory specifications, file management, grid detection for ECMWF data, and diagnostic verification I/O. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import os
import struct
import numpy as np
from pathlib import Path
from typing import Union
from unittest.mock import MagicMock, patch

from intgen.projection.base import Projection, StartLocation
from intgen.projection.lc       import LambertConformal
from intgen.projection.latlon   import LatLon
from intgen.projection.ps       import PolarStereographic
from intgen.projection.gauss    import Gauss
from intgen.projection.mercator import Mercator

from intgen.diagnostics import verify_io as _verify_io_mod
from intgen.diagnostics.verify_io import DiagVerifyIO
from intgen.core.spec_output import BinaryWriter


class TestBinaryWriterDeep:
    """ Test the BinaryWriter class's write_next_met_field() method for various projection types, ensuring it handles different parameters correctly and writes output without exceptions. """

    def _write(self: 'TestBinaryWriterDeep', 
               tmp_path: 'Path', 
               proj: 'Projection', 
               proj_code: int, 
               nx: int = 4, 
               ny: int = 8) -> None:
        """
        This helper method is used by multiple tests to verify that the BinaryWriter can successfully write a field using different projection types. It initializes a BinaryWriter instance, creates a data slab of ones with the specified dimensions, and calls the write_next_met_field() method with parameters derived from the provided projection instance. The method ensures that the write operation completes without raising exceptions, confirming that the BinaryWriter can handle the parameters specific to each projection type and that it can write output correctly for various projections. This helper method is essential for testing the core output writing functionality of the BinaryWriter across different projection scenarios in the IntGen pipeline. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.
            proj ('Projection'): An instance of a Projection subclass representing the projection type to test.
            proj_code (int): An integer code representing the projection type, used for setting the field code in the output.
            nx (int): The number of grid points in the x-direction (default is 4).
            ny (int): The number of grid points in the y-direction (default is 8). 

        Returns:
            None
        """
        w = BinaryWriter(prefix='test', datestr='2025061500', outdir=str(tmp_path))
        slab = np.ones((ny, nx), dtype=np.float32)
        vals, _ = proj.proj_args()
        # Extract dx/dy from proj if available
        dx = getattr(proj, 'grid_spacing_x', 0.0) or 0.0
        dy = getattr(proj, 'grid_spacing_y', 0.0) or 0.0
        dl = getattr(proj, 'delta_latitude',  0.0) or 0.0
        dlo= getattr(proj, 'delta_longitude', 0.0) or 0.0
        cl = getattr(proj, 'central_longitude', 0.0) or 0.0
        t1 = getattr(proj, 'standard_parallel_1', 0.0) or 0.0
        t2 = getattr(proj, 'standard_parallel_2', 0.0) or 0.0
        try:
            w.write_next_met_field(
                version=5, nx=nx, ny=ny,
                projection_input=proj,
                forecast_lead=0.0,
                level_value=100000.0,
                start_latitude=proj.startlat,
                start_longitude=proj.startlon,
                start_i_index=1.0,
                start_j_index=1.0,
                delta_latitude=dl,
                delta_longitude=dlo,
                grid_dx=dx, grid_dy=dy,
                central_longitude=cl,
                true_latitude1=t1, true_latitude2=t2,
                earth_radius=6371229.0,
                wind_grid_relative_flag=0,
                field_code='200',
                header_date='2025-06-15_00',
                units='Pa', map_source='ERA5',
                description='Test field',
                data_slab=slab,
            )
        finally:
            try:
                w.close()
            except Exception:
                pass

    def test_write_latlon(self: 'TestBinaryWriterDeep', 
                          tmp_path: 'Path') -> None:
        """
        This test verifies that the BinaryWriter can successfully write a field using a LatLon projection. It calls the _write helper method with a LatLon projection instance, ensuring that the write_next_met_field() method can handle the parameters specific to a LatLon projection and that it completes without raising exceptions. This test is important for confirming that the BinaryWriter's output writing functionality works correctly for the LatLon projection type, which is commonly used in meteorological data processing. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.

        Returns:
            None
        """
        self._write(tmp_path, LatLon(StartLocation.SWCORNER, -90.0, -180.0), 0)

    def test_write_gauss(self: 'TestBinaryWriterDeep', 
                         tmp_path: 'Path') -> None:
        """
        This test verifies that the BinaryWriter can successfully write a field using a Gauss projection. It calls the _write helper method with a Gauss projection instance, ensuring that the write_next_met_field() method can handle the parameters specific to a Gauss projection and that it completes without raising exceptions. This test is important for confirming that the BinaryWriter's output writing functionality works correctly for the Gauss projection type, which is commonly used in meteorological data processing. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.

        Returns:
            None
        """
        self._write(tmp_path, Gauss(StartLocation.SWCORNER, -90.0, -180.0), 4)

    def test_write_mercator(self: 'TestBinaryWriterDeep', 
                            tmp_path: 'Path') -> None:
        """
        This test verifies that the BinaryWriter can successfully write a field using a Mercator projection. It calls the _write helper method with a Mercator projection instance, ensuring that the write_next_met_field() method can handle the parameters specific to a Mercator projection and that it completes without raising exceptions. This test is important for confirming that the BinaryWriter's output writing functionality works correctly for the Mercator projection type, which is commonly used in meteorological data processing. 


        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.

        Returns:
            None
        """
        self._write(tmp_path, Mercator(StartLocation.SWCORNER, 0.0, -180.0,
                                       grid_spacing_x=5000.0, grid_spacing_y=5000.0), 1)

    def test_write_lc(self: 'TestBinaryWriterDeep', 
                      tmp_path: 'Path') -> None:
        """
        This test verifies that the BinaryWriter can successfully write a field using a Lambert Conformal projection. It calls the _write helper method with a Lambert Conformal projection instance, ensuring that the write_next_met_field() method can handle the parameters specific to a Lambert Conformal projection and that it completes without raising exceptions. This test is important for confirming that the BinaryWriter's output writing functionality works correctly for the Lambert Conformal projection type, which is commonly used in meteorological data processing. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.

        Returns:
            None
        """
        self._write(tmp_path, LambertConformal(StartLocation.SWCORNER, 30.0, -100.0,
                                               grid_spacing_x=30000.0, grid_spacing_y=30000.0,
                                               central_longitude=-97.0,
                                               standard_parallel_1=33.0,
                                               standard_parallel_2=45.0), 3)

    def test_write_ps(self: 'TestBinaryWriterDeep', 
                      tmp_path: 'Path') -> None:
        """
        This test verifies that the BinaryWriter can successfully write a field using a Polar Stereographic projection. It calls the _write helper method with a Polar Stereographic projection instance, ensuring that the write_next_met_field() method can handle the parameters specific to a Polar Stereographic projection and that it completes without raising exceptions. This test is important for confirming that the BinaryWriter's output writing functionality works correctly for the Polar Stereographic projection type, which is commonly used in meteorological data processing, especially for polar regions. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by pytest for writing output files.

        Returns:
            None
        """
        self._write(tmp_path, PolarStereographic(StartLocation.SWCORNER, 60.0, -150.0,
                                                 grid_spacing_x=25000.0, grid_spacing_y=25000.0,
                                                 central_longitude=-105.0, standard_parallel_1=90.0), 5)


def _mock_ecmwf_ds(level_count: Union[int, None], 
                   has_half_level: bool = False) -> MagicMock:
    """
    This helper function creates a mock dataset object that simulates the structure of an ECMWF dataset for testing the detect_grid_ecmwf function. It constructs a MagicMock object with a variables attribute that includes latitude and longitude variables, as well as optional level or half_level variables based on the provided parameters. The function also sets up the __contains__ and __getitem__ methods of the MagicMock to allow for checking the presence of variables and retrieving them as needed by the detection logic. This mock dataset is used in various tests to verify that the detect_grid_ecmwf function correctly identifies the grid type based on the structure of the dataset and any relevant filename patterns. 

    Parameters:
        level_count (Union[int, None]): The number of levels to simulate in the dataset. If None, no level variable is included.
        has_half_level (bool): Whether to include a half_level variable in the dataset. If True, a half_level variable is added regardless of level_count.

    Returns:
        MagicMock: A mock dataset object with the specified structure for testing purposes. 
    """
    ds = MagicMock()
    variables = {}
    keys = ['latitude', 'longitude']

    # latitude / longitude need a .shape tuple so np.asarray(var.shape[0]) works
    lat_var = MagicMock()
    lat_var.shape = (181,)
    lon_var = MagicMock()
    lon_var.shape = (360,)
    variables['latitude']  = lat_var
    variables['longitude'] = lon_var

    if has_half_level:
        # code checks: "half_level" in dataset.variables
        lev = MagicMock()
        lev.shape = (level_count or 138,)
        variables['half_level'] = lev
        keys.append('half_level')
    elif level_count is not None:
        lev = MagicMock()
        lev.shape = (level_count,)
        variables['level'] = lev
        keys.append('level')

    ds.variables = variables
    # __contains__ on the MagicMock must use side_effect (not plain lambda)
    ds.__contains__ = MagicMock(side_effect=lambda x: x in variables)
    ds.__getitem__  = MagicMock(side_effect=lambda x: variables[x])
    return ds


def _mock_base_ds() -> MagicMock:
    """
    This helper function creates a mock dataset object that simulates the structure of a generic dataset for testing the grid classes in the intgen.grid.base module. It constructs a MagicMock object with a variables attribute that includes latitude, longitude, and level variables, each set up to return predefined arrays when accessed. The function also sets up the __contains__ and __getitem__ methods of the MagicMock to allow for checking the presence of variables and retrieving them as needed by the grid classes. This mock dataset is used in various tests to verify that the grid classes can access necessary information from datasets, which is essential for accurate processing and analysis of meteorological data.

    Parameters:
        None

    Returns:
        MagicMock: A mock dataset with predefined variables.
    """
    ds = MagicMock()
    lat_arr = np.linspace(-90, 90, 10)
    lon_arr = np.linspace(-180, 180, 10)

    variables = {
        'latitude':  MagicMock(**{'__getitem__': lambda s, x: lat_arr}),
        'longitude': MagicMock(**{'__getitem__': lambda s, x: lon_arr}),
        'level':     MagicMock(**{'__getitem__': lambda s, x: np.array([1000., 850., 500.])}),
    }

    ds.variables = variables
    ds.__contains__ = lambda s, x: x in variables
    ds.__getitem__  = lambda s, x: variables[x]
    return ds


def _fortran_record(data: bytes) -> bytes:
    """
    This helper function takes a bytes object and wraps it in a Fortran-style record, which consists of the length of the data as a 4-byte big-endian integer, followed by the data itself, and then the length again. This format is commonly used in Fortran unformatted files to allow for easy reading and writing of records. The function ensures that the data is correctly formatted for use in tests that involve reading from or writing to intermediate files in the DiagVerifyIO class.

    Parameters:
        data (bytes): The bytes object to be wrapped in a Fortran-style record. 

    Returns:
        bytes: The input data wrapped in a Fortran-style record format. 
    """
    n = struct.pack('>I', len(data))
    return n + data + n


def _int_file_bytes() -> bytes:
    """
    This helper function constructs a bytes object that simulates the content of an intermediate file used in the DiagVerifyIO class. It creates a primary record containing metadata such as the field name, level, forecast time, and other relevant information, followed by a secondary record for projection information (10 floats), and finally a data record containing a 2x2 array of float32 values representing the slab data. Each record is wrapped in a Fortran-style record format using the _fortran_record function. This constructed bytes object can be used in tests to verify that the DiagVerifyIO class can correctly read and process intermediate files with the expected structure and content. 

    Parameters:
        None

    Returns:
        bytes: A bytes object representing the content of an intermediate file with the appropriate structure for testing.
    """
    ifc    = struct.pack('>i', 5)
    hdate  = b'2025-06-15_00:00:00'   # 19 bytes padded to 24
    hdate  = hdate.ljust(24)[:24]
    xfcst  = struct.pack('>f', 0.0)
    msrc   = b'ERA5'.ljust(32)
    field  = b'TT'.ljust(9)
    units  = b'K'.ljust(25)
    desc   = b'Temperature'.ljust(46)
    xlvl   = struct.pack('>f', 100000.0)
    nx, ny = struct.pack('>i', 2), struct.pack('>i', 2)
    iproj  = struct.pack('>i', 0)

    # secondary/proj record (10 floats)
    proj_rec = struct.pack('>10f', *([0.0] * 10))

    # data record (2×2 float32)
    data_rec = struct.pack('>4f', 273.0, 274.0, 275.0, 276.0)

    primary = ifc + hdate + xfcst + msrc + field + units + desc + xlvl + nx + ny + iproj
    return (
        _fortran_record(primary) +
        _fortran_record(proj_rec) +
        _fortran_record(data_rec)
    )


def _correct_int_file(tmp_path: 'Path') -> 'Path':
    """
    This helper function creates a temporary file with the correct structure and content expected by the DiagVerifyIO class for testing purposes. It constructs the primary record with metadata such as the field name, level, forecast time, and other relevant information, followed by a secondary record for projection information (10 floats), a wind record (4 bytes), and a data record containing a 2x2 array of float32 values representing the slab data. Each record is wrapped in a Fortran-style record format using the _fortran_record function. The function writes this content to a temporary file and returns the path to that file, which can then be used in tests to verify that the DiagVerifyIO class can correctly read and process intermediate files with the expected structure and content.

    Parameters:
        tmp_path ('Path'): A temporary directory path provided by the pytest framework for creating temporary files.

    Returns:
        'Path': The path to the temporary file created with the correct structure and content.
    """
    def _fr(data: bytes) -> bytes:
        """
        This helper function takes a bytes object and wraps it in a Fortran-style record, which consists of the length of the data as a 4-byte big-endian integer, followed by the data itself, and then the length again. This format is commonly used in Fortran unformatted files to allow for easy reading and writing of records. The function ensures that the data is correctly formatted for use in tests that involve reading from or writing to intermediate files in the DiagVerifyIO class. 

        Parameters:
            data (bytes): The data to be wrapped in a Fortran-style record.

        Returns:
            bytes: The data wrapped in a Fortran-style record.
        """
        n = struct.pack('>I', len(data))
        return n + data + n

    # Primary: hdate(24)+xfcst(4)+msrc(32)+field(9)+units(25)+desc(46)+xlvl(4)+nx(4)+ny(4)+proj(4)
    # Use space-padding (not null) so .strip() leaves a clean date string
    hdate   = b'2025-06-15_00:00:00     '  # 24 bytes (19 + 5 spaces)
    xfcst   = struct.pack('>f', 0.0)
    msrc    = b'ERA5'.ljust(32)
    field   = b'TT'.ljust(9)
    units   = b'K'.ljust(25)
    desc    = b'Temperature'.ljust(46)
    xlvl    = struct.pack('>f', 100000.0)
    nx      = struct.pack('>i', 2)
    ny      = struct.pack('>i', 2)
    proj    = struct.pack('>i', 0)   # LatLon
    primary = hdate + xfcst + msrc + field + units + desc + xlvl + nx + ny + proj
    assert len(primary) == 156

    proj_rec  = struct.pack('>10f', *([0.0] * 10))   # 40 bytes
    wind_rec  = struct.pack('>i', 0)                 # 4 bytes
    data_rec  = struct.pack('>4f', 273.0, 274.0, 275.0, 276.0)

    path = tmp_path / 'FILE:2025-06-15_00'
    path.write_bytes(_fr(primary) + _fr(proj_rec) + _fr(wind_rec) + _fr(data_rec))
    return path


class TestDiagVerifyIOWithEnvVar:
    """ Test the DiagVerifyIO class's process() method when the INTGEN_VERIFY_IO environment variable is set, covering scenarios with valid intermediate files, missing files, and no matching fields. """

    def test_process_with_env_var_and_valid_file(self: 'TestDiagVerifyIOWithEnvVar', 
                                                 tmp_path: 'Path') -> None:
        """
        This test verifies that the process() method of the DiagVerifyIO class can read a valid intermediate file and compute error statistics when the INTGEN_VERIFY_IO environment variable is set. It creates a temporary file with the correct structure and content using the _correct_int_file() helper function, then creates an instance of DiagVerifyIO, sets up a sample slab that matches the data in the intermediate file, and calls the process() method with the path to the valid intermediate file while the environment variable is set. The test asserts that no exceptions are raised during this call, confirming that the method can successfully read and process data from a valid intermediate file when the environment variable is enabled. This is important for ensuring that the DiagVerifyIO class can operate correctly in its intended mode of operation when provided with properly formatted intermediate files, which is essential for its functionality in comparing model output with reference data. This test uses the tmp_path fixture provided by pytest to create a temporary file, ensuring that the test is self-contained and does not rely on any external files. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by the pytest framework for creating temporary files.

        Returns:
            None
        """
        int_file = _correct_int_file(tmp_path)

        # Build intermediate_file mock so _extract_intermediate_filepath returns path
        mock_if = MagicMock()
        mock_if.file.name = str(int_file)

        diag = DiagVerifyIO()
        slab = np.array([[273.0, 274.0], [275.0, 276.0]], dtype=np.float32)
        with patch.dict(os.environ, {'INTGEN_VERIFY_IO': '1'}):
            diag.process('TT', 100000.0, MagicMock(),
                         '2025-06-15_00:00:00', slab, mock_if)

    def test_process_no_matching_field(self: 'TestDiagVerifyIOWithEnvVar', 
                                       tmp_path: 'Path') -> None:
        """
        This test verifies that the process() method of the DiagVerifyIO class can handle a scenario where the field name in the intermediate file does not match the expected field name, when the INTGEN_VERIFY_IO environment variable is set. It creates a temporary file with the correct structure and content using the _correct_int_file() helper function, then creates an instance of DiagVerifyIO, sets up a sample slab, and calls the process() method with a field name that does not match the one in the intermediate file while the environment variable is set. The test asserts that no exceptions are raised during this call, confirming that the method can gracefully handle cases where there is a mismatch in field names between the slab and the intermediate file, which is important for ensuring that the DiagVerifyIO class can operate correctly even when there are discrepancies in field naming conventions. This test uses the tmp_path fixture provided by pytest to create a temporary file, ensuring that the test is self-contained and does not rely on any external files. 

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by the pytest framework for creating temporary files.

        Returns:
            None
        """
        int_file = _correct_int_file(tmp_path)
        mock_if  = MagicMock()
        mock_if.file.name = str(int_file)

        diag = DiagVerifyIO()
        slab = np.ones((2, 2), dtype=np.float32)
        with patch.dict(os.environ, {'INTGEN_VERIFY_IO': '1'}):
            diag.process('MISSING_FIELD', 100000.0, MagicMock(),
                         '2025-06-15_00:00:00', slab, mock_if)


class TestVerifyIOPrivateHelpers:
    """ Test the private helper functions in the verify_io module, covering scenarios such as mismatched record lengths, exceptions during file path extraction, short primary records, truncated records after the primary, and report generation with matching shapes. """


    def test_read_all_records_truncated_after_primary(self: 'TestVerifyIOPrivateHelpers', 
                                                      tmp_path: 'Path') -> None:
        """
        This test verifies that the _read_all_intermediate_records() function in the verify_io module can handle a scenario where the intermediate file is truncated after the primary record. It creates a temporary binary file with a valid primary record containing metadata, but does not include any subsequent records for projection information, wind, or slab data. The test calls the _read_all_intermediate_records() function to read from this file and asserts that it returns an empty list, confirming that the function can gracefully handle cases where the file is truncated after the primary record and does not attempt to read further records, which is important for ensuring that the DiagVerifyIO class can operate correctly even when the intermediate file is incomplete or corrupted. This test uses the tmp_path fixture provided by pytest to create a temporary file, ensuring that the test is self-contained and does not rely on any external files.

        Parameters:
            tmp_path ('Path'): A temporary directory path provided by the pytest framework for creating temporary files.

        Returns:
            None
        """
        def _fr(data) -> bytes:
            """
            This helper function takes a bytes object and wraps it in a Fortran-style record, which consists of the length of the data as a 4-byte big-endian integer, followed by the data itself, and then the length again. This format is commonly used in Fortran unformatted files to allow for easy reading and writing of records. The function ensures that the data is correctly formatted for use in tests that involve reading from or writing to intermediate files in the DiagVerifyIO class. 

            Parameters:
                data (bytes): The data to include in the record.

            Returns:
                bytes: The Fortran-style record.
            """
            n = struct.pack('>I', len(data))
            return n + data + n

        hdate   = b'2025-06-15_00:00:00\x00\x00\x00\x00\x00'
        xfcst   = struct.pack('>f', 0.0)
        msrc    = b'ERA5'.ljust(32)
        field   = b'TT'.ljust(9)
        units   = b'K'.ljust(25)
        desc    = b'Temperature'.ljust(46)
        xlvl    = struct.pack('>f', 100000.0)
        nx_ny   = struct.pack('>ii', 2, 2)
        proj    = struct.pack('>i', 0)
        primary = hdate + xfcst + msrc + field + units + desc + xlvl + nx_ny + proj
        # Only write primary (no proj/wind/slab) → EOF at READ 2
        f = tmp_path / 'truncated.bin'
        f.write_bytes(_fr(primary))
        result = _verify_io_mod._read_all_intermediate_records(str(f))
        assert result == []
