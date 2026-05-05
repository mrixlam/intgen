#!/usr/bin/env python3

"""
IntGen Test Suite: BinaryWriter Ordering and Roundtrip

This test verifies that the `BinaryWriter` class correctly writes 2-D slab data in the expected order and format. It creates a uniquely-valued 2-D array, writes it using `BinaryWriter`, and then reads the resulting Fortran-unformatted records to reconstruct the slab. The test asserts that the reconstructed array matches the original values and shape, ensuring that the writer's ordering and record structure are correct. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
from __future__ import annotations

import os
import struct
import numpy as np
from typing import Optional, BinaryIO
from pathlib import Path
from intgen.core.spec_output import BinaryWriter


def _read_fortran_record(f: BinaryIO) -> Optional[bytes]:
    """
    This helper function reads a single Fortran-unformatted record from the given binary file object. It expects the record to be structured with a 4-byte big-endian integer indicating the byte count of the payload, followed by the payload bytes, and then another 4-byte big-endian integer as a trailing byte count (which may be ignored for this test). The function returns the payload bytes if the record is successfully read, or `None` if the end of the file is reached or if the record cannot be read properly. 

    Parameters:
        f (BinaryIO): Open binary file object positioned at the start of a record.

    Returns:
        Optional[bytes]: The payload bytes, or `None` if the record could not be read.
    """
    length_header_bytes = f.read(4)
    if not length_header_bytes or len(length_header_bytes) < 4:
        return None
    record_byte_count = struct.unpack('>I', length_header_bytes)[0]
    payload = f.read(record_byte_count)
    trailing_length_bytes = f.read(4)
    try:
        trailing_byte_count = struct.unpack('>I', trailing_length_bytes)[0]
        # trailer mismatch is non-fatal for the test
        _ = trailing_byte_count
    except Exception:
        pass
    return payload


def test_writer_order_roundtrip(tmp_path: Path) -> None:
    """
    This test verifies that the `BinaryWriter` correctly writes a 2-D slab of data in the expected order and format. It creates a uniquely-valued 2-D array, writes it using `BinaryWriter`, and then reads the resulting Fortran-unformatted records to reconstruct the slab. The test asserts that the reconstructed array matches the original values and shape, ensuring that the writer's ordering and record structure are correct. 

    Parameters:
        tmp_path (Path): Temporary directory provided by pytest for output files.

    Returns:
        None
    """
    nx = 7
    ny = 5
    source_slab = np.zeros((ny, nx), dtype=np.float32)
    for row_index in range(ny):
        for col_index in range(nx):
            source_slab[row_index, col_index] = float(row_index * 1000 + col_index)

    outdir = str(tmp_path)
    prefix = 'TEST'
    datestr = '20250101_00'
    writer = BinaryWriter(prefix, datestr, outdir=outdir)

    status = writer.write_next_met_field(
        version=5,
        nx=nx,
        ny=ny,
        projection_input=0,
        forecast_lead=0.0,
        level_value=0.0,
        start_latitude=0.0,
        start_longitude=0.0,
        start_i_index=1.0,
        start_j_index=1.0,
        delta_latitude=1.0,
        delta_longitude=1.0,
        grid_dx=1.0,
        grid_dy=1.0,
        central_longitude=1.0,
        true_latitude1=0.0,
        true_latitude2=0.0,
        earth_radius=6371229.0,
        wind_grid_relative_flag=0,
        field_code='TST',
        header_date='2025-01-01_00',
        units='unit',
        map_source='map',
        description='desc',
        data_slab=source_slab,
    )
    writer.close()

    assert status == 0

    output_file_path = os.path.join(outdir, prefix + ':' + datestr)
    assert os.path.exists(output_file_path)

    with open(output_file_path, 'rb') as f:
        reconstructed_array = None
        while True:
            raw_record_bytes = _read_fortran_record(f)
            if raw_record_bytes is None:
                break
            # try parse primary header (min size 156)
            if len(raw_record_bytes) < 156:
                continue
            try:
                written_nx = struct.unpack('>i', raw_record_bytes[144:148])[0]
                written_ny = struct.unpack('>i', raw_record_bytes[148:152])[0]
            except Exception:
                continue

            # skip proj args + wind args
            _ = _read_fortran_record(f)
            _ = _read_fortran_record(f)
            slab_record_bytes = _read_fortran_record(f)
            if slab_record_bytes is None:
                break

            element_count = written_nx * written_ny
            reshaped_slab = np.frombuffer(slab_record_bytes, dtype='>f4', count=element_count)
            reshaped_slab = reshaped_slab.reshape((written_ny, written_nx), order='C')
            reconstructed_array = reshaped_slab

    assert reconstructed_array is not None
    assert reconstructed_array.shape == source_slab.shape
    assert np.allclose(reconstructed_array, source_slab, atol=1e-6, rtol=0)
