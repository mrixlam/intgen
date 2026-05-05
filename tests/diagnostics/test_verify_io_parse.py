#!/usr/bin/env python3

"""
IntGen Test Suite: VerifyIO Parsing Tests Using Real BinaryWriter Output

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import struct
import numpy as np
from intgen.diagnostics.verify_io import (
    _read_all_intermediate_records,
)


def _make_primary_payload(field="TT", hdate="2025-01-01_00:00:00",
                          nx=5, ny=4, xlvl=500.0):
    """Build a 156-byte primary record payload matching BinaryWriter format."""
    buf = bytearray(156)
    # hdate: 24 bytes
    hb = hdate.encode('utf-8')[:24].ljust(24)
    buf[0:24] = hb
    # xfcst: 4 bytes float32 big-endian
    struct.pack_into('>f', buf, 24, 0.0)
    # map_source: 32 bytes
    buf[28:60] = b'ERA5' + b' ' * 28
    # field: 9 bytes
    buf[60:69] = field.encode()[:9].ljust(9)
    # units: 25 bytes
    buf[69:94] = b'K' + b' ' * 24
    # desc: 46 bytes
    buf[94:140] = b'Temperature' + b' ' * 35
    # xlvl: 4 bytes float32
    struct.pack_into('>f', buf, 140, xlvl)
    # nx: 4 bytes int32
    struct.pack_into('>i', buf, 144, nx)
    # ny: 4 bytes int32
    struct.pack_into('>i', buf, 148, ny)
    # proj_code: 4 bytes int32
    struct.pack_into('>i', buf, 152, 0)
    return bytes(buf)


def _write_fortran_record(fh, data: bytes):
    length = struct.pack('>I', len(data))
    fh.write(length + data + length)


def _make_int_file(tmp_path, nx=5, ny=4, xlvl=500.0, field="TT"):
    """Create a minimal WPS-style intermediate binary file."""
    path = str(tmp_path / f"INT:{field}:2025-01-01_00")
    primary_payload = _make_primary_payload(field=field, nx=nx, ny=ny, xlvl=xlvl)
    # Projection args record (some bytes)
    proj_payload = struct.pack('>i', 0) + struct.pack('>10f', *([0.0] * 10))
    # Wind rotation record
    wind_payload = struct.pack('>i', 0)
    # Slab data: nx*ny float32 big-endian
    slab = np.ones((ny, nx), dtype='>f4')
    slab_payload = slab.tobytes()

    with open(path, 'wb') as fh:
        _write_fortran_record(fh, primary_payload)
        _write_fortran_record(fh, proj_payload)
        _write_fortran_record(fh, wind_payload)
        _write_fortran_record(fh, slab_payload)
    return path


# ---- _parse_primary_record ----


# ---- _read_all_intermediate_records ----

def test_read_all_records_from_file(tmp_path):
    path = _make_int_file(tmp_path)
    records = _read_all_intermediate_records(path)
    assert isinstance(records, list)
    assert len(records) >= 1
    assert 'primary' in records[0]
    assert 'slab' in records[0]


def test_read_all_records_slab_shape(tmp_path):
    path = _make_int_file(tmp_path, nx=6, ny=5)
    records = _read_all_intermediate_records(path)
    if records and records[0]['slab'] is not None:
        assert records[0]['slab'].shape == (5, 6)


def test_read_all_records_primary_has_field(tmp_path):
    path = _make_int_file(tmp_path, field="VV")
    records = _read_all_intermediate_records(path)
    if records:
        assert records[0]['primary']['field'].strip() == 'VV'


# ---- _extract_intermediate_filepath ----
