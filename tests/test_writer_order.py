#!/usr/bin/env python3
"""
Pytest for BinaryWriter ordering/roundtrip.

This test writes a small uniquely-valued slab with `BinaryWriter`, reads
the produced Fortran-unformatted records and verifies the written slab
matches the original when reshaped with C-order and interpreted as
big-endian float32.
"""
from __future__ import annotations

import os
import struct
import numpy as np
from intgen.core.spec_output import BinaryWriter


def _read_fortran_record(f):
    hdr = f.read(4)
    if not hdr or len(hdr) < 4:
        return None
    size = struct.unpack('>I', hdr)[0]
    payload = f.read(size)
    trailer = f.read(4)
    try:
        tsize = struct.unpack('>I', trailer)[0]
        # trailer mismatch is non-fatal for the test
        _ = tsize
    except Exception:
        pass
    return payload


def test_writer_order_roundtrip(tmp_path):
    nx = 7
    ny = 5
    src = np.zeros((ny, nx), dtype=np.float32)
    for i in range(ny):
        for j in range(nx):
            src[i, j] = float(i * 1000 + j)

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
        data_slab=src,
    )
    writer.close()

    assert status == 0

    fname = os.path.join(outdir, prefix + ':' + datestr)
    assert os.path.exists(fname)

    with open(fname, 'rb') as f:
        parsed = None
        while True:
            rec = _read_fortran_record(f)
            if rec is None:
                break
            # try parse primary header (min size 156)
            if len(rec) < 156:
                continue
            try:
                nx_r = struct.unpack('>i', rec[144:148])[0]
                ny_r = struct.unpack('>i', rec[148:152])[0]
            except Exception:
                continue

            # skip proj args + wind args
            _ = _read_fortran_record(f)
            _ = _read_fortran_record(f)
            slab_rec = _read_fortran_record(f)
            if slab_rec is None:
                break

            count = nx_r * ny_r
            arr = np.frombuffer(slab_rec, dtype='>f4', count=count)
            arr = arr.reshape((ny_r, nx_r), order='C')
            parsed = arr

    assert parsed is not None
    assert parsed.shape == src.shape
    assert np.allclose(parsed, src, atol=1e-6, rtol=0)
