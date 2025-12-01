#!/usr/bin/env python3
"""
Test writer ordering: write a synthetic uniquely-valued slab through
BinaryWriter, read it back using Fortran record reader logic and compare
ordering (Fortran vs C), endianness, and element-wise equality.

Run: python3 scripts/test_writer_order.py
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
    # basic check
    try:
        tsize = struct.unpack('>I', trailer)[0]
        if tsize != size:
            print('[test] warning: trailer size mismatch')
    except Exception:
        pass
    return payload


def main():
    outdir = './output'
    os.makedirs(outdir, exist_ok=True)

    nx = 7
    ny = 5
    # make unique values easily readable: value = i*1000 + j
    src = np.zeros((ny, nx), dtype=np.float32)
    for i in range(ny):
        for j in range(nx):
            src[i, j] = float(i * 1000 + j)

    print('[test] source array (ny,nx)=', src.shape)
    print(src)

    # instantiate writer
    prefix = 'TEST'
    datestr = '20250101_00'
    writer = BinaryWriter(prefix, datestr, outdir=outdir)

    # Call write_next_met_field with minimal sane metadata.
    # Use iproj=0 (latlon fallback), and simple numeric params.
    status = writer.write_next_met_field(
        5,  # version
        nx,
        ny,
        0,  # iproj
        0.0,  # xfcst
        0.0,  # xlvl
        0.0,  # startlat
        0.0,  # startlon
        1.0,  # start_i_index
        1.0,  # start_j_index
        1.0,  # delta_latitude
        1.0,  # delta_longitude
        1.0,  # grid_spacing_x
        1.0,  # grid_spacing_y
        0.0,  # central_longitude
        0.0,  # standard_parallel_1
        0.0,  # standard_parallel_2
        6371229.0,  # earth_radius
        0,  # is_wind_grid_rel
        'TST',  # field
        '2025-01-01_00',  # hdate
        'unit',  # units
        'map',  # map_source
        'desc',  # desc
        src,
    )

    writer.close()
    fname = os.path.join(outdir, prefix + ':' + datestr)
    print('[test] wrote file:', fname, ' status=', status)

    # Read back
    with open(fname, 'rb') as f:
        entries = []
        while True:
            rec = _read_fortran_record(f)
            if rec is None:
                break
            # try to parse primary header by size: minimal 156 bytes
            if len(rec) >= 156:
                # parse primary fields similar to verify_io
                try:
                    hdate = rec[0:24].decode('utf-8', errors='ignore').strip()
                    xfcst = struct.unpack('>f', rec[24:28])[0]
                    map_source = rec[28:60].decode('utf-8', errors='ignore').strip()
                    field = rec[60:69].decode('utf-8', errors='ignore').strip()
                    units = rec[69:94].decode('utf-8', errors='ignore').strip()
                    desc = rec[94:140].decode('utf-8', errors='ignore').strip()
                    xlvl = struct.unpack('>f', rec[140:144])[0]
                    nx_r = struct.unpack('>i', rec[144:148])[0]
                    ny_r = struct.unpack('>i', rec[148:152])[0]
                    proj_code = struct.unpack('>i', rec[152:156])[0]
                except Exception:
                    continue
                # read proj args, wind args, slab
                proj_rec = _read_fortran_record(f)
                wind_rec = _read_fortran_record(f)
                slab_rec = _read_fortran_record(f)
                if slab_rec is None:
                    print('[test] no slab record')
                    break
                count = nx_r * ny_r
                arr = np.frombuffer(slab_rec, dtype='>f4', count=count)
                arr_f = arr.reshape((ny_r, nx_r), order='F')
                arr_c = arr.reshape((ny_r, nx_r), order='C')
                entries.append({'field': field, 'hdate': hdate, 'nx': nx_r, 'ny': ny_r, 'arr_f': arr_f, 'arr_c': arr_c})

    if not entries:
        print('[test] no entries parsed')
        return

    ent = entries[-1]
    print('[test] parsed field:', ent['field'], ' hdate:', ent['hdate'])
    print('[test] read (Fortran-order reshape)')
    print(ent['arr_f'])
    print('[test] read (C-order reshape)')
    print(ent['arr_c'])

    # compare
    src_arr = src
    read_f = ent['arr_f']
    read_c = ent['arr_c']

    def compare(a, b, label):
        # Handle mismatched shapes by attempting a single transpose on one
        # side. If shapes are still incompatible, skip the numeric compare
        # and report shapes.
        trans_note = ''
        a2 = a
        b2 = b
        if a.shape != b.shape:
            if a.T.shape == b.shape:
                a2 = a.T
                trans_note = ' (transposed a)'
            elif b.T.shape == a.shape:
                b2 = b.T
                trans_note = ' (transposed b)'
            else:
                print(f'[test] compare {label}: shape mismatch {a.shape} vs {b.shape}, skipping numeric comparison')
                return False

        equal = np.allclose(a2, b2, atol=1e-6, rtol=0)
        diff = a2 - b2
        print(f'[test] compare {label}{trans_note}: equal={equal} min/max/mean/std {np.min(diff):.6g}/{np.max(diff):.6g}/{np.mean(diff):.6g}/{np.std(diff):.6g}')
        return equal

    eq_f = compare(src_arr, read_f, 'src vs read_fortran')
    eq_c = compare(src_arr, read_c, 'src vs read_c')

    # also check if src transposed equals any
    tsrc = src_arr.T
    eq_t_f = compare(tsrc, read_f, 'src.T vs read_fortran')
    eq_t_c = compare(tsrc, read_c, 'src.T vs read_c')

    print('[test] summary: eq_f=', eq_f, ' eq_c=', eq_c, ' eq_t_f=', eq_t_f, ' eq_t_c=', eq_t_c)


if __name__ == '__main__':
    main()
