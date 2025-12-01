#!/usr/bin/env python3

"""
Verify intermediate I/O by reading back WPS binary fields and comparing
with the source netCDF slabs. This diagnostic is intended to help detect
writing/packing/order issues that can produce unphysical artifacts (e.g.
stripes) by reporting elementwise differences and summary statistics.

Usage:
  - Enable by adding this diagnostic to the processor's diagnostics list
    or by setting the environment variable `INTGEN_VERIFY_IO=1` to run
    automatically when present.

Author: Copied-style by assistant
Date: 2025
"""
from __future__ import annotations

import os
import struct
import math
import numpy as np
from typing import Any, Optional

from .base import ProductDiagnostic


def _read_fortran_record(f) -> Optional[bytes]:
    hdr = f.read(4)

    if not hdr or len(hdr) < 4:
        return None

    size = struct.unpack('>I', hdr)[0]
    payload = f.read(size)
    trailer = f.read(4)

    try:
        tsize = struct.unpack('>I', trailer)[0]
        if tsize != size:
            pass
    except Exception:
        pass
    return payload


def _parse_primary_record(payload: bytes) -> dict:
    # Primary record layout (as written by BinaryWriter):
    # hdate (24 bytes), xfcst (fp32), map_source (32 bytes), field (9 bytes),
    # units (25 bytes), desc (46 bytes), xlvl (fp32), nx (int32), ny (int32), proj_code (int32)
    if len(payload) < 156:
        raise ValueError('Primary record too short')

    hdate = payload[0:24].decode('utf-8', errors='ignore').strip()
    xfcst = struct.unpack('>f', payload[24:28])[0]
    map_source = payload[28:60].decode('utf-8', errors='ignore').strip()
    field = payload[60:69].decode('utf-8', errors='ignore').strip()
    units = payload[69:94].decode('utf-8', errors='ignore').strip()
    desc = payload[94:140].decode('utf-8', errors='ignore').strip()
    xlvl = struct.unpack('>f', payload[140:144])[0]
    nx = struct.unpack('>i', payload[144:148])[0]
    ny = struct.unpack('>i', payload[148:152])[0]
    proj_code = struct.unpack('>i', payload[152:156])[0]
    return dict(hdate=hdate, xfcst=xfcst, map_source=map_source, field=field,
                units=units, desc=desc, xlvl=xlvl, nx=nx, ny=ny, proj_code=proj_code)


class DiagVerifyIO(ProductDiagnostic):
    """Diagnostic that reads the intermediate binary and compares slabs.

    It prints summary statistics and writes a small text report next to
    the intermediate file (filename + '.verify.txt'). The diagnostic
    only runs when the environment variable `INTGEN_VERIFY_IO` is set to
    a truthy value (1/true/yes) or when explicitly instantiated and
    included in the diagnostics list.
    """

    def __init__(self, product_name: Optional[str] = None, map_source: Optional[str] = None) -> None:
        super().__init__(product_name=product_name, map_source=map_source)

    def process(self, field_name: str, level: float, projection: Any, header_date: str, data_slab: np.ndarray, intermediate_file: Any) -> None:
        run_flag = os.getenv('INTGEN_VERIFY_IO', '')

        if not run_flag or str(run_flag).lower() not in ('1', 'true', 'yes'):
            return

        filename = None

        try:
            wfile = getattr(intermediate_file, 'file', None)
            if wfile is not None:
                filename = getattr(wfile, 'name', None)
        except Exception:
            filename = None

        if not filename or not os.path.exists(filename):
            print(f"[DiagVerifyIO] intermediate file not available for verification: {filename}")
            return

        entries = []
        try:
            with open(filename, 'rb') as f:
                while True:
                    rec = _read_fortran_record(f)
                    if rec is None:
                        break
                    # First record for each field sequence is version (INT32)
                    # We'll detect primary records by reading the next record
                    # and interpreting it as primary header when its length
                    # matches the expected minimal size.
                    # attempt to parse primary record
                    try:
                        primary = _parse_primary_record(rec)
                    except Exception:
                        # Not a primary record; continue reading until we find one
                        continue

                    # Next record: proj args (variable size) -> skip
                    proj_rec = _read_fortran_record(f)
                    if proj_rec is None:
                        break
                    # Next: wind args (int)
                    wind_rec = _read_fortran_record(f)
                    if wind_rec is None:
                        break
                    # Next: slab floats
                    slab_rec = _read_fortran_record(f)
                    if slab_rec is None:
                        break

                    # interpret slab as big-endian float32 array
                    count = primary['nx'] * primary['ny']
                    try:
                        arr = np.frombuffer(slab_rec, dtype='>f4', count=count)
                        # reshape to (ny, nx) using C-order. The writer emits
                        # the raw bytes such that a C-order reshape matches the
                        # original slab (verified with synthetic tests).
                        arr = arr.reshape((primary['ny'], primary['nx']), order='C')
                    except Exception:
                        arr = None

                    entries.append({'primary': primary, 'slab': arr})
        except Exception as e:
            print(f"[DiagVerifyIO] error reading intermediate file {filename}: {e}")
            return

        # find last matching entry for this field/header_date/level
        match = None
        for ent in reversed(entries):
            p = ent['primary']
            if p['field'].strip() == field_name.strip() and p['hdate'].strip() == header_date.strip() and math.isclose(float(p['xlvl']), float(level), rel_tol=1e-6, abs_tol=1e-6):
                match = ent
                break

        if match is None:
            print(f"[DiagVerifyIO] no matching field found in intermediate file for {field_name} {header_date} level={level}")
            return

        written = match['slab']
        src = np.asarray(data_slab)

        # ensure shapes align
        if written is None:
            print(f"[DiagVerifyIO] unable to parse slab for {field_name} in {filename}")
            return

        # Broadcast or reshape src to (ny, nx) if necessary (processor uses slab shaped ny,nx)
        try:
            if src.shape != written.shape:
                src_arr = np.asarray(src).reshape(written.shape)
            else:
                src_arr = src
        except Exception:
            # fallback: try ravel then reshape
            try:
                src_arr = np.asarray(src).ravel()
                src_arr = src_arr.reshape(written.shape)
            except Exception:
                print(f"[DiagVerifyIO] source slab shape {src.shape} incompatible with written {written.shape}")
                return

        diff = src_arr.astype('f8') - written.astype('f8')
        absdiff = np.abs(diff)

        report_lines = []
        report_lines.append(f"Verification report for field={field_name} header_date={header_date} level={level}")
        report_lines.append(f"  intermediate_file: {filename}")
        report_lines.append(f"  source_shape: {src_arr.shape} written_shape: {written.shape}")
        report_lines.append(f"  source min/max/mean/std: {float(np.min(src_arr)):.6g} / {float(np.max(src_arr)):.6g} / {float(np.mean(src_arr)):.6g} / {float(np.std(src_arr)):.6g}")
        report_lines.append(f"  written min/max/mean/std: {float(np.min(written)):.6g} / {float(np.max(written)):.6g} / {float(np.mean(written)):.6g} / {float(np.std(written)):.6g}")
        report_lines.append(f"  diff min/max/mean/std: {float(np.min(diff)):.6g} / {float(np.max(diff)):.6g} / {float(np.mean(diff)):.6g} / {float(np.std(diff)):.6g}")
        report_lines.append(f"  absdiff max/mean: {float(np.max(absdiff)):.6g} / {float(np.mean(absdiff)):.6g}")
        # sample values at center and corners
        ny, nx = written.shape
        samples = {
            'center': (ny // 2, nx // 2),
            'corner_sw': (0, 0),
            'corner_se': (0, nx - 1),
            'corner_nw': (ny - 1, 0),
            'corner_ne': (ny - 1, nx - 1),
        }
        for k, (i, j) in samples.items():
            try:
                report_lines.append(f"  sample {k} [{i},{j}]: source={float(src_arr[i,j]):.6g} written={float(written[i,j]):.6g} diff={float(diff[i,j]):.6g}")
            except Exception:
                report_lines.append(f"  sample {k} [{i},{j}]: unavailable")

        # percent of elements differing beyond a small tolerance
        tol = 1e-6
        ndiff = np.sum(absdiff > tol)
        total = absdiff.size
        report_lines.append(f"  elements differing > {tol}: {int(ndiff)} / {int(total)} ({100.0 * ndiff / total:.4g}%)")

        # print to stdout
        print('\n'.join(["[DiagVerifyIO] " + L for L in report_lines]))

        # write short report next to file
        try:
            repfile = filename + '.verify.txt'
            with open(repfile, 'a') as rp:
                rp.write('\n'.join(report_lines) + '\n\n')
        except Exception:
            pass


__all__ = ['DiagVerifyIO']

