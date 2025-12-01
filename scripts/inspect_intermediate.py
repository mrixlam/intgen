#!/usr/bin/env python3
"""
Inspect WPS-style intermediate binary files produced by this project.

Usage:
  python scripts/inspect_intermediate.py <file> [--dump <out.npy>]

The script will read Fortran-unformatted records (big-endian) and
parse the primary header, projection header, wind flag, and the
main FP32 slab. It prints basic metadata and simple statistics for the
first field encountered.

This is a diagnostic helper intended for quick investigation when
downstream tools (e.g. MPAS) fail to read the intermediate files.
"""

import struct
import sys
import argparse
import numpy as np
from intgen.visualization.process_int import IntermediateProcessor


def inspect_file(path, dump=None):
    proc = IntermediateProcessor()
    field_idx = 0
    for arr, primary in proc.iterate_fields(path, mask_sentinel=True):
        field_idx += 1
        print(f"\nField #{field_idx}:")
        for k, v in primary.items():
            print(f'  {k}: {v}')
        try:
            print(f'  Slab shape (ny, nx): {arr.shape}')
            print('  Slab stats: min=%g max=%g mean=%g' % (float(np.nanmin(arr)), float(np.nanmax(arr)), float(np.nanmean(arr))))
            if dump:
                np.save(dump.replace('.npy', f'.field{field_idx}.npy'), arr)
                print('  Saved slab to', dump)
        except Exception as e:
            print('  Failed to compute slab stats:', e)
            continue


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Inspect intermediate WPS binary file')
    p.add_argument('file', help='Intermediate binary filename')
    p.add_argument('--dump', help='Save slab as .npy file')
    args = p.parse_args()
    inspect_file(args.file, dump=args.dump)
