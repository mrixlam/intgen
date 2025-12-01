#!/usr/bin/env python3
"""
Compare grid dimensions and coordinates between an intermediate WPS binary
and an ERA5 NetCDF file. Prints header/projection info from the intermediate
binary and attempts to find latitude/longitude coordinates in the NetCDF
for comparison.

Usage:
  python scripts/compare_grids.py --int output/ERA5:2025-01-01_00 [--nc path/to/era5.nc] [--field NAME]
"""

import argparse
import struct
import numpy as np
from netCDF4 import Dataset
from intgen.visualization.process_int import IntermediateProcessor


def load_intermediate_header(int_path, target_field=None, target_level=None):
    proc = IntermediateProcessor()
    for arr, primary in proc.iterate_fields(int_path, mask_sentinel=True):
        field = primary.get('field')
        lvl = primary.get('xlvl')
        if target_field is None or (field == target_field and (target_level is None or (lvl is not None and abs(float(lvl) - float(target_level)) < 1e-6))):
            primary['record_bytes'] = arr.nbytes
            primary['endianness'] = '>'
            return primary
    return None


def find_latlon_in_nc(nc):
    lat_names = ['latitude', 'lat', 'latitudes']
    lon_names = ['longitude', 'lon', 'longitudes', 'longitude0']
    lats = None
    lons = None
    for name in lat_names:
        if name in nc.variables:
            lats = np.array(nc.variables[name][:])
            break
    for name in lon_names:
        if name in nc.variables:
            lons = np.array(nc.variables[name][:])
            break
    return lats, lons


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--int', required=True, help='Intermediate binary path')
    p.add_argument('--nc', help='ERA5 NetCDF path (optional)')
    p.add_argument('--field', help='Field name to match in intermediate (optional)')
    p.add_argument('--level', type=float, help='Level to match (optional)')
    args = p.parse_args()

    header = load_intermediate_header(args.int, args.field, args.level)
    if header is None:
        print('No matching header found in intermediate file')
        return

    print('Intermediate file header:')
    for k in ('field', 'xlvl', 'nx', 'ny', 'iproj', 'startloc', 'startlat', 'startlon', 'delta_latitude', 'delta_longitude', 'record_bytes', 'endianness'):
        if k in header:
            print(f'  {k}: {header[k]}')

    nx = int(header.get('nx', 0))
    ny = int(header.get('ny', 0))

    if args.nc:
        nc = Dataset(args.nc)
        # attempt to find lat/lon variables
        lats, lons = find_latlon_in_nc(nc)
        # attempt to derive from matched variable dims if lat/lon not found
        if (lats is None or lons is None) and args.field:
            # try to find a variable matching the field name
            var = None
            for v in nc.variables:
                if v.lower().startswith(args.field.lower()):
                    var = nc.variables[v]
                    break
            if var is not None:
                dims = var.dimensions
                # guess last two dims are (lat, lon)
                if len(dims) >= 2:
                    try:
                        latdim = dims[-2]
                        londim = dims[-1]
                        if latdim in nc.variables:
                            lats = np.array(nc.variables[latdim][:])
                        if londim in nc.variables:
                            lons = np.array(nc.variables[londim][:])
                    except Exception:
                        pass

        print('\nNetCDF coordinate summary:')
        if lats is None:
            print('  latitudes: not found')
        else:
            print(f'  latitudes: len={len(lats)}, first={lats[0]}, last={lats[-1]}, delta≈{(lats[1]-lats[0]) if len(lats)>1 else "N/A"}')
        if lons is None:
            print('  longitudes: not found')
        else:
            print(f'  longitudes: len={len(lons)}, first={lons[0]}, last={lons[-1]}, delta≈{(lons[1]-lons[0]) if len(lons)>1 else "N/A"}')

        # compare lengths
        if lats is not None and lons is not None:
            print('\nComparisons:')
            print(f'  intermediate ny,nx = {ny},{nx}')
            print(f'  nc lat/lon lengths = {len(lats)},{len(lons)}')
            if ny == len(lats) and nx == len(lons):
                print('  Dimensions match exactly (ny==len(lat) and nx==len(lon))')
            else:
                print('  Dimension mismatch!')
        nc.close()
    else:
        print('\nNo NetCDF provided; provide --nc to compare coordinates.')


if __name__ == '__main__':
    main()
