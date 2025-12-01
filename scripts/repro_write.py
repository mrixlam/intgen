#!/usr/bin/env python3
"""
Quick repro: write one intermediate field using BinaryWriter to inspect record sizes.

This script demonstrates creating projection class instances from
`intgen.projection` and passing them to `BinaryWriter.write_next_met_field`.
Run with `python scripts/repro_write.py --proj latlon` to exercise the
LatLon path (default).
"""

import argparse
import numpy as np
from intgen.core.spec_output import BinaryWriter
from intgen.projection import (
    LatLon,
    Gauss,
    Mercator,
    LambertConformal,
    PolarStereographic,
    PolarStereographicWGS84,
    Cylindrical,
    Cassini,
    AlbersNAD83,
    RotatedLatLon,
    StartLocation,
)


def make_projection(name: str):
    base_kwargs = dict(startloc=StartLocation.SWCORNER, startlat=0.0, startlon=0.0)
    if name == 'latlon':
        return LatLon(**{**base_kwargs, 'delta_latitude': -0.25, 'delta_longitude': 0.25})
    if name == 'gauss':
        return Gauss(**{**base_kwargs, 'delta_latitude': -0.25, 'delta_longitude': 0.25})
    if name == 'mercator':
        return Mercator(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0, 'standard_parallel_1': 45.0})
    if name == 'lc':
        return LambertConformal(**{**base_kwargs, 'grid_spacing_x': 12000.0, 'grid_spacing_y': 12000.0, 'central_longitude': 0.0, 'standard_parallel_1': 30.0, 'standard_parallel_2': 60.0})
    if name == 'ps':
        return PolarStereographic(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0, 'central_longitude': 0.0, 'standard_parallel_1': 70.0})
    if name == 'ps_wgs84':
        return PolarStereographicWGS84(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0, 'central_longitude': 0.0, 'standard_parallel_1': 70.0})
    if name == 'cyl':
        return Cylindrical(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0, 'central_longitude': 0.0})
    if name == 'cassini':
        return Cassini(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0, 'central_longitude': 0.0})
    if name == 'albers':
        return AlbersNAD83(**{**base_kwargs, 'grid_spacing_x': 25000.0, 'grid_spacing_y': 25000.0,
                              'central_longitude': 0.0,
                              'standard_parallel_1': 29.5,
                              'standard_parallel_2': 45.5})
    if name == 'rotll':
        return RotatedLatLon(**{**base_kwargs, 'delta_latitude': -0.25, 'delta_longitude': 0.25, 'rot_pole_lat': 37.5, 'rot_pole_lon': -177.5})
    raise ValueError(f'Unknown projection: {name}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--proj', default='latlon', help='Projection name (latlon, gauss, mercator, lc, ps, ps_wgs84, cyl, cassini, albers, rotll)')
    p.add_argument('--outdir', default='./out_test')
    args = p.parse_args()

    slab = np.arange(10 * 15, dtype=np.float32).reshape((10, 15))

    proj = make_projection(args.proj)

    writer = BinaryWriter('TEST', '2025-11-26_00', outdir=args.outdir)
    try:
        # Extract common parameters from projection instance when available
        startlat = proj.startlat
        startlon = proj.startlon
        delta_latitude = proj.delta_latitude
        delta_longitude = proj.delta_longitude
        grid_dx = proj.grid_spacing_x
        grid_dy = proj.grid_spacing_y
        central_longitude = proj.central_longitude
        standard_parallel_1 = proj.standard_parallel_1
        standard_parallel_2 = proj.standard_parallel_2
        earth_radius = proj.earth_radius

        status = writer.write_next_met_field(
            5,  # version
            slab.shape[1],  # nx
            slab.shape[0],  # ny
            proj,
            0.0,  # xfcst
            200100.0,  # xlvl (surface sentinel)
            startlat,
            startlon,
            1.0,  # start_i_index
            1.0,  # start_j_index
            delta_latitude,
            delta_longitude,
            grid_dx,
            grid_dy,
            central_longitude,
            standard_parallel_1,
            standard_parallel_2,
            earth_radius,
            0,  # is_wind_grid_rel
            'TESTF',  # field
            '2025-11-26_00:00:00',
            'unit',
            'test source',
            f'test description ({args.proj})',
            slab,
        )
        print('write status:', status)
    finally:
        writer.close()


if __name__ == '__main__':
    main()
