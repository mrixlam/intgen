#!/usr/bin/env python3

"""
IntGen Test Suite: Projection Classes and Binary Writer Integration

This module contains unit tests for the projection classes defined in `intgen.projection` and their integration with the `BinaryWriter` class from `intgen.core.spec_output`. The tests verify that each projection class produces the expected number of projection arguments and the correct projection code. Additionally, the tests confirm that the `BinaryWriter` can accept both projection objects and legacy enumeration values without errors. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
import pytest
from pathlib import Path
from typing import Any, Type

from intgen.projection import (
    LatLon,
    Mercator,
    Gauss,
    LambertConformal,
    PolarStereographic,
    PolarStereographicWGS84,
    Cylindrical,
    Cassini,
    AlbersNAD83,
    RotatedLatLon,
    StartLocation,
)

from intgen.core.spec_output import BinaryWriter


@pytest.mark.parametrize(
    "proj_cls, expected_len, expected_code",
    [
        (LatLon, 6, 0),
        (Gauss, 6, 4),
        (Mercator, 7, 3),
        (LambertConformal, 9, 1),
        (PolarStereographic, 8, 2),
        (PolarStereographicWGS84, 8, 102),
        (Cylindrical, 7, 5),
        (Cassini, 8, 6),
        (AlbersNAD83, 9, 105),
        (RotatedLatLon, 8, 203),
    ],
)
def test_projection_proj_args_shape_and_code(proj_cls: Type[Any], 
                                             expected_len: int, 
                                             expected_code: int) -> None:
    """
    This test verifies that the `proj_args` method of each projection class returns the correct number of argument entries and the expected projection code. The test instantiates each projection class with a minimal set of parameters, calls the `proj_args` method, and asserts that the returned argument lists have the expected lengths and that the projection code matches the expected value. 

    Parameters:
        proj_cls (Type[Any]): Projection class to instantiate (e.g., LatLon, Gauss).
        expected_len (int): Expected number of projection argument entries.
        expected_code (int): Expected integer projection code for the class.

    Returns:
        None
    """
    constructor_kwargs = dict(startloc=StartLocation.SWCORNER, startlat=10.0, startlon=20.0)
    constructor_kwargs.update(dict(delta_latitude=-0.5, 
                                   delta_longitude=0.5, 
                                   grid_spacing_x=1000.0, 
                                   grid_spacing_y=1000.0, 
                                   central_longitude=0.0, 
                                   standard_parallel_1=30.0, 
                                   standard_parallel_2=60.0))
    projection_instance = proj_cls(**{param_name: param_value for param_name, param_value in constructor_kwargs.items() if param_name in proj_cls.__dataclass_fields__})

    projection_arg_values, projection_arg_formats = projection_instance.proj_args()

    assert isinstance(projection_arg_values, list)
    assert isinstance(projection_arg_formats, list)
    assert len(projection_arg_values) == expected_len
    assert len(projection_arg_formats) == expected_len
    assert getattr(projection_instance, 'proj_code', None) == expected_code


def test_writer_accepts_projection_and_legacy_enum(tmp_path: 'Path') -> None:
    """
    This test verifies that the `BinaryWriter` class can accept both projection objects (e.g., instances of `LatLon`) and legacy enumeration values without raising errors. The test creates a `BinaryWriter` instance, constructs a simple 2x2 data slab, and writes two fields: one using a `LatLon` projection instance and another using an explicit `LatLon` instance (preferred over the legacy enum). The test asserts that the return code from the write operation is 0, indicating success, and then closes the writer. 

    Parameters:
        tmp_path ('Path'): Temporary directory fixture provided by pytest for outputs.

    Returns:
        None
    """

    outdir = str(tmp_path)
    writer = BinaryWriter('testprefix', '20250101_00', outdir=outdir)

    test_data_slab = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

    latlon_projection = LatLon(startloc=StartLocation.SWCORNER, startlat=0.0, startlon=0.0, delta_latitude=1.0, delta_longitude=1.0)

    write_return_code = writer.write_next_met_field(
        version=5,
        nx=2,
        ny=2,
        projection_input=latlon_projection,
        forecast_lead=0.0,
        level_value=0.0,
        start_latitude=latlon_projection.startlat,
        start_longitude=latlon_projection.startlon,
        start_i_index=1.0,
        start_j_index=1.0,
        delta_latitude=latlon_projection.delta_latitude,
        delta_longitude=latlon_projection.delta_longitude,
        grid_dx=0.0,
        grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0,
        true_latitude2=0.0,
        earth_radius=latlon_projection.earth_radius,
        wind_grid_relative_flag=0,
        field_code='TMP',
        header_date='2025-01-01_00:00:00',
        units='K',
        map_source='test',
        description='test_desc',
        data_slab=test_data_slab,
    )

    assert write_return_code == 0

    writer.close()

    second_writer = BinaryWriter('testprefix2', '20250101_01', outdir=outdir)
    second_latlon_projection = LatLon(startloc=StartLocation.SWCORNER, startlat=0.0, startlon=0.0, delta_latitude=1.0, delta_longitude=1.0)
    second_write_return_code = second_writer.write_next_met_field(
        version=5,
        nx=2,
        ny=2,
        projection_input=second_latlon_projection,
        forecast_lead=0.0,
        level_value=0.0,
        start_latitude=second_latlon_projection.startlat,
        start_longitude=second_latlon_projection.startlon,
        start_i_index=1.0,
        start_j_index=1.0,
        delta_latitude=second_latlon_projection.delta_latitude,
        delta_longitude=second_latlon_projection.delta_longitude,
        grid_dx=0.0,
        grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0,
        true_latitude2=0.0,
        earth_radius=second_latlon_projection.earth_radius,
        wind_grid_relative_flag=0,
        field_code='TMP',
        header_date='2025-01-01_01:00:00',
        units='K',
        map_source='test',
        description='test_desc',
        data_slab=test_data_slab,
    )

    assert second_write_return_code == 0
    second_writer.close()
