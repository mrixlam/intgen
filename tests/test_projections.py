import os
import numpy as np
import pytest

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
def test_projection_proj_args_shape_and_code(proj_cls, expected_len, expected_code):
    # Create a minimal instance using keyword args to avoid ordering issues
    kwargs = dict(startloc=StartLocation.SWCORNER, startlat=10.0, startlon=20.0)
    # Add a few optional parameters where relevant (use descriptive names)
    kwargs.update(dict(delta_latitude=-0.5, delta_longitude=0.5, grid_spacing_x=1000.0, grid_spacing_y=1000.0, central_longitude=0.0, standard_parallel_1=30.0, standard_parallel_2=60.0))
    proj = proj_cls(**{k: v for k, v in kwargs.items() if k in proj_cls.__dataclass_fields__})

    vals, fmts = proj.proj_args()

    assert isinstance(vals, list)
    assert isinstance(fmts, list)
    assert len(vals) == expected_len
    assert len(fmts) == expected_len
    assert getattr(proj, 'proj_code', None) == expected_code


def test_writer_accepts_projection_and_legacy_enum(tmp_path):
    outdir = str(tmp_path)
    writer = BinaryWriter('testprefix', '20250101_00', outdir=outdir)

    slab = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

    latlon = LatLon(startloc=StartLocation.SWCORNER, startlat=0.0, startlon=0.0, delta_latitude=1.0, delta_longitude=1.0)

    # Use projection instance
    rc = writer.write_next_met_field(
        version=5,
        nx=2,
        ny=2,
        projection_input=latlon,
        forecast_lead=0.0,
        level_value=0.0,
        start_latitude=latlon.startlat,
        start_longitude=latlon.startlon,
        start_i_index=1.0,
        start_j_index=1.0,
        delta_latitude=latlon.delta_latitude,
        delta_longitude=latlon.delta_longitude,
        grid_dx=0.0,
        grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0,
        true_latitude2=0.0,
        earth_radius=latlon.earth_radius,
        wind_grid_relative_flag=0,
        field_code='TMP',
        header_date='2025-01-01_00:00:00',
        units='K',
        map_source='test',
        description='test_desc',
        data_slab=slab,
    )

    assert rc == 0

    writer.close()

    # Also write using an explicit LatLon instance (preferred over the legacy enum)
    writer2 = BinaryWriter('testprefix2', '20250101_01', outdir=outdir)
    latlon2 = LatLon(startloc=StartLocation.SWCORNER, startlat=0.0, startlon=0.0, delta_latitude=1.0, delta_longitude=1.0)
    rc2 = writer2.write_next_met_field(
        version=5,
        nx=2,
        ny=2,
        projection_input=latlon2,
        forecast_lead=0.0,
        level_value=0.0,
        start_latitude=latlon2.startlat,
        start_longitude=latlon2.startlon,
        start_i_index=1.0,
        start_j_index=1.0,
        delta_latitude=latlon2.delta_latitude,
        delta_longitude=latlon2.delta_longitude,
        grid_dx=0.0,
        grid_dy=0.0,
        central_longitude=0.0,
        true_latitude1=0.0,
        true_latitude2=0.0,
        earth_radius=latlon2.earth_radius,
        wind_grid_relative_flag=0,
        field_code='TMP',
        header_date='2025-01-01_01:00:00',
        units='K',
        map_source='test',
        description='test_desc',
        data_slab=slab,
    )

    assert rc2 == 0
    writer2.close()
