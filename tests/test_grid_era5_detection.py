import numpy as np
import netCDF4
import tempfile
import os

from intgen.grid.era5 import detect_grid_era5
from intgen.grid.base import ModelLevelGrid


def make_temp_era5_half_level(lat_n=640, lon_n=1280, nlevels=137):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".nc")
    tmp.close()
    path = tmp.name
    ds = netCDF4.Dataset(path, "w", format="NETCDF4")
    ds.createDimension("latitude", lat_n)
    ds.createDimension("longitude", lon_n)
    ds.createDimension("level", nlevels)

    lat = ds.createVariable("latitude", "f4", ("latitude",))
    lon = ds.createVariable("longitude", "f4", ("longitude",))
    lev = ds.createVariable("half_level", "f4", ("level",))

    lat[:] = np.linspace(-90, 90, lat_n)
    lon[:] = np.linspace(0, 360, lon_n)
    lev[:] = np.arange(nlevels)

    ds.close()
    return path


def test_detect_era5_sets_gaussian_metadata():
    path = make_temp_era5_half_level()
    try:
        grid = detect_grid_era5(path)
        # Diagnostic prints to help inspect detection behavior
        print(f"detected grid: {grid}")
        print(f"is_gaussian: {getattr(grid, 'is_gaussian', None)}")
        print(f"source_grid_name: {getattr(grid, 'source_grid_name', None)}")
        print(f"native_shape: {getattr(grid, 'native_shape', None)}")

        # Re-open dataset to inspect lat spacing
        import netCDF4
        import numpy as np

        with netCDF4.Dataset(path) as ds2:
            lats = None
            for n in ("latitude", "lat", "latitudes"):
                if n in ds2.variables:
                    lats = np.asarray(ds2.variables[n][:])
                    break
            if lats is not None:
                diffs = np.diff(lats)
                print(f"lat[0:5]={lats[:5]!r}")
                print(f"diffs[0:5]={diffs[:5]!r}")
                print(f"lat uniform spacing? {np.allclose(diffs, diffs[0], atol=1e-8)}")

        assert isinstance(grid, ModelLevelGrid)
        assert getattr(grid, "is_gaussian", False) is True
        assert getattr(grid, "source_grid_name", None) == "N320"
        assert getattr(grid, "native_shape", None) == (640, 1280)
    finally:
        os.remove(path)
