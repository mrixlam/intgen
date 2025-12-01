import datetime
import tempfile
import os

import numpy as np
from netCDF4 import Dataset

from intgen.core.spec_vars import Era5Var


def make_nc_file(path, varname, values, units=None, dtype='i4'):
    with Dataset(path, 'w') as ds:
        ds.createDimension('time', len(values))
        v = ds.createVariable(varname, dtype, ('time',))
        v[:] = values
        if units is not None:
            v.units = units


def test_find_time_index_cf_units(tmp_path):
    # Create a CF-style time variable (hours since base) -> num2date returns array
    base = datetime.datetime(2025, 1, 1, 0)
    values = np.array([0, 6, 12], dtype='i4')
    fpath = str(tmp_path / 'cf_time.nc')
    make_nc_file(fpath, 'time', values, units='hours since 2025-01-01 00:00:00')

    v = Era5Var('VAR', 'VAR', 'tmpl', spec=None)
    idx = v.find_time_index(fpath, '2025-01-01_06')
    assert idx == 1


def test_find_time_index_scalar_utc_date(tmp_path):
    # Scalar utc_date stored as a single-element array
    values = np.array([2025010106], dtype='i4')
    fpath = str(tmp_path / 'scalar_utc.nc')
    make_nc_file(fpath, 'utc_date', values, units=None)

    v = Era5Var('VAR', 'VAR', 'tmpl', spec=None)
    idx = v.find_time_index(fpath, '2025-01-01_06')
    assert idx == 0


def test_find_time_index_integer_dates(tmp_path):
    # Integer YYYYMMDD stored in utc_date
    values = np.array([20250101, 20250102], dtype='i4')
    fpath = str(tmp_path / 'int_dates.nc')
    make_nc_file(fpath, 'utc_date', values, units=None)

    v = Era5Var('VAR', 'VAR', 'tmpl', spec=None)
    idx = v.find_time_index(fpath, '2025-01-02_00')
    assert idx == 1
