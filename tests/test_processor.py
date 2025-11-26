"""Tests for high-level processing behavior in ``IntProcessor``.

This module defines a small collection of lightweight fake/stub classes
used to exercise the processing code paths without requiring real
netCDF files or external dependencies. The single test verifies that the
processor writes output fields and invokes diagnostics when processing a
time record. Each helper class emulates only the attributes and methods
required by the code under test and is intentionally minimal.
"""

import sys
import types
import numpy as np
import datetime

from intgen.core.processor import IntProcessor


class FakeVar:
    """
    The real code reads variables from netCDF4.Dataset objects. For unit
    tests we only need something that exposes ``units``, ``long_name`` and
    supports indexing via ``__getitem__`` to return NumPy-like arrays or
    slices. This fake keeps the interface tiny and deterministic.

    Attributes:
        units (str): A placeholder units string.
        long_name (str): A placeholder descriptive name.
        _data (array-like): Backing data returned on indexing.
    """

    def __init__(self, name, data):
        self.units = 'unit'
        self.long_name = 'long'
        self._data = data

    def __getitem__(self, key):
        """
        This mirrors the behavior of netCDF variable objects that allow array
        slicing and indexing.
        """
        return self._data[key]


class FakeDatasetObj:
    """
    The processor opens netCDF datasets using a context manager. This stub
    provides a ``variables`` mapping containing the requested variable and
    a minimal ``utc_date`` variable that some code paths read. It also
    implements the context manager protocol so it can be used in ``with``
    statements.

    Args:
        varname (str): The variable name to expose in ``variables``.
        data (array-like): The backing data for the fake variable.
    """

    def __init__(self, varname, data):
        self.variables = {
            varname: FakeVar(varname, data),
            'utc_date': [2025010100],
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeIntFile:
    """
    The real writer writes to intermediate files; for tests we only need to
    track that the processor attempted to write fields. Calls to
    ``write_next_met_field`` are stored in ``written`` for assertions.
    """

    def __init__(self):
        self.written = []

    def write_next_met_field(self, *args, **kwargs):
        """
        The return value mirrors the writer API which may return success
        status; the test only relies on the side-effect of recording the
        call.
        """
        self.written.append((args, kwargs))
        return True


class FakeDiag:
    """
    Diagnostics in the project implement a ``process`` method that is
    called for each output variable and level. This fake stores tuples of
    the key arguments so tests can assert diagnostics were executed.
    """

    def __init__(self):
        self.called = []

    def process(self, outVarName, xlvl, proj, hdate, slab, intfile):
        """
        Only a small subset of arguments is stored; the test checks that
        at least one invocation occurred and that the call signature is
        consistent with expectations.
        """
        self.called.append((outVarName, xlvl, hdate))


class FakeVarDescriptor:
    """
    The real variable descriptors locate ERA5 files and determine which
    time index corresponds to the processing time. For tests we return
    simple, deterministic values so the processor proceeds along its
    normal control flow without external I/O.

    Attributes:
        outVarName (str): Output variable name used by the processor.
        ERA5name (str): The corresponding ERA5 variable name.
        mapProj: Optional mapping projection metadata (kept minimal here).
    """

    def __init__(self, outVarName, ERA5name, mapProj=None):
        self.outVarName = outVarName
        self.ERA5name = ERA5name
        self.mapProj = mapProj

    def find_era5_file(self, initdate, paths):
        """
        Tests don't need the file to exist; returning a constant string is
        sufficient for the monkeypatched Dataset to be used later.
        """
        return 'dummy.nc'

    def find_time_index(self, filename, initdate):
        """
        The processor expects an integer index; returning ``0`` keeps the
        example simple and deterministic.
        """
        return 0


def test_intprocessor_process_record_monkeypatch(monkeypatch):
    """
    This test replaces ``netCDF4.Dataset`` with a simple factory that
    returns a ``FakeDatasetObj``. The fake descriptor and diagnostic allow
    the processor to run without file I/O. The assertions verify that the
    processor attempted to write output fields and that diagnostics were
    called at least once.
    """

    fake_mod = types.SimpleNamespace()

    def Dataset(path):
        data = np.ones((1, 2, 3))
        return FakeDatasetObj('VAR', data)

    fake_mod.Dataset = Dataset
    monkeypatch.setitem(sys.modules, 'netCDF4', fake_mod)

    args = types.SimpleNamespace(isobaric=False)
    v = FakeVarDescriptor('VAR', 'VAR')
    diag = FakeDiag()
    intfile = FakeIntFile()

    proc = IntProcessor(args=args, variables=[v], diagnostics=[diag], dont_output=[], paths=None)

    initdate = '2025-01-01_00'
    import intgen.core.processor as proc_mod
    proc_mod.intdate_to_string = lambda x: '2025-01-01_00'

    proc.process_time_record(initdate, intfile, writer=None)

    assert len(intfile.written) >= 1
    assert len(diag.called) >= 1
