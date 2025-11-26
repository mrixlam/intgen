"""
Tests for ERA5 invariant variable handling and processor overrides.

This module verifies two related behaviors:

- The ERA5 specification builder produces ``invariant`` descriptors that
    reference files from the expected historical prefix (e.g. ``197901/``).
- The processor's handling of invariant variables uses the processing
    initialization date for conversion messages while non-invariant
    variables use the file's own ``utc_date`` value. The test uses a
    lightweight ``DummyDataset`` to emulate a netCDF dataset containing an
    invariant variable and a ``utc_date`` variable.

Tests patch ``sys.modules['netCDF4']`` with a fake module exposing a
``Dataset`` class to avoid importing the real netCDF4 package in unit
tests.
"""

import datetime
import types
import sys
import builtins

from intgen.core.era5_spec import InputSpecERA5
from intgen.core.spec_vars import VarDesc
from intgen.core.processor import IntProcessor
from intgen.utils import intdate_to_string


def test_invariant_descriptors_month():
    """
    The ERA5 invariant dataset is expected to come from a historical
    directory (for these tests the code uses paths beginning with
    ``197901/``). This test builds descriptors for a sample date and
    asserts that there is at least one descriptor in the ``invariant``
    group and that each such descriptor points to an ERA5 file path
    beginning with the expected prefix.
    """

    s = InputSpecERA5()
    dt = datetime.datetime(2025, 1, 1, 0)
    descs = s.build_intvar_descriptors(isobaric=False, dt=dt)
    inv = [d for d in descs if d.get('group') == 'invariant']
    assert inv, "no invariant descriptors found"
    for d in inv:
        assert d['ERA5file'].startswith('197901/')


class DummyDataset:
    def __init__(self, path):
        class Var:
            def __init__(self, val):
                self._v = [val]

            def __getitem__(self, idx):
                return self._v[idx]

        self.variables = {'utc_date': Var(1979010100), 'LSM': Var(0)}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DummyIntfile:
    def __init__(self):
        self.written = []

    def write_next_met_field(self, *args, **kwargs):
        self.written.append((args, kwargs))

    def close(self):
        pass


class FakeVar(VarDesc):
    def __init__(self, *args, found_path=None, **kw):
        super().__init__(*args, **kw)
        self._found = found_path

    def find_era5_file(self, initdate, paths=None):
        return self._found

    def find_time_index(self, filename, initdate):
        return 0


def test_processor_invariant_hdate_override(monkeypatch, capsys):
        """
        The processor should report conversions of invariant variables using
        the processing initialization date (the date being processed) rather
        than the file's own ``utc_date``. To test this behavior we:

        - Build ERA5 descriptors and select one invariant and one common
            descriptor.
        - Patch ``sys.modules['netCDF4']`` with a fake module that returns
            a ``DummyDataset`` so the processor can open the fake file.
        - Construct two ``FakeVar`` instances: one for the invariant group
            (with a found path under a historical prefix) and one for a common
            (non-invariant) variable referencing a current-year prefix.
        - Run ``process_time_record`` and capture stdout to assert the
            printed conversion messages contain the expected processing date
            for the invariant variable.

        The test cleans up the injected module afterwards to avoid polluting
        other tests.
        """

        s = InputSpecERA5()
        dt = datetime.datetime(2025, 1, 1, 0)
        descs = s.build_intvar_descriptors(isobaric=False, dt=dt)
        inv = [d for d in descs if d.get('group') == 'invariant']
        assert inv

        fake_module = types.ModuleType('netCDF4')
        setattr(fake_module, 'Dataset', DummyDataset)
        sys.modules['netCDF4'] = fake_module

        inv_d = inv[0]
        common_d = next(d for d in descs if d.get('group') == 'common')

        v_inv = FakeVar(varname=inv_d['outVarName'], era5=inv_d['ERA5name'], template=inv_d['template'], spec=s, group='invariant', found_path='/glade/.../197901/{}'.format(inv_d['template']))
        v_common = FakeVar(varname=common_d['outVarName'], era5=common_d['ERA5name'], template=common_d['template'], spec=s, group='common', found_path='/glade/.../202501/{}'.format(common_d['template']))

        proc = IntProcessor(args=types.SimpleNamespace(debug=False, isobaric=False), variables=[v_inv, v_common], diagnostics=[], dont_output=[], paths=None)
        intfile = DummyIntfile()

        proc.process_time_record('2025-01-01_00', intfile, types.SimpleNamespace())
        captured = capsys.readouterr()

        assert 'Converting LANDSEA at 2025-01-01_00:00:00' in captured.out or 'Converting SOILGEO at 2025-01-01_00:00:00' in captured.out
        assert 'Converting ' in captured.out

        del sys.modules['netCDF4']
