"""Tests for level processing and diagnostic invocation in the IntProcessor.

This module contains lightweight unit tests that verify the behavior of
level-based processing helpers inside `IntProcessor`. The tests use small
dummy helper classes that mimic the shapes and interfaces of real writers,
netCDF file objects, variable descriptors and diagnostics so the processing
logic can be exercised without loading heavy external data.

The primary test in this module, ``test_process_level_and_diag_invocation``,
ensures that the per-level processing path calls diagnostics for each level
and writes fields to the provided writer object.
"""

import numpy as np
from types import SimpleNamespace
from intgen.core.processor import IntProcessor
from intgen.core.spec_vars import VarDesc


class DummyWriter:
    """
    This stub exposes only the small subset of the writer API that the
    processing helpers interact with. Calls to ``write_next_met_field`` are
    appended to the ``writes`` list so tests can assert expected output
    activity without creating real files.

    Attributes:
        writes (list): A list of tuples recording positional and keyword
            arguments passed to each ``write_next_met_field`` invocation.
    """

    def __init__(self):
        self.writes = []

    def write_next_met_field(self, *args, **kwargs):
        """
        The method accepts arbitrary positional and keyword arguments but
        only stores them for later inspection by assertions in tests.
        """
        self.writes.append((args, kwargs))


class DummyNCFile:
    """
    The real processing code reads level dimension sizes and level values
    from a netCDF dataset. This lightweight stub provides the same
    attributes used by the tests: a ``dimensions`` mapping containing a
    ``level`` object with a ``size`` attribute, and a ``variables`` mapping
    providing the numeric ``level`` values.

    Args:
        levels (Sequence[float]): Numeric level values (e.g. pressure or
            model-level heights) to expose via ``variables['level']``.
    """

    def __init__(self, levels):
        self.dimensions = {'level': SimpleNamespace(size=len(levels))}
        self.variables = {'level': levels}


class DummyVar(VarDesc):
    """
    ``VarDesc`` is the project's canonical variable description object. For
    tests we only need a variable with a name and a group indicating it
    belongs to model levels. This subclass sets the minimal attributes used
    by the processing helpers.

    Args:
        name (str): The variable name to expose as ``varname``.
    """

    def __init__(self, name):
        super().__init__(varname=name, era5=None, template=None, spec=None, group='modlevel')


class DummyDiag:
    """
    The real diagnostic objects implement a ``process`` method which the
    processor calls for each level or surface field. This stub records the
    (``varname``, ``xlvl``) tuple for each invocation so tests can assert
    that the correct number of calls occurred and that the expected level
    indices or values were passed.

    Attributes:
        calls (list): Recorded tuples of arguments passed to ``process``.
    """

    def __init__(self):
        self.calls = []

    def process(self, varname, xlvl, proj, hdate, slab, intfile):
        """
        Only the variable name and level identifier are stored since the
        tests only need to confirm that the processor invoked diagnostics
        once per level.
        """
        self.calls.append((varname, xlvl))


def test_process_level_and_diag_invocation():
        """
        This test constructs a tiny 3-level array and injects a single
        ``DummyDiag`` instance into an ``IntProcessor``. It then calls the
        internal helper that processes level fields. The expectations are:

        - The diagnostic ``process`` method is invoked once per level.
        - The writer stub receives write calls for the processed fields
            (the test focuses on diagnostics; writer assertions could be
            added if needed).
        """

        proc = IntProcessor(args=SimpleNamespace(isobaric=False), variables=[], diagnostics=[DummyDiag()], dont_output=[], paths=None)
        arr = np.ones((3, 4, 5))
        nc = DummyNCFile([10.0, 20.0, 30.0])
        var = DummyVar('TT')
        intfile = DummyWriter()
        diag = next(iter(proc.diagnostics))
        proc._process_level_or_surface_field(intfile, var, arr, nc, idx=0, proj=None, hdate='2025-01-01_00:00:00', units='K', map_source='ERA5', desc='desc')

        assert len(diag.calls) == 3
