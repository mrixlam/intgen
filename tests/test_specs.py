"""Unit tests for the input specification builders.

This module contains tests that exercise the ERA5 and IFS input
specification classes (`InputSpecERA5` and `InputSpecIFS`) to ensure they
produce expected variable descriptor dictionaries and locate source files
correctly. The tests use temporary directories provided by pytest's
``tmp_path`` fixture so they are self-contained and filesystem-independent.
"""

import datetime
import os

from intgen.core.era5_spec import InputSpecERA5
from intgen.core.ifs_spec import InputSpecIFS


def test_era5_descriptors_and_locator(tmp_path):
    """
    The test builds variable descriptors for a single datetime and checks
    that the returned list contains at least one descriptor in the
    ``common`` group and at least one descriptor belonging to one of the
    vertical groups (``isobaric``, ``non_isobaric``, or ``modlevel``).

    It also exercises the file-locating helper by passing the ERA5 file
    pattern from a descriptor to ``locate_era5_file`` and asserting that
    the returned candidates are a non-empty list and that the first
    candidate path is rooted in the test's temporary directory.
    """

    es = InputSpecERA5(base_dir=str(tmp_path))
    dt = datetime.datetime(2025, 1, 1)
    des = es.build_intvar_descriptors(False, dt)

    assert any(d['group'] == 'common' for d in des)
    assert any(d['group'] in ('isobaric', 'non_isobaric', 'modlevel') for d in des)

    sample = des[0]
    era5file = sample['ERA5file']
    candidates = es.locate_era5_file(era5file, return_candidates=True)

    assert isinstance(candidates, list) and len(candidates) >= 2
    assert candidates[0].startswith(os.path.abspath(str(tmp_path)))


def test_ifs_descriptors_monthly(tmp_path):
    """
    The IFS specification organizes input files under year/month-style
    prefixes (e.g. ``202501/`` for January 2025). This test builds the
    descriptors for January 1, 2025 and asserts that each descriptor's
    ``IFSfile`` entry begins with the ``YYYYMM/`` prefix. It also checks
    that both ``modlevel`` and ``common`` groups are present among the
    descriptors.
    """

    ispec = InputSpecIFS(base_dir=str(tmp_path))
    dt = datetime.datetime(2025, 1, 1)
    des = ispec.build_intvar_descriptors(False, dt)
    assert all(d['IFSfile'].startswith('202501/') for d in des)
    assert any(d['group'] == 'modlevel' for d in des)
    assert any(d['group'] == 'common' for d in des)
