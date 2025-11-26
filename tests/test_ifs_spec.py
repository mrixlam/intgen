"""Tests for IFS input specification and variable file lookup.

These tests validate that `InputSpecIFS` builds variable descriptors with
expected metadata and that `IfsVar` instances can locate actual files on
disk when provided with a repository layout matching the expected
``YYYYMM`` prefix convention. The tests create small temporary
directories/files under ``tmp_path`` so they are hermetic and fast.
"""

import tempfile
import os
import datetime
from types import SimpleNamespace
from intgen.core.ifs_spec import InputSpecIFS
from intgen.core.spec_vars import IfsVar


def test_build_intvar_descriptors_and_locate(tmp_path):
        """
        Create a minimal IFS layout and verify descriptor building and lookup.

        Steps:
        - Create a ``base/202501`` directory under ``tmp_path`` and write a
            tiny file whose name matches the pattern used for IFS surface files.
        - Build descriptors for the 2025-01-01 date and locate the SST
            descriptor among them.
        - Construct an ``IfsVar`` from the descriptor and call
            ``find_ifs_file`` to verify it returns a path that exists on disk.
        """

        base = tmp_path / "base"
        base.mkdir()
        sub = base / "202501"
        sub.mkdir()
        fname = sub / "ec.oper.an.sfc.128_034_sstk.regn1280sc.20250101.nc"
        fname.write_text('x')

        spec = InputSpecIFS(base_dir=str(base))
        dt = datetime.datetime(2025, 1, 1, 0)
        descs = spec.build_intvar_descriptors(isobaric=False, dt=dt)
        sst = next((d for d in descs if d.get('outVarName') == 'SST'), None)
        assert sst is not None

        v = IfsVar(varname=sst.get('outVarName'), era5=sst.get('IFSname'), template=sst.get('template'), spec=spec, group=sst.get('group'))
        found = v.find_ifs_file('2025010100')
        assert found is not None and os.path.exists(found)
