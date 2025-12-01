"""Tests for the input directory specification helper.

These unit tests exercise `InputDirectorySpec` which centralizes the
configuration and validation of input directory mappings used by the
project. Tests use pytest's ``tmp_path`` fixture to create temporary
directory layouts and verify the helper's conversion, lookup and
validation helpers behave as expected.
"""

import os
import datetime

from intgen.core.spec_input import InputDirectorySpec
from intgen.utils import add_trailing_slash


def test_input_directory_spec_to_from_and_validate(tmp_path):
        """
        Exercise conversion and validation helpers of ``InputDirectorySpec``.

        - Create two directories under ``tmp_path`` and register one in the
            spec mappings.
        - Verify ``to_dict`` returns trailing-slash-terminated paths.
        - Confirm that ``get_dir`` returns the explicitly configured path and
            can fall back to default conventions for missing entries.
        - Call ``validate_all`` and assert that the returned mapping marks the
            existing directory as valid.
        - Finally, construct a spec with a raw config mapping via
            ``from_config`` and assert the returned directory path is normalized
            with a trailing slash.
        """

        hourly = tmp_path / 'hourly'
        monthly = tmp_path / 'monthly'
        hourly.mkdir()
        monthly.mkdir()

        spec = InputDirectorySpec(mappings={'hourly': str(hourly)}, default_root=str(tmp_path))
        d = spec.as_dict()

        assert 'hourly' in d
        assert d['hourly'] is not None and d['hourly'].endswith('/')

        assert spec.get_directory('hourly') == add_trailing_slash(str(hourly))
        mon = spec.get_directory('monthly')
        assert mon is not None and mon.endswith('/monthly/')

        res = spec.validate_paths()
        assert res.get('hourly') is True
        assert isinstance(res, dict)

        spec2 = InputDirectorySpec.from_mapping({'foo': '/tmp'}, default_root=None)
        assert spec2.get_directory('foo') == add_trailing_slash('/tmp')
