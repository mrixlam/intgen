"""Unit tests for ERA5 filename parsing utilities.

These tests verify internal helper methods in ``InputSpecERA5`` that parse
date tokens embedded in ERA5 filenames and expand candidate file lists
using glob-like matching. They are lightweight, rely on temporary
directories from pytest's ``tmp_path`` fixture when creating files, and
avoid external I/O beyond the ephemeral test files.
"""

import os
import tempfile
import datetime
from intgen.core.era5_spec import InputSpecERA5


def test_parse_date_tokens_two_tokens():
    """
    ERA5 invariant and other filenames sometimes contain two date tokens
    (start and end) separated by an underscore. This test ensures
    ``_parse_date_tokens`` returns both a valid start and end
    ``datetime.datetime`` instance and that the parsed year/month/day are
    sensible for the provided example filename.
    """

    s = InputSpecERA5()
    start, end = s._parse_date_tokens('e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc', None, None)
    assert start is not None, "expected start datetime, got None"
    assert end is not None, "expected end datetime, got None"
    assert start.year == 1979 and start.month == 1 and start.day == 1
    assert end.year == 1979


def test_parse_date_tokens_single_token():
    """
    Some ERA5 filenames include only a single YYYYMMDD token, implying a
    daily file spanning the full day. The parser should return a start
    datetime at midnight of that day and an end datetime at 23:00 (end of
    day) when hour information is not explicit.
    """

    s = InputSpecERA5()
    start, end = s._parse_date_tokens('prefix.20250101.nc', None, None)
    assert start is not None, "expected start datetime, got None"
    assert end is not None, "expected end datetime, got None"
    assert start.year == 2025 and start.month == 1 and start.day == 1
    assert end.hour == 23


def test_glob_for_candidates_matches_similar_files(tmp_path):
    """
    The private helper ``_glob_for_candidates`` is used to expand a list
    of candidate file paths to include other files that match the same
    filename base (for example, files with additional suffixes). This
    test creates two similarly-named files and asserts that passing the
    first file path into the helper yields a match containing the second
    file as well.
    """

    s = InputSpecERA5()
    base = tmp_path / "197901"
    base.mkdir()
    f1 = base / "e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc"
    f2 = base / "e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.extra.nc"
    f1.write_text('a')
    f2.write_text('b')

    cand = str(f1)
    matches = s._glob_for_candidates([cand])
    assert any(str(f2) in m for m in matches)
