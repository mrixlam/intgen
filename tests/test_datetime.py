"""
Tests for date/time parsing and formatting utilities in SpecDateTime.

This module verifies the behavior of helper routines used to convert
between string/int datetime formats and Python ``datetime`` objects.
The tests cover dashed and compact string formats, date-only inputs
which should default to midnight, and the round-trip formatting helpers
that produce the canonical ``YYYY-MM-DD_HH`` representation used by the
project.
"""

import datetime
from intgen.core.spec_datetime import SpecDateTime


def test_string_to_yyyymmddhh_dashed():
    """
    The dashed format ``YYYY-MM-DD_HH`` is a canonical input format used
    by the CLI. Ensure the parser returns the correct integer tuple.
    """

    yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components('2025-11-26_12')
    assert (yyyy, mm, dd, hh) == (2025, 11, 26, 12)


def test_string_to_yyyymmddhh_compact():
    """
    The compact format ``YYYYMMDDHH`` should be accepted and parsed
    identically to the dashed representation.
    """

    yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components('2025112612')
    assert (yyyy, mm, dd, hh) == (2025, 11, 26, 12)


def test_string_to_yyyymmddhh_date_only():
    """
    When input contains only a YYYYMMDD token, the parser should return
    hour zero to indicate the start of the day.
    """

    yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components('20251126')
    assert (yyyy, mm, dd, hh) == (2025, 11, 26, 0)


def test_intdate_to_string_and_datetime_to_string():
    """
    ``intdate_to_string`` should accept an integer in ``YYYYMMDDHH`` form
    and return a human-friendly representation that includes
    ``YYYY-MM-DD_HH``. ``datetime_to_string`` should perform the inverse
    operation for ``datetime.datetime`` instances.
    """

    s = SpecDateTime.intdate_to_string(2025112612)
    assert '2025-11-26_12' in s
    dt = datetime.datetime(2025, 11, 26, 12)
    compact = SpecDateTime.datetime_to_string(dt)
    assert compact == '2025-11-26_12'
