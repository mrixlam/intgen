#!/usr/bin/env python3

"""
Date/time utilities and compact timestamp helpers.

`SpecDateTime` provides small, stateless helpers used throughout the
codebase to format, parse, and compute canonical time boundaries used
for filenames and dataset selection (for example 6-hour windows,
daily/monthly starts and ends). The methods are deliberately simple and
static so callers can import and use them without instantiation or
side-effects; this makes them easy to mock in unit tests. Typical
helpers include conversions between integer timestamps, compact
strings ('YYYY-MM-DD_HH' and 'YYYYMMDDHH'), and convenience routines
for computing windowed start/end times.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import datetime
from typing import Tuple


class SpecDateTime:
    """
    Utility methods for date/time conversions and boundaries.
    All methods are static so they can be used without instantiating the
    class. This keeps usage explicit (e.g. `SpecDateTime.days_in_month`).
    """

    @staticmethod
    def intdate_to_string(utc_int: int) -> str:
        """
        This helper accepts legacy integer timestamps and returns a
        human- and filename-friendly representation including zeroed minutes
        and seconds. It centralizes formatting used by logging and header
        generation so callers get consistent timestamp output across the codebase.

        Parameters:
            utc_int (int): Integer timestamp formatted as YYYYMMDDHH.

        Returns:
            str: Formatted datetime string in the form 'YYYY-MM-DD_HH:00:00'.
        """
        year = utc_int // 1000000
        month = (utc_int // 10000) % 100
        day = (utc_int // 100) % 100
        hour = utc_int % 100
        return '{:04d}-{:02d}-{:02d}_{:02d}:00:00'.format(year, month, day, hour)

    @staticmethod
    def datetime_to_string(dt: datetime.datetime) -> str:
        """
        Returns a string of the pattern 'YYYY-MM-DD_HH' omitting minutes and
        seconds; this compact form is used extensively for filenames and
        dataset identifiers. The helper preserves the hour component and
        intentionally omits timezone information — callers should normalize to UTC when required.

        Parameters:
            dt (datetime.datetime): Datetime object to format.

        Returns:
            str: Formatted compact string 'YYYY-MM-DD_HH'.
        """
        return '{:04d}-{:02d}-{:02d}_{:02d}'.format(dt.year, dt.month, dt.day, dt.hour)

    @staticmethod
    def parse_compact_to_components(s: str) -> Tuple[int, int, int, int]:
        """
        Accepts strings in the canonical 'YYYY-MM-DD_HH' form as well as
        digit-only variants (e.g., 'YYYYMMDDHH' or 'YYYYMMDD'). Returns a
        tuple of integers (year, month, day, hour) suitable for constructing
        `datetime` objects or for numeric comparisons.

        Parameters:
            s (str): Timestamp string like '2025-11-22_12' or '2025112212'.

        Returns:
            Tuple[int, int, int, int]: Tuple `(year, month, day, hour)` parsed from `s`.
        """
        if '-' in s:
            parts = s.split('-')
            year = int(parts[0])
            month = int(parts[1])
            day_and_hour = parts[2]
            day = int(day_and_hour.split('_')[0])
            hour = int(day_and_hour.split('_')[1])
            return year, month, day, hour

        digits = ''.join(ch for ch in s if ch.isdigit())

        if len(digits) >= 10:
            year = int(digits[0:4])
            month = int(digits[4:6])
            day = int(digits[6:8])
            hour = int(digits[8:10])
            return year, month, day, hour

        if len(digits) == 8:
            year = int(digits[0:4])
            month = int(digits[4:6])
            day = int(digits[6:8])
            hour = 0
            return year, month, day, hour

        raise ValueError(f"Unrecognized time string format: {s}")

    @staticmethod
    def compact_string_to_datetime(s: str) -> datetime.datetime:
        """
        This helper accepts canonical compact strings (e.g. 'YYYY-MM-DD_HH')
        and returns a `datetime.datetime` constructed from the parsed
        components. The returned object is timezone-naive and represents the
        specified UTC hour — callers should attach tzinfo if a timezone-aware
        value is required.

        Parameters:
            s (str): Timestamp string like '2025-11-22_12'.

        Returns:
            datetime.datetime: Timezone-naive `datetime` for the parsed hour.
        """
        yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(s)
        return datetime.datetime(yyyy, mm, dd, hh)

    @staticmethod
    def current_utc_datetime() -> datetime.datetime:
        """
        This convenience wrapper centralizes access to the current UTC time
        and returns a timezone-aware `datetime` with `datetime.timezone.utc`.
        Using this helper instead of calling `datetime.datetime.utcnow()`
        directly makes it easier to mock time in tests and ensures callers
        consistently receive UTC-aware objects suitable for arithmetic.

        Parameters:
            None

        Returns:
            datetime.datetime: Timezone-aware UTC `datetime.datetime` set to now.
        """
        return datetime.datetime.now(datetime.timezone.utc)


__all__ = ["SpecDateTime"]
