#!/usr/bin/env python3

"""
IntGen Core Module: Date and Time Utilities for Compact Timestamp Handling

This module provides a collection of static methods for handling date and time conversions, formatting, and parsing in a consistent way across the IntGen codebase. The `SpecDateTime` class includes methods to convert integer timestamps to formatted strings, parse compact timestamp strings into components, convert compact strings to `datetime` objects, and retrieve the current UTC time as a timezone-aware `datetime`. By centralizing these utilities, we ensure that all date/time handling in IntGen follows the same conventions and formats, making it easier to maintain and extend in the future. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

from __future__ import annotations

import datetime
from typing import Tuple


class SpecDateTime:
    """ Collection of static methods for date/time conversions and compact timestamp handling. """

    @staticmethod
    def intdate_to_string(utc_int: int) -> str:
        """
        This method converts an integer timestamp in the format `YYYYMMDDHH` to a formatted datetime string in the form `YYYY-MM-DD_HH:00:00`. It extracts the year, month, day, and hour components from the integer using integer division and modulus operations, and then formats them into the desired string representation. This utility is useful for converting compact integer timestamps into a more human-readable format that can be used in filenames, headers, or logs. 

        Parameters:
            utc_int (int): Integer timestamp in the format `YYYYMMDDHH` representing a specific UTC date and hour. 

        Returns:
            str: Formatted datetime string in the form `YYYY-MM-DD_HH:00:00` corresponding to the input integer timestamp. 
        """
        year = utc_int // 1000000
        month = (utc_int // 10000) % 100
        day = (utc_int // 100) % 100
        hour = utc_int % 100
        return '{:04d}-{:02d}-{:02d}_{:02d}:00:00'.format(year, month, day, hour)

    @staticmethod
    def datetime_to_string(dt: datetime.datetime) -> str:
        """
        This method converts a `datetime.datetime` object to a compact timestamp string in the format `YYYY-MM-DD_HH`. It extracts the year, month, day, and hour components from the `datetime` object and formats them into the specified string representation. This utility is useful for generating compact timestamp strings that can be used in filenames, headers, or logs while still being human-readable. 

        Parameters:
            dt (datetime.datetime): A `datetime` object representing a specific date and time, typically in UTC. 

        Returns:
            str: Compact timestamp string in the format `YYYY-MM-DD_HH` corresponding to the input `datetime` object.  
        """
        return '{:04d}-{:02d}-{:02d}_{:02d}'.format(dt.year, dt.month, dt.day, dt.hour)

    @staticmethod
    def parse_compact_to_components(s: str) -> Tuple[int, int, int, int]:
        """
        This method parses a compact timestamp string, which can be in the form `YYYY-MM-DD_HH` or `YYYYMMDDHH`, and extracts the year, month, day, and hour components as integers. It first checks for the presence of dashes to determine the format of the input string. If dashes are present, it splits the string accordingly; if not, it extracts digits directly. The method then returns a tuple containing the parsed components in the order of (year, month, day, hour). This utility is essential for converting compact timestamp strings into their individual components for further processing or conversion to `datetime` objects. 

        Parameters:
            s (str): Compact timestamp string, either in the format `YYYY-MM-DD_HH` or `YYYYMMDDHH`, representing a specific date and hour. 

        Returns:
            Tuple[int, int, int, int]: A tuple containing the parsed components (year, month, day, hour) as integers extracted from the input string.  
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
        This method converts a compact timestamp string in the format `YYYY-MM-DD_HH` or `YYYYMMDDHH` to a timezone-naive `datetime.datetime` object. It first calls the `parse_compact_to_components` method to extract the year, month, day, and hour components from the input string. Then, it constructs and returns a `datetime.datetime` object using these components. The resulting `datetime` is timezone-naive, meaning it does not have any timezone information attached, and is typically assumed to be in UTC for consistency across the IntGen codebase. This utility is crucial for converting compact timestamp strings into `datetime` objects that can be used for arithmetic, comparisons, or formatting in other parts of the code. 

        Parameters:
            s (str): Compact timestamp string in the format `YYYY-MM-DD_HH` or `YYYYMMDDHH`, representing a specific date and hour. 

        Returns:
            datetime.datetime: A timezone-naive `datetime` object corresponding to the input compact timestamp string. 
        """
        yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(s)
        return datetime.datetime(yyyy, mm, dd, hh)

    @staticmethod
    def current_utc_datetime() -> datetime.datetime:
        """
        This method retrieves the current date and time in UTC as a timezone-aware `datetime.datetime` object. It uses the `datetime.datetime.now()` function with the `datetime.timezone.utc` argument to ensure that the resulting `datetime` is aware of its timezone and is set to UTC. This utility is essential for obtaining the current UTC time in a consistent format that can be used for timestamping, logging, or any operations that require knowledge of the current time in UTC. 

        Parameters:
            None

        Returns:
            datetime.datetime: A timezone-aware `datetime` object representing the current date and time in UTC. 
        """
        return datetime.datetime.now(datetime.timezone.utc)


__all__ = ["SpecDateTime"]
