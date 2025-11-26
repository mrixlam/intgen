#!/usr/bin/env python3

"""
Lightweight utility helpers for timestamps, path normalization, and I/O.

This module collects small, frequently used helpers so callers can import
convenient top-level functions from `intgen.utils` instead of reaching
into lower-level classes. It provides thin wrappers around
`SpecDateTime` for timestamp formatting and range helpers, a small
path-normalization helper (`add_trailing_slash`), a `debug` logging
toggle, and `write_intermediate_data` — an adapter that prepares 2-D
slabs for the project's IntermediateFile API (fills masked arrays and
ensures a minimal projection). The utilities are intentionally simple to
minimize import-time cost and to keep behavior predictable during unit
tests.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import os
import datetime
from types import SimpleNamespace
from typing import Optional, Any, Tuple

_INTGEN_DEBUG: Optional[bool] = None


def intdate_to_string(utc_int: int) -> str:
    """
    This convenience wrapper delegates to `SpecDateTime.intdate_to_string`
    and returns a filename- and log-friendly timestamp. It is intended
    for code paths that still operate with legacy integer timestamps
    and require human-readable representations. Validation and any
    raised errors are forwarded from the underlying utility.

    Parameters:
        utc_int (int): Integer timestamp formatted as YYYYMMDDHH.

    Returns:
        str: Formatted datetime string 'YYYY-MM-DD_HH:00:00'.
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.intdate_to_string(utc_int)


def datetime_to_string(dt: datetime.datetime) -> str:
    """
    This wrapper calls `SpecDateTime.datetime_to_string` and returns the
    project's canonical compact timestamp used for filenames and matching
    operations. Callers should normalize datetimes to UTC when appropriate
    before invoking this helper to avoid ambiguous local times. The
    function preserves timezone information on timezone-aware datetimes.

    Parameters:
        dt (datetime.datetime): Datetime object to format.

    Returns:
        str: Formatted string 'YYYY-MM-DD_HH'.
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.datetime_to_string(dt)


def string_to_yyyymmddhh(s: str) -> Tuple[int, int, int, int]:
    """
    This helper delegates to `SpecDateTime.string_to_yyyymmddhh` and
    returns the numeric components (year, month, day, hour) useful for
    arithmetic or validation. The function accepts a few compact input
    formats common in this project and raises `ValueError` for
    unrecognized strings.

    Parameters:
        s (str): Timestamp string like '2025-11-22_12' or similar compact forms.

    Returns:
        Tuple[int, int, int, int]: (year, month, day, hour).
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.string_to_yyyymmddhh(s)


def add_trailing_slash(s: Optional[str]) -> Optional[str]:
    """
    This small helper appends a trailing slash to path-like strings when
    one is not already present. It is useful when programmatically
    building directory paths to avoid accidental double-slashes or
    missing separators. When `None` is supplied the function returns
    `None` unchanged and it performs no filesystem validation.

    Parameters:
        s (str or None): Input path or URL string. If `None`, the function returns `None` unchanged.

    Returns:
        Optional[str]: The input string guaranteed to end with '/' when a non-None value is supplied, otherwise `None`.
    """
    if s is None:
        return None
    s_val: str = s
    return s_val if s_val.endswith('/') else s_val + '/'


def write_intermediate_data(intfile: Any, slab: Any, xlvl: float, proj: Any, outVarName: str, hdate: str, units: str, map_source: str, desc: str) -> None:
    """
    This adapter fills masked arrays with a large missing-value sentinel,
    ensures a minimal projection object exists for legacy consumers,
    and dispatches the write to the intermediate file's
    `write_next_met_field` API using the expected argument order. It is
    used by diagnostics and the processor to produce consistent
    intermediate MET fields and to centralize header formatting logic.

    Parameters:
        intfile (Any): Intermediate writer providing `write_next_met_field`.
        slab (Any): 2-D array-like slab (may be a masked array).
        xlvl (float): Vertical level sentinel or value for the slab.
        proj (Any): Projection object with expected attributes; a minimal
            fallback is created when `None` is provided.
        outVarName (str): Variable name for the MET header.
        hdate (str): Header date string in compact form.
        units (str): Units string for the slab values.
        map_source (str): Source/map metadata to include in the header.
        desc (str): Human-readable variable description.

    Returns:
        None: Side-effect writes to `intfile`.
    """
    missing_value = -1.0e30
    try:
        slab_filled = slab.filled(missing_value)
    except Exception:
        slab_filled = slab

    if proj is None:
        proj = SimpleNamespace(
            projType=0,
            startLat=0.0,
            startLon=0.0,
            startI=0,
            startJ=0,
            deltaLat=0.0,
            deltaLon=0.0,
            dx=0.0,
            dy=0.0,
            xlonc=0.0,
            truelat1=0.0,
            truelat2=0.0,
        )

    intfile.write_next_met_field(
        5, slab.shape[1], slab.shape[0], proj.projType, 0.0, xlvl,
        proj.startLat, proj.startLon, proj.startI, proj.startJ,
        proj.deltaLat, proj.deltaLon, proj.dx, proj.dy, proj.xlonc,
        proj.truelat1, proj.truelat2, 6371229.0, 0, outVarName,
        hdate, units, map_source, desc, slab_filled)


def debug(msg: str, *args: Any) -> None:
    """
    This helper centralizes debug output so the codebase remains quiet
    during normal runs and tests while still allowing verbose output
    when debugging is requested. It respects an in-process override set
    by `set_debug()` and falls back to the `INTGEN_DEBUG` environment
    variable when the in-process flag is not configured. The message
    template may be formatted with the provided positional `args` using
    Python's `str.format` semantics.

    Parameters:
        msg (str): Message template or string to print. If the template contains format fields, the function will attempt to format it with the subsequent `args` values.
        *args (any): Optional positional values used to format `msg`.

    Returns:
        None: No return value; side-effect writes to stdout when enabled.
    """
    global _INTGEN_DEBUG

    if _INTGEN_DEBUG is None:
        val = os.getenv('INTGEN_DEBUG', '')
        enabled = bool(val and val.lower() in ('1', 'true', 'yes'))
    else:
        enabled = bool(_INTGEN_DEBUG)

    if enabled:
        if args:
            try:
                msg = msg.format(*args)
            except Exception:
                pass
        print('[intgen-debug] ' + msg)


def set_debug(flag: bool) -> None:
    """
    Call this from program code (for example, the CLI) to toggle debug
    output for the current process without requiring environment
    variables. The in-process flag set by this function takes precedence
    over the `INTGEN_DEBUG` environment variable while it is defined.

    Parameters:
        flag (bool): True to enable debug output, False to disable it.

    Returns:
        None: No return value; the effect is applied to module-level state.
    """
    global _INTGEN_DEBUG
    _INTGEN_DEBUG = bool(flag)
