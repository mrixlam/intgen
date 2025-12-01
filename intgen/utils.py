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

    return SpecDateTime.parse_compact_to_components(s)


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
        # Provide a minimal projection object with the new descriptive
        # attribute names only. Legacy short names have been removed.
        proj = SimpleNamespace(
            proj_code=0,
            startlat=0.0,
            startlon=0.0,
            start_i_index=0,
            start_j_index=0,
            delta_latitude=0.0,
            delta_longitude=0.0,
            grid_spacing_x=0.0,
            grid_spacing_y=0.0,
            central_longitude=0.0,
            standard_parallel_1=0.0,
            standard_parallel_2=0.0,
            earth_radius=6371229.0,
        )

    # Collect values with graceful fallbacks between new descriptive
    # attribute names and older legacy names to preserve runtime
    # compatibility with external scripts and callers.
    projection_input = getattr(proj, 'proj_code', 0)
    start_latitude = getattr(proj, 'startlat', 0.0)
    start_longitude = getattr(proj, 'startlon', 0.0)
    start_i_index = getattr(proj, 'start_i_index', 0)
    start_j_index = getattr(proj, 'start_j_index', 0)
    delta_latitude = getattr(proj, 'delta_latitude', 0.0)
    delta_longitude = getattr(proj, 'delta_longitude', 0.0)
    grid_dx = getattr(proj, 'grid_spacing_x', 0.0)
    grid_dy = getattr(proj, 'grid_spacing_y', 0.0)
    central_longitude = getattr(proj, 'central_longitude', 0.0)
    true_lat1 = getattr(proj, 'standard_parallel_1', 0.0)
    true_lat2 = getattr(proj, 'standard_parallel_2', 0.0)
    earth_radius = getattr(proj, 'earth_radius', 6371229.0)

    intfile.write_next_met_field(
        5,
        slab.shape[1],
        slab.shape[0],
        projection_input,
        0.0,
        xlvl,
        start_latitude,
        start_longitude,
        start_i_index,
        start_j_index,
        delta_latitude,
        delta_longitude,
        grid_dx,
        grid_dy,
        central_longitude,
        true_lat1,
        true_lat2,
        earth_radius,
        0,
        outVarName,
        hdate,
        units,
        map_source,
        desc,
        slab_filled,
    )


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


class VarNameMatcher:
    """
    Heuristic matcher to map intermediate field names (e.g., 'TT', 'SST')
    to likely NetCDF variable names. Instantiate with a NetCDF4
    `Dataset` object or a sequence of variable names/metadata and call
    `match(int_field, int_level=None, preferred=None)` to get the best
    match or `None` when no reasonable mapping is found.

    The matcher uses a few heuristics in order:
    - If `preferred` is provided and matches (case-insensitive), return it.
    - Consult a small built-in common-name map for typical mappings.
    - Case-insensitive exact match against variable names.
    - Case-insensitive substring match against variable names.
    - Scan variable `standard_name`/`long_name` attributes for token matches.
    """

    COMMON = {
        'GEOPT': 'z',
        'SPECHUMD': 'q',
        'TT': 't2m',
        'UU': 'var_10u',
        'VV': 'var_10v',
        'PSFC': 'sp',
        'PMSL': 'msl',
        'SST': 'sstk',
        'SKINTEMP': 'skt',
        'SM000007': 'swvl1',
        'SM007028': 'swvl2',
        'SM028100': 'swvl3',
        'SM100289': 'swvl4',
        'ST000007': 'stl1',
        'ST007028': 'stl2',
        'ST028100': 'stl3',
        'ST100289': 'stl4',
        'SEAICE': 'ci',
        'DEWPT': 'var_2d',
        'SNOW_DEN': 'rsn',
        'SNOW_EC': 'sd',
        'LANDSEA': 'lsm',
        'SOILGEO': 'z',
    }

    def __init__(self, nc_dataset):
        self.nc = nc_dataset


    def _get_var_attr(self, var, attr: str):
        try:
            return getattr(var, attr) if hasattr(var, attr) else var.getncattr(attr)
        except Exception:
            return None

    def _match_by_name_or_attr(self, varnames, tokens):
        # tokens: sequence of lowercase tokens to check
        if not tokens:
            return None
        # exact name match
        for v in varnames:
            if v.lower() in tokens:
                return v
        # substring match
        for v in varnames:
            name = v.lower()
            if any(t in name for t in tokens):
                return v
        # attribute match (inline attribute-inspection to avoid single-use helper)
        for v in varnames:
            var = self.nc.variables[v]
            if not tokens:
                continue
            for attr in ('standard_name', 'long_name', 'units'):
                val = self._get_var_attr(var, attr)
                if not val:
                    continue
                sval = str(val).lower()
                if any(t in sval for t in tokens):
                    return v
        return None

    def _level_heuristic_match(self, varnames, lvl: Optional[float]):
        if lvl is None:
            return None
        # surface-like
        if lvl >= 200000:
            surface_keys = ('surface', 'sfc', 'sea', 'sst', 'skin', 'sea_surface', 'landsea')
            for v in varnames:
                name = v.lower()
                if any(k in name for k in surface_keys):
                    return v
                var = self.nc.variables[v]
                for attr in ('long_name', 'standard_name'):
                    val = self._get_var_attr(var, attr)
                    if val and any(k in str(val).lower() for k in surface_keys):
                        return v

        # meter keys for 2m/10m
        try:
            small_int = int(lvl)
        except Exception:
            small_int = None
        if small_int in (2, 10):
            meter_keys = (f"{small_int}m", f"{small_int}_m", f"_{small_int}m", f"{small_int}metre")
            for v in varnames:
                name = v.lower()
                if any(k in name for k in meter_keys):
                    return v
                var = self.nc.variables[v]
                for attr in ('long_name', 'standard_name'):
                    val = self._get_var_attr(var, attr)
                    if val and any(k in str(val).lower() for k in meter_keys):
                        return v

        # pressure/level heuristics
        if 20 < (lvl or 0) <= 2000:
            level_keys = ('level', 'plev', 'hpa', 'mb', 'pa', 'pressure')
            for v in varnames:
                name = v.lower()
                if any(k in name for k in level_keys):
                    return v
                var = self.nc.variables[v]
                for attr in ('long_name', 'standard_name'):
                    val = self._get_var_attr(var, attr)
                    if val and any(k in str(val).lower() for k in level_keys):
                        return v

        return None

    def _match_special_tuv(self, key: str, int_level: Optional[float], varnames):
        """Handle TT/UU/VV special-case matching using candidates and level heuristics."""
        if key not in ('TT', 'UU', 'VV'):
            return None

        lvl = None
        if int_level is not None:
            try:
                lvl = float(int_level)
            except Exception:
                lvl = None

        is_surface = False
        if lvl is not None:
            if lvl >= 200000 or int(lvl) in (2, 10):
                is_surface = True

        if key == 'TT':
            candidates = ['t2m', 't_2m', '2t', 'temp2m', 'air_temperature', 'tas', 't2'] if is_surface else ['t', 'temp', 'air_temperature', 'tas']
        elif key == 'UU':
            candidates = ['u10', 'u_10', 'var_10u', '10u', 'u10m'] if is_surface else ['u', 'ua', 'uwind']
        else:  # VV
            candidates = ['v10', 'v_10', 'var_10v', '10v', 'v10m'] if is_surface else ['v', 'va', 'vwind']

        tokens = [c.lower() for c in candidates]
        found = self._match_by_name_or_attr(varnames, tokens)

        if found:
            return found

        # Fall back to level heuristics if candidate matching failed
        return self._level_heuristic_match(varnames, lvl)

    def match(self, int_field: str, int_level: Optional[float] = None, preferred: Optional[str] = None):
        if not int_field:
            return None

        varnames = list(self.nc.variables.keys())

        # 1) Preferred explicit name
        if preferred:
            pref_lower = preferred.lower()
            for v in varnames:
                if v.lower() == pref_lower:
                    return v

        key = int_field.strip()
        found = self._match_special_tuv(key, int_level, varnames)

        if found:
            return found

        # 2) Common map
        if key in self.COMMON:
            guess = self.COMMON[key]
            for v in varnames:
                if v.lower() == guess.lower():
                    return v

        # 3) Exact case-insensitive match
        key_lower = key.lower()
        for v in varnames:
            if v.lower() == key_lower:
                return v

        # 4) Substring match
        for v in varnames:
            name = v.lower()
            if key_lower in name or name in key_lower:
                return v

        # 5) Inspect attributes like long_name or standard_name
        for v in varnames:
            var = self.nc.variables[v]
            for attr in ('standard_name', 'long_name', 'units'):
                val = self._get_var_attr(var, attr)
                if not val:
                    continue
                if key_lower in str(val).lower():
                    return v

        # 6) Level heuristics
        if int_level is not None:
            try:
                lvl = float(int_level)
            except Exception:
                lvl = None
            found = self._level_heuristic_match(varnames, lvl)
            if found:
                return found

        return None
