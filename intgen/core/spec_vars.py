#!/usr/bin/env python3

"""
Variable descriptor helpers and file-location utilities.

This module defines `VarDesc` (and lightweight subclasses) — the minimal
variable descriptor objects consumed by the CLI and `IntProcessor`. A
`VarDesc` encapsulates output and source names, a filename template, a
reference to an input `spec`, and small helpers that translate templates
and spec descriptors into prioritized candidate paths. The primary
responsibility here is locating the correct input file for a given
initialization time: formatting template names, building candidate
relative paths, delegating to spec `locate_*` functions when available,
and returning the first existing file path (with configurable
fallbacks). Keeping this logic centralized simplifies the CLI and
processor code and makes unit testing straightforward.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""
from __future__ import annotations

import os
import datetime
from typing import Optional, Any, List, Tuple

from intgen.core.spec_datetime import SpecDateTime
from intgen.utils import debug


class VarDesc:
    """
    VarDesc provides a compact description of a variable including output
    and source names, a filename template, and a reference to a source
    `spec` object implementing locator helpers. It centralizes logic for
    formatting templates, building candidate relative paths and locating
    the first existing input file for a given initialization time. The
    object is intentionally lightweight so the `IntProcessor` and CLI
    can consume it without depending on heavy I/O logic.
    """

    def __init__(self, varname: Optional[str], era5: Optional[str], template: Optional[str], spec: Any, group: Optional[str] = None, fail_on_missing: bool = False, primary_source: str = 'era5', allow_isobaric_fallback: Optional[bool] = None) -> None:
        """
        The constructor stores variable naming metadata, template strings
        and a reference to a spec object that implements file-locating
        helpers. The `group` and `primary_source` control template
        interpretation and whether ERA5 or IFS locators are preferred.

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            era5 (Optional[str]): Source name used for ERA5 mappings.
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors.
            primary_source (str): Which source locator to prefer ('era5'|'ifs').

        Returns:
            None
        """
        self.outVarName = varname
        self.ERA5name = era5
        self.template = template
        self.mapProj = None
        self._spec = spec
        self.fail_on_missing = fail_on_missing
        self.group = group
        # Whether a modlevel -> isobaric fallback is permitted when modlevel
        # files are not found. When `None` the original behavior is
        # preserved (fallback allowed); callers (e.g. CLI) can set this to
        # False to disallow implicit isobaric fallbacks.
        self.allow_isobaric_fallback = True if allow_isobaric_fallback is None else bool(allow_isobaric_fallback)
        # Which locate_* implementation to prefer: 'era5' or 'ifs'
        self._primary_source = (primary_source or 'era5').lower()

    def _format_template_filename(self, dt: datetime.datetime, tmpl: str, use_hour: bool) -> str:
        """
        The helper applies group-specific semantics (for example
        `isobaric`, `modlevel` or `common`) and fills multiple placeholders
        when present. When the template does not include explicit
        placeholders it delegates formatting to the associated spec
        object's `format_template` method.

        Parameters:
            dt (datetime.datetime): Reference datetime used for formatting.
            tmpl (str): Template string possibly containing placeholders.
            use_hour (bool): Whether hour-resolution should be used when delegating to the spec formatter.

        Returns:
            str: The formatted filename (relative or absolute depending on the template).
        """
        grp = (self.group or '').lower()

        if tmpl.count("{}") >= 2:
            if grp == 'isobaric':
                start = dt.strftime('%Y%m%d') + '00'
                end = dt.strftime('%Y%m%d') + '23'
                return tmpl.format(start, end)
            if grp == 'common':
                try:
                    month_start = dt.replace(day=1)
                    next_month = (month_start + datetime.timedelta(days=32)).replace(day=1)
                    month_end = next_month - datetime.timedelta(days=1)
                    start = month_start.strftime('%Y%m%d') + '00'
                    end = month_end.strftime('%Y%m%d') + '23'
                    return tmpl.format(start, end)
                except Exception:
                    pass
            if grp == 'modlevel':
                start = dt.strftime('%Y%m%d%H')
                end = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
                return tmpl.format(start, end)
        return self._spec.format_template(tmpl, dt, use_hour=use_hour)

    def _get_preferred_relative_path(self, dt: datetime.datetime, tmpl: str) -> Optional[str]:
        """
        The method requests generated variable descriptors from the spec
        (via `build_intvar_descriptors`) and searches for one matching this
        descriptor's `outVarName`. If a descriptor with a matching
        `template` is found, the function returns the `ERA5file` or
        `IFSfile` relative path from that descriptor; otherwise it may
        return the first matched descriptor's preferred path.

        Parameters:
            dt (datetime.datetime): Reference datetime used to build descriptors.
            tmpl (str): Template string used to match descriptors.

        Returns:
            Optional[str]: Relative path when available, else `None`.
        """
        try:
            isobaric_flag = (self.group or '').lower() == 'isobaric'
            descs = self._spec.build_intvar_descriptors(isobaric=isobaric_flag, dt=dt)
            matches = [d for d in descs if (d.get('outVarName') or '').upper() == (self.outVarName or '').upper()]

            if not matches:
                return None

            for d in matches:
                if (d.get('template') or '') == tmpl:
                    return d.get('ERA5file') or d.get('IFSfile')
            return matches[0].get('ERA5file') or matches[0].get('IFSfile')
        except Exception:
            return None

    def _build_candidate_variants(self, preferred_rel: Optional[str], base_name: str, dt: datetime.datetime) -> List[str]:
        """
        When a `preferred_rel` is supplied it will be the highest priority
        entry; otherwise sensible defaults derived from `dt` are returned
        (e.g. `YYYYMMDD/filename`, `YYYYMM/filename`, or bare `filename`).

        Parameters:
            preferred_rel (Optional[str]): Preferred relative path from the spec descriptor, or `None`.
            base_name (str): Basename of the expected file.
            dt (datetime.datetime): Reference datetime used to compute date-based directory components.

        Returns:
            List[str]: Ordered list of candidate relative paths.
        """
        if not preferred_rel:
            return [os.path.join(dt.strftime('%Y%m%d'), base_name), os.path.join(dt.strftime('%Y%m'), base_name), base_name]

        res: List[str] = [preferred_rel]
        rel_norm = os.path.normpath(preferred_rel)

        first_comp = rel_norm.split(os.path.sep)[0] if rel_norm else ''

        if first_comp.isdigit() and len(first_comp) == 8:
            res.append(os.path.join(dt.strftime('%Y%m'), base_name))
        elif first_comp.isdigit() and len(first_comp) == 6:
            pass
        else:
            res.extend([os.path.join(dt.strftime('%Y%m%d'), base_name), os.path.join(dt.strftime('%Y%m'), base_name)])
        return res

    def _get_spec_locators(self, p: str) -> Tuple[Optional[Any], Optional[Any]]:
        """
        Based on the preference string `p` this returns a tuple
        `(primary_locator, secondary_locator)` where each element is either
        a callable locator function from the spec (`locate_era5_file` or
        `locate_ifs_file`) or `None` if the spec does not provide it.

        Parameters:
            p (str): Preference string, either `'era5'` or `'ifs'`.

        Returns:
            Tuple[Optional[callable], Optional[callable]]: (primary_locator, secondary_locator).
        """
        loc_era = getattr(self._spec, 'locate_era5_file', None)
        loc_ifs = getattr(self._spec, 'locate_ifs_file', None)

        if (p or '').lower() == 'ifs':
            return loc_ifs, loc_era

        return loc_era, loc_ifs

    def _collect_candidate_paths(self, vars_list: List[str], primary_loc: Optional[Any], secondary_loc: Optional[Any]) -> List[str]:
        """
        For each relative path in `vars_list` this function attempts to call
        `primary_loc` (if present) to obtain concrete absolute paths. If
        `primary_loc` is not available it falls back to `secondary_loc`. On
        any error the code falls back to using `os.path.abspath` for the
        candidate.

        Parameters:
            vars_list (List[str]): List of relative path candidates.
            primary_loc (Optional[callable]): Primary locator callable from the spec (may be `None`).
            secondary_loc (Optional[callable]): Secondary locator callable from the spec (may be `None`).

        Returns:
            List[str]: Flattened list of absolute candidate paths.
        """
        cands_all: List[str] = []

        for v in vars_list:
            try:
                if primary_loc:
                    cands = primary_loc(v, return_candidates=True, group=self.group)
                elif secondary_loc:
                    cands = secondary_loc(v, return_candidates=True, group=self.group)
                else:
                    cands = [os.path.abspath(v)]
            except Exception:
                cands = [os.path.abspath(v)]
            cands_all.extend(cands or [])
        return cands_all

    def _first_existing_path(self, candidates: List[str]) -> Optional[str]:
        """
        The function iterates over the ordered `candidates` list and tests
        each path using `os.path.exists`, returning the first match. Any
        errors encountered while checking a path are ignored and the loop
        continues.

        Parameters:
            candidates (List[str]): Ordered list of filesystem paths to test.

        Returns:
            Optional[str]: The first existing path or `None` when none exist.
        """
        for c in candidates:
            try:
                if os.path.exists(c):
                    return c
            except Exception:
                continue
        return None

    def _build_vars_list(self, dt: datetime.datetime, tmpl: str) -> Tuple[str, List[str]]:
        """Return (fname, vars_list) for the given template and group.

        Encapsulates template formatting, preferred-relative lookup and
        candidate-variant construction used by `_locate_input_file`.
        """
        fname = tmpl
        grp = (self.group or '').lower()

        if grp == 'invariant':
            base = os.path.basename(tmpl)
            try:
                start_dt, _ = self._spec._parse_date_tokens(base, None, None)
            except Exception:
                start_dt = None

            if start_dt:
                vars_list = [os.path.join(start_dt.strftime('%Y%m'), base), base]
            else:
                vars_list = [base]
            return fname, vars_list

        fname = self._format_template_filename(dt, tmpl, (self.group or '').lower() in ('modlevel', 'isobaric'))
        preferred_rel = self._get_preferred_relative_path(dt, tmpl)
        base = os.path.basename(fname)
        vars_list = self._build_candidate_variants(preferred_rel, base, dt)
        return fname, vars_list

    def _try_modlevel_isobaric_fallback(self, dt: datetime.datetime, primary: str) -> Optional[str]:
        """Attempt fallback lookup for modlevel -> isobaric alternatives.

        Mirrors the original long fallback block in `_locate_input_file`.
        Returns a found path or None.
        """
        try:
            # If callers have explicitly disabled isobaric fallbacks (for
            # example when the CLI did not request `--isobaric`) we must not
            # attempt to locate isobaric alternatives.
            if not getattr(self, 'allow_isobaric_fallback', True):
                return None
            grp = (self.group or '').lower()
            if grp != 'modlevel' or not hasattr(self._spec, 'default_intvar_templates'):
                return None

            templates = getattr(self._spec, 'default_intvar_templates', {})
            isos = templates.get('isobaric', [])

            for wps_name, era_name, alt_tmpl in isos:
                if wps_name != (self.outVarName or ''):
                    continue

                alt_rel = None

                try:
                    descs_iso = self._spec.build_intvar_descriptors(isobaric=True, dt=dt)
                    for dd in descs_iso:
                        if (dd.get('outVarName') or '').upper() == (wps_name or '').upper():
                            alt_rel = dd.get('ERA5file') or dd.get('IFSfile')
                            break
                except Exception:
                    alt_rel = None

                if not alt_rel:
                    if alt_tmpl.count("{}") >= 2:
                        start = dt.strftime('%Y%m%d') + '00'
                        end = dt.strftime('%Y%m%d') + '23'
                        alt_rel = alt_tmpl.format(start, end)
                    else:
                        alt_rel = self._spec.format_template(alt_tmpl, dt, use_hour=True)

                prim, sec = self._get_spec_locators(primary)

                try:
                    if prim:
                        found_alt = prim(alt_rel, group='isobaric')
                    elif sec:
                        found_alt = sec(alt_rel, group='isobaric')
                    else:
                        found_alt = None
                except Exception:
                    found_alt = None

                if found_alt:
                    return found_alt
        except Exception:
            return None
        return None

    def _locate_input_file(self, initdate: str, paths: Optional[List[str]] = None, primary: str = 'era5') -> Optional[str]:
        """
        The method converts `initdate` into a datetime, formats the
        variable's template (handling invariant/modlevel/isobaric groups),
        builds prioritized candidate relative paths and asks the spec's
        locator functions to expand them into absolute paths. If no path
        is found the method optionally attempts group-specific fallbacks
        for `isobaric` and raises a `FileNotFoundError` when
        `fail_on_missing` is set.

        Parameters:
            initdate (str): Initialization date string parseable by `SpecDateTime.string_to_yyyymmddhh` (e.g. '2022010100').
            paths (Optional[List[str]]): Optional list of base search paths (kept for API compatibility).
            primary (str): Which locator to prefer: `'era5'` or `'ifs'`.

        Returns:
            Optional[str]: Absolute path of the first matching input file, or `None` if no file was found.
        """
        yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(initdate)
        dt = datetime.datetime(yyyy, mm, dd, hh)
        tmpl = self.template or ''

        fname, vars_list = self._build_vars_list(dt, tmpl)

        primary_loc, secondary_loc = self._get_spec_locators(primary)
        all_candidates = self._collect_candidate_paths(vars_list, primary_loc, secondary_loc)
        found = self._first_existing_path(all_candidates)

        if found is None:
            try:
                alt = self._try_modlevel_isobaric_fallback(dt, primary)
                if alt:
                    return alt
            except Exception:
                pass

        if found is None and self.fail_on_missing:
            src = 'ERA5/IFS' if (getattr(self._spec, 'locate_era5_file', None) or getattr(self._spec, 'locate_ifs_file', None)) else 'input'
            raise FileNotFoundError(f"Input file not found for {self.outVarName} (template {fname}) at {initdate} — source={src}")
        return found

    def find_era5_file(self, initdate: str, paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This thin wrapper calls `_locate_input_file` while preferring the
        spec's ERA5 locator implementation. The method preserves the CLI
        API and returns an absolute path when available.

        Parameters:
            initdate (str): Initialization date string (see `_locate_input_file`).
            paths (Optional[List[str]]): Optional search paths passed through for API compatibility.

        Returns:
            Optional[str]: Absolute path to the ERA5-style input file, or `None` if not found.
        """
        return self._locate_input_file(initdate, paths=paths, primary='era5')

    def find_ifs_file(self, initdate: str, paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This wrapper calls `_locate_input_file` while preferring the spec's
        IFS locator implementation and returns a concrete absolute path if
        one is found.

        Parameters:
            initdate (str): Initialization date string (see `_locate_input_file`).
            paths (Optional[List[str]]): Optional search paths for API compatibility.

        Returns:
            Optional[str]: Absolute path to the IFS-style input file, or `None` if not found.
        """
        return self._locate_input_file(initdate, paths=paths, primary='ifs')

    def _to_datetime(self, obj: Any) -> Optional[datetime.datetime]:
        """Normalize various datetime-like objects to a timezone-naive datetime.

        This replaces the former `_to_dt` name with a more descriptive
        `_to_datetime` to make the purpose clearer in tests and logs.
        """
        if isinstance(obj, datetime.datetime):
            return obj.replace(tzinfo=None)
        try:
            import numpy as _np

            if isinstance(obj, _np.datetime64):
                try:
                    py = obj.astype('datetime64[s]').astype('O')
                    if isinstance(py, datetime.datetime):
                        return py
                except Exception:
                    pass
        except Exception:
            pass

        try:
            s = str(obj)
            if s.isdigit():
                if len(s) >= 10:
                    return datetime.datetime.strptime(s[:10], '%Y%m%d%H')
                if len(s) >= 8:
                    return datetime.datetime.strptime(s[:8], '%Y%m%d')
            s2 = s.replace('T', ' ')
            # strip timezone offsets like +00:00
            if '+' in s2:
                s2 = s2.split('+')[0]
            if '-' in s2[11:]:
                # avoid chopping the date component
                s2 = s2[:19]
            try:
                return datetime.datetime.fromisoformat(s2)
            except Exception:
                for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y%m%d%H', '%Y%m%d'):
                    try:
                        return datetime.datetime.strptime(s2, fmt)
                    except Exception:
                        continue
        except Exception:
            return None
        return None

    def _preview_values(self, tv: Any) -> List[Any]:
        """Return a small preview (up to 5 items) of an array-like value.

        Used to create concise debug output without materializing large arrays.
        """
        try:
            import numpy as _np

            if isinstance(tv, _np.ndarray):
                flat = tv.reshape(-1)
                return flat[:5].tolist()
        except Exception:
            pass
        try:
            it = iter(tv)
            res = []
            for _, v in zip(range(5), it):
                res.append(v)
            return res
        except Exception:
            return [tv]

    def _match_time_iterable(self, times_iter: Any, target: Optional[datetime.datetime]) -> Optional[int]:
        """Try to match an iterable of time-like objects to `target` using `_to_datetime`.

        Returns the matching index or None if not found.
        """
        if target is None:
            return None
        try:
            for i, t in enumerate(times_iter):
                td = self._to_datetime(t)
                if td is not None and target == td:
                    return i
        except Exception:
            return None
        return None

    def _match_numeric_timestamps(self, arr_like: Any, target: Optional[datetime.datetime]) -> Optional[int]:
        """Attempt numeric matches for arrays storing YYYYMMDD or YYYYMMDDHH-like ints.

        Returns the matching index or None when no match is found.
        """
        if target is None:
            return None
        try:
            nums = [int(x) for x in arr_like]
        except Exception:
            return None

        try:
            targ_int = int(target.strftime('%Y%m%d%H'))

            for i, n in enumerate(nums):
                if n == targ_int:
                    return i

            targ_day = int(target.strftime('%Y%m%d'))

            for i, n in enumerate(nums):
                if n == targ_day:
                    return i
        except Exception:
            return None
        return None

    def _scan_canonical_time_variables(self, ds: Any, target: Optional[datetime.datetime]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """Scan the canonical time variables (utc_date, time, date) for a match.

        Returns (index_or_None, checked_for_debug).
        """
        from netCDF4 import num2date
        checked: List[Tuple[str, Any]] = []
        time_keys = ['utc_date', 'time', 'date']

        try:
            for key in time_keys:
                if key not in ds.variables:
                    continue
                try:
                    tv = ds.variables[key][:]
                except Exception:
                    continue

                try:
                    checked.append((key, self._preview_values(tv)))
                except Exception:
                    try:
                        checked.append((key, str(tv)))
                    except Exception:
                        checked.append((key, []))

                var = ds.variables[key]
                units = getattr(var, 'units', None)

                if units and target is not None:
                    try:
                        times = num2date(tv, units)
                        if isinstance(times, datetime.datetime):
                            times_iter = [times]
                        else:
                            try:
                                iter(times)
                                times_iter = times
                            except Exception:
                                times_iter = [times]

                        idx = self._match_time_iterable(times_iter, target)

                        if idx is not None:
                            return idx, checked
                    except Exception:
                        pass

                try:
                    idx = self._match_numeric_timestamps(tv, target)
                    if idx is not None:
                        return idx, checked
                except Exception:
                    pass
        except Exception:
            return None, checked
        return None, checked

    def _scan_all_one_dimensional_variables(self, ds: Any, target: Optional[datetime.datetime], checked: List[Tuple[str, Any]]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """Scan all 1-D variables as a last resort for numeric time-like arrays.

        Appends to `checked` for debug and returns (index_or_None, checked).
        """
        try:
            for name, var in ds.variables.items():
                try:
                    arr = var[:]
                except Exception:
                    continue

                if getattr(arr, 'ndim', 0) != 1:
                    continue

                try:
                    checked.append((name, self._preview_values(arr)))
                except Exception:
                    checked.append((name, []))

                try:
                    idx = self._match_numeric_timestamps(arr, target)
                    if idx is not None:
                        return idx, checked
                except Exception:
                    continue
        except Exception:
            return None, checked
        return None, checked

    def _scan_dataset_for_time_index(self, ds: Any, target: Optional[datetime.datetime]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """Scan an open netCDF4 Dataset for a matching time index.

        Returns a tuple: (found_index_or_None, checked_list_for_debug).
        The `checked_list_for_debug` mirrors the previous `checked` variable
        used for diagnostics when no match is found.
        """
        checked: List[Tuple[str, Any]] = []

        try:
            idx, checked = self._scan_canonical_time_variables(ds, target)

            if idx is not None:
                return idx, checked

            idx, checked = self._scan_all_one_dimensional_variables(ds, target, checked)

            if idx is not None:
                return idx, checked
        except Exception:
            return None, checked
        return None, checked

    def find_time_index(self, filename: str, initdate: str) -> int:
        """
        This method forms part of the minimal descriptor API expected by
        `IntProcessor`. The base-class implementation is a placeholder
        that returns zero; concrete spec implementations or subclasses
        should override it with format-aware logic to compute the proper
        time index.

        Parameters:
            filename (str): Path to the input file.
            initdate (str): Initialization date string used to compute the time index.

        Returns:
            int: Time index (0-based) corresponding to `initdate` in the provided `filename`.
        """
        from netCDF4 import Dataset

        try:
            yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(initdate)
            target = None

            try:
                target = datetime.datetime(yyyy, mm, dd, hh)
            except Exception:
                target = None

            with Dataset(filename) as ds:
                idx, checked = self._scan_dataset_for_time_index(ds, target)
                if idx is not None:
                    return idx
        except Exception:
            return 0

        try:
            checked_str = ', '.join(f"{n}=>{v}" for n, v in checked)
            debug("find_time_index: no matching time found in '{}' for initdate '{}'; checked={}", filename, initdate, checked_str)
        except Exception:
            pass
        return -1


class Era5Var(VarDesc):
    """
    This thin subclass fixes `primary_source` to `'era5'` so that calls to
    `find_era5_file` and the internal locating logic will prefer ERA5
    locators when expanding candidate paths. It otherwise behaves like
    `VarDesc` and inherits all template and locating helpers.
    """
    def __init__(self, varname: Optional[str], era5: Optional[str], template: Optional[str], spec: Any, group: Optional[str] = None, fail_on_missing: bool = False) -> None:
        """
        Initialize an Era5Var which prefers ERA5 locators.

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            era5 (Optional[str]): Source name mapping for ERA5.
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors.

        Returns:
            None
        """
        super().__init__(varname, era5, template, spec, group=group, fail_on_missing=fail_on_missing, primary_source='era5')


class IfsVar(VarDesc):
    """
    This subclass is analogous to `Era5Var` but configures the descriptor
    to prefer IFS locators when expanding candidate paths. It otherwise
    inherits all functionality from `VarDesc`.
    """
    def __init__(self, varname: Optional[str], era5: Optional[str], template: Optional[str], spec: Any, group: Optional[str] = None, fail_on_missing: bool = False) -> None:
        """
        Initialize an IfsVar which prefers IFS locators.

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            era5 (Optional[str]): Source name mapping (may be unused for IFS).
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors.

        Returns:
            None
        """
        super().__init__(varname, era5, template, spec, group=group, fail_on_missing=fail_on_missing, primary_source='ifs')


__all__ = ["VarDesc", "Era5Var", "IfsVar"]
