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

    def __init__(self, varname: Optional[str], era5: Optional[str], template: Optional[str], spec: Any, group: Optional[str] = None, fail_on_missing: bool = False, primary_source: str = 'era5') -> None:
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
            if grp == 'modlevel':
                start = dt.strftime('%Y%m%d%H')
                end = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
                return tmpl.format(start, end)
            if grp == 'common':
                start = dt.strftime('%Y%m%d') + '00'
                end = dt.strftime('%Y%m%d') + '23'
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
        yyyy, mm, dd, hh = SpecDateTime.string_to_yyyymmddhh(initdate)
        dt = datetime.datetime(yyyy, mm, dd, hh)
        tmpl = self.template or ''
        use_hour = (self.group or '').lower() in ('modlevel', 'isobaric')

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
        else:
            fname = self._format_template_filename(dt, tmpl, use_hour)
            preferred_rel = self._get_preferred_relative_path(dt, tmpl)
            base = os.path.basename(fname)
            vars_list = self._build_candidate_variants(preferred_rel, base, dt)

        primary_loc, secondary_loc = self._get_spec_locators(primary)
        all_candidates = self._collect_candidate_paths(vars_list, primary_loc, secondary_loc)
        found = self._first_existing_path(all_candidates)

        if found is None:
            try:
                grp = (self.group or '').lower()
                if grp == 'modlevel' and hasattr(self._spec, 'default_intvar_templates'):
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
        return 0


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
