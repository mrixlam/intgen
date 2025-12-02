#!/usr/bin/env python3

"""
ERA5 input-spec and archive layout utilities.

`InputSpecERA5` centralizes knowledge about common ERA5 archive
layouts, filename templates, and runtime discovery heuristics. It
provides helpers to format variable templates for a given date (with
special handling for multi-placeholder templates), probe archive
locations to detect model-level availability, resolve relative
template names to concrete filesystem candidates (with optional glob
fallbacks), and produce descriptor dictionaries that the processor and
CLI consume to build `VarDesc` objects. Keeping template-formatting and
lookup logic here keeps higher-level processing code simple and makes
it straightforward to mock or override discovery behavior in tests.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import os
import re
import glob
import datetime
from typing import Optional, List, Dict, Union, Tuple

from intgen.utils import add_trailing_slash, debug
from intgen.core.spec_input import InputDirectorySpec


class InputSpecERA5:
    """
    Keys used in the underlying `InputDirectorySpec` are:
      - `hourly` : hourly ERA5 files
      - `monthly`: monthly aggregated ERA5 files
      - `model`  : model-level ERA5 files
      - `pressure`: pressure-level ERA5 files
      - `surface`: surface-level ERA5 files

    Each getter will fall back to a composed path using `base_dir` when a
    specific mapping is not provided.
    """

    def __init__(self, base_dir: Optional[str] = None, mappings: Optional[dict] = None) -> None:
        """
        This initializer configures base directory settings and default
        templates used to identify ERA5 hourly, monthly, model-level,
        pressure-level and surface files. It also probes common archive
        locations to determine whether model-level (modlevel) files are
        available which influences subsequent lookup behavior.

        Parameters:
            base_dir (Optional[str]): Optional base directory to prepend to
                relative file paths when locating files.
            mappings (Optional[dict]): Optional directory mappings passed to
                the underlying `InputDirectorySpec`.

        Returns:
            None: This constructor does not return a value.
        """
        self.spec = InputDirectorySpec(mappings=mappings)
        self.base_dir = add_trailing_slash(base_dir) if base_dir else None

        self.default_glade_paths = [
            '/glade/campaign/collections/rda/data/d633006/e5.oper.an.ml/',
            '/glade/campaign/collections/rda/data/d633000/e5.oper.an.pl/',
            '/glade/campaign/collections/rda/data/d633000/e5.oper.an.sfc/',
            '/glade/campaign/collections/rda/data/d633000/e5.oper.invariant/',
        ]

        self.default_intvar_templates = {
            'isobaric': [
                ('GEOPT', 'Z', 'e5.oper.an.pl.128_129_z.regn320sc.{}_{}.nc'),
                ('SPECHUMD', 'Q', 'e5.oper.an.pl.128_133_q.regn320sc.{}_{}.nc'),
                ('TT', 'T', 'e5.oper.an.pl.128_130_t.regn320sc.{}_{}.nc'),
                ('UU', 'U', 'e5.oper.an.pl.128_131_u.regn320uv.{}_{}.nc'),
                ('VV', 'V', 'e5.oper.an.pl.128_132_v.regn320uv.{}_{}.nc'),
            ],
            'modlevel': [
                ('SPECHUMD', 'Q', 'e5.oper.an.ml.0_5_0_1_0_q.regn320sc.{}_{}.nc'),
                ('TT', 'T', 'e5.oper.an.ml.0_5_0_0_0_t.regn320sc.{}_{}.nc'),
                ('UU', 'U', 'e5.oper.an.ml.0_5_0_2_2_u.regn320uv.{}_{}.nc'),
                ('VV', 'V', 'e5.oper.an.ml.0_5_0_2_3_v.regn320uv.{}_{}.nc'),
            ],
            'common': [
                ('SST', 'SSTK', 'e5.oper.an.sfc.128_034_sstk.regn320sc.{}_{}.nc'),
                ('SKINTEMP', 'SKT', 'e5.oper.an.sfc.128_235_skt.regn320sc.{}_{}.nc'),
                ('SM000007', 'SWVL1', 'e5.oper.an.sfc.128_039_swvl1.regn320sc.{}_{}.nc'),
                ('SM007028', 'SWVL2', 'e5.oper.an.sfc.128_040_swvl2.regn320sc.{}_{}.nc'),
                ('SM028100', 'SWVL3', 'e5.oper.an.sfc.128_041_swvl3.regn320sc.{}_{}.nc'),
                ('SM100289', 'SWVL4', 'e5.oper.an.sfc.128_042_swvl4.regn320sc.{}_{}.nc'),
                ('ST000007', 'STL1', 'e5.oper.an.sfc.128_139_stl1.regn320sc.{}_{}.nc'),
                ('ST007028', 'STL2', 'e5.oper.an.sfc.128_170_stl2.regn320sc.{}_{}.nc'),
                ('ST028100', 'STL3', 'e5.oper.an.sfc.128_183_stl3.regn320sc.{}_{}.nc'),
                ('ST100289', 'STL4', 'e5.oper.an.sfc.128_236_stl4.regn320sc.{}_{}.nc'),
                ('SEAICE', 'CI', 'e5.oper.an.sfc.128_031_ci.regn320sc.{}_{}.nc'),
                ('TT', 'VAR_2T', 'e5.oper.an.sfc.128_167_2t.regn320sc.{}_{}.nc'),
                ('DEWPT', 'VAR_2D', 'e5.oper.an.sfc.128_168_2d.regn320sc.{}_{}.nc'),
                ('UU', 'VAR_10U', 'e5.oper.an.sfc.128_165_10u.regn320sc.{}_{}.nc'),
                ('VV', 'VAR_10V', 'e5.oper.an.sfc.128_166_10v.regn320sc.{}_{}.nc'),
                ('SNOW_DEN', 'RSN', 'e5.oper.an.sfc.128_033_rsn.regn320sc.{}_{}.nc'),
                ('SNOW_EC', 'SD', 'e5.oper.an.sfc.128_141_sd.regn320sc.{}_{}.nc'),
                ('PMSL', 'MSL', 'e5.oper.an.sfc.128_151_msl.regn320sc.{}_{}.nc'),
                ('PSFC', 'SP', 'e5.oper.an.sfc.128_134_sp.regn320sc.{}_{}.nc'),
            ],
            'invariant': [
                ('LANDSEA', 'LSM', 'e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc'),
                ('SOILGEO', 'Z', 'e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc'),
            ],
        }

        self._has_model_level = None
        self._probe_archive_availability()

    def _ensure_template_has_placeholder(self) -> None:
        """
        This helper scans the `default_intvar_templates` mapping and verifies
        that every non-invariant template contains at least one '{}' placeholder
        required for date substitution. If missing placeholders are found the
        method raises a `ValueError` listing the offending template entries.
        This check prevents subtle runtime formatting errors later in the
        lookup pipeline.

        Parameters:
            None

        Raises:
            ValueError: If any template is missing the '{}' placeholder.

        Returns:
            None: This function raises on failure and returns `None` on success.
        """
        missing = []

        for group, items in self.default_intvar_templates.items():
            for varname, era5, tmpl in items:
                if group == 'invariant':
                    continue
                if '{}' not in tmpl:
                    missing.append((group, varname, tmpl))

        if missing:
            msgs = [f"{g}:{w}:{t}" for g, w, t in missing]
            raise ValueError('Templates missing "{}" placeholder: ' + ', '.join(msgs))

    def format_template(self, template: str, dt: datetime.datetime, use_hour: bool = False) -> str:
        """
        The function substitutes the '{}' token in `template` with either a
        YYYYMMDD or YYYYMMDDHH formatted string depending on `use_hour`. It
        also leaves any 'yyyymm' token intact for callers that compose
        directory names separately. This helper centralizes date formatting
        semantics for the era5 templates used throughout the class.

        Parameters:
            template (str): Template string containing '{}' and optionally 'yyyymm'.
            dt (datetime.datetime): Date to format into the template.
            use_hour (bool): If True, include hour (HH) in the replacement.

        Returns:
            str: Formatted filename or path with date tokens substituted.
        """
        if use_hour:
            return template.format(dt.strftime('%Y%m%d%H'))
        return template.format(dt.strftime('%Y%m%d'))

    def _probe_archive_availability(self) -> None:
        """
        This routine walks a set of common archive locations and attempts to
        detect a representative model-level file. The result is cached in
        `self._has_model_level` and used to short-circuit later lookups for
        modlevel variables when the archive is not present. The probing is
        intentionally conservative and tolerates filesystem errors.

        Parameters:
            None

        Returns:
            None: Sets `self._has_model_level` as a side effect.
        """
        self._has_model_level = False
        for p in self.default_glade_paths:
            if 'e5.oper.an.ml' not in p and 'e5.oper.an.ml' not in os.path.basename(p):
                continue
            if not os.path.exists(p):
                continue
            try:
                for root, dirs, files in os.walk(p):
                    for fn in files:
                        if fn.endswith('.nc') and ('_q.' in fn or '.0_5_0_1_0_q' in fn):
                            self._has_model_level = True
                            return
                    break
            except Exception:
                continue

    def build_intvar_descriptors(self, isobaric: bool, dt: datetime.datetime) -> List[Dict[str, str]]:
        """
        Given a datetime `dt` and a group hint (`isobaric` vs. model-level),
        this helper formats the configured templates (including those with
        multiple '{}' placeholders) and composes relative ERA5 file paths.
        The produced descriptors contain metadata such as the output variable
        name, ERA5 variable name, relative file path, original template and
        group; callers can convert these descriptors into `VarDesc` objects
        or use them to search for files on disk.

        Parameters:
            isobaric (bool): If True, build descriptors for isobaric (pressure) level variables.
            dt (datetime.datetime): Reference datetime used to format names.

        Returns:
            List[Dict[str, str]]: A list of descriptor dictionaries with keys
                like 'outVarName', 'ERA5name', 'ERA5file', 'template', and 'group'.
        """
        self._ensure_template_has_placeholder()
        group = 'isobaric' if isobaric else 'modlevel'
        out: List[Dict[str, str]] = []

        subdir = dt.strftime('%Y%m')

        for items, grp in (
            (self.default_intvar_templates.get(group, []), group),
            (self.default_intvar_templates.get('common', []), 'common'),
            (self.default_intvar_templates.get('invariant', []), 'invariant'),
        ):
            for varname, era5name, tmpl in items:
                use_hour = grp in ('modlevel', 'isobaric')
                if tmpl.count("{}") >= 2:
                    if grp == 'isobaric':
                        try:
                            start = dt.strftime('%Y%m%d') + '00'
                            end = dt.strftime('%Y%m%d') + '23'
                            fname = tmpl.format(start, end)
                        except Exception:
                            fname = self.format_template(tmpl, dt, use_hour=use_hour)
                    elif grp == 'common':
                        try:
                            month_start = dt.replace(day=1)
                            next_month = (month_start + datetime.timedelta(days=32)).replace(day=1)
                            month_end = next_month - datetime.timedelta(days=1)
                            start = month_start.strftime('%Y%m%d') + '00'
                            end = month_end.strftime('%Y%m%d') + '23'
                            fname = tmpl.format(start, end)
                        except Exception:
                            fname = self.format_template(tmpl, dt, use_hour=use_hour)
                    elif grp == 'modlevel':
                        try:
                            start = dt.strftime('%Y%m%d%H')
                            end = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
                            fname = tmpl.format(start, end)
                        except Exception:
                            fname = self.format_template(tmpl, dt, use_hour=use_hour)
                    else:
                        fname = self.format_template(tmpl, dt, use_hour=use_hour)
                else:
                    fname = self.format_template(tmpl, dt, use_hour=use_hour)

                base = os.path.basename(fname)

                if grp == 'invariant':
                    start_dt, _ = self._parse_date_tokens(base, None, None)
                    if start_dt:
                        full = os.path.join(start_dt.strftime('%Y%m'), base)
                    else:
                        full = base
                else:
                    full = os.path.join(subdir, base)
                out.append({'outVarName': varname, 'ERA5name': era5name, 'ERA5file': full, 'template': tmpl, 'group': grp})

        return out

    def _prefix_for_basename(self, base: str) -> Optional[str]:
        """
        The method looks for a dotted filename component that contains the
        numeric underscore pattern (e.g. '128_129_') and returns the portion
        of the basename up to and including that token. The prefix is useful
        when composing glob patterns to expand logical variable ensembles on
        disk.

        Parameters:
            base (str): Basename of a file (no directory component).

        Returns:
            Optional[str]: The inferred prefix string or `None` if no token was found.
        """
        parts = base.split('.')
        for i, p in enumerate(parts):
            if re.search(r"\d+_\d+_", p):
                return '.'.join(parts[: i + 1])
        return None

    def _glob_for_candidates(self, cands: List[str]) -> List[str]:
        """
        For each candidate path this helper infers a filename prefix (using
        `_prefix_for_basename`) and performs a filesystem glob to find other
        files that share the same ensemble prefix. The output is a de-duplicated
        list of matching absolute paths suitable as fallback candidates.

        Parameters:
            cands (List[str]): List of candidate file paths to expand.

        Returns:
            List[str]: Ordered list of glob-expanded candidate paths.
        """
        glob_matches: List[str] = []

        for c in cands:
            d = os.path.dirname(c) or '.'
            base = os.path.basename(c)
            prefix = self._prefix_for_basename(base)
            if not prefix:
                continue
            pattern = os.path.join(d, prefix + '.*.nc')
            try:
                matches = glob.glob(pattern)
            except Exception:
                matches = []
            for m in matches:
                if m not in cands and m not in glob_matches:
                    glob_matches.append(m)
        return glob_matches

    def _parse_date_tokens(self, fn: str, month_start: Optional[datetime.datetime], month_end: Optional[datetime.datetime]) -> Tuple[Optional[datetime.datetime], Optional[datetime.datetime]]:
        """
        The parser searches `fn` for tokens of the form `YYYYMMDD` or
        `YYYYMMDDHH`. When two tokens are present they are interpreted as
        start and end; a single token yields a start datetime with an
        hour-normalized end. If no tokens are found the function falls back
        to `month_start/month_end` when provided or a conservative default
        (1979-01-01) to indicate coverage.

        Parameters:
            fn (str): Filename to inspect for date tokens.
            month_start (Optional[datetime.datetime]): Optional fallback start datetime.
            month_end (Optional[datetime.datetime]): Optional fallback end datetime.

        Returns:
            Tuple[Optional[datetime.datetime], Optional[datetime.datetime]]: A
                two-element tuple `(start_dt, end_dt)` or `(None, None)` if parsing fails.
        """
        start_dt = None
        end_dt = None
        date_tokens = re.findall(r"(\d{8}(?:\d{2})?)", fn)

        if len(date_tokens) >= 2:
            s_tok = date_tokens[0]
            e_tok = date_tokens[1]
            try:
                start_dt = datetime.datetime.strptime(s_tok, '%Y%m%d%H') if len(s_tok) == 10 else datetime.datetime.strptime(s_tok, '%Y%m%d')
                if len(e_tok) == 10:
                    end_dt = datetime.datetime.strptime(e_tok, '%Y%m%d%H')
                else:
                    end_dt = datetime.datetime.strptime(e_tok, '%Y%m%d')
                    end_dt = end_dt.replace(hour=23)
            except Exception:
                start_dt = None
                end_dt = None
        elif len(date_tokens) == 1:
            tok = date_tokens[0]
            try:
                if len(tok) == 10:
                    start_dt = datetime.datetime.strptime(tok, '%Y%m%d%H')
                    end_dt = start_dt
                else:
                    start_dt = datetime.datetime.strptime(tok, '%Y%m%d')
                    end_dt = start_dt.replace(hour=23)
            except Exception:
                start_dt = None
                end_dt = None

        if start_dt is None and month_start is not None:
            start_dt = month_start
            end_dt = month_end
        elif start_dt is None:
            start_dt = datetime.datetime(1979, 1, 1, 0)
            end_dt = datetime.datetime(1979, 1, 1, 23)

        return start_dt, end_dt

    def locate_era5_file(self, era5file: str, return_candidates: bool = False, group: Optional[str] = None, suppress_debug: bool = True) -> Optional[Union[str, List[str]]]:
        """
        The method builds an ordered list of absolute candidate paths using
        `era5file`, any configured `base_dir`, and the common archive
        locations. It can return either the first existing file path or the
        full candidate list (optionally glob-expanded) to aid debugging or
        advanced resolution strategies. The behavior adapts based on the file
        type inferred from the basename (surface, pressure, model-level,
        invariant) and on whether model-level archives appear available.

        Parameters:
            era5file (str): Relative ERA5 file path (e.g. 'YYYYMM/file.nc').
            return_candidates (bool): If True, return the full candidate list instead of the first match.
            group (Optional[str]): Optional hint for the group type.
            suppress_debug (bool): If False, emit debug messages via `debug()`.

        Returns:
            Optional[Union[str, List[str]]]: Either the first existing absolute
                path as `str`, a list of candidate paths when `return_candidates` is True, or `None`.
        """
        candidates: List[str] = []
        basename = os.path.basename(era5file)

        is_sfc = '.sfc.' in basename
        is_pl = '.pl.' in basename
        is_ml = '.ml.' in basename
        is_inv = '.invariant.' in basename

        if self.base_dir:
            candidates.append(os.path.abspath(os.path.join(self.base_dir, era5file)))
            candidates.append(os.path.abspath(era5file))

        for p in self.default_glade_paths:
            if is_ml and 'e5.oper.an.ml' not in p:
                continue
            if is_pl and 'e5.oper.an.pl' not in p:
                continue
            if is_sfc and 'e5.oper.an.sfc' not in p:
                continue
            if is_inv and 'e5.oper.invariant' not in p:
                continue
            if not getattr(self, '_has_model_level', True) and ('e5.oper.an.ml' in p or 'e5.oper.an.ml' in os.path.basename(p)):
                continue
            candidates.append(os.path.abspath(os.path.join(p, era5file)))

        if not suppress_debug:
            debug("locate_era5_file: looking for template='{}' base_dir='{}' candidates count={}", era5file, self.base_dir, len(candidates))

        if return_candidates:
            all_candidates = candidates + self._glob_for_candidates(list(candidates))
            tokens = re.findall(r"(\d{8}(?:\d{2})?)", era5file)
            if tokens:
                filtered = [c for c in all_candidates if any(tok in os.path.basename(c) for tok in tokens)]
                if not suppress_debug:
                    debug("locate_era5_file: returning {} filtered candidates matching tokens {}", len(filtered), tokens)
                return filtered
            if not suppress_debug:
                debug("locate_era5_file: returning candidates (no existence check) total={}", len(all_candidates))
            return all_candidates

        for c in candidates:
            if not suppress_debug:
                debug("  checking candidate: {}", c)
            if os.path.exists(c):
                if not suppress_debug:
                    debug("  found file: {}", c)
                return c

        glob_fallback = self._glob_for_candidates(candidates)

        if glob_fallback:
            tokens = re.findall(r"(\d{8}(?:\d{2})?)", era5file)
            if tokens:
                for tok in tokens:
                    for g in glob_fallback:
                        if tok in os.path.basename(g):
                            if not suppress_debug:
                                debug("  glob fallback matched {} files; returning best match containing token {} -> {}", len(glob_fallback), tok, g)
                            return g
                if not suppress_debug:
                    debug("  glob fallback matched {} files but none contain expected tokens {}; returning None", len(glob_fallback), tokens)
                return None
            if not suppress_debug:
                debug("  glob fallback matched {} files; returning {}", len(glob_fallback), glob_fallback[0])
            return glob_fallback[0]

        if not suppress_debug:
            debug("  no candidate existed for template: {}", era5file)
        return None

    def get_hourly_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        If an explicit hourly directory is set in the underlying spec it is
        returned. Otherwise, when `base_dir` is configured this method
        composes `base_dir/hourly` as the candidate. When `require_exists` is
        True the returned path is validated to exist on the filesystem.

        Parameters:
            require_exists (bool): If True, return `None` when the resolved directory does not exist.

        Returns:
            Optional[str]: Path to the hourly directory, or `None` if not configured or not found.
        """
        p = self.spec.get_directory('hourly')

        if p:
            if not require_exists:
                return p
            try:
                if os.path.exists(p):
                    return p
            except Exception:
                return None

        if self.base_dir is not None:
            candidate = add_trailing_slash(os.path.join(self.base_dir, 'hourly'))
            if not require_exists:
                return candidate
            try:
                if candidate is not None and os.path.exists(candidate):
                    return candidate
            except Exception:
                return None

        return None

    def get_monthly_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        Semantics mirror `get_hourly_dir` but operate on the monthly
        aggregated files directory. When `require_exists` is True the path
        is verified to exist before being returned.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the monthly directory, or `None`.
        """
        p = self.spec.get_directory('monthly')

        if p:
            if not require_exists:
                return p
            try:
                if os.path.exists(p):
                    return p
            except Exception:
                return None

        if self.base_dir is not None:
            candidate = add_trailing_slash(os.path.join(self.base_dir, 'monthly'))
            if not require_exists:
                return candidate
            try:
                if candidate is not None and os.path.exists(candidate):
                    return candidate
            except Exception:
                return None

        return None

    def get_model_level_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        When a specific model-level directory is configured in the underlying
        spec it is returned. Otherwise this method composes a candidate
        directory `base_dir/model-level`. The `require_exists` flag controls
        whether to validate the directory's existence on disk.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the model-level directory, or `None`.
        """
        p = self.spec.get_directory('model')

        if p:
            if not require_exists:
                return p
            try:
                if os.path.exists(p):
                    return p
            except Exception:
                return None

        if self.base_dir is not None:
            candidate = add_trailing_slash(os.path.join(self.base_dir, 'model-level'))
            if not require_exists:
                return candidate
            try:
                if candidate is not None and os.path.exists(candidate):
                    return candidate
            except Exception:
                return None

        return None

    def get_pressure_level_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        Return the configured pressure-level directory, or a composed candidate from `base_dir`.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the pressure-level directory, or `None`.
        """
        p = self.spec.get_directory('pressure')

        if p:
            if not require_exists:
                return p
            try:
                if os.path.exists(p):
                    return p
            except Exception:
                return None

        if self.base_dir is not None:
            candidate = add_trailing_slash(os.path.join(self.base_dir, 'pressure-level'))
            if not require_exists:
                return candidate
            try:
                if candidate is not None and os.path.exists(candidate):
                    return candidate
            except Exception:
                return None

        return None

    def get_surface_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        Return the configured surface directory, or a composed candidate from `base_dir`.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the surface directory, or `None`.
        """
        p = self.spec.get_directory('surface')

        if p:
            if not require_exists:
                return p
            try:
                if os.path.exists(p):
                    return p
            except Exception:
                return None

        if self.base_dir is not None:
            candidate = add_trailing_slash(os.path.join(self.base_dir, 'surface'))
            if not require_exists:
                return candidate
            try:
                if candidate is not None and os.path.exists(candidate):
                    return candidate
            except Exception:
                return None

        return None

    def build_time_variable_dictionary(
        self,
        dts: List[datetime.datetime],
        verbose: bool = False,
        groups: Optional[List[str]] = None,
    ) -> Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]:
        """
        For each datetime in `dts` this method expands the configured
        templates for the requested groups, attempts to locate files on
        disk via `locate_era5_file`, and constructs descriptor dictionaries
        describing availability and resolved paths. The resulting structure
        mirrors the API used by the IFS implementation so processors can
        present a consistent availability interface across sources.

        Parameters:
            dts (List[datetime.datetime]): List of datetimes to probe for availability.
            verbose (bool): If True, emit a human-readable availability summary to stdout.
            groups (Optional[List[str]]): Optional list of groups to include (subset of 'isobaric','modlevel','common','invariant').

        Returns:
            Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]: Mapping from datetime to a
                group-name-to-descriptor-list dictionary describing available variables.
        """
        self._ensure_template_has_placeholder()
        out: Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]] = {}
        default_groups = ['isobaric', 'modlevel', 'common', 'invariant']

        if groups is None:
            groups_to_use = [g for g in default_groups if not (g == 'modlevel' and not self._has_model_level)]
        else:
            groups_to_use = []
            for g in groups:
                if g not in default_groups:
                    raise ValueError(f"Unknown group requested: {g}")
                if g == 'modlevel' and not self._has_model_level:
                    if verbose:
                        print(f"[InputSpecERA5] skipping 'modlevel' group: archives not available")
                    continue
                groups_to_use.append(g)

        for dt in dts:
            grp_map: Dict[str, List[Dict[str, object]]] = {g: [] for g in groups_to_use}
            subdir = dt.strftime('%Y%m')

            for grp in ('isobaric', 'modlevel', 'common', 'invariant'):
                if grp not in groups_to_use:
                    continue

                items = self.default_intvar_templates.get(grp, [])

                for varname, era5name, tmpl in items:
                    use_hour = grp in ('modlevel', 'isobaric')
                    if tmpl.count("{}") >= 2:
                        if grp == 'isobaric':
                            start = dt.strftime('%Y%m%d') + '00'
                            end = dt.strftime('%Y%m%d') + '23'
                            fname = tmpl.format(start, end)
                        elif grp == 'common':
                            month_start = dt.replace(day=1)
                            next_month = (month_start + datetime.timedelta(days=32)).replace(day=1)
                            month_end = next_month - datetime.timedelta(days=1)
                            start = month_start.strftime('%Y%m%d') + '00'
                            end = month_end.strftime('%Y%m%d') + '23'
                            fname = tmpl.format(start, end)
                        elif grp == 'modlevel':
                            start = dt.strftime('%Y%m%d%H')
                            end = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
                            fname = tmpl.format(start, end)
                        else:
                            fname = self.format_template(tmpl, dt, use_hour=use_hour)
                    else:
                        fname = self.format_template(tmpl, dt, use_hour=use_hour)

                    base = os.path.basename(fname)

                    if grp == 'invariant':
                        start_dt, _ = self._parse_date_tokens(base, None, None)
                        if start_dt:
                            rel = os.path.join(start_dt.strftime('%Y%m'), base)
                        else:
                            rel = base
                    else:
                        rel = os.path.join(subdir, base)

                    located = self.locate_era5_file(rel, suppress_debug=True)

                    descriptor: Dict[str, object] = {
                        'outVarName': varname,
                        'ERA5name': era5name,
                        'ERA5file': rel,
                        'template': tmpl,
                        'group': grp,
                        'available': bool(located),
                        'path': located,
                    }
                    grp_map[grp].append(descriptor)

            out[dt] = grp_map

            if verbose:
                avail_summary = {g: sum(1 for d in grp_map[g] if d.get('available')) for g in groups_to_use}
                total_summary = {g: len(grp_map[g]) for g in groups_to_use}

                print(f"[InputSpecERA5] {dt.isoformat()} availability:")

                for g in groups_to_use:
                    print(f"  - {g}: {avail_summary[g]} available / {total_summary[g]} total")

                for g in groups_to_use:
                    samples = [d for d in grp_map[g] if d.get('available')]
                    if samples:
                        print(f"    sample {g}: {samples[0]['ERA5file']} -> {samples[0]['path']}")
                    elif grp_map[g]:
                        print(f"    sample {g}: {grp_map[g][0]['ERA5file']} -> (not found)")

        return out

    def load_from_environment(self, prefix: str = 'INTGEN_ERA5_') -> None:
        """
        Delegates to the underlying `InputDirectorySpec` to read environment
        variables that begin with `prefix` and populate configured directory
        mappings. The default prefix is `'INTGEN_ERA5_'` but callers may supply
        a different prefix to support testing or alternative deployments.

        Parameters:
            prefix (str): Environment variable prefix to use when loading directory mappings.

        Returns:
            None: This method updates the internal `spec` state in-place.
        """
        self.spec.load_from_environment(prefix)

    def validate_paths(self) -> dict:
        """
        The validator checks for the existence of the configured hourly,
        monthly, model-level, pressure-level and surface directories, taking
        into account any explicit `InputDirectorySpec` mappings and the
        configured `base_dir`. The result is a simple dictionary of booleans
        useful for health checking and CLI reporting.

        Parameters:
            None

        Returns:
            dict: Mapping of directory type (str) to boolean indicating presence.
        """
        base_ok = False
        if self.base_dir is not None:
            try:
                base_ok = os.path.exists(self.base_dir)
            except Exception:
                base_ok = False

        result = {
            'hourly': bool(self.get_hourly_dir(require_exists=True)),
            'monthly': bool(self.get_monthly_dir(require_exists=True)),
            'model': bool(self.get_model_level_dir(require_exists=True)),
            'pressure': bool(self.get_pressure_level_dir(require_exists=True)),
            'surface': bool(self.get_surface_dir(require_exists=True)),
            'base_dir': base_ok,
        }

        return result


__all__ = ['InputSpecERA5']
