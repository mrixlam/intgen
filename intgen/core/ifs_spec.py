#!/usr/bin/env python3

"""
IFS input-spec helpers and archive layout utilities.

`InputSpecIFS` encapsulates knowledge about typical IFS archive
directory layouts and filename templates used by the processing code.
It exposes helpers to format variable templates for a given date,
probe archive availability (to detect presence of model-level files),
resolve concrete file paths from relative templates by searching a set
of prioritized directories, and provide per-type getters (hourly,
monthly, model/pressure/surface) with optional existence checks. The
module is intentionally conservative about side-effects: it performs a
shallow probe for archive contents during initialization but otherwise
delegates path resolution to the caller and the underlying
`InputDirectorySpec`.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import os
import re
import glob
import datetime
from typing import Optional, List, Dict, Union

from intgen.core.spec_input import InputDirectorySpec
from intgen.utils import add_trailing_slash


class InputSpecIFS:
    """
    Uses the same logical keys as `InputSpecERA5`:
      - `hourly` : hourly files
      - `monthly`: monthly aggregated files
      - `model`  : model-level files
      - `pressure`: pressure-level files
      - `surface`: surface-level files

    Each getter will fall back to a composed path using `base_dir` when a
    specific mapping is not provided.
    """

    def __init__(self, base_dir: Optional[str] = None, mappings: Optional[dict] = None) -> None:
        """
        This constructor sets up directory mappings, default templates for
        isobaric/modlevel/common files, and probes common archive paths to
        detect the availability of model-level data. Callers can optionally
        provide an explicit `base_dir` or mapping dictionary for overrides.

        Parameters:
            base_dir (Optional[str]): Optional base directory used when
                resolving relative file paths.
            mappings (Optional[dict]): Optional directory mappings forwarded
                to the underlying `InputDirectorySpec`.

        Returns:
            None: This constructor does not return a value.
        """
        self.spec = InputDirectorySpec(mappings=mappings)
        self.base_dir = add_trailing_slash(base_dir) if base_dir else None

        self.default_glade_paths = [
            '/gdex/data/d113001/ec.oper.an.ml/',
            '/gdex/data/d113001/ec.oper.an.pl/',
            '/gdex/data/d113001/ec.oper.an.sfc/',
        ]

        self.default_intvar_templates = {
            'isobaric': [
                ('GEOPT', 'Z', 'ec.oper.an.pl.128_129_z.regn1280sc.{}.nc'),
                ('SPECHUMD', 'Q', 'ec.oper.an.pl.128_133_q.regn1280sc.{}.nc'),
                ('TT', 'T', 'ec.oper.an.pl.128_130_t.regn1280sc.{}.nc'),
                ('UU', 'U', 'ec.oper.an.pl.128_131_u.regn1280uv.{}.nc'),
                ('VV', 'V', 'ec.oper.an.pl.128_132_v.regn1280uv.{}.nc'),
            ],
            'modlevel': [
                ('SPECHUMD', 'Q', 'ec.oper.an.ml.0_5_0_1_0_q.regn1280sc.{}.nc'),
                ('TT', 'T', 'ec.oper.an.ml.0_5_0_0_0_t.regn1280sc.{}.nc'),
                ('UU', 'U', 'ec.oper.an.ml.0_5_0_2_2_u.regn1280uv.{}.nc'),
                ('VV', 'V', 'ec.oper.an.ml.0_5_0_2_3_v.regn1280uv.{}.nc'),
            ],
            'common': [
                ('LANDSEA', 'LSM', 'ec.oper.an.sfc.128_172_lsm.regn1280sc.{}.nc'),
                ('SST', 'SSTK', 'ec.oper.an.sfc.128_034_sstk.regn1280sc.{}.nc'),
                ('SKINTEMP', 'SKT', 'ec.oper.an.sfc.128_235_skt.regn1280sc.{}.nc'),
                ('SM000007', 'SWVL1', 'ec.oper.an.sfc.128_039_swvl1.regn1280sc.{}.nc'),
                ('SM007028', 'SWVL2', 'ec.oper.an.sfc.128_040_swvl2.regn1280sc.{}.nc'),
                ('SM028100', 'SWVL3', 'ec.oper.an.sfc.128_041_swvl3.regn1280sc.{}.nc'),
                ('SM100289', 'SWVL4', 'ec.oper.an.sfc.128_042_swvl4.regn1280sc.{}.nc'),
                ('ST000007', 'STL1', 'ec.oper.an.sfc.128_139_stl1.regn1280sc.{}.nc'),
                ('ST007028', 'STL2', 'ec.oper.an.sfc.128_170_stl2.regn1280sc.{}.nc'),
                ('ST028100', 'STL3', 'ec.oper.an.sfc.128_183_stl3.regn1280sc.{}.nc'),
                ('ST100289', 'STL4', 'ec.oper.an.sfc.128_236_stl4.regn1280sc.{}.nc'),
                ('SEAICE', 'CI', 'ec.oper.an.sfc.128_031_ci.regn1280sc.{}.nc'),
                ('TT', 'VAR_2T', 'ec.oper.an.sfc.128_167_2t.regn1280sc.{}.nc'),
                ('DEWPT', 'VAR_2D', 'ec.oper.an.sfc.128_168_2d.regn1280sc.{}.nc'),
                ('UU', 'VAR_10U', 'ec.oper.an.sfc.128_165_10u.regn1280sc.{}.nc'),
                ('VV', 'VAR_10V', 'ec.oper.an.sfc.128_166_10v.regn1280sc.{}.nc'),
                ('SNOW_DEN', 'RSN', 'ec.oper.an.sfc.128_033_rsn.regn1280sc.{}.nc'),
                ('SNOW_EC', 'SD', 'ec.oper.an.sfc.128_141_sd.regn1280sc.{}.nc'),
                ('PMSL', 'MSL', 'ec.oper.an.sfc.128_151_msl.regn1280sc.{}.nc'),
                ('PSFC', 'SP', 'ec.oper.an.sfc.128_134_sp.regn1280sc.{}.nc'),
                ('SOILGEO', 'Z', 'ec.oper.an.sfc.128_129_z.regn1280sc.{}.nc'),
            ]
        }

        self._has_model_level = None
        self._probe_archive_availability()

    def _ensure_template_has_placeholder(self) -> None:
        """
        This helper inspects `default_intvar_templates` and ensures every
        template string contains the '{}' token used for date substitution.
        If misconfigured templates are detected a `ValueError` is raised with
        a concise list of offending entries to aid debugging and correction.

        Parameters:
            None

        Raises:
            ValueError: If any template lacks the '{}' placeholder.

        Returns:
            None: This function raises on failure and returns `None` on success.
        """
        missing = []
        for group, items in self.default_intvar_templates.items():
            for varname, ifsname, tmpl in items:
                if '{}' not in tmpl:
                    missing.append((group, varname, tmpl))
        if missing:
            msgs = [f"{g}:{w}:{t}" for g, w, t in missing]
            raise ValueError('Templates missing "{}" placeholder: ' + ', '.join(msgs))

    def _probe_archive_availability(self) -> None:
        """
        The routine performs a shallow filesystem check in configured
        `default_glade_paths` and sets `self._has_model_level` to True when a
        representative model-level file is discovered. This cached flag is
        used to avoid unnecessary lookups on systems where modlevel archives
        are not present. The probing logic is conservative and tolerates errors.

        Parameters:
            None

        Returns:
            None: Sets `self._has_model_level` as a side effect.
        """
        import os
        self._has_model_level = False
        for p in self.default_glade_paths:
            if 'ec.oper.an.ml' not in p:
                continue
            if not os.path.exists(p):
                continue
            try:
                for root, dirs, files in os.walk(p):
                    for fn in files:
                        if fn.endswith('.nc') and ('_q.' in fn or '_q_' in fn or '.0_5_0_1_0_q' in fn):
                            self._has_model_level = True
                            return
                    break
            except Exception:
                continue

    def format_template(self, template: str, dt: datetime.datetime, use_hour: bool = False) -> str:
        """
        Substitutes the '{}' placeholder with YYYYMMDD or YYYYMMDDHH depending
        on `use_hour`. This centralizes date formatting for templates used by
        the class and keeps callers free of ad-hoc date-substitution details.

        Parameters:
            template (str): Template containing a '{}' placeholder.
            dt (datetime.datetime): Datetime used to format the template.
            use_hour (bool): If True, include hour information (HH) in the substitution.

        Returns:
            str: Formatted filename or relative path with date tokens substituted.
        """
        if use_hour:
            return template.format(dt.strftime('%Y%m%d%H'))
        return template.format(dt.strftime('%Y%m%d'))

    # NOTE: no external alias provided; internal attribute is `_has_model_level`

    def build_intvar_descriptors(self, isobaric: bool, dt: datetime.datetime) -> List[Dict[str, str]]:
        """
        For the supplied datetime `dt` and group selection (isobaric vs
        modlevel) this helper formats templates into concrete relative
        filenames and returns descriptors containing metadata such as the
        output variable name, IFS variable name, relative file path,
        original template and group. Callers may convert these descriptors
        into `VarDesc` objects or use them to locate files on disk.

        Parameters:
            isobaric (bool): If True, produce descriptors for isobaric (pressure) levels.
            dt (datetime.datetime): Reference datetime to expand templates.

        Returns:
            List[Dict[str, str]]: Descriptor dictionaries with keys like
                'outVarName','IFSname','IFSfile','template','group'.
        """
        self._ensure_template_has_placeholder()

        group = 'isobaric' if isobaric else 'modlevel'
        out: List[Dict[str, str]] = []
        subdir = dt.strftime('%Y%m')

        for items, grp in (
            (self.default_intvar_templates.get(group, []), group),
            (self.default_intvar_templates.get('common', []), 'common'),
        ):
            for varname, ifsname, tmpl in items:
                use_hour = grp in ('modlevel', 'isobaric')
                fname = self.format_template(tmpl, dt, use_hour=use_hour)
                base = os.path.basename(fname)
                full = os.path.join(subdir, base)
                out.append({'outVarName': varname, 'IFSname': ifsname, 'IFSfile': full, 'template': tmpl, 'group': grp})

        return out

    def build_time_variable_dictionary(
        self,
        dts: List[datetime.datetime],
        verbose: bool = False,
        groups: Optional[List[str]] = None,
    ) -> Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]:
        """
        For each datetime in `dts` this method expands configured templates
        for the requested groups and attempts to resolve them with
        `locate_ifs_file`. The returned mapping links each datetime to a
        group-name keyed list of descriptor dictionaries that include
        availability flags and resolved filesystem paths suitable for
        downstream processing and reporting.

        Parameters:
            dts (List[datetime.datetime]): Datetimes to probe for availability.
            verbose (bool): If True, print a human-readable availability summary to stdout.
            groups (Optional[List[str]]): Optional subset of groups to include (allowed: 'isobaric','modlevel','common').

        Returns:
            Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]: Nested mapping from datetime to group name to descriptor list.
        """
        self._ensure_template_has_placeholder()
        out: Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]] = {}
        default_groups = ['isobaric', 'modlevel', 'common']

        if groups is None:
            groups_to_use = [g for g in default_groups if not (g == 'modlevel' and not self._has_model_level)]
        else:
            groups_to_use = []
            for g in groups:
                if g not in default_groups:
                    raise ValueError(f"Unknown group requested: {g}")
                if g == 'modlevel' and not self._has_model_level:
                    if verbose:
                        print(f"[InputSpecIFS] skipping 'modlevel' group: archives not available")
                    continue
                groups_to_use.append(g)

        for dt in dts:
            grp_map: Dict[str, List[Dict[str, object]]] = {g: [] for g in groups_to_use}
            subdir = dt.strftime('%Y%m')
            for grp in ('isobaric', 'modlevel', 'common'):
                if grp not in groups_to_use:
                    continue
                items = self.default_intvar_templates.get(grp, [])
                for varname, ifsname, tmpl in items:
                    use_hour = grp in ('modlevel', 'isobaric')
                    fname = self.format_template(tmpl, dt, use_hour=use_hour)
                    base = os.path.basename(fname)
                    rel = os.path.join(subdir, base)
                    located = self.locate_ifs_file(rel)
                    descriptor: Dict[str, object] = {
                        'outVarName': varname,
                        'IFSname': ifsname,
                        'IFSfile': rel,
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

                print(f"[InputSpecIFS] {dt.isoformat()} availability:")

                for g in groups_to_use:
                    print(f"  - {g}: {avail_summary[g]} available / {total_summary[g]} total")

                for g in groups_to_use:
                    samples = [d for d in grp_map[g] if d.get('available')]
                    if samples:
                        print(f"    sample {g}: {samples[0]['IFSfile']} -> {samples[0]['path']}")
                    elif grp_map[g]:
                        print(f"    sample {g}: {grp_map[g][0]['IFSfile']} -> (not found)")

        return out

    def locate_ifs_file(self, ifsfile: str, return_candidates: bool = False, group: Optional[str] = None) -> Optional[Union[str, List[str]]]:
        """
        The method composes a prioritized list of absolute candidate paths
        from `ifsfile`, any configured `base_dir`, and the `default_glade_paths`.
        Depending on `return_candidates` it either returns the list of
        candidate paths (useful for debugging) or the first existing path on
        disk. The search respects inferred file types (surface, pressure,
        model-level) when filtering archive locations.

        Parameters:
            ifsfile (str): Relative file path such as 'YYYYMM/file.nc'.
            return_candidates (bool): If True, return the list of candidate absolute paths.
            group (Optional[str]): Optional group hint (unused currently).

        Returns:
            Optional[Union[str, List[str]]]: Either the first existing absolute path as a `str`, a
                list of candidate paths when `return_candidates` is True, or `None` if not found.
        """
        candidates: List[str] = []
        basename = os.path.basename(ifsfile)
        is_surface = '.sfc.' in basename
        is_pressure_level = '.pl.' in basename
        is_model_level = '.ml.' in basename

        # Prefer any explicit base directory configured by the caller
        if self.base_dir:
            candidates.append(os.path.abspath(os.path.join(self.base_dir, ifsfile)))
            candidates.append(os.path.abspath(ifsfile))

        for archive_root in self.default_glade_paths:
            if is_model_level and 'ec.oper.an.ml' not in archive_root:
                continue
            if is_pressure_level and 'ec.oper.an.pl' not in archive_root:
                continue
            if is_surface and 'ec.oper.an.sfc' not in archive_root:
                continue
            if not self._has_model_level and 'ec.oper.an.ml' in archive_root:
                continue
            candidates.append(os.path.abspath(os.path.join(archive_root, ifsfile)))

        if return_candidates:
            return candidates

        for c in candidates:
            if os.path.exists(c):
                return c

        # Attempt glob-based fallback similar to ERA5 logic: infer a filename
        # prefix from candidates and glob for nearby files that may have
        # different grid tags or date-range tokens (e.g. ll025sc vs regn*).
        glob_fallback = self._glob_for_candidates(candidates)

        if glob_fallback:
            tokens = re.findall(r"(\d{8}(?:\d{2})?)", ifsfile)
            if tokens:
                for tok in tokens:
                    for g in glob_fallback:
                        if tok in os.path.basename(g):
                            return g
            return glob_fallback[0]

        return None

    def _prefix_for_basename(self, base: str) -> Optional[str]:
        parts = base.split('.')
        for i, p in enumerate(parts):
            if re.search(r"\d+_\d+_", p):
                return '.'.join(parts[: i + 1])
        return None

    def _glob_for_candidates(self, cands: List[str]) -> List[str]:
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

    def get_hourly_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        If the underlying `InputDirectorySpec` provides an explicit hourly
        directory it is returned. Otherwise, when `base_dir` is configured
        the method composes `base_dir/hourly` as a candidate. When
        `require_exists` is True the returned path is validated to exist.

        Parameters:
            require_exists (bool): If True, return `None` when the resolved directory does not exist.

        Returns:
            Optional[str]: Path to the hourly directory, or `None` if not configured or not found.
        """
        configured = self.spec.get_directory('hourly')
        if configured:
            if not require_exists:
                return configured
            try:
                if os.path.exists(configured):
                    return configured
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
        is checked for existence before being returned.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the monthly directory, or `None`.
        """
        configured = self.spec.get_directory('monthly')
        if configured:
            if not require_exists:
                return configured
            try:
                if os.path.exists(configured):
                    return configured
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
        When an explicit model-level directory is set in the underlying spec
        it is returned. Otherwise this method composes `base_dir/model-level`
        as the candidate. Use `require_exists` to demand that the returned
        path actually exists on disk.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the model-level directory, or `None`.
        """
        configured = self.spec.get_directory('model')
        if configured:
            if not require_exists:
                return configured
            try:
                if os.path.exists(configured):
                    return configured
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
        Return the configured pressure-level directory, or compose one from `base_dir`.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the pressure-level directory, or `None`.
        """
        configured = self.spec.get_directory('pressure')
        if configured:
            if not require_exists:
                return configured
            try:
                if os.path.exists(configured):
                    return configured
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
        Return the configured surface directory, or compose one from `base_dir`.

        Parameters:
            require_exists (bool): If True, verify the returned directory exists.

        Returns:
            Optional[str]: Path to the surface directory, or `None`.
        """
        configured = self.spec.get_directory('surface')
        if configured:
            if not require_exists:
                return configured
            try:
                if os.path.exists(configured):
                    return configured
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

    def load_from_env(self, prefix: str = 'INTGEN_IFS_') -> None:
        """
        Delegates to the underlying `InputDirectorySpec` to read environment
        variables beginning with `prefix` and populate configured directory
        mappings. The prefix supports different deployments or testing
        scenarios that use distinct environment variable namespaces.

        Parameters:
            prefix (str): Environment variable prefix to use when loading directory mappings.

        Returns:
            None: Updates the internal `spec` state in-place.
        """
        # Renamed: directly call the underlying environment loader.
        self.spec.load_from_environment(prefix)

    def validate_paths(self) -> dict:
        """
        The validator checks for the existence of the configured hourly,
        monthly, model-level, pressure-level and surface directories, taking
        into account any explicit `InputDirectorySpec` mappings and the
        configured `base_dir`. Its output is a simple mapping of booleans
        suitable for health checks and CLI reporting.

        Parameters:
            None

        Returns:
            dict: Mapping from directory type (str) to boolean indicating presence.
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


__all__ = ['InputSpecIFS']
