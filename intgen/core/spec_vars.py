#!/usr/bin/env python3

"""
IntGen Core Module: Variable Descriptors and Input File Location Logic

This module defines the `VarDesc` class, which provides a compact description of a variable including output and source names, a filename template, and a reference to a source `spec` object implementing locator helpers. It centralizes logic for formatting templates, building candidate relative paths, and locating the first existing input file for a given initialization time. The object is intentionally lightweight so the `IntProcessor` and CLI can consume it without depending on heavy I/O logic. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import datetime
from typing import Optional, Any, List, Tuple

from intgen.core.spec_datetime import SpecDateTime
from intgen.utils import debug


class VarDesc:
    """ A compact descriptor for a variable including naming metadata and file location logic. """

    def __init__(self: "VarDesc", 
                 varname: Optional[str], 
                 data: Optional[str], 
                 template: Optional[str], 
                 spec: Any, 
                 group: Optional[str] = None, 
                 fail_on_missing: bool = False, 
                 primary_source: str = 'era5', 
                 allow_isobaric_fallback: Optional[bool] = None) -> None:
        """
        This constructor initializes a VarDesc instance with variable naming metadata and a reference to a spec object. The `spec` is expected to implement locator and template formatting helpers that this class will utilize for file location logic. The `group` parameter can be used to apply specific formatting rules for certain variable groups (e.g. 'isobaric', 'modlevel'). The `fail_on_missing` flag controls whether the file location method raises an error when no input file is found, and `primary_source` determines which locator to prefer when both ERA5 and IFS locators are available. The `allow_isobaric_fallback` flag controls whether a fallback from modlevel to isobaric files is permitted when modlevel files are not found. 

        Parameters:
            varname (Optional[str]): Output variable name used in the processing pipeline.
            data (Optional[str]): Original variable name in the source dataset, if applicable.
            template (Optional[str]): Filename template string with placeholders for date formatting.
            spec (Any): Reference to a spec object that provides locator and formatting helpers.
            group (Optional[str]): Optional group name to apply specific formatting rules (e.g. 'isobaric').
            fail_on_missing (bool): Whether to raise an error when no input file is found during location.
            primary_source (str): Which locator to prefer when both ERA5 and IFS locators are available ('era5' or 'ifs').
            allow_isobaric_fallback (Optional[bool]): Whether to allow fallback from modlevel to isobaric files when modlevel files are not found.

        Returns:
            None
        """
        self.outVarName = varname
        self.data = data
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

    def _format_template_filename(self: "VarDesc", 
                                  dt: datetime.datetime, 
                                  tmpl: str, 
                                  use_hour: bool) -> str:
        """
        This helper formats `tmpl` according to group-specific rules or delegates to the spec formatter. Certain groups (e.g. 'isobaric', 'modlevel', 'common') have special formatting logic that generates date ranges or specific timestamp formats. If `tmpl` contains at least two '{}' placeholders and the group matches one of these special cases, the helper applies the corresponding formatting rules. Otherwise, it delegates to the spec's `format_template` method, passing `use_hour` to control whether hour-resolution formatting should be applied. This design allows for flexible template formatting while supporting group-specific conventions when needed. 

        Parameters:
            dt (datetime.datetime): Reference datetime used for formatting.
            tmpl (str): Template string to format, potentially containing '{}' placeholders.
            use_hour (bool): Whether to apply hour-resolution formatting when delegating to the spec.

        Returns:
            str: Formatted filename string according to group-specific rules or spec formatting. 
        """
        group_lower = (self.group or '').lower()

        if tmpl.count("{}") >= 2:
            if group_lower == 'isobaric':
                start = dt.strftime('%Y%m%d') + '00'
                end = dt.strftime('%Y%m%d') + '23'
                return tmpl.format(start, end)
            if group_lower == 'common':
                try:
                    month_start = dt.replace(day=1)
                    next_month = (month_start + datetime.timedelta(days=32)).replace(day=1)
                    month_end = next_month - datetime.timedelta(days=1)
                    start = month_start.strftime('%Y%m%d') + '00'
                    end = month_end.strftime('%Y%m%d') + '23'
                    return tmpl.format(start, end)
                except Exception:
                    pass
            if group_lower == 'modlevel':
                start = dt.strftime('%Y%m%d%H')
                end = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
                return tmpl.format(start, end)
        return self._spec.format_template(tmpl, dt, use_hour=use_hour)

    def _get_preferred_relative_path(self: "VarDesc", 
                                     dt: datetime.datetime, 
                                     tmpl: str) -> Optional[str]:
        """
        This helper queries the spec for variable descriptors matching `outVarName` and returns a preferred relative path when available. It builds descriptors using the spec's `build_intvar_descriptors` method, filtering for entries where `outVarName` matches (case-insensitive). If multiple matches are found it prioritizes those with a `template` field equal to `tmpl`. The returned relative path is taken from the `ERA5file` or `IFSfile` field of the matched descriptor. If no matches are found or an error occurs, the function returns `None`, allowing callers to fall back to template-based candidate generation. 

        Parameters:
            dt (datetime.datetime): Reference datetime used for building descriptors.
            tmpl (str): Template string used to prioritize matching descriptors. 

        Returns:
            Optional[str]: Preferred relative path from the spec descriptor, or `None` if no match is found or an error occurs. 
        """
        try:
            isobaric_flag = (self.group or '').lower() == 'isobaric'
            descriptors = self._spec.build_intvar_descriptors(isobaric=isobaric_flag, dt=dt)
            matches = [descriptor for descriptor in descriptors if (descriptor.get('outVarName') or '').upper() == (self.outVarName or '').upper()]

            if not matches:
                return None

            for descriptor in matches:
                if (descriptor.get('template') or '') == tmpl:
                    return descriptor.get('ERA5file') or descriptor.get('IFSfile')
            return matches[0].get('ERA5file') or matches[0].get('IFSfile')
        except Exception:
            return None

    def _build_candidate_variants(self: "VarDesc", 
                                  preferred_rel: Optional[str], 
                                  base_name: str, 
                                  dt: datetime.datetime) -> List[str]:
        """
        This helper constructs an ordered list of candidate relative paths based on the preferred relative path and the reference datetime. If `preferred_rel` is not provided, it generates candidates by prepending date-based directories (YYYYMMDD and YYYYMM) to `base_name`. If `preferred_rel` is available, it normalizes the path and checks its first component to determine if it already contains date information. Depending on this analysis, it constructs a prioritized list of candidates that includes the preferred path and potential date-based variants. This approach allows for flexible candidate generation that can adapt to both explicit spec descriptors and implicit date-based conventions. 

        Parameters:
            preferred_rel (Optional[str]): Preferred relative path from the spec descriptor, if available.
            base_name (str): Base filename extracted from the formatted template.
            dt (datetime.datetime): Reference datetime used for constructing date-based candidates. 

        Returns:
            List[str]: Ordered list of candidate relative paths to attempt when locating the input file. 
        """
        if not preferred_rel:
            return [os.path.join(dt.strftime('%Y%m%d'), base_name), os.path.join(dt.strftime('%Y%m'), base_name), base_name]

        candidates: List[str] = [preferred_rel]
        normalized_relative_path = os.path.normpath(preferred_rel)

        first_path_component = normalized_relative_path.split(os.path.sep)[0] if normalized_relative_path else ''

        if first_path_component.isdigit() and len(first_path_component) == 8:
            candidates.append(os.path.join(dt.strftime('%Y%m'), base_name))
        elif first_path_component.isdigit() and len(first_path_component) == 6:
            pass
        else:
            candidates.extend([os.path.join(dt.strftime('%Y%m%d'), base_name), os.path.join(dt.strftime('%Y%m'), base_name)])
        return candidates

    def _get_spec_locators(self: "VarDesc", 
                           preference: str) -> Tuple[Optional[Any], Optional[Any]]:
        """
        This helper retrieves the primary and secondary locator callables from the spec based on the specified preference. It checks for the presence of `locate_era5_file`, `locate_ifs_file`, and `locate_gfs_file` methods on the spec and returns them in an order determined by the `preference` argument. If `preference` is 'gfs', it prioritizes the GFS locator; if 'ifs', it prioritizes the IFS locator; otherwise, it defaults to prioritizing the ERA5 locator. The returned tuple contains the primary and secondary locators, which may be `None` if they are not implemented on the spec. This design allows for flexible locator selection based on user preference while maintaining compatibility with specs that may implement different subsets of locators. 

        Parameters:
            preference (str): Which locator to prefer ('era5', 'ifs', or 'gfs') when both are available.

        Returns:
            Tuple[Optional[Any], Optional[Any]]: Tuple containing the primary and secondary locator callables from the spec, ordered according to the specified preference. Each element may be `None` if the corresponding locator is not implemented on the spec. 
        """
        locator_era5 = getattr(self._spec, 'locate_era5_file', None)
        locator_ifs = getattr(self._spec, 'locate_ifs_file', None)
        locator_gfs = getattr(self._spec, 'locate_gfs_file', None)

        if (preference or '').lower() == 'gfs':
            return locator_gfs, None

        if (preference or '').lower() == 'ifs':
            return locator_ifs, locator_era5

        return locator_era5, locator_ifs

    def _collect_candidate_paths(self: "VarDesc", 
                                 vars_list: List[str], 
                                 primary_loc: Optional[Any], 
                                 secondary_loc: Optional[Any]) -> List[str]:
        """
        This helper collects absolute candidate paths by applying the spec locators to the list of relative candidates. For each relative path in `vars_list`, it first attempts to resolve it using the `primary_loc` callable (if available), then falls back to `secondary_loc` if the primary locator is not present or raises an error. If both locators are unavailable or raise exceptions, it defaults to treating the relative path as a direct filesystem path and converts it to an absolute path. The function aggregates all resolved candidate paths into a single flattened list, which is returned for subsequent existence checks. This approach allows for flexible resolution of candidate paths using spec-defined locators while providing a fallback mechanism that ensures all candidates are represented as absolute paths for consistent downstream processing. 

        Parameters:
            vars_list (List[str]): List of relative candidate paths to resolve.
            primary_loc (Optional[Any]): Primary locator callable from the spec, or `None` if not implemented.
            secondary_loc (Optional[Any]): Secondary locator callable from the spec, or `None` if not implemented. 

        Returns:
            List[str]: Flattened list of absolute candidate paths resolved using the spec locators or treated as direct paths when locators are unavailable. 
        """
        all_candidate_paths: List[str] = []

        for relative_path in vars_list:
            try:
                if primary_loc:
                    candidates = primary_loc(relative_path, return_candidates=True, group=self.group)
                elif secondary_loc:
                    candidates = secondary_loc(relative_path, return_candidates=True, group=self.group)
                else:
                    candidates = [os.path.abspath(relative_path)]
            except Exception:
                candidates = [os.path.abspath(relative_path)]
            all_candidate_paths.extend(candidates or [])
        return all_candidate_paths

    def _first_existing_path(self: "VarDesc", 
                             candidates: List[str]) -> Optional[str]:
        """
        This helper iterates through the list of candidate paths and returns the first one that exists on the filesystem. It uses `os.path.exists` to check for the existence of each candidate path, and it gracefully handles any exceptions that may arise during this check (e.g. due to permission issues or invalid paths) by simply skipping to the next candidate. If no existing path is found after checking all candidates, the function returns `None`, allowing callers to handle the absence of valid input files according to their logic (e.g. attempting fallbacks or raising errors). 

        Parameters:
            candidates (List[str]): List of candidate paths to check for existence. 

        Returns:
            Optional[str]: The first existing path from the candidates list, or `None` if no existing path is found. 
        """
        for candidate in candidates:
            try:
                if os.path.exists(candidate):
                    return candidate
            except Exception:
                continue
        return None

    def _build_vars_list(self: "VarDesc", 
                         dt: datetime.datetime, 
                         tmpl: str) -> Tuple[str, List[str]]:
        """
        This helper builds the formatted filename and the ordered list of relative candidate paths based on the reference datetime and the template. It first formats the template using group-specific rules or the spec formatter, then queries the spec for a preferred relative path using the formatted template. It extracts the base filename from the formatted template and constructs a prioritized list of candidate relative paths that includes the preferred path (if available) and potential date-based variants. The function returns a tuple containing the formatted filename and the list of candidate relative paths, which will be used in subsequent steps to locate the input file. 

        Parameters:
            dt (datetime.datetime): Reference datetime used for formatting and candidate generation.
            tmpl (str): Template string to format and use for querying the spec. 

        Returns:
            Tuple[str, List[str]]: A tuple containing the formatted filename string and the ordered list of relative candidate paths. 
        """
        formatted_filename = tmpl
        group_lower = (self.group or '').lower()

        formatted_filename = self._format_template_filename(dt, tmpl, group_lower in ('modlevel', 'isobaric'))
        preferred_rel = self._get_preferred_relative_path(dt, tmpl)
        filename_basename = os.path.basename(formatted_filename)
        vars_list = self._build_candidate_variants(preferred_rel, filename_basename, dt)
        return formatted_filename, vars_list

    def _resolve_isobaric_relative_path(self: "VarDesc",
                                        wps_name: str,
                                        fallback_template: str,
                                        dt: datetime.datetime,) -> Optional[str]:
        """
        This helper attempts to resolve a relative path for an isobaric variable by querying the spec's descriptors and applying group-specific formatting rules. It first builds isobaric descriptors using the spec's `build_intvar_descriptors` method, filtering for entries where `outVarName` matches `wps_name` (case-insensitive). If a matching descriptor is found, it returns the relative path from the `ERA5file` or `IFSfile` field. If no matching descriptor is found or an error occurs during this process, the helper falls back to formatting the provided `fallback_template` directly using group-specific rules (e.g. generating date ranges) or delegating to the spec formatter. The resulting formatted string is returned as a potential relative path for subsequent resolution by the locators. This design allows for flexible resolution of isobaric variable paths while providing a fallback mechanism that can adapt to both explicit spec descriptors and implicit formatting conventions. 

        Parameters:
            wps_name (str): The `outVarName` to match against the spec descriptors for isobaric variables.
            fallback_template (str): Template string to format as a fallback when no matching descriptor is found.
            dt (datetime.datetime): Reference datetime used for formatting the fallback template. 

        Returns:
            Optional[str]: Resolved relative path from the spec descriptor or formatted fallback template, or `None` if resolution fails. 
        """
        try:
            isobaric_descriptors = self._spec.build_intvar_descriptors(isobaric=True, dt=dt)
            for descriptor in isobaric_descriptors:
                if (descriptor.get('outVarName') or '').upper() == wps_name.upper():
                    return descriptor.get('ERA5file') or descriptor.get('IFSfile')
        except Exception:
            pass

        # Descriptor lookup failed — format the template directly
        if fallback_template.count('{}') >= 2:
            start = dt.strftime('%Y%m%d') + '00'
            end   = dt.strftime('%Y%m%d') + '23'
            return fallback_template.format(start, end)
        try:
            return self._spec.format_template(fallback_template, dt, use_hour=True)
        except Exception:
            return None

    def _resolve_path_with_locators(self: "VarDesc", 
                                    relative_path: str,
                                    primary: str,
                                    group: str = 'isobaric',) -> Optional[str]:
        """
        This helper attempts to resolve a relative path to an absolute path using the spec's locators based on the specified primary preference. It retrieves the primary and secondary locator callables from the spec using `_get_spec_locators` and applies them in order to the provided `relative_path`. If a locator successfully resolves the path, it returns the resolved absolute path. If both locators are unavailable or raise exceptions during resolution, the function returns `None`, allowing callers to handle unresolved paths according to their logic (e.g. trying other candidates or raising errors). This design provides a flexible mechanism for resolving paths using spec-defined locators while gracefully handling cases where locators may not be implemented or may fail.

        Parameters:
            relative_path (str): The relative path to resolve using the spec locators.
            primary (str): Which locator to prefer ('era5', 'ifs', or 'gfs') when both are available.
            group (str): Optional group name to pass to the locators for group-specific resolution rules (default is 'isobaric'). 

        Returns:
            Optional[str]: Resolved absolute path from the spec locators, or `None` if resolution fails. 
        """
        primary_locator, secondary_locator = self._get_spec_locators(primary)
        for locator in (primary_locator, secondary_locator):
            if locator is None:
                continue
            try:
                resolved = locator(relative_path, group=group)
                if resolved:
                    return resolved
            except Exception:
                continue
        return None

    def _try_modlevel_isobaric_fallback(self: "VarDesc", 
                                        dt: datetime.datetime, 
                                        primary: str) -> Optional[str]:
        """
        This helper implements the logic to attempt a fallback from modlevel to isobaric files when the variable group is 'modlevel' and no modlevel files are found. It first checks if the fallback is allowed based on the `allow_isobaric_fallback` flag and whether the group is 'modlevel'. If eligible, it retrieves the `default_intvar_templates` from the spec and looks for entries under the 'isobaric' key that match the variable's `outVarName`. For each matching entry, it attempts to resolve a relative path using `_resolve_isobaric_relative_path`, then applies the spec locators to find an absolute path. If a valid path is found through this process, it is returned; otherwise, the function returns `None`, allowing callers to handle the absence of a valid fallback according to their logic. This design provides a controlled mechanism for falling back to isobaric files when modlevel files are not available, while respecting user preferences and spec-defined templates. 

        Parameters:
            dt (datetime.datetime): Reference datetime used for formatting templates and building descriptors.
            primary (str): Which locator to prefer ('era5', 'ifs', or 'gfs') when both are available. 

        Returns:
            Optional[str]: Resolved absolute path from the isobaric fallback process, or `None` if no valid fallback is found. 
        """
        if not getattr(self, 'allow_isobaric_fallback', True):
            return None
        if (self.group or '').lower() != 'modlevel':
            return None

        templates = getattr(self._spec, 'default_intvar_templates', None)
        if not templates:
            return None

        try:
            for wps_name, _grib_filter_key, fallback_template in templates.get('isobaric', []):
                if wps_name != (self.outVarName or ''):
                    continue

                relative_path = self._resolve_isobaric_relative_path(wps_name, fallback_template, dt)
                if not relative_path:
                    continue

                resolved = self._resolve_path_with_locators(relative_path, primary, group='isobaric')
                if resolved:
                    return resolved
        except Exception:
            return None
        return None

    def _locate_input_file(self: "VarDesc", 
                           initdate: str, 
                           paths: Optional[List[str]] = None, 
                           primary: str = 'era5') -> Optional[str]:
        """
        This core helper implements the logic to locate the input file for the variable based on the initialization date and the specified primary locator preference. It first parses the `initdate` string into a `datetime` object, then builds the formatted filename and candidate relative paths using `_build_vars_list`. It retrieves the primary and secondary locators from the spec based on the `primary` argument and applies them to resolve absolute candidate paths. The function checks for the existence of these candidate paths and returns the first one that exists. If no existing path is found, it attempts a fallback from modlevel to isobaric files if applicable. If all attempts fail and `fail_on_missing` is `True`, it raises a `FileNotFoundError` with a descriptive message; otherwise, it returns `None`. This design centralizes the complex logic of locating input files while providing flexibility through spec-defined locators, group-specific formatting rules, and controlled fallback mechanisms. 

        Parameters:
            initdate (str): Initialization date string in a compact format (e.g. '2023111500') used for formatting templates and building candidate paths.
            paths (Optional[List[str]]): Optional list of search paths passed through for API compatibility; not directly used in this implementation but can be utilized by spec locators if needed.
            primary (str): Which locator to prefer ('era5', 'ifs', or 'gfs') when both are available. 

        Returns:
            Optional[str]: Absolute path to the located input file, or `None` if no file is found and `fail_on_missing` is `False`. Raises `FileNotFoundError` if no file is found and `fail_on_missing` is `True`. 
        """
        yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(initdate)
        dt = datetime.datetime(yyyy, mm, dd, hh)
        filename_template = self.template or ''

        formatted_filename, vars_list = self._build_vars_list(dt, filename_template)

        primary_loc, secondary_loc = self._get_spec_locators(primary)
        all_candidates = self._collect_candidate_paths(vars_list, primary_loc, secondary_loc)
        found = self._first_existing_path(all_candidates)

        if found is None:
            try:
                fallback_path = self._try_modlevel_isobaric_fallback(dt, primary)
                if fallback_path:
                    return fallback_path
            except Exception:
                pass

        if found is None and self.fail_on_missing:
            source_description = 'ERA5/IFS' if (getattr(self._spec, 'locate_era5_file', None) or getattr(self._spec, 'locate_ifs_file', None)) else 'input'
            raise FileNotFoundError(f"Input file not found for {self.outVarName} (template {formatted_filename}) at {initdate} — source={source_description}")

        return found

    def find_era5_file(self: "VarDesc", 
                       initdate: str, 
                       paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This wrapper locates a file using the spec's ERA5 locator preference. It invokes `_locate_input_file` with `primary='era5'` to prefer ERA5-style locators when resolving candidates and returns a concrete absolute path when one is found. If no file is found and `fail_on_missing` is `False`, it returns `None`; if `fail_on_missing` is `True`, it raises a `FileNotFoundError`. 

        Parameters:
            initdate (str): Initialization date string (see `_locate_input_file`).
            paths (Optional[List[str]]): Optional search paths for API compatibility.

        Returns:
            Optional[str]: Absolute path to the ERA5-style input file, or `None` if not found and `fail_on_missing` is `False`. Raises `FileNotFoundError` if not found and `fail_on_missing` is `True`. 
        """
        return self._locate_input_file(initdate, paths=paths, primary='era5')

    def find_ifs_file(self: "VarDesc", 
                      initdate: str, 
                      paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This wrapper locates a file using the spec's IFS locator preference. It invokes `_locate_input_file` with `primary='ifs'` to prefer IFS-style locators when resolving candidates and returns a concrete absolute path when one is found. If no file is found and `fail_on_missing` is `False`, it returns `None`; if `fail_on_missing` is `True`, it raises a `FileNotFoundError`. 

        Parameters:
            initdate (str): Initialization date string (see `_locate_input_file`).
            paths (Optional[List[str]]): Optional search paths for API compatibility. 

        Returns:
            Optional[str]: Absolute path to the IFS-style input file, or `None` if not found and `fail_on_missing` is `False`. Raises `FileNotFoundError` if not found and `fail_on_missing` is `True`. 
        """
        return self._locate_input_file(initdate, paths=paths, primary='ifs')

    def _to_datetime(self: "VarDesc", 
                     obj: Any) -> Optional[datetime.datetime]:
        """
        This helper attempts to normalize various time-like objects to timezone-naive `datetime` instances for comparison purposes. It handles direct `datetime` objects, numpy `datetime64` types, and strings that may represent dates in common formats (e.g. 'YYYYMMDD', 'YYYYMMDDHH', ISO 8601). The function applies a series of checks and parsing attempts to convert the input `obj` into a `datetime.datetime` object without timezone information. If the input cannot be parsed or normalized, it returns `None`, allowing callers to handle non-datetime inputs gracefully. This design provides a flexible mechanism for working with diverse time representations while ensuring consistent comparison logic based on timezone-naive datetimes. 

        Parameters:
            obj (Any): The object to attempt to convert to a timezone-naive `datetime`. This can be a `datetime` instance, a numpy `datetime64`, or a string representing a date in common formats. 

        Returns:
            Optional[datetime.datetime]: A timezone-naive `datetime` object if conversion is successful, or `None` if the input cannot be parsed as a datetime. 
        """
        if isinstance(obj, datetime.datetime):
            return obj.replace(tzinfo=None)
        try:
            import numpy as _np

            if isinstance(obj, _np.datetime64):
                try:
                    python_datetime = obj.astype('datetime64[s]').astype('O')
                    if isinstance(python_datetime, datetime.datetime):
                        return python_datetime
                except Exception:
                    pass
        except Exception:
            pass

        try:
            input_string = str(obj)
            if input_string.isdigit():
                if len(input_string) >= 10:
                    return datetime.datetime.strptime(input_string[:10], '%Y%m%d%H')
                if len(input_string) >= 8:
                    return datetime.datetime.strptime(input_string[:8], '%Y%m%d')
            normalized_string = input_string.replace('T', ' ')
            # strip timezone offsets like +00:00
            if '+' in normalized_string:
                normalized_string = normalized_string.split('+')[0]
            if '-' in normalized_string[11:]:
                # avoid chopping the date component
                normalized_string = normalized_string[:19]
            try:
                return datetime.datetime.fromisoformat(normalized_string)
            except Exception:
                for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y%m%d%H', '%Y%m%d'):
                    try:
                        return datetime.datetime.strptime(normalized_string, fmt)
                    except Exception:
                        continue
        except Exception:
            return None
        return None

    def _preview_values(self: "VarDesc", 
                        time_values: Any) -> List[Any]:
        """
        This helper attempts to extract a short preview of values from `time_values` for diagnostic purposes. It first checks if `time_values` is a numpy array and, if so, flattens it and returns the first five elements as a list. If that fails, it tries to treat `time_values` as an iterable and collects up to five items into a preview list. If both approaches fail (e.g. due to type errors), it falls back to returning a single-item list containing the original `time_values`. This design provides a flexible mechanism for generating concise previews of time-like data structures while gracefully handling various input types and potential exceptions. 

        Parameters:
            time_values (Any): The object from which to extract preview values. This can be a numpy array, an iterable, or any other type. 

        Returns:
            List[Any]: A list containing a short preview of values extracted from `time_values`, or a single-item list with the original `time_values` if extraction fails. 
        """
        try:
            import numpy as _np

            if isinstance(time_values, _np.ndarray):
                flattened_array = time_values.reshape(-1)
                return flattened_array[:5].tolist()
        except Exception:
            pass
        try:
            time_iterator = iter(time_values)
            preview_items = []
            for _, v in zip(range(5), time_iterator):
                preview_items.append(v)
            return preview_items
        except Exception:
            return [time_values]

    def _match_time_iterable(self: "VarDesc", 
                             times_iter: Any, 
                             target: Optional[datetime.datetime]) -> Optional[int]:
        """
        This helper attempts to find a matching index in `times_iter` where the time-like elements match the `target` datetime. It iterates through `times_iter`, converts each candidate time to a timezone-naive `datetime` using `_to_datetime`, and compares it against the `target`. If a match is found, it returns the corresponding index. If no match is found after exhausting the iterable, or if any exceptions occur during iteration or conversion, it returns `None`. This design allows for flexible matching of diverse time-like iterables against a target datetime while gracefully handling potential issues with data types and formats. 

        Parameters:
            times_iter (Any): An iterable containing time-like elements that can be converted to `datetime` objects for comparison.
            target (Optional[datetime.datetime]): The target datetime to match against the elements of `times_iter`. 

        Returns:
            Optional[int]: The index of the matching element in `times_iter` if a match is found, or `None` if no match is found or if an error occurs. 
        """
        if target is None:
            return None

        try:
            for time_index, candidate_time in enumerate(times_iter):
                candidate_datetime = self._to_datetime(candidate_time)
                if candidate_datetime is not None and target == candidate_datetime:
                    return time_index
        except Exception:
            return None

        return None

    def _match_numeric_timestamps(self: "VarDesc", 
                                  arr_like: Any, 
                                  target: Optional[datetime.datetime]) -> Optional[int]:
        """
        This helper attempts to match numeric timestamp-like values in `arr_like` against the `target` datetime by converting the target to common numeric formats (e.g. YYYYMMDDHH, YYYYMMDD) and comparing against integer representations of the elements in `arr_like`. It first tries to convert `arr_like` into a list of integers, then generates the target timestamps in both YYYYMMDDHH and YYYYMMDD formats. It iterates through the numeric timestamps and returns the index of the first match found for either format. If no match is found or if any exceptions occur during conversion or iteration, it returns `None`. This design provides a fallback mechanism for matching time-like data that may be represented as numeric timestamps rather than decoded datetime objects. 

        Parameters:
            arr_like (Any): An array-like object containing numeric timestamp values that can be converted to integers for comparison.
            target (Optional[datetime.datetime]): The target datetime to convert into numeric formats and match against the elements of `arr_like`.

        Returns:
            Optional[int]: The index of the matching element in `arr_like` if a match is found, or `None` if no match is found or if an error occurs. 
        """
        if target is None:
            return None

        try:
            numeric_timestamps = [int(x) for x in arr_like]
        except Exception:
            return None

        try:
            target_yyyymmddhh = int(target.strftime('%Y%m%d%H'))

            for time_index, timestamp_value in enumerate(numeric_timestamps):
                if timestamp_value == target_yyyymmddhh:
                    return time_index

            target_yyyymmdd = int(target.strftime('%Y%m%d'))

            for time_index, timestamp_value in enumerate(numeric_timestamps):
                if timestamp_value == target_yyyymmdd:
                    return time_index
        except Exception:
            return None

        return None

    def _scan_canonical_time_variables(self: "VarDesc", 
                                       ds: Any, 
                                       target: Optional[datetime.datetime]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """
        This helper scans canonical time variable names in the provided netCDF4 Dataset for a matching time index corresponding to the `target` datetime. It looks for variables with common time-related names (e.g. 'utc_date', 'valid_time', 'time', 'date'), attempts to decode them using their units if available, and compares the decoded times against the `target`. If a match is found, it returns the corresponding index. The function also collects diagnostic information about the variables it checks, including short previews of their values, which is returned as part of the output for debugging purposes when no match is found. If any exceptions occur during this process, it returns `None` for the index and includes whatever diagnostic information was collected up to that point. This design allows for robust scanning of canonical time variables while providing valuable insights into the dataset's structure when expected time variables do not yield a match. 

        Parameters:
            ds (Any): An open netCDF4 Dataset object to scan for canonical time variables.
            target (Optional[datetime.datetime]): The target datetime to match against the decoded time variables in the dataset.

        Returns:
            Tuple[Optional[int], List[Tuple[str, Any]]]: A tuple containing the index of the matching time variable if found (or `None` if not found) and a list of tuples with variable names and their value previews for diagnostic purposes. 
        """
        from netCDF4 import num2date
        checked: List[Tuple[str, Any]] = []
        time_keys = ['utc_date', 'valid_time', 'time', 'date']

        try:
            for key in time_keys:
                if key not in ds.variables:
                    continue
                try:
                    time_variable_data = ds.variables[key][:]
                except Exception:
                    continue

                try:
                    checked.append((key, self._preview_values(time_variable_data)))
                except Exception:
                    try:
                        checked.append((key, str(time_variable_data)))
                    except Exception:
                        checked.append((key, []))

                time_variable = ds.variables[key]
                units = getattr(time_variable, 'units', None)

                if units and target is not None:
                    try:
                        decoded_times = num2date(time_variable_data, units)
                        if isinstance(decoded_times, datetime.datetime):
                            times_iterable = [decoded_times]
                        else:
                            try:
                                iter(decoded_times)
                                times_iterable = decoded_times
                            except Exception:
                                times_iterable = [decoded_times]

                        matched_index = self._match_time_iterable(times_iterable, target)

                        if matched_index is not None:
                            return matched_index, checked
                    except Exception:
                        pass

                try:
                    matched_index = self._match_numeric_timestamps(time_variable_data, target)
                    if matched_index is not None:
                        return matched_index, checked
                except Exception:
                    pass
        except Exception:
            return None, checked
        return None, checked

    def _scan_all_one_dimensional_variables(self: "VarDesc", 
                                            ds: Any, 
                                            target: Optional[datetime.datetime], 
                                            checked: List[Tuple[str, Any]]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """
        This helper scans all one-dimensional variables in the provided netCDF4 Dataset for a matching time index corresponding to the `target` datetime. It iterates through all variables, checks if they are one-dimensional, and attempts to match their values against the `target` using both time decoding (if units are available) and numeric timestamp matching. The function appends diagnostic information about each variable it checks, including short previews of their values, to the `checked` list for debugging purposes. If a match is found, it returns the corresponding index along with the updated `checked` list. If no match is found after scanning all one-dimensional variables, it returns `None` for the index along with the complete `checked` list. This design allows for an exhaustive scan of potential time variables while providing valuable insights into the dataset's structure when expected time variables do not yield a match. 

        Parameters:
            ds (Any): An open netCDF4 Dataset object to scan for one-dimensional variables.
            target (Optional[datetime.datetime]): The target datetime to match against the variables in the dataset.
            checked (List[Tuple[str, Any]]): A list of tuples containing variable names and their value previews that have been checked so far, which will be updated with additional variables during this scan for diagnostic purposes.

        Returns:
            Tuple[Optional[int], List[Tuple[str, Any]]]: A tuple containing the index of the matching time variable if found (or `None` if not found) and the updated list of tuples with variable names and their value previews for diagnostic purposes. 
        """
        try:
            for variable_name, nc_variable in ds.variables.items():
                try:
                    variable_data = nc_variable[:]
                except Exception:
                    continue

                if getattr(variable_data, 'ndim', 0) != 1:
                    continue

                try:
                    checked.append((variable_name, self._preview_values(variable_data)))
                except Exception:
                    checked.append((variable_name, []))

                try:
                    matched_index = self._match_numeric_timestamps(variable_data, target)
                    if matched_index is not None:
                        return matched_index, checked
                except Exception:
                    continue
        except Exception:
            return None, checked
        return None, checked

    def _scan_dataset_for_time_index(self: "VarDesc", 
                                     ds: Any, 
                                     target: Optional[datetime.datetime]) -> Tuple[Optional[int], List[Tuple[str, Any]]]:
        """
        This helper orchestrates the scanning of the netCDF4 Dataset for a matching time index corresponding to the `target` datetime by first checking canonical time variable names and then scanning all one-dimensional variables if no match is found in the canonical names. It collects diagnostic information about the variables it checks, including short previews of their values, which is returned as part of the output for debugging purposes when no match is found. If a match is found at any stage, it returns the corresponding index along with the collected diagnostic information up to that point. If no match is found after both scanning stages, it returns `None` for the index along with the complete diagnostic information collected. This design provides a structured approach to finding time indices while offering insights into the dataset's structure when expected time variables do not yield a match. 

        Parameters:
            ds (Any): An open netCDF4 Dataset object to scan for time variables.
            target (Optional[datetime.datetime]): The target datetime to match against the variables in the dataset.

        Returns:
            Tuple[Optional[int], List[Tuple[str, Any]]]: A tuple containing the index of the matching time variable if found (or `None` if not found) and a list of tuples with variable names and their value previews for diagnostic purposes. 
        """
        checked: List[Tuple[str, Any]] = []

        try:
            matched_index, checked = self._scan_canonical_time_variables(ds, target)

            if matched_index is not None:
                return matched_index, checked

            matched_index, checked = self._scan_all_one_dimensional_variables(ds, target, checked)

            if matched_index is not None:
                return matched_index, checked
        except Exception:
            return None, checked
        return None, checked

    def find_time_index(self: "VarDesc", 
                        filename: str, 
                        initdate: str) -> int:
        """
        This method attempts to find the time index in the specified netCDF file that corresponds to the provided initialization date. It opens the file using netCDF4, extracts the target datetime from the `initdate` string, and scans for matching time variables using `_scan_dataset_for_time_index`. If a matching time index is found, it returns that index; if no match is found, it returns `-1`. The method also collects diagnostic information about the variables it checks during the scanning process and logs this information for debugging purposes when no match is found. If any exceptions occur during this process (e.g. file access issues, parsing errors), it returns `0` as a fallback index. This design allows for robust extraction of time indices while providing insights into the dataset's structure when expected time variables do not yield a match. 

        Parameters:
            filename (str): The path to the netCDF file to scan for time variables.
            initdate (str): The initialization date in compact string format (e.g. '2024091700') to match against the time variables in the dataset. 

        Returns:
            int: The index of the matching time variable if found, `-1` if no match is found, or `0` if an error occurs during the process. 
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
                matched_index, checked = self._scan_dataset_for_time_index(ds, target)
                if matched_index is not None:
                    return matched_index
        except Exception:
            return 0

        try:
            checked_variables_summary = ', '.join(f"{n}=>{v}" for n, v in checked)
            debug("find_time_index: no matching time found in '{}' for initdate '{}'; checked={}", filename, initdate, checked_variables_summary)
        except Exception:
            pass
        return -1


class ERA5Variable(VarDesc):
    """ This subclass of `VarDesc` configures the descriptor to prefer ERA5 locators when expanding candidate paths. """

    def __init__(self: "ERA5Variable", 
                 varname: Optional[str], 
                 era5: Optional[str], 
                 template: Optional[str], 
                 spec: Any, 
                 group: Optional[str] = None, 
                 fail_on_missing: bool = False) -> None:
        """
        This initializer sets up an `ERA5Variable` which prioritizes ERA5 locators when resolving candidate paths. It accepts the same parameters as the base `VarDesc` but passes `primary_source='era5'` to the superclass initializer to ensure that ERA5-style locators are preferred during the file resolution process. The parameters include the canonical variable name, source name mapping for ERA5 variables, filename template, spec object, logical group, and a flag for handling missing files. This design allows for flexible configuration of variable descriptors while maintaining a clear preference for ERA5 data sources when available. 

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            era5 (Optional[str]): Source name mapping for ERA5 variables.
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors. 

        Returns:
            None
        """
        super().__init__(
            varname, 
            era5, 
            template, 
            spec, 
            group=group, 
            fail_on_missing=fail_on_missing, 
            primary_source='era5'
        )


class IFSVariable(VarDesc):
    """ This subclass of `VarDesc` configures the descriptor to prefer IFS locators when expanding candidate paths. """

    def __init__(self: "IFSVariable", 
                 varname: Optional[str], 
                 ifs: Optional[str], 
                 template: Optional[str], 
                 spec: Any, 
                 group: Optional[str] = None, 
                 fail_on_missing: bool = False) -> None:
        """
        This initializer sets up an `IFSVariable` which prioritizes IFS locators when resolving candidate paths. It accepts the same parameters as the base `VarDesc` but passes `primary_source='ifs'` to the superclass initializer to ensure that IFS-style locators are preferred during the file resolution process. The parameters include the canonical variable name, source name mapping for IFS variables, filename template, spec object, logical group, and a flag for handling missing files. This design allows for flexible configuration of variable descriptors while maintaining a clear preference for IFS data sources when available. 

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            ifs (Optional[str]): Source name mapping for IFS variables.
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors.

        Returns:
            None
        """
        super().__init__(
            varname, 
            ifs, 
            template, 
            spec, 
            group=group, 
            fail_on_missing=fail_on_missing, 
            primary_source='ifs'
        )


class GFSVariable(VarDesc):
    """ This subclass of `VarDesc` configures the descriptor to prefer GFS locators when expanding candidate paths, and it implements GFS-specific file location logic. """

    def __init__(self: "GFSVariable",
                 varname: Optional[str],
                 gfs: Optional[str],
                 template: Optional[str],
                 spec: Any,
                 group: Optional[str] = None,
                 fail_on_missing: bool = False,) -> None:
        """
        This initializer sets up a `GFSVariable` which prioritizes GFS locators when resolving candidate paths. It accepts the same parameters as the base `VarDesc` but passes `primary_source='gfs'` to the superclass initializer to ensure that GFS-style locators are preferred during the file resolution process. The parameters include the canonical variable name, source name mapping for GFS variables, filename template, spec object, logical group, and a flag for handling missing files. This design allows for flexible configuration of variable descriptors while maintaining a clear preference for GFS data sources when available. Additionally, this class implements GFS-specific file location logic in its locator methods to handle the unique structure of GFS GRIB2 files. 

        Parameters:
            varname (Optional[str]): Canonical output variable name.
            gfs (Optional[str]): Source name mapping for GFS variables.
            template (Optional[str]): Filename template for the input file.
            spec (Any): Spec object implementing locator and template helpers.
            group (Optional[str]): Logical group (e.g. 'isobaric', 'modlevel').
            fail_on_missing (bool): If True, missing input files raise errors.

        Returns:
            None
        """
        super().__init__(
            varname, 
            gfs, 
            template, 
            spec,
            group=group,
            fail_on_missing=fail_on_missing,
            primary_source='gfs',
        )

    def find_gfs_file(self: "GFSVariable", 
                      initdate: str, 
                      paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This method implements the logic to locate the GFS GRIB2 file corresponding to the provided initialization date. It parses the `initdate` string into its components, formats the filename using the spec's template, and attempts to locate the file using a GFS-specific locator if available. If the locator does not find the file, it falls back to checking for the file in absolute or current working directory paths. The method returns the absolute path to the matched GRIB2 file if found, or `None` if no file is found. This design encapsulates the unique file location logic for GFS descriptors while maintaining compatibility with the expected locator API. 

        Parameters:
            initdate (str): Initialization date in compact form (e.g. '2023111500') used for formatting the filename and locating the corresponding GFS GRIB2 file.
            paths (Optional[List[str]]): Optional search paths for API compatibility; not directly used in this implementation but can be utilized by spec locators if needed. 

        Returns:
            Optional[str]: Absolute path to the located GFS GRIB2 file, or `None` if no file is found. 
        """
        yyyy, mm, dd, hh = SpecDateTime.parse_compact_to_components(initdate)
        dt = datetime.datetime(yyyy, mm, dd, hh)
        tmpl = self.template or ''
        fname = self._spec.format_template(tmpl, dt)

        locator = getattr(self._spec, 'locate_gfs_file', None)

        if locator is not None:
            found = locator(fname)
            if found:
                return found

        # Fallback: try absolute / cwd
        if os.path.isfile(fname):
            return os.path.abspath(fname)

        return None

    # Override ERA5/IFS locators so fallback logic never fires
    def find_era5_file(self: "GFSVariable", 
                       initdate: str, 
                       paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This method serves as a shim for ERA5-style locators when the descriptor is backed by GFS GRIB2 files. Since GFS descriptors do not have separate ERA5 or IFS locators, this function simply delegates to `find_gfs_file` to ensure that any code expecting an ERA5 locator can operate transparently when the descriptor is backed by GFS GRIB2 files. This design allows for seamless integration of GFS descriptors into workflows that may also involve ERA5 data without requiring changes to the calling code. 

        Parameters:
            initdate (str): Initialization date in compact form.
            paths (list of str or None): Optional search paths (unused for GFS). 

        Returns:
            Optional[str]: Path resolved by `find_gfs_file` or `None`. 
        """
        return self.find_gfs_file(initdate, paths)

    def find_ifs_file(self: "GFSVariable", 
                      initdate: str, 
                      paths: Optional[List[str]] = None) -> Optional[str]:
        """
        This method serves as a shim for IFS-style locators when the descriptor is backed by GFS GRIB2 files. Since GFS descriptors do not have separate ERA5 or IFS locators, this function simply delegates to `find_gfs_file` to ensure that any code expecting an IFS locator can operate transparently when the descriptor is backed by GFS GRIB2 files. This design allows for seamless integration of GFS descriptors into workflows that may also involve IFS data without requiring changes to the calling code. 

        Parameters:
            initdate (str): Initialization date in compact form.
            paths (list of str or None): Optional search paths (unused for GFS). 

        Returns:
            Optional[str]: Path resolved by `find_gfs_file` or `None`. 
        """
        return self.find_gfs_file(initdate, paths)

    def find_time_index(self: "GFSVariable", 
                        filename: str, 
                        initdate: str) -> int:
        """
        This method overrides the base `find_time_index` to return a fixed index of `0` for GFS GRIB2 files. Since GFS GRIB2 files typically contain a single time step corresponding to the initialization date, this implementation assumes that the relevant data is always at index `0`. This design simplifies the time index retrieval for GFS descriptors while maintaining compatibility with the expected API, allowing calling code to operate without modification regardless of the underlying data source. 

        Parameters:
            filename (str): The path to the GFS GRIB2 file (unused in this implementation since we assume a single time step).
            initdate (str): The initialization date (unused in this implementation since we assume a single time step). 

        Returns:
            int: The fixed time index `0` for GFS GRIB2 files. 
        """
        return 0


__all__ = [
    "VarDesc", 
    "ERA5Variable", 
    "IFSVariable", 
    "GFSVariable"
]
