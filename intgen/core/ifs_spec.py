#!/usr/bin/env python3

"""
IntGen Core Module: IFS Input Specification and Archive Management

This module defines the `InputSpecIFS` class, which encapsulates the logic for constructing file paths to IFS analysis files based on a configurable archive layout. It provides methods to build variable descriptors for isobaric and model-level variables, check file availability across multiple datetimes, and resolve relative IFS file paths to absolute paths on disk with multi-strategy fallback. The class relies on a set of default filename templates that can be overridden by user-provided mappings or a base directory configuration. The design emphasizes robustness in file discovery and clear reporting of availability status for downstream processing. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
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
    """ Specification and file discovery logic for ECMWF IFS analysis files. """

    def __init__(self: "InputSpecIFS", 
                 base_dir: Optional[str] = None, 
                 mappings: Optional[dict] = None, 
                 file_manager=None) -> None:
        """
        This constructor initializes the `InputSpecIFS` instance with optional configuration for archive layout and file discovery. The `base_dir` parameter allows callers to specify a root directory that will be prepended to relative file paths during discovery, while the `mappings` parameter can contain explicit directory mappings for different IFS file types. An optional `file_manager` can be provided to enable fallback lookups for files that are not found through the normal archive search process. The constructor also sets up default filename templates for isobaric, model-level, and common variables, and performs an initial probe to detect the availability of model-level archives on disk. 

        Parameters:
            base_dir (Optional[str]): Optional root directory to prepend to relative file paths during discovery.
            mappings (Optional[dict]): Optional explicit directory mappings for different IFS file types.
            file_manager (Optional[object]): Optional FileManager instance for fallback file lookups. 

        Returns:
            None
        """
        self.spec = InputDirectorySpec(mappings=mappings)
        self.base_dir = add_trailing_slash(base_dir) if base_dir else None
        self._file_manager = file_manager

        self.default_archive_paths = [
            '/Users/mrislam/Documents/pandac/data/hres/ec.oper.an.ml/',
            '/Users/mrislam/Documents/pandac/data/hres/ec.oper.an.pl/',
            '/Users/mrislam/Documents/pandac/data/hres/ec.oper.an.sfc/',
        ]

        self.default_intvar_templates = {
            'isobaric': [
                ('GEOPT', 'z', 'ec.oper.an.pl.129.128.z.regn1280sc.{}.nc'),
                ('SPECHUMD', 'q', 'ec.oper.an.pl.133.128.q.regn1280sc.{}.nc'),
                ('TT', 't', 'ec.oper.an.pl.130.128.t.regn1280sc.{}.nc'),
                ('UU', 'u', 'ec.oper.an.pl.131.128.u.regn1280sc.{}.nc'),
                ('VV', 'v', 'ec.oper.an.pl.132.128.v.regn1280sc.{}.nc'),
            ],
            'modlevel': [
                # NOTE: GEOPT (z/geopotential) is NOT available on model levels in ECMWF.
                # It must be computed by DiagPRES from T, Q, and surface pressure.
                ('SPECHUMD', 'q', 'ec.oper.an.ml.133.128.q.regn1280sc.{}.nc'),
                ('TT', 't', 'ec.oper.an.ml.130.128.t.regn1280sc.{}.nc'),
                ('UU', 'u', 'ec.oper.an.ml.131.128.u.regn1280sc.{}.nc'),
                ('VV', 'v', 'ec.oper.an.ml.132.128.v.regn1280sc.{}.nc'),
            ],
            'common': [
                # CRITICAL: Process PSFC FIRST so DiagPRES can compute PRESSURE early
                # and avoid buffering all 137 model levels before computing (saves 2-4 GB RAM)
                ('PSFC', 'sp', 'ec.oper.an.sfc.134.128.sp.regn1280sc.{}.nc'),
                ('LANDSEA', 'lsm', 'ec.oper.an.sfc.172.128.lsm.regn1280sc.{}.nc'),
                ('SST', 'sst', 'ec.oper.an.sfc.34.128.sst.regn1280sc.{}.nc'),
                ('SKINTEMP', 'skt', 'ec.oper.an.sfc.235.128.skt.regn1280sc.{}.nc'),
                ('SM000007', 'swvl1', 'ec.oper.an.sfc.39.128.swvl1.regn1280sc.{}.nc'),
                ('SM007028', 'swvl2', 'ec.oper.an.sfc.40.128.swvl2.regn1280sc.{}.nc'),
                ('SM028100', 'swvl3', 'ec.oper.an.sfc.41.128.swvl3.regn1280sc.{}.nc'),
                ('SM100289', 'swvl4', 'ec.oper.an.sfc.42.128.swvl4.regn1280sc.{}.nc'),
                ('ST000007', 'stl1', 'ec.oper.an.sfc.139.128.stl1.regn1280sc.{}.nc'),
                ('ST007028', 'stl2', 'ec.oper.an.sfc.170.128.stl2.regn1280sc.{}.nc'),
                ('ST028100', 'stl3', 'ec.oper.an.sfc.183.128.stl3.regn1280sc.{}.nc'),
                ('ST100289', 'stl4', 'ec.oper.an.sfc.236.128.stl4.regn1280sc.{}.nc'),
                ('SEAICE', 'siconc', 'ec.oper.an.sfc.31.128.ci.regn1280sc.{}.nc'),
                ('TT', 't2m', 'ec.oper.an.sfc.167.128.t2m.regn1280sc.{}.nc'),
                ('DEWPT', 'd2m', 'ec.oper.an.sfc.168.128.d2m.regn1280sc.{}.nc'),
                ('UU', 'u10', 'ec.oper.an.sfc.165.128.u10.regn1280sc.{}.nc'),
                ('VV', 'v10', 'ec.oper.an.sfc.166.128.v10.regn1280sc.{}.nc'),
                ('SNOW_DEN', 'rsn', 'ec.oper.an.sfc.33.128.rsn.regn1280sc.{}.nc'),
                ('SNOW_EC', 'sd', 'ec.oper.an.sfc.141.128.sd.regn1280sc.{}.nc'),
                ('PMSL', 'msl', 'ec.oper.an.sfc.151.128.msl.regn1280sc.{}.nc'),
                ('SOILGEO', 'z', 'ec.oper.an.sfc.129.128.z.regn1280sc.{}.nc'),
            ]
        }

        self._has_model_level = None
        self._probe_archive_availability()

    def _ensure_template_has_placeholder(self: "InputSpecIFS") -> None:
        """
        This internal method validates that all filename templates in `default_intvar_templates` contain the required '{}' placeholder for datetime substitution. It iterates through every template string across all groups and collects any that lack the placeholder. If any invalid templates are found, a `ValueError` is raised with a message listing the offending group, variable name, and template string for each case. This check is critical to ensure that the `format_template` method can successfully substitute datetime tokens without encountering runtime errors.

        Parameters:
            None

        Returns:
            None
        """
        missing_placeholder_templates = []
        for group_name, group_items in self.default_intvar_templates.items():
            for var_name, ifs_name, template_string in group_items:
                if '{}' not in template_string:
                    missing_placeholder_templates.append((group_name, var_name, template_string))
        if missing_placeholder_templates:
            msgs = [f"{g}:{w}:{t}" for g, w, t in missing_placeholder_templates]
            raise ValueError('Templates missing "{}" placeholder: ' + ', '.join(msgs))

    def _probe_archive_availability(self: "InputSpecIFS") -> None:
        """
        This internal method checks the configured archive paths for the presence of model-level files to determine if the 'modlevel' group can be supported. It iterates through the `default_archive_paths` and an additional path derived from `base_dir` if configured, looking for any files that match the pattern of model-level IFS files (i.e. containing '.ml.' in their name). The search is limited to a reasonable directory depth to avoid performance issues. If at least one model-level file is found, `self._has_model_level` is set to `True`; otherwise it remains `False`. This flag is used later to conditionally include or exclude the 'modlevel' group from processing when building variable descriptors or checking availability. 

        Parameters:
            None

        Returns:
            None
        """
        import os
        self._has_model_level = False
        
        # Check paths from both default_archive_paths and base_dir
        paths_to_check = list(self.default_archive_paths)
        if self.base_dir:
            paths_to_check.append(os.path.join(self.base_dir, 'ec.oper.an.ml'))
        
        for p in paths_to_check:
            if not os.path.exists(p):
                continue
            try:
                # Walk through directory tree looking for .ml. files
                # Limit depth to avoid performance issues
                for root, dirs, files in os.walk(p):
                    # Check files in current directory
                    for fn in files:
                        # Look for .ml. in filename (most reliable indicator)
                        if fn.endswith('.nc') and '.ml.' in fn:
                            self._has_model_level = True
                            return  # Exit early once we find one
                    
                    # Limit depth: only go 2 levels deep (YYYYMMDD/HHz/)
                    depth = root[len(p):].count(os.sep)
                    if depth >= 2:
                        dirs[:] = []  # Don't descend further
            except Exception:
                continue

    def format_template(self: "InputSpecIFS", 
                        template: str, 
                        dt: datetime.datetime, 
                        use_hour: bool = True) -> str:
        """
        This method formats a filename template by substituting the '{}' placeholder with a datetime token derived from the provided `datetime` object. The token is formatted as 'YYYYMMDDThh', where 'hh' is the hour component, ensuring that the hour is always included for backwards compatibility. The method uses `datetime.strftime` to generate the token and then applies `str.format` to substitute it into the template string. This allows for dynamic generation of filenames based on different datetimes while maintaining a consistent naming convention across all files.

        Parameters:
            template (str): The filename template string containing a '{}' placeholder for datetime substitution.
            dt (datetime.datetime): The datetime object used to generate the substitution token.
            use_hour (bool): If True, include the hour component in the formatted token; otherwise, only use the date.

        Returns:
            str: The formatted filename with the datetime token substituted in place of the '{}' placeholder.
        """
        # All files now use the same format: YYYYMMDDThh
        return template.format(dt.strftime('%Y%m%dT%H'))

    # NOTE: no external alias provided; internal attribute is `_has_model_level`

    def build_intvar_descriptors(self: "InputSpecIFS", 
                                 isobaric: bool, 
                                 dt: datetime.datetime) -> List[Dict[str, str]]:
        """
        This method constructs a list of variable descriptor dictionaries for either isobaric or model-level variables based on the configured templates. It first validates that all templates contain the required '{}' placeholder for datetime substitution. The method then determines which group of templates to use ('isobaric' or 'modlevel') based on the `isobaric` flag and iterates through the relevant templates along with any 'common' templates. For each template, it formats the filename using the provided datetime, constructs the relative file path by combining the date/hour subdirectory with the formatted filename, and compiles a descriptor dictionary containing the output variable name, IFS parameter name, relative file path, original template string, and group name. The resulting list of descriptor dictionaries is returned in an ordered manner.

        Parameters:
            isobaric (bool): If True, build descriptors for isobaric variables; if False, build for model-level variables.
            dt (datetime.datetime): The reference datetime used for formatting the filename templates and constructing the relative file paths.

        Returns:
            List[Dict[str, str]]: A list of dictionaries, each containing 'outVarName', 'IFSname', 'IFSfile', 'template', and 'group' keys for the corresponding variable descriptor.
        """
        self._ensure_template_has_placeholder()

        group_key = 'isobaric' if isobaric else 'modlevel'
        variable_descriptor_list: List[Dict[str, str]] = []

        date_hour_subdirectory = os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z')

        for group_items, group_name in (
            (self.default_intvar_templates.get('common', []), 'common'),
            (self.default_intvar_templates.get(group_key, []), group_key),
        ):
            for var_name, ifs_name, template_string in group_items:
                formatted_filename = self.format_template(template_string, dt, use_hour=True)
                filename_basename = os.path.basename(formatted_filename)
                relative_file_path = os.path.join(date_hour_subdirectory, filename_basename)
                variable_descriptor_list.append({'outVarName': var_name, 'IFSname': ifs_name, 'IFSfile': relative_file_path, 'template': template_string, 'group': group_name})

        return variable_descriptor_list

    def _resolve_groups(self: "InputSpecIFS", 
                        groups: Optional[List[str]], 
                        verbose: bool) -> List[str]:
        """
        This internal method validates and resolves the list of group names to process based on the caller-supplied `groups` parameter and the availability of model-level archives. If `groups` is `None`, all default groups are included except 'modlevel' when model-level files are unavailable. When `groups` is provided, each candidate group is checked against the known defaults, with an error raised for any unrecognized group name. The 'modlevel' group is conditionally included based on the `_has_model_level` flag, and a notice is printed to stdout if it is skipped due to archive unavailability when `verbose` is True. The final result is an ordered list of validated group names that can be used for subsequent processing.

        Parameters:
            groups (Optional[List[str]]): Optional list of group names to include; if `None`, defaults are used with conditional exclusion of 'modlevel'.
            verbose (bool): If True, print notices about any groups that are skipped due to archive unavailability.

        Returns:
            List[str]: An ordered list of validated group names to process, filtered based on availability and caller input.
        """
        default_groups = ['isobaric', 'modlevel', 'common']
        if groups is None:
            return [g for g in default_groups if not (g == 'modlevel' and not self._has_model_level)]
        groups_to_use: List[str] = []
        for candidate_group in groups:
            if candidate_group not in default_groups:
                raise ValueError(f"Unknown group requested: {candidate_group}")
            if candidate_group == 'modlevel' and not self._has_model_level:
                if verbose:
                    print("[InputSpecIFS] skipping 'modlevel' group: archives not available")
                continue
            groups_to_use.append(candidate_group)
        return groups_to_use

    def _expand_group_descriptors(self: "InputSpecIFS", 
                                  group_name: str, 
                                  dt: datetime.datetime) -> List[Dict[str, object]]:
        """
        This internal method expands the variable templates for a specific group and datetime into a list of descriptor dictionaries that include availability information. It constructs the expected relative file path for each template by formatting the template string with the provided datetime and combining it with the appropriate date/hour subdirectory. The method then attempts to locate each file using `locate_ifs_file`, which returns an absolute path if found or `None` otherwise. Each descriptor dictionary includes the output variable name, IFS parameter name, relative file path, original template string, group name, an 'available' boolean flag indicating whether the file was found, and the resolved absolute path (or `None` if not found). This enriched descriptor list can be used for downstream availability checks and conditional processing. 

        Parameters:
            group_name (str): The name of the group whose templates are being expanded (e.g. 'isobaric', 'modlevel', 'common').
            dt (datetime.datetime): The reference datetime used for formatting the filename templates and constructing the relative file paths.

        Returns:
            List[Dict[str, object]]: A list of dictionaries, each containing 'outVarName', 'IFSname', 'IFSfile', 'template', 'group', 'available', and 'path' keys for the corresponding variable descriptor with availability information. 
        """
        date_hour_subdirectory = os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z')
        descriptors: List[Dict[str, object]] = []
        for var_name, ifs_name, template_string in self.default_intvar_templates.get(group_name, []):
            formatted_filename  = self.format_template(template_string, dt, use_hour=True)
            relative_file_path  = os.path.join(date_hour_subdirectory, os.path.basename(formatted_filename))
            resolved_path       = self.locate_ifs_file(relative_file_path)
            descriptors.append({
                'outVarName': var_name,
                'IFSname':    ifs_name,
                'IFSfile':    relative_file_path,
                'template':   template_string,
                'group':      group_name,
                'available':  bool(resolved_path),
                'path':       resolved_path,
            })
        return descriptors

    def _print_group_availability_summary(self: "InputSpecIFS",
                                          dt: datetime.datetime,
                                          availability_by_group: Dict[str, List[Dict[str, object]]],
                                          groups_to_use: List[str],) -> None:
        """
        This internal method prints a human-readable summary of file availability for each group at a specific datetime. It counts the number of available files versus total files for each group and prints this information in a structured format to stdout. Additionally, it provides a sample file path for one available file per group, or indicates when no files were found. This summary is intended to give users a quick overview of which variables are accessible for a given datetime and can help with troubleshooting missing data issues.

        Parameters:
            dt (datetime.datetime): The reference datetime for which the availability summary is being printed.
            availability_by_group (Dict[str, List[Dict[str, object]]]): A mapping from group names to lists of variable descriptor dictionaries that include availability information.
            groups_to_use (List[str]): Ordered list of group names to iterate and display.

        Returns:
            None
        """
        available_count = {g: sum(1 for d in availability_by_group[g] if d.get('available')) for g in groups_to_use}
        total_count     = {g: len(availability_by_group[g]) for g in groups_to_use}
        print(f"[InputSpecIFS] {dt.isoformat()} availability:")
        for grp in groups_to_use:
            print(f"  - {grp}: {available_count[grp]} available / {total_count[grp]} total")
        for grp in groups_to_use:
            descriptors = availability_by_group[grp]
            found = [d for d in descriptors if d.get('available')]
            if found:
                print(f"    sample {grp}: {found[0]['IFSfile']} -> {found[0]['path']}")
            elif descriptors:
                print(f"    sample {grp}: {descriptors[0]['IFSfile']} -> (not found)")

    def build_time_variable_dictionary(self: "InputSpecIFS",
                                       dts: List[datetime.datetime],
                                       verbose: bool = False,
                                       groups: Optional[List[str]] = None,) -> Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]:
        """
        This method builds a nested dictionary mapping from datetimes to group names to lists of variable descriptor dictionaries that include file availability information. It first ensures that all templates contain the required '{}' placeholder, then resolves the list of groups to process based on the caller input and archive availability. For each datetime in the input list, it expands the variable descriptors for each group using `_expand_group_descriptors`, which checks for file existence and includes the resolved path in the descriptor. The resulting structure allows callers to easily query which variables are available for specific datetimes and groups, and can be used for conditional processing or reporting. When `verbose` is True, a summary of availability is printed to stdout for each datetime. 

        Parameters:
            dts (List[datetime.datetime]): A list of datetimes for which to build the variable descriptor dictionary.
            verbose (bool): If True, print availability summaries to stdout for each datetime.
            groups (Optional[List[str]]): Optional list of group names to include; if `None`, defaults are used with conditional exclusion of 'modlevel'.

        Returns:
            Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]: A nested dictionary where the first key is a datetime, the second key is a group name, and the value is a list of variable descriptor dictionaries that include availability information and resolved paths.
        """
        self._ensure_template_has_placeholder()
        groups_to_use = self._resolve_groups(groups, verbose)
        result_by_datetime: Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]] = {}

        for dt in dts:
            availability_by_group = {
                group_name: self._expand_group_descriptors(group_name, dt)
                for group_name in groups_to_use
            }
            result_by_datetime[dt] = availability_by_group
            if verbose:
                self._print_group_availability_summary(dt, availability_by_group, groups_to_use)

        return result_by_datetime

    def _build_base_candidates(self: "InputSpecIFS", 
                               ifs_filename: str) -> List[str]:
        """
        This internal method constructs an ordered list of absolute candidate paths for a given relative IFS filename based on the configured archive layout and file-type inference. It first determines the type of file (surface, pressure-level, or model-level) by inspecting the filename for specific substrings. The method then builds a list of candidate paths by prepending the `base_dir` if configured, followed by paths derived from the `default_archive_paths` that match the inferred file type. Model-level candidates are conditionally included based on the `_has_model_level` flag. The resulting list of absolute paths is returned without any existence checks applied, allowing the caller to perform flexible discovery strategies such as direct checks or glob-based fallbacks. 

        Parameters:
            ifs_filename (str): The relative IFS file path (e.g. 'YYYYMMDD/HHz/file.nc') for which to build candidate absolute paths.

        Returns:
            List[str]: An ordered list of absolute candidate paths derived from the configured archive layout and file-type inference, without any existence checks applied.
        """
        basename          = os.path.basename(ifs_filename)
        is_surface        = '.sfc.' in basename
        is_pressure_level = '.pl.'  in basename
        is_model_level    = '.ml.'  in basename

        candidates: List[str] = []
        if self.base_dir:
            candidates.append(os.path.abspath(os.path.join(self.base_dir, ifs_filename)))
            candidates.append(os.path.abspath(ifs_filename))

        for archive_root in self.default_archive_paths:
            if is_model_level    and 'ec.oper.an.ml'  not in archive_root:
                continue
            if is_pressure_level and 'ec.oper.an.pl'  not in archive_root:
                continue
            if is_surface        and 'ec.oper.an.sfc' not in archive_root:
                continue
            if not self._has_model_level and 'ec.oper.an.ml' in archive_root:
                continue
            candidates.append(os.path.abspath(os.path.join(archive_root, ifs_filename)))

        return candidates

    def _filemanager_candidate(self: "InputSpecIFS", 
                               ifs_filename: str) -> Optional[str]:
        """
        This internal method attempts to locate an IFS file using the configured `FileManager` instance as a fallback when normal archive discovery fails. It extracts key components from the `ifs_filename`, such as the data type (surface, pressure-level, model-level), short name, and date tokens, to construct lookup keys for the `FileManager`. If a valid candidate is found in the `FileManager`, its absolute path is returned; otherwise, `None` is returned to indicate that no match was found. This method provides an additional layer of robustness in file discovery by leveraging any files that may have been downloaded or cached through the `FileManager` that are not present in the standard archive layout. 

        Parameters:
            ifs_filename (str): The relative IFS file path for which to attempt a `FileManager` lookup.

        Returns:
            Optional[str]: The absolute path to the located file if found in the `FileManager`, or `None` if no match was found.
        """
        if not self._file_manager:
            return None
        from intgen.core.file_manager import FileManager as _FM
        dtype  = _FM.infer_dtype(ifs_filename)
        sname  = _FM.extract_param_short_name(ifs_filename)
        dates  = re.findall(r'(\d{8})', ifs_filename)
        if dtype and sname and dates:
            return self._file_manager.locate_downloaded('ifs', dtype, sname, dates[0])
        return None

    def _filter_glob_by_date_tokens(self: "InputSpecIFS", 
                                    glob_candidates: List[str], 
                                    ifs_filename: str) -> Optional[str]:
        """
        This internal method filters a list of glob-discovered candidate paths by matching date tokens extracted from the `ifs_filename`. It uses a regular expression to find all occurrences of date tokens in the format 'YYYYMMDD' or 'YYYYMMDDhh' within the `ifs_filename`. For each extracted token, the method checks if it is present in the basename of any of the `glob_candidates`. If a match is found, the first candidate path containing that token is returned. If no tokens are found in the filename or if none of the candidates contain any of the tokens, the method returns `None`. This filtering step helps to prioritize candidates that are more likely to be relevant based on their embedded date information, which is critical for correctly resolving files in a directory that may contain multiple versions or time steps.

        Parameters:
            glob_candidates (List[str]): A list of absolute file paths discovered through globbing that need to be filtered based on date tokens.
            ifs_filename (str): The original relative IFS filename from which to extract date tokens for matching.

        Returns:
            Optional[str]: The first candidate path that contains a matching date token from the `ifs_filename`, or `None` if no matches are found.
        """
        date_tokens = re.findall(r'(\d{8}(?:\d{2})?)', ifs_filename)
        if not date_tokens:
            return None
        for token in date_tokens:
            for candidate in glob_candidates:
                if token in os.path.basename(candidate):
                    return candidate
        return None

    def locate_ifs_file(self: "InputSpecIFS", 
                        ifs_filename: str, 
                        return_candidates: bool = False, 
                        group: Optional[str] = None) -> Optional[Union[str, List[str]]]:
        """
        This method attempts to locate an IFS file on disk given a relative filename by applying a multi-strategy discovery process. It first builds a list of absolute candidate paths based on the configured archive layout and file-type inference. If `return_candidates` is True, it returns the full list of candidates (with the `FileManager` candidate prioritized if available) without checking for existence. If `return_candidates` is False, it performs a direct existence check on each candidate path in order, returning the first one that exists. If no candidates exist, it falls back to glob-based discovery using `_glob_for_candidates`, which may return multiple matches; in this case, it applies `_filter_glob_by_date_tokens` to prioritize candidates that match date tokens from the original filename. If globbing yields no results or if no token matches are found, it finally attempts a `FileManager` lookup as a last resort. The method returns either the first existing path, a list of candidates when requested, or `None` if no valid paths are found through any strategy. 

        Parameters:
            ifs_filename (str): The relative IFS filename for which to locate the absolute path on disk.
            return_candidates (bool): If True, return the list of candidate paths without checking for existence; if False, return the first existing path or `None`.
            group (Optional[str]): An optional group name that can be used to influence candidate generation or logging (not currently utilized in this implementation).    

        Returns:
            Optional[Union[str, List[str]]]: If `return_candidates` is False, returns the first existing absolute path to the IFS file or `None` if not found; if `return_candidates` is True, returns a list of candidate paths with the `FileManager` candidate prioritized if available.
        """
        candidates = self._build_base_candidates(ifs_filename)

        if return_candidates:
            fm_hit = self._filemanager_candidate(ifs_filename)
            if fm_hit and fm_hit not in candidates:
                candidates.insert(0, fm_hit)
            return candidates

        # Direct existence check
        for candidate_path in candidates:
            if os.path.exists(candidate_path):
                return candidate_path

        # Glob fallback
        glob_candidates = self._glob_for_candidates(candidates)
        if glob_candidates:
            token_match = self._filter_glob_by_date_tokens(glob_candidates, ifs_filename)
            if token_match is not None:
                return token_match
            return glob_candidates[0]

        # FileManager fallback
        return self._filemanager_candidate(ifs_filename)

    def _prefix_for_basename(self: "InputSpecIFS", 
                             base_filename: str) -> Optional[str]:
        """
        This internal method infers a filename prefix from a given basename by searching for a specific numeric-underscore pattern (e.g. '128_') that is commonly used in IFS filenames to denote grid resolution and other metadata. The method splits the basename into parts using the period character as a delimiter and checks each part for the presence of the pattern using a regular expression. If a part matches the pattern, the method returns the prefix string composed of all parts up to and including the matched part, joined by periods. If no matching part is found, the method returns `None`, indicating that no valid prefix could be inferred. This prefix can then be used for glob-based discovery to find related files that share the same base naming structure but may differ in specific tokens such as date or time.

        Parameters:
            base_filename (str): The basename of the IFS file (e.g. 'ec.oper.an.pl.130.128.t.regn1280sc.20240101T00.nc') from which to infer the prefix.

        Returns:
            Optional[str]: The inferred filename prefix (e.g. 'ec.oper.an.pl.130.128') if a matching pattern is found, or `None` if no valid prefix can be inferred.
        """
        filename_parts = base_filename.split('.')
        for part_index, filename_part in enumerate(filename_parts):
            if re.fullmatch(r"[^_]*\d+_\d+_[^_]*", filename_part):
                return '.'.join(filename_parts[: part_index + 1])
        return None

    def _glob_for_candidates(self: "InputSpecIFS", 
                             candidate_paths: List[str]) -> List[str]:
        """
        This internal method performs a glob-based search for related files based on a list of candidate paths. For each candidate path, it extracts the directory and basename, infers a filename prefix using `_prefix_for_basename`, and constructs a glob search pattern that looks for files in the same directory that share the prefix and end with the expected '.nc' extension. The method then executes the glob search and collects any matched paths that are not already present in the original `candidate_paths` list. The resulting list of newly discovered candidate paths is returned, allowing the caller to consider these additional files for existence checks or further processing. This glob-based discovery is particularly useful for finding files that may have been missed due to slight variations in naming or when multiple related files exist in the same directory.

        Parameters:
            candidate_paths (List[str]): A list of absolute candidate paths that were initially generated for a given IFS filename, which may not have yielded any existing files upon direct checks.

        Returns:
            List[str]: A list of absolute file paths discovered through globbing that share a common prefix with the original candidates, excluding any paths that were already in the `candidate_paths` list.
        """
        glob_matched_paths: List[str] = []

        for candidate_path in candidate_paths:
            candidate_directory = os.path.dirname(candidate_path) or '.'
            candidate_basename = os.path.basename(candidate_path)
            glob_filename_prefix = self._prefix_for_basename(candidate_basename)
            if not glob_filename_prefix:
                continue
            glob_search_pattern = os.path.join(candidate_directory, glob_filename_prefix + '.*.nc')
            try:
                glob_results = glob.glob(glob_search_pattern)
            except Exception:
                glob_results = []
            for matched_path in glob_results:
                if matched_path not in candidate_paths and matched_path not in glob_matched_paths:
                    glob_matched_paths.append(matched_path)
        return glob_matched_paths

    def get_hourly_dir(self: "InputSpecIFS", 
                       require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured hourly archive directory for IFS files, applying a fallback mechanism that composes a default path based on `base_dir` when no explicit mapping exists in the `InputDirectorySpec`. The method first checks if there is a configured directory for the 'hourly' key in the `InputDirectorySpec` and returns it if found. If not, it constructs a candidate path by joining `base_dir` with 'hourly' and returns that. When `require_exists` is set to `True`, the method performs an existence check using `os.path.exists` on the resolved path and returns `None` if the directory does not exist on disk. This allows callers to ensure that they only receive valid paths that are present in the filesystem, while still providing flexibility in how the archive layout is defined.

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path regardless of its existence.

        Returns:
            Optional[str]: The absolute path to the hourly directory if configured and (optionally) exists on disk, or `None` if not configured or not found.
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

    def get_monthly_dir(self: "InputSpecIFS", 
                        require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured monthly archive directory for IFS files, applying a fallback mechanism that composes a default path based on `base_dir` when no explicit mapping exists in the `InputDirectorySpec`. It first checks for a configured directory under the 'monthly' key and returns it if found. If not, it constructs a candidate path by joining `base_dir` with 'monthly' and returns that. When `require_exists` is `True`, the method verifies that the resolved path exists on disk using `os.path.exists` and returns `None` if it does not. This approach allows for flexible configuration of the archive layout while ensuring that callers can enforce the presence of required directories when necessary.

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path regardless of its existence.

        Returns:
            Optional[str]: The absolute path to the monthly directory if configured and (optionally) exists on disk, or `None` if not configured or not found.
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

    def get_model_level_dir(self: "InputSpecIFS", 
                            require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured model-level archive directory for IFS files, applying a fallback mechanism that composes a default path based on `base_dir` when no explicit mapping exists in the `InputDirectorySpec`. Model-level files contain 3D fields on model levels and are stored separately from surface and pressure-level files. The method first checks for a configured directory under the 'model' key and returns it if found. If not, it constructs a candidate path by joining `base_dir` with 'model-level' and returns that. When `require_exists` is `True`, the method verifies that the resolved path exists on disk using `os.path.exists` and returns `None` if it does not. This allows callers to ensure they receive valid paths that are present in the filesystem while still providing flexibility in how the archive layout is defined.

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path regardless of its existence.

        Returns:
            Optional[str]: The absolute path to the model-level directory if configured and (optionally) exists on disk, or `None` if not configured or not found.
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

    def get_pressure_level_dir(self: "InputSpecIFS", 
                               require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured pressure-level archive directory for IFS files, applying a fallback mechanism that composes a default path based on `base_dir` when no explicit mapping exists in the `InputDirectorySpec`. Pressure-level files hold isobaric 3D fields and are stored separately from surface and model-level files. The method first checks for a configured directory under the 'pressure' key and returns it if found. If not, it constructs a candidate path by joining `base_dir` with 'pressure-level' and returns that. When `require_exists` is `True`, the method verifies that the resolved path exists on disk using `os.path.exists` and returns `None` if it does not. This allows callers to ensure they receive valid paths that are present in the filesystem while still providing flexibility in how the archive layout is defined.

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path regardless of its existence.

        Returns:
            Optional[str]: The absolute path to the pressure-level directory if configured and (optionally) exists on disk, or `None` if not configured or not found.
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

    def get_surface_dir(self: "InputSpecIFS", 
                        require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured surface archive directory for IFS files, applying a fallback mechanism that composes a default path based on `base_dir` when no explicit mapping exists in the `InputDirectorySpec`. Surface files contain 2D fields and are stored separately from model-level and pressure-level files. The method first checks for a configured directory under the 'surface' key and returns it if found. If not, it constructs a candidate path by joining `base_dir` with 'surface' and returns that. When `require_exists` is `True`, the method verifies that the resolved path exists on disk using `os.path.exists` and returns `None` if it does not. This allows callers to ensure they receive valid paths that are present in the filesystem while still providing flexibility in how the archive layout is defined. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path regardless of its existence.

        Returns:
            Optional[str]: The absolute path to the surface directory if configured and (optionally) exists on disk, or `None` if not configured or not found. 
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

    def load_from_env(self: "InputSpecIFS", 
                      prefix: str = 'INTGEN_IFS_') -> None:
        """
        This method updates the `InputSpecIFS` instance's `spec` attribute by loading directory mappings from environment variables that start with a specified prefix. It delegates the actual loading logic to the underlying `InputDirectorySpec` instance, which is responsible for parsing the environment variables and updating its internal state accordingly. The method does not return any value, as it modifies the `spec` in-place. By using a consistent prefix for environment variables, this method allows for flexible configuration of directory mappings without requiring changes to code or configuration files, enabling users to easily switch between different archive layouts or override defaults as needed.

        Parameters:
            prefix (str): The prefix string that identifies which environment variables should be considered for loading directory mappings into the `InputDirectorySpec`. Only variables that start with this prefix will be processed.

        Returns:
            None
        """
        # Renamed: directly call the underlying environment loader.
        self.spec.load_from_environment(prefix)

    def validate_paths(self: "InputSpecIFS") -> Dict[str, bool]:
        """
        This method validates the existence of the configured directories for each logical type (hourly, monthly, model-level, pressure-level, surface) as well as the `base_dir` if it is set. It returns a dictionary mapping each logical directory type to a boolean indicating whether the corresponding path exists on disk. The method uses the specific getter methods for each directory type to resolve their paths and checks for existence using `os.path.exists`, handling any exceptions that may arise during this process. This validation step allows users to quickly assess which parts of their archive layout are correctly configured and accessible before attempting to locate specific files. 

        Parameters:
            None

        Returns:
            Dict[str, bool]: A dictionary where the keys are logical directory types ('hourly', 'monthly', 'model', 'pressure', 'surface', 'base_dir') and the values are booleans indicating whether the corresponding paths exist on disk.
        """
        
        # Use explicit typing in the signature for clarity
        # (the function body remains unchanged)
        base_dir_exists = False
        if self.base_dir is not None:
            try:
                base_dir_exists = os.path.exists(self.base_dir)
            except Exception:
                base_dir_exists = False

        path_existence_map = {
            'hourly': bool(self.get_hourly_dir(require_exists=True)),
            'monthly': bool(self.get_monthly_dir(require_exists=True)),
            'model': bool(self.get_model_level_dir(require_exists=True)),
            'pressure': bool(self.get_pressure_level_dir(require_exists=True)),
            'surface': bool(self.get_surface_dir(require_exists=True)),
            'base_dir': base_dir_exists,
        }

        return path_existence_map


__all__ = ['InputSpecIFS']
