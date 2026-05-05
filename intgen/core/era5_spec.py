#!/usr/bin/env python3

"""
IntGen Core Module: ERA5 Input Specification and Archive Management

This module defines the `InputSpecERA5` class, which encapsulates the logic for managing input specifications and archive layouts for ERA5 data. It provides methods for building variable descriptors based on predefined templates, probing archive availability, and locating ERA5 files using a multi-strategy approach that includes direct existence checks, glob-based discovery, and optional integration with a `FileManager`. The class is designed to be flexible and robust, allowing for configuration of base directories and mappings while ensuring that filename templates are properly formatted for dynamic generation based on datetimes. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
# Load future annotations for improved type hinting
from __future__ import annotations

# Load standard libraries
import os
import re
import glob
import datetime
from typing import Optional, List, Dict, Union, Tuple

# Load necessary intgen core components and utilities
from intgen.core.file_manager import FileManager
from intgen.utils import add_trailing_slash, debug
from intgen.core.spec_input import InputDirectorySpec

class InputSpecERA5:
    """ Input specification and archive layout management for ERA5 data. """

    def __init__(self: "InputSpecERA5", 
                 base_dir: Optional[str] = None, 
                 mappings: Optional[dict] = None, 
                 file_manager: Optional["FileManager"] = None) -> None:
        """
        This constructor initializes an instance of the `InputSpecERA5` class, which manages input specifications and archive layouts for ERA5 data. It sets up the internal state of the instance by creating an `InputDirectorySpec` with optional mappings, configuring a base directory for file discovery, and optionally integrating a `FileManager` for fallback lookups. The constructor also defines default archive paths and filename templates for both isobaric and model-level variables, which are used in subsequent methods to build variable descriptors and locate files. Finally, it probes the configured archive paths to determine if model-level files are available, optimizing future discovery processes based on this information. 

        Parameters:
            base_dir (Optional[str]): An optional base directory path that serves as the root for file discovery; if not provided, discovery will rely solely on default archive paths.
            mappings (Optional[dict]): An optional dictionary of mappings to configure the `InputDirectorySpec`, allowing for flexible specification of directory structures and naming conventions.
            file_manager (Optional[FileManager]): An optional instance of `FileManager` that can be used for fallback lookups when direct existence checks and globbing do not yield results. 

        Returns:
            None
        """
        self.spec = InputDirectorySpec(mappings=mappings)
        self.base_dir = add_trailing_slash(base_dir) if base_dir else None
        self._file_manager = file_manager

        self.default_archive_paths = [
            '/Users/mrislam/Documents/pandac/data/era5/era5.oper.an.ml/',
            '/Users/mrislam/Documents/pandac/data/era5/era5.oper.an.pl/',
            '/Users/mrislam/Documents/pandac/data/era5/era5.oper.an.sfc/',
        ]

        self.default_intvar_templates = {
            'isobaric': [
                ('GEOPT', 'z', 'era5.oper.an.pl.129.128.z.regn320sc.{}.nc'),
                ('SPECHUMD', 'q', 'era5.oper.an.pl.133.128.q.regn320sc.{}.nc'),
                ('TT', 't', 'era5.oper.an.pl.130.128.t.regn320sc.{}.nc'),
                ('UU', 'u', 'era5.oper.an.pl.131.128.u.regn320sc.{}.nc'),
                ('VV', 'v', 'era5.oper.an.pl.132.128.v.regn320sc.{}.nc'),
            ],
            'modlevel': [
                ('SPECHUMD', 'q', 'era5.oper.an.ml.133.128.q.regn320sc.{}.nc'),
                ('TT', 't', 'era5.oper.an.ml.130.128.t.regn320sc.{}.nc'),
                ('UU', 'u', 'era5.oper.an.ml.131.128.u.regn320sc.{}.nc'),
                ('VV', 'v', 'era5.oper.an.ml.132.128.v.regn320sc.{}.nc'),
            ],
            'common': [
                # CRITICAL: Process PSFC FIRST so DiagPRES can compute PRESSURE early
                # and avoid buffering all 137 model levels before computing (saves 2-4 GB RAM)
                ('PSFC', 'sp', 'era5.oper.an.sfc.134.128.sp.regn320sc.{}.nc'),
                ('LANDSEA', 'lsm', 'era5.oper.an.sfc.172.128.lsm.regn320sc.{}.nc'),
                ('SST', 'sst', 'era5.oper.an.sfc.34.128.sst.regn320sc.{}.nc'),
                ('SKINTEMP', 'skt', 'era5.oper.an.sfc.235.128.skt.regn320sc.{}.nc'),
                ('SM000007', 'swvl1', 'era5.oper.an.sfc.40.128.swvl1.regn320sc.{}.nc'),
                ('SM007028', 'swvl2', 'era5.oper.an.sfc.41.128.swvl2.regn320sc.{}.nc'),
                ('SM028100', 'swvl3', 'era5.oper.an.sfc.42.128.swvl3.regn320sc.{}.nc'),
                ('SM100289', 'swvl4', 'era5.oper.an.sfc.43.128.swvl4.regn320sc.{}.nc'),
                ('ST000007', 'stl1', 'era5.oper.an.sfc.139.128.stl1.regn320sc.{}.nc'),
                ('ST007028', 'stl2', 'era5.oper.an.sfc.170.128.stl2.regn320sc.{}.nc'),
                ('ST028100', 'stl3', 'era5.oper.an.sfc.183.128.stl3.regn320sc.{}.nc'),
                ('ST100289', 'stl4', 'era5.oper.an.sfc.236.128.stl4.regn320sc.{}.nc'),
                ('SEAICE', 'ci', 'era5.oper.an.sfc.31.128.ci.regn320sc.{}.nc'),
                ('TT', 't2m', 'era5.oper.an.sfc.167.128.t2m.regn320sc.{}.nc'),
                ('DEWPT', 'd2m', 'era5.oper.an.sfc.168.128.d2m.regn320sc.{}.nc'),
                ('UU', 'u10', 'era5.oper.an.sfc.165.128.u10.regn320sc.{}.nc'),
                ('VV', 'v10', 'era5.oper.an.sfc.166.128.v10.regn320sc.{}.nc'),
                ('SNOW_DEN', 'rsn', 'era5.oper.an.sfc.33.128.rsn.regn320sc.{}.nc'),
                ('SNOW_EC', 'sd', 'era5.oper.an.sfc.141.128.sd.regn320sc.{}.nc'),
                ('PMSL', 'msl', 'era5.oper.an.sfc.151.128.msl.regn320sc.{}.nc'),
                ('SOILGEO', 'z', 'era5.oper.an.sfc.129.128.z.regn320sc.{}.nc'),
            ],
        }

        self._has_model_level = None
        self._probe_archive_availability()

    def _ensure_template_has_placeholder(self: "InputSpecERA5") -> None:
        """
        This method validates that all filename templates defined in `default_intvar_templates` contain the required '{}' placeholder for datetime substitution. It iterates through each group of templates and checks if the '{}' placeholder is present in each filename template. If any template is found to be missing the placeholder, it collects information about the offending templates and raises a `ValueError` with a message listing all templates that are missing the required placeholder. This validation step is crucial to ensure that the dynamic formatting of filenames based on datetimes can be performed correctly in subsequent methods, preventing runtime errors and ensuring that the expected filename patterns are maintained. 

        Parameters:
            None

        Returns:
            None 
        """
        missing_placeholder_templates = []

        for group_name, group_template_entries in self.default_intvar_templates.items():
            for var_name, era5_variable_name, filename_template in group_template_entries:
                if '{}' not in filename_template:
                    missing_placeholder_templates.append((group_name, var_name, filename_template))

        if missing_placeholder_templates:
            missing_error_messages = [f"{g}:{w}:{t}" for g, w, t in missing_placeholder_templates]
            raise ValueError('Templates missing "{}" placeholder: ' + ', '.join(missing_error_messages))

    def format_template(self: "InputSpecERA5", 
                        template: str, 
                        dt: datetime.datetime, 
                        use_hour: bool = False) -> str:
        """
        This method formats a given filename template by substituting the '{}' placeholder with a datetime token derived from the provided `dt` datetime object. The method uses the `strftime` function to format the datetime according to the specified pattern. If `use_hour` is True, the datetime token will include both the date and hour in the format 'YYYYMMDDTHH'; if `use_hour` is False, it will include only the date in the format 'YYYYMMDD'. The formatted filename string is then returned with the datetime token substituted in place of the '{}' placeholder. This method is essential for generating expected filenames based on templates and datetimes, enabling dynamic file discovery and processing based on temporal information. 

        Parameters:
            template (str): The filename template containing a '{}' placeholder for datetime substitution.
            dt (datetime.datetime): The datetime object used to generate the datetime token for substitution.
            use_hour (bool): If True, include the hour in the datetime token; if False, include only the date. 

        Returns:
            str: The formatted filename string with the datetime token substituted in place of '{}'. 
        """
        return template.format(dt.strftime('%Y%m%dT%H'))

    def _probe_archive_availability(self: "InputSpecERA5") -> None:
        """
        This method probes the configured archive paths to determine if model-level files are available, which optimizes future discovery processes by allowing the instance to skip checking for model-level files if they are not present in any of the archive paths. It iterates through a list of paths to check, which includes the `default_archive_paths` and additional paths derived from the `base_dir` if it is configured. For each path, it walks through the directory structure and checks for any files that match the pattern of model-level ERA5 files (i.e., files that end with '.nc' and contain '.ml.' in their name). If such a file is found, it sets the `_has_model_level` flag to True and returns immediately, indicating that model-level files are available. If no model-level files are found after checking all paths, the flag remains False, allowing other methods to optimize their behavior based on this information. 

        Parameters:
            None

        Returns:
            None
        """
        import os

        self._has_model_level = False
        paths_to_check = list(self.default_archive_paths)

        if self.base_dir:
            paths_to_check.append(os.path.join(self.base_dir, 'ml'))
            paths_to_check.append(os.path.join(self.base_dir, 'era5.oper.an.ml'))

        for p in paths_to_check:
            if not os.path.exists(p):
                continue
            try:
                for root, dirs, files in os.walk(p):
                    for fn in files:
                        if fn.endswith('.nc') and '.ml.' in fn:
                            self._has_model_level = True
                            return

                    depth = root[len(p):].count(os.sep)

                    if depth >= 2:
                        dirs[:] = []  
            except Exception:
                continue

    def build_intvar_descriptors(self: "InputSpecERA5", 
                                 isobaric: bool, 
                                 dt: datetime.datetime) -> List[Dict[str, str]]:
        """
        This method builds an ordered list of variable descriptor dictionaries based on the predefined templates in `default_intvar_templates` for either isobaric or model-level variables, depending on the `isobaric` flag. It first ensures that all templates contain the required '{}' placeholder for datetime substitution. It then selects the appropriate group of templates based on the `isobaric` parameter and iterates through the common templates as well as the selected group templates to construct variable descriptors. Each descriptor is a dictionary containing keys such as 'outVarName', 'ERA5name', 'ERA5file', 'template', and 'group', where 'ERA5file' is constructed by formatting the template with the provided datetime and organizing it into a subdirectory structure based on the date and hour. The method returns a list of these variable descriptor dictionaries, which can be used for subsequent processing and file discovery based on the expected filenames derived from the templates. 

        Parameters:
            isobaric (bool): A flag indicating whether to build descriptors for isobaric variables (True) or model-level variables (False).
            dt (datetime.datetime): The datetime object used to format the filename templates and generate the expected ERA5 file paths.

        Returns:
            List[Dict[str, str]]: An ordered list of variable descriptor dictionaries containing information about the output variable name, corresponding ERA5 variable name, expected ERA5 file path, original template, and group name. 
        """
        self._ensure_template_has_placeholder()
        selected_group_name = 'isobaric' if isobaric else 'modlevel'
        variable_descriptor_list: List[Dict[str, str]] = []

        date_hour_subdirectory = os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z')

        for group_template_entries, group_name in (
            (self.default_intvar_templates.get('common', []), 'common'),
            (self.default_intvar_templates.get(selected_group_name, []), selected_group_name),
        ):
            for var_name, era5_variable_name, filename_template in group_template_entries:
                formatted_filename = self.format_template(filename_template, dt)
                filename_basename = os.path.basename(formatted_filename)
                relative_file_path = os.path.join(date_hour_subdirectory, filename_basename)
                variable_descriptor_list.append({'outVarName': var_name, 'ERA5name': era5_variable_name, 'ERA5file': relative_file_path, 'template': filename_template, 'group': group_name})

        return variable_descriptor_list

    def _prefix_for_basename(self: "InputSpecERA5", 
                             base_filename: str) -> Optional[str]:
        """
        This method attempts to infer a filename prefix from a given `base_filename` by splitting the filename into parts and searching for a part that matches the pattern of containing two sets of digits separated by an underscore (e.g., 'YYYYMMDD_HH'). If such a part is found, the method constructs and returns a prefix by joining all parts of the filename up to and including the matched part. If no matching part is found, the method returns `None`, indicating that a prefix could not be inferred. This method is used in the glob-based discovery process to identify related files that share a common naming convention based on their prefixes, allowing for dynamic discovery of files that are likely to be related based on their temporal tokens. 

        Parameters:
            base_filename (str): The basename of a filename from which to infer a prefix (e.g., 'era5.oper.an.pl.129.128.z.regn320sc.20210101T00.nc'). 

        Returns:
            Optional[str]: A string representing the inferred filename prefix if a matching pattern is found, or `None` if no such pattern is identified in the `base_filename`. 
        """
        filename_parts = base_filename.split('.')

        for part_index, filename_part in enumerate(filename_parts):
            if re.fullmatch(r"[^_]*\d+_\d+_[^_]*", filename_part):
                return '.'.join(filename_parts[: part_index + 1])

        return None

    def _glob_for_candidates(self: "InputSpecERA5", 
                             candidate_paths: List[str]) -> List[str]:
        """
        This method performs glob-based discovery of related files based on a list of provided candidate file paths. For each candidate path, it extracts the directory and basename, infers a filename prefix using the `_prefix_for_basename` method, and constructs a glob search pattern that looks for files in the same directory that start with the inferred prefix and end with '.nc'. It then performs the glob search and collects any matching file paths that are not already in the original list of candidate paths. The method returns a list of these discovered file paths, which can be used as additional candidates for file discovery when direct existence checks do not yield results. This approach allows for dynamic discovery of related files that share common naming conventions based on their prefixes, which often include temporal tokens. 

        Parameters:
            candidate_paths (List[str]): A list of absolute file paths that serve as the initial candidates for glob-based discovery. These paths are used to infer prefixes for glob patterns, and any matches found that are not already in this list will be returned as additional candidates. 

        Returns:
            List[str]: A list of file paths discovered through glob-based search that share common prefixes with the provided candidate paths, excluding any paths that were already in the original list of candidates. 
        """
        glob_matches: List[str] = []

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
                if matched_path not in candidate_paths and matched_path not in glob_matches:
                    glob_matches.append(matched_path)

        return glob_matches

    def _parse_date_tokens(self: "InputSpecERA5", 
                           fn: str, 
                           month_start: Optional[datetime.datetime], 
                           month_end: Optional[datetime.datetime]) -> Tuple[Optional[datetime.datetime], Optional[datetime.datetime]]:
        """
        This method attempts to parse date tokens from a given filename string `fn` using regular expressions to identify patterns that match 'YYYYMMDD' or 'YYYYMMDDHH'. It extracts these tokens and tries to convert them into `datetime` objects. If two tokens are found, it treats the first as the start datetime and the second as the end datetime, applying appropriate formatting based on whether the token includes an hour component. If only one token is found, it treats it as both the start and end datetime, with the end datetime set to 23:00 if the token does not include an hour. If parsing fails at any point, it falls back to using the provided `month_start` and `month_end` datetimes if available; if not, it defaults to a start datetime of January 1, 1979 at 00:00 and an end datetime of January 1, 1979 at 23:00. The method returns a tuple containing the inferred start and end datetimes, which can be used for further processing or filtering based on temporal coverage. 

        Parameters:
            fn (str): The filename string from which to extract date tokens (e.g., 'era5.oper.an.pl.129.128.z.regn320sc.20210101T00.nc').
            month_start (Optional[datetime.datetime]): An optional fallback start datetime to use if parsing fails; if not provided, a default will be used.
            month_end (Optional[datetime.datetime]): An optional fallback end datetime to use if parsing fails; if not provided, a default will be used. 

        Returns:
            Tuple[Optional[datetime.datetime], Optional[datetime.datetime]]: A tuple containing the inferred start and end datetimes based on the parsed tokens, or fallback values if parsing fails. The start datetime represents the beginning of the temporal coverage inferred from the filename, while the end datetime represents the end of that coverage. 
        """
        start_dt = None
        end_dt = None

        date_tokens = re.findall(r"(\d{8}(?:\d{2})?)", fn)

        if len(date_tokens) >= 2:
            start_date_token = date_tokens[0]
            end_date_token = date_tokens[1]
            try:
                start_dt = datetime.datetime.strptime(start_date_token, '%Y%m%d%H') if len(start_date_token) == 10 else datetime.datetime.strptime(start_date_token, '%Y%m%d')
                if len(end_date_token) == 10:
                    end_dt = datetime.datetime.strptime(end_date_token, '%Y%m%d%H')
                else:
                    end_dt = datetime.datetime.strptime(end_date_token, '%Y%m%d')
                    end_dt = end_dt.replace(hour=23)
            except Exception:
                start_dt = None
                end_dt = None
        elif len(date_tokens) == 1:
            single_date_token = date_tokens[0]
            try:
                if len(single_date_token) == 10:
                    start_dt = datetime.datetime.strptime(single_date_token, '%Y%m%d%H')
                    end_dt = start_dt
                else:
                    start_dt = datetime.datetime.strptime(single_date_token, '%Y%m%d')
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

    def _build_base_candidates(self: "InputSpecERA5", 
                               era5file: str) -> List[str]:
        """
        This method builds an ordered list of candidate absolute file paths based on a provided relative `era5file` path by combining the configured `base_dir` and `default_archive_paths`. It first checks if a `base_dir` is configured and, if so, constructs candidate paths by joining the `base_dir` with the provided `era5file` path, as well as potential subdirectory structures based on the presence of 'sfc', 'pl', or 'ml' in the filename. It also includes the provided `era5file` path as an absolute path in the candidates. Then, it iterates through the `default_archive_paths` and constructs candidate paths by joining each archive path with the provided `era5file`, applying filters to include only relevant paths based on the type of file (e.g., model-level, isobaric, surface) inferred from the filename. The method returns a list of these candidate paths in an ordered manner, which can be used for subsequent existence checks or glob-based discovery without applying any existence validation at this stage. 

        Parameters:
            era5file (str): The relative ERA5 file path for which to build candidate absolute paths (e.g., 'YYYYMMDD/HHz/file.nc'). 

        Returns:
            List[str]: An ordered list of candidate absolute file paths constructed based on the `base_dir` and `default_archive_paths`, without checking for their existence. These candidates are generated based on the expected directory structures and naming conventions for ERA5 files. 
        """
        basename = os.path.basename(era5file)

        is_sfc = '.sfc.' in basename
        is_pl  = '.pl.'  in basename
        is_ml  = '.ml.'  in basename

        candidates: List[str] = []

        if self.base_dir:
            candidates.append(os.path.abspath(os.path.join(self.base_dir, era5file)))

            if is_sfc:
                candidates.append(os.path.abspath(os.path.join(self.base_dir, 'sfc', era5file)))

            if is_ml:
                candidates.append(os.path.abspath(os.path.join(self.base_dir, 'ml', era5file)))

            if is_pl:
                candidates.append(os.path.abspath(os.path.join(self.base_dir, 'pl', era5file)))

            candidates.append(os.path.abspath(era5file))

        for archive_path in self.default_archive_paths:
            if is_ml  and 'era5.oper.an.ml'  not in archive_path:
                continue

            if is_pl  and 'era5.oper.an.pl'  not in archive_path:
                continue

            if is_sfc and 'era5.oper.an.sfc' not in archive_path:
                continue

            if not getattr(self, '_has_model_level', True) and 'era5.oper.an.ml' in archive_path:
                continue

            candidates.append(os.path.abspath(os.path.join(archive_path, era5file)))

        return candidates

    def _filemanager_candidate(self: "InputSpecERA5", 
                               era5file: str) -> Optional[str]:
        """
        This method attempts to locate an ERA5 file using the `FileManager` by extracting relevant information from the provided `era5file` path, such as the data type, short name, and date tokens. It first checks if a `FileManager` instance is configured; if not, it returns `None`. If a `FileManager` is available, it uses utility methods to infer the data type and extract the short name from the `era5file`, as well as to find date tokens in the filename. If all necessary information is successfully extracted, it calls the `locate_downloaded` method of the `FileManager` with the appropriate parameters to attempt to locate the file. If the lookup is successful, it returns the absolute path to the ERA5 file as returned by the `FileManager`; if any step fails or if the lookup does not yield a result, it returns `None`. This method serves as a fallback mechanism for locating files when direct existence checks and globbing do not yield results, leveraging the capabilities of the `FileManager` for more robust file discovery. 

        Parameters:
            era5file (str): The relative ERA5 file path for which to attempt a lookup using the `FileManager` (e.g., 'YYYYMMDD/HHz/file.nc'). 

        Returns:
            Optional[str]: The absolute path to the ERA5 file as returned by the `FileManager` if the lookup is successful, or `None` if the lookup fails or if no `FileManager` is configured. 
        """
        if not self._file_manager:
            return None

        from intgen.core.file_manager import FileManager as _FM

        dtype  = _FM.infer_dtype(era5file)
        sname  = _FM.extract_param_short_name(era5file)
        dates  = re.findall(r'(\d{8})', era5file)

        if dtype and sname and dates:
            return self._file_manager.locate_downloaded('era5', dtype, sname, dates[0])

        return None

    def _filter_by_date_tokens(self: "InputSpecERA5",
                               candidates: List[str],
                               era5file: str,
                               suppress_debug: bool = True,) -> Optional[List[str]]:
        """
        This method filters a list of candidate file paths based on date tokens extracted from a provided `era5file` path. It uses regular expressions to find all occurrences of date tokens in the format 'YYYYMMDD' or 'YYYYMMDDHH' within the `era5file` string. If no date tokens are found, it returns `None`, indicating that filtering cannot be performed. If date tokens are found, it iterates through the list of candidate paths and retains only those that contain at least one of the extracted date tokens in their basename. The method then returns the filtered list of candidate paths that match the date tokens. If `suppress_debug` is False, it also emits a debug message indicating how many candidates matched the tokens and what those tokens were, providing insight into the filtering process. This method is used to prioritize candidate files that are likely to be relevant based on their temporal information as inferred from their filenames. 

        Parameters:
            candidates (List[str]): A list of candidate file paths to be filtered based on date tokens.
            era5file (str): The relative ERA5 file path from which to extract date tokens for filtering (e.g., 'YYYYMMDD/HHz/file.nc').
            suppress_debug (bool): If False, emit a debug message indicating the number of candidates that matched the tokens and what those tokens were; if True, suppress this debug output. 

        Returns:
            Optional[List[str]]: A list of candidate file paths that contain at least one of the extracted date tokens in their basename, or `None` if no date tokens were found in the `era5file`. 
        """
        date_tokens = re.findall(r'(\d{8}(?:\d{2})?)', era5file)

        if not date_tokens:
            return None

        filtered = [
            p for p in candidates
            if any(token in os.path.basename(p) for token in date_tokens)
        ]

        if not suppress_debug:
            debug('locate_era5_file: returning {} filtered candidates matching tokens {}',
                  len(filtered), date_tokens)

        return filtered

    def locate_era5_file(self: "InputSpecERA5", 
                         era5file: str, 
                         return_candidates: bool = False, 
                         group: Optional[str] = None, 
                         suppress_debug: bool = True) -> Optional[Union[str, List[str]]]:
        """
        This method attempts to locate an ERA5 file based on a provided relative `era5file` path using a multi-strategy approach that includes direct existence checks, glob-based discovery, and optional integration with a `FileManager`. It first builds a list of candidate absolute file paths based on the `base_dir` and `default_archive_paths` without checking for their existence. If `return_candidates` is True, it returns the list of candidate paths after optionally filtering them by date tokens extracted from the `era5file`. If `return_candidates` is False, it performs direct existence checks on the candidate paths in order, returning the first existing path it finds. If no candidates exist, it falls back to glob-based discovery to find related files based on inferred prefixes, and applies date token filtering to prioritize relevant files. If globbing does not yield results, it attempts to locate the file using the `FileManager` if one is configured. If all strategies fail to locate an existing file, it returns `None`. Throughout the process, if `suppress_debug` is False, it emits debug messages to provide insight into the candidate generation and filtering steps. 

        Parameters:
            era5file (str): The relative ERA5 file path to locate (e.g., 'YYYYMMDD/HHz/file.nc').
            return_candidates (bool): If True, return the list of candidate paths after optional filtering without checking for their existence; if False, perform existence checks and return the first existing path or `None`.
            group (Optional[str]): An optional group name that can be used for additional filtering or categorization of candidates; currently not utilized in the method but reserved for future use.
            suppress_debug (bool): If False, emit debug messages throughout the process to provide insight into candidate generation and filtering; if True, suppress these debug outputs.

        Returns:
            Optional[Union[str, List[str]]]: If `return_candidates` is False, returns the absolute path to the located ERA5 file if found, or `None` if no existing file is located. If `return_candidates` is True, returns a list of candidate paths that were generated and optionally filtered by date tokens, without checking for their existence. 
        """
        candidates = self._build_base_candidates(era5file)

        if not suppress_debug:
            debug("locate_era5_file: looking for template='{}' base_dir='{}' candidates count={}",
                  era5file, self.base_dir, len(candidates))

        if return_candidates:
            all_candidates = candidates + self._glob_for_candidates(list(candidates))
            fm_hit = self._filemanager_candidate(era5file)

            if fm_hit and fm_hit not in all_candidates:
                all_candidates.insert(0, fm_hit)

            filtered = self._filter_by_date_tokens(all_candidates, era5file, suppress_debug)

            if filtered is not None:
                return filtered

            if not suppress_debug:
                debug('locate_era5_file: returning candidates (no existence check) total={}',
                      len(all_candidates))

            return all_candidates

        # Direct existence check
        for candidate_path in candidates:
            if not suppress_debug:
                debug('  checking candidate: {}', candidate_path)
            if os.path.exists(candidate_path):
                if not suppress_debug:
                    debug('  found file: {}', candidate_path)
                return candidate_path

        # Glob fallback
        glob_candidates = self._glob_for_candidates(candidates)

        if glob_candidates:
            filtered = self._filter_by_date_tokens(glob_candidates, era5file, suppress_debug)

            if filtered is not None:
                if filtered:
                    if not suppress_debug:
                        debug('  glob fallback returning token-matched: {}', filtered[0])
                    return filtered[0]
                if not suppress_debug:
                    debug('  glob fallback matched {} files but none contain expected tokens; returning None',
                          len(glob_candidates))
                return None

            if not suppress_debug:
                debug('  glob fallback matched {} files; returning {}',
                      len(glob_candidates), glob_candidates[0])
            return glob_candidates[0]

        # FileManager fallback
        fm_hit = self._filemanager_candidate(era5file)

        if fm_hit:
            if not suppress_debug:
                debug('  FileManager fallback found: {}', fm_hit)
            return fm_hit

        if not suppress_debug:
            debug('  no candidate existed for template: {}', era5file)

        return None

    def get_hourly_dir(self: "InputSpecERA5", 
                       require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured hourly archive directory for ERA5 files, composing a default path when no explicit mapping exists. It first checks the `InputDirectorySpec` for a mapping under the key 'hourly'. If such a mapping exists, it is returned directly or validated for existence based on the `require_exists` flag. If no explicit mapping is found, the method constructs a candidate path by joining `base_dir` with 'hourly' and applies the same existence logic. If neither approach yields a valid directory, the method returns `None`, indicating that no hourly directory could be resolved. This allows for flexible configuration of archive layouts while providing sensible defaults based on common directory structures. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path without existence checks. 

        Returns:
            Optional[str]: The absolute path to the hourly directory if configured and valid, or `None` if no valid directory could be resolved. 
        """
        configured_directory_path = self.spec.get_directory('hourly')

        if configured_directory_path:
            if not require_exists:
                return configured_directory_path
            try:
                if os.path.exists(configured_directory_path):
                    return configured_directory_path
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

    def get_monthly_dir(self: "InputSpecERA5", 
                        require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured monthly archive directory for ERA5 files, composing a default path when no explicit mapping exists. Monthly files contain monthly averaged fields and are stored separately from hourly files in the ERA5 archive. The method first checks the `InputDirectorySpec` for a mapping under the key 'monthly'. If such a mapping exists, it is returned directly or validated for existence based on the `require_exists` flag. If no explicit mapping is found, the method constructs a candidate path by joining `base_dir` with 'monthly' and applies the same existence logic. If neither approach yields a valid directory, the method returns `None`, indicating that no monthly directory could be resolved. This allows for flexible configuration of archive layouts while providing sensible defaults based on common directory structures. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path without existence checks. 

        Returns:
            Optional[str]: The absolute path to the monthly directory if configured and valid, or `None` if no valid directory could be resolved. 
        """
        configured_directory_path = self.spec.get_directory('monthly')

        if configured_directory_path:
            if not require_exists:
                return configured_directory_path
            try:
                if os.path.exists(configured_directory_path):
                    return configured_directory_path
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

    def get_model_level_dir(self: "InputSpecERA5", 
                            require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured model-level archive directory for ERA5 files, composing a default path when no explicit mapping exists. Model-level files contain 3D fields on model levels and are stored separately from surface and pressure-level files in the ERA5 archive. The method first checks the `InputDirectorySpec` for a mapping under the key 'model'. If such a mapping exists, it is returned directly or validated for existence based on the `require_exists` flag. If no explicit mapping is found, the method constructs a candidate path by joining `base_dir` with 'model-level' and applies the same existence logic. If neither approach yields a valid directory, the method returns `None`, indicating that no model-level directory could be resolved. This allows for flexible configuration of archive layouts while providing sensible defaults based on common directory structures. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path without existence checks. 

        Returns:
            Optional[str]: The absolute path to the model-level directory if configured and valid, or `None` if no valid directory could be resolved. 
        """
        configured_directory_path = self.spec.get_directory('model')

        if configured_directory_path:
            if not require_exists:
                return configured_directory_path
            try:
                if os.path.exists(configured_directory_path):
                    return configured_directory_path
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

    def get_pressure_level_dir(self: "InputSpecERA5", 
                              require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured pressure-level archive directory for ERA5 files, composing a default path when no explicit mapping exists. Pressure-level files contain 3D fields on isobaric levels and are stored separately from surface and model-level files in the ERA5 archive. The method first checks the `InputDirectorySpec` for a mapping under the key 'pressure'. If such a mapping exists, it is returned directly or validated for existence based on the `require_exists` flag. If no explicit mapping is found, the method constructs a candidate path by joining `base_dir` with 'pressure-level' and applies the same existence logic. If neither approach yields a valid directory, the method returns `None`, indicating that no pressure-level directory could be resolved. This allows for flexible configuration of archive layouts while providing sensible defaults based on common directory structures. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path without existence checks. 

        Returns:
            Optional[str]: The absolute path to the pressure-level directory if configured and valid, or `None` if no valid directory could be resolved. 
        """
        configured_directory_path = self.spec.get_directory('pressure')

        if configured_directory_path:
            if not require_exists:
                return configured_directory_path
            try:
                if os.path.exists(configured_directory_path):
                    return configured_directory_path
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

    def get_surface_dir(self: "InputSpecERA5", 
                        require_exists: bool = False) -> Optional[str]:
        """
        This method returns the configured surface archive directory for ERA5 files, composing a default path when no explicit mapping exists. Surface files contain 2D fields at the surface and are stored separately from pressure-level and model-level files in the ERA5 archive. The method first checks the `InputDirectorySpec` for a mapping under the key 'surface'. If such a mapping exists, it is returned directly or validated for existence based on the `require_exists` flag. If no explicit mapping is found, the method constructs a candidate path by joining `base_dir` with 'surface' and applies the same existence logic. If neither approach yields a valid directory, the method returns `None`, indicating that no surface directory could be resolved. This allows for flexible configuration of archive layouts while providing sensible defaults based on common directory structures. 

        Parameters:
            require_exists (bool): If True, verify that the returned directory exists on disk before returning it; if False, return the resolved path without existence checks.

        Returns:
            Optional[str]: The absolute path to the surface directory if configured and valid, or `None` if no valid directory could be resolved. 
        """
        configured_directory_path = self.spec.get_directory('surface')

        if configured_directory_path:
            if not require_exists:
                return configured_directory_path
            try:
                if os.path.exists(configured_directory_path):
                    return configured_directory_path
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

    def _resolve_groups(self: "InputSpecERA5", 
                        groups: Optional[List[str]], 
                        verbose: bool) -> List[str]:
        """
        This method resolves a list of group names to process based on the provided `groups` parameter and the availability of certain data types in the archive. If `groups` is `None`, it defaults to using all available groups, which include 'isobaric', 'modlevel', and 'common'. However, if the 'modlevel' group is requested but model-level files are not available in the archive (as indicated by the `_has_model_level` attribute), it will be skipped. The method validates that any specified group names are recognized and emits informational messages if certain groups are skipped due to unavailability. The resulting list of validated group names is returned in an ordered manner, which can then be used for further processing of variables within those groups. 

        Parameters:
            groups (Optional[List[str]]): An optional list of group names to process (e.g., ['isobaric', 'modlevel']); if `None`, all available groups will be processed by default.
            verbose (bool): If True, emit informational messages about any groups that are skipped due to unavailability; if False, suppress these messages.

        Returns:
            List[str]: A list of validated group names to process, filtered based on availability and the provided `groups` parameter. This list will include only recognized group names and will exclude any groups that are not available in the archive. 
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
                    print("[InputSpecERA5] skipping 'modlevel' group: archives not available")
                continue
            groups_to_use.append(candidate_group)
        return groups_to_use

    def _format_template_for_dt(self: "InputSpecERA5", 
                                filename_template: str, 
                                group_name: str, 
                                dt: datetime.datetime) -> str:
        """
        This method formats a filename template string by substituting date tokens based on the provided `group_name` and reference datetime `dt`. The method checks the number of `{}` placeholders in the `filename_template` to determine if date token substitution is needed. If there are fewer than 2 placeholders, it simply formats the template with the reference datetime. If there are 2 or more placeholders, it applies group-specific logic to derive appropriate start and end date tokens based on the reference datetime. For the 'isobaric' group, it derives start and end tokens for the same day at 00:00 and 23:00 hours. For the 'common' group, it derives tokens for the start of the month and the end of the month. For the 'modlevel' group, it derives tokens for a 6-hour window starting from the reference datetime. If the `group_name` does not match any of these cases, it defaults to formatting the template with the reference datetime. The resulting formatted filename with substituted date tokens is returned as a string. 

        Parameters:
            filename_template (str): The filename template string that may contain `{}` placeholders for date tokens (e.g., 'era5.oper.an.pl.129.128.z.regn320sc.{}.nc').
            group_name (str): The name of the group (e.g., 'isobaric', 'modlevel', 'common') that determines the logic for deriving date tokens.
            dt (datetime.datetime): The reference datetime used for deriving date tokens to substitute into the template.

        Returns:
            str: The formatted filename with date tokens substituted based on the group-specific logic and the reference datetime. This filename is ready to be used for locating files in the archive. 
        """
        if filename_template.count('{}') < 2:
            return self.format_template(filename_template, dt)

        if group_name == 'isobaric':
            start_token = dt.strftime('%Y%m%d') + '00'
            end_token   = dt.strftime('%Y%m%d') + '23'
        elif group_name == 'common':
            month_start = dt.replace(day=1)
            next_month  = (month_start + datetime.timedelta(days=32)).replace(day=1)
            month_end   = next_month - datetime.timedelta(days=1)
            start_token = month_start.strftime('%Y%m%d') + '00'
            end_token   = month_end.strftime('%Y%m%d')   + '23'
        elif group_name == 'modlevel':
            start_token = dt.strftime('%Y%m%d%H')
            end_token   = (dt + datetime.timedelta(hours=5)).strftime('%Y%m%d%H')
        else:
            return self.format_template(filename_template, dt)

        return filename_template.format(start_token, end_token)

    def _build_relative_era5_path(self: "InputSpecERA5", 
                                  group_name: str, 
                                  formatted_filename: str, 
                                  dt: datetime.datetime) -> str:
        """
        This method builds a relative ERA5 file path based on the provided `group_name`, `formatted_filename`, and reference datetime `dt`. The method constructs the path in the format 'YYYYMMDD/HHz/filename', where 'YYYYMMDD' is derived from the reference datetime, 'HH' is the hour component of the datetime followed by 'z', and 'filename' is the basename of the provided `formatted_filename`. The `group_name` parameter is currently not used in the path construction logic but is included for potential future use where group-specific path structures may be needed. The resulting relative path is returned as a string, which can then be used for locating files in the archive. 

        Parameters:
            group_name (str): The name of the group (e.g., 'isobaric', 'modlevel', 'common') that may influence the path structure in future implementations; currently not used in the path construction logic.
            formatted_filename (str): The formatted filename for which to build the relative path; the basename of this filename will be used in the final path.
            dt (datetime.datetime): The reference datetime used to derive the date components for the path.

        Returns:
            str: The constructed relative ERA5 file path in the format 'YYYYMMDD/HHz/filename', where 'YYYYMMDD' and 'HH' are derived from the reference datetime, and 'filename' is the basename of the provided `formatted_filename`. 
        """
        basename = os.path.basename(formatted_filename)
        return os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z', basename)

    def _expand_group_descriptors(self: "InputSpecERA5", 
                                  group_name: str, 
                                  dt: datetime.datetime) -> List[Dict[str, object]]:
        """
        This method expands variable descriptors for a given `group_name` and reference datetime `dt` by iterating through the default variable templates defined for that group. For each variable template, it formats the filename using `_format_template_for_dt`, builds the relative ERA5 file path using `_build_relative_era5_path`, and attempts to locate the file using `locate_era5_file`. It compiles a list of descriptor dictionaries for each variable, containing information such as the output variable name, ERA5 variable name, ERA5 file path, template used, group name, availability status (whether the file was found), and the resolved path to the file if available. This list of descriptors provides a structured overview of the variables in the group along with their corresponding file paths and availability, which can be used for further processing or reporting. 

        Parameters:
            group_name (str): The name of the group for which to expand variable descriptors (e.g., 'isobaric', 'modlevel', 'common').
            dt (datetime.datetime): The reference datetime used for formatting filenames and building paths for the variables in the group. 

        Returns:
            List[Dict[str, object]]: A list of dictionaries, each representing a variable descriptor for the group, containing keys such as 'outVarName', 'ERA5name', 'ERA5file', 'template', 'group', 'available', and 'path'. This list provides detailed information about each variable in the group, including its availability and the path to its corresponding ERA5 file if found. 
        """
        descriptors: List[Dict[str, object]] = []
        for var_name, era5_variable_name, filename_template in self.default_intvar_templates.get(group_name, []):
            formatted_filename = self._format_template_for_dt(filename_template, group_name, dt)
            relative_file_path = self._build_relative_era5_path(group_name, formatted_filename, dt)
            resolved_path      = self.locate_era5_file(relative_file_path, suppress_debug=True)
            descriptors.append({
                'outVarName': var_name,
                'ERA5name':   era5_variable_name,
                'ERA5file':   relative_file_path,
                'template':   filename_template,
                'group':      group_name,
                'available':  bool(resolved_path),
                'path':       resolved_path,
            })
        return descriptors

    def _print_group_availability_summary(self: "InputSpecERA5",
                                          dt: datetime.datetime,
                                          availability_by_group: Dict[str, List[Dict[str, object]]],
                                          groups_to_use: List[str],) -> None:
        """
        This method prints a summary of variable availability for each group to stdout based on the provided `availability_by_group` mapping and the list of `groups_to_use`. For each group, it counts how many variables are available (i.e., have a corresponding ERA5 file found) and how many total variables are defined for that group. It then prints a summary line for each group indicating the number of available variables out of the total. Additionally, for each group, it prints a sample variable descriptor showing the ERA5 file and its resolved path if available, or indicates that the file was not found. This provides a clear overview of which variables are available for processing for each reference datetime and group, along with examples of the files that were located. 

        Parameters:
            dt (datetime.datetime): The reference datetime for which the availability summary is being printed.
            availability_by_group (Dict[str, List[Dict[str, object]]]): A mapping from group names to lists of variable descriptor dictionaries that include availability information for each variable in the group.
            groups_to_use (List[str]): The list of group names for which to print the availability summary; this should be a subset of the keys in `availability_by_group`.

        Returns:
            None
        """
        available_count = {g: sum(1 for d in availability_by_group[g] if d.get('available')) for g in groups_to_use}
        total_count     = {g: len(availability_by_group[g]) for g in groups_to_use}

        print(f"[InputSpecERA5] {dt.isoformat()} availability:")

        for grp in groups_to_use:
            print(f"  - {grp}: {available_count[grp]} available / {total_count[grp]} total")

        for grp in groups_to_use:
            descriptors = availability_by_group[grp]
            found = [d for d in descriptors if d.get('available')]
            if found:
                print(f"    sample {grp}: {found[0]['ERA5file']} -> {found[0]['path']}")
            elif descriptors:
                print(f"    sample {grp}: {descriptors[0]['ERA5file']} -> (not found)")

    def build_time_variable_dictionary(self: "InputSpecERA5",
                                       datetimes: List[datetime.datetime],
                                       verbose: bool = False,
                                       groups: Optional[List[str]] = None,) -> Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]:
        """
        This method builds a nested dictionary that maps each reference datetime to a mapping of group names to lists of variable descriptor dictionaries, which include availability information for each variable. It first ensures that the filename template contains the necessary placeholders for date token substitution. It then resolves the list of groups to use based on the provided `groups` parameter and the availability of certain data types in the archive. For each reference datetime, it expands the variable descriptors for each group using `_expand_group_descriptors`, which formats filenames, builds relative paths, and attempts to locate corresponding ERA5 files. The resulting availability information is compiled into a nested dictionary structure. If `verbose` is True, it also prints a summary of availability for each datetime and group to stdout, providing insight into which variables are available for processing. This method is useful for pre-assessing the availability of required variables for a set of reference datetimes before attempting to perform any data processing or analysis. 

        Parameters:
            datetimes (List[datetime.datetime]): A list of reference datetimes for which to build the variable availability dictionary.
            verbose (bool): If True, print a summary of variable availability for each datetime and group to stdout; if False, suppress these summary outputs.
            groups (Optional[List[str]]): An optional list of group names to include in the availability dictionary; if `None`, all available groups will be included by default.

        Returns:
            Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]]: A nested dictionary mapping each reference datetime to a mapping of group names to lists of variable descriptor dictionaries, which include availability information for each variable in the group. The structure is as follows:
            {
                datetime1: {
                    group1: [descriptor_dict1, descriptor_dict2, ...],
                    group2: [descriptor_dict3, descriptor_dict4, ...],
                    ...
                },
                datetime2: {
                    group1: [descriptor_dict5, descriptor_dict6, ...],
                    group2: [descriptor_dict7, descriptor_dict8, ...],
                    ...
                },
                ...            }
        where each `descriptor_dict` contains keys such as 'outVarName', 'ERA5name', 'ERA5file', 'template', 'group', 'available', and 'path'.
        """
        self._ensure_template_has_placeholder()
        groups_to_use = self._resolve_groups(groups, verbose)

        availability_by_datetime: Dict[datetime.datetime, Dict[str, List[Dict[str, object]]]] = {}

        for dt in datetimes:
            availability_by_group = {
                group_name: self._expand_group_descriptors(group_name, dt)
                for group_name in groups_to_use
            }

            availability_by_datetime[dt] = availability_by_group

            if verbose:
                self._print_group_availability_summary(dt, availability_by_group, groups_to_use)

        return availability_by_datetime

    def load_from_environment(self: "InputSpecERA5", 
                              prefix: str = 'INTGEN_ERA5_') -> None:
        """
        This method loads directory mappings from environment variables that start with the specified `prefix` and updates the internal state of `self.spec` accordingly. It delegates the actual loading logic to the `load_from_environment` method of the `InputDirectorySpec` instance (`self.spec`), which is responsible for parsing environment variables, extracting relevant directory mappings, and updating its internal configuration. The `prefix` parameter allows for flexibility in naming environment variables, enabling users to define their own conventions while still adhering to a recognizable pattern for ERA5-related configurations. This method does not return a value but instead modifies the internal state of the `InputSpecERA5` instance to reflect any directory mappings found in the environment. 

        Parameters:
            prefix (str): The prefix to filter environment variables for loading directory mappings; only environment variables that start with this prefix will be considered for loading. The default value is 'INTGEN_ERA5_', which allows for clear identification of relevant environment variables for ERA5 configurations. 

        Returns:
            None
        """
        self.spec.load_from_environment(prefix)

    def validate_paths(self: "InputSpecERA5") -> Dict[str, bool]:
        """
        This method validates the existence of key directories related to the ERA5 archive based on the current configuration of the `InputSpecERA5` instance. It checks for the existence of directories for 'hourly', 'monthly', 'model', 'pressure', and 'surface' data by invoking the corresponding getter methods with `require_exists=True`. Additionally, it checks for the existence of the `base_dir` if it is configured. The results of these existence checks are compiled into a dictionary that maps each directory type to a boolean value indicating whether the corresponding path exists on disk. This method provides a comprehensive overview of which key directories are available based on the current configuration, allowing users to identify any missing paths that may be necessary for processing ERA5 data. 

        Parameters:
            None

        Returns:
            Dict[str, bool]: A dictionary mapping directory types ('hourly', 'monthly', 'model', 'pressure', 'surface', 'base_dir') to boolean values indicating whether the corresponding paths exist on disk. For example:
            {
                'hourly': True,
                'monthly': False,
                'model': True,
                'pressure': True,
                'surface': False,
                'base_dir': True
            }
        This output allows users to quickly assess the availability of key directories needed for processing ERA5 data based on the current configuration of the `InputSpecERA5` instance.
        """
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


__all__ = ['InputSpecERA5']
