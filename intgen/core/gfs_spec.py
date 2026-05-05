#!/usr/bin/env python3

"""
IntGen Core Module: GFS Input Specification and Archive Management

This module defines the :class:`InputSpecGFS` class which encapsulates the logic for specifying which GFS variables to extract, how to format the expected filenames, and how to manage the file layout. The class provides methods to build variable descriptors, format filename templates with timestamps, and locate GFS files on the filesystem based on a relative path and an optional logical group hint. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import re
import datetime
from typing import Optional, List, Dict, Any


class InputSpecGFS:
    """ Encapsulates GFS input variable specifications, filename formatting, and file location logic. """

    _FILENAME_TEMPLATE = 'gfs.0p25.{}.f000.grib2'

    def __init__(self: "InputSpecGFS", 
                 base_dir: Optional[str] = None, 
                 file_manager: Any = None) -> None:
        """ 
        This constructor initializes the GFS input specification with optional parameters for base directory and file manager. It also defines the standard pressure levels and the default variable templates for both isobaric and common groups. The `base_dir` is used as a root for locating files, while the `file_manager` can provide additional path resolution capabilities if available. 

        Parameters:
            base_dir (str or None): Optional base directory for GFS input files; if None, file location will rely on the `file_manager` or relative paths.
            file_manager (Any): Optional file manager object that may provide methods for constructing paths to GFS files based on a managed directory structure.

        Returns:
            None
        """
        self.base_dir = os.path.expanduser(base_dir) if base_dir else None
        self._file_manager = file_manager

        self.pressure_levels = [
            1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100,
            150, 200, 250, 300, 350, 400, 450, 500, 550, 600,
            650, 700, 750, 800, 850, 900, 925, 950, 975, 1000,
        ]

        _filename_template = self._FILENAME_TEMPLATE

        self.default_intvar_templates: Dict[str, List[tuple]] = {
            'isobaric': [
                ('TT',      't:isobaricInhPa',   _filename_template),
                ('GHT',     'gh:isobaricInhPa',   _filename_template),
                ('SPECHUMD','q:isobaricInhPa',    _filename_template),
                ('UU',      'u:isobaricInhPa',    _filename_template),
                ('VV',      'v:isobaricInhPa',    _filename_template),
                ('RH',      'r:isobaricInhPa',    _filename_template),
            ],
            'common': [
                ('PSFC',     'sp:surface',                            _filename_template),
                ('PMSL',     'prmsl:meanSea',                        _filename_template),
                ('SOILHGT',  'orog:surface',                         _filename_template),
                ('SKINTEMP', 't:surface',                            _filename_template),
                ('LANDSEA',  'lsm:surface',                          _filename_template),
                ('SEAICE',   'ci:surface',                           _filename_template),
                ('SNOW',     'sdwe:surface',                         _filename_template),
                ('SNOWH',    'sde:surface',                          _filename_template),
                ('TT',       '2t:heightAboveGround',                 _filename_template),
                ('DEWPT',    '2d:heightAboveGround',                 _filename_template),
                ('RH',       '2r:heightAboveGround',                 _filename_template),
                ('UU',       '10u:heightAboveGround',                _filename_template),
                ('VV',       '10v:heightAboveGround',                _filename_template),
                ('SM000010', 'soilw:depthBelowLandLayer:0.0-0.1',   _filename_template),
                ('SM010040', 'soilw:depthBelowLandLayer:0.1-0.4',   _filename_template),
                ('SM040100', 'soilw:depthBelowLandLayer:0.4-1.0',   _filename_template),
                ('SM100200', 'soilw:depthBelowLandLayer:1.0-2.0',   _filename_template),
                ('ST000010', 'st:depthBelowLandLayer:0.0-0.1',      _filename_template),
                ('ST010040', 'st:depthBelowLandLayer:0.1-0.4',      _filename_template),
                ('ST040100', 'st:depthBelowLandLayer:0.4-1.0',      _filename_template),
                ('ST100200', 'st:depthBelowLandLayer:1.0-2.0',      _filename_template),
            ],
        }

    def format_template(self: "InputSpecGFS", 
                        template: str, 
                        dt: datetime.datetime, 
                        use_hour: bool = True) -> str:
        """
        This method formats a given filename template by filling in the timestamp based on the provided reference datetime `dt`. The template is expected to contain a single `{}` placeholder where the formatted timestamp will be inserted. The timestamp is formatted as `YYYYMMDDHH` using the `strftime` method of the datetime object. The `use_hour` parameter is included for backwards compatibility but is currently ignored since GFS filenames always include the hour component. 

        Parameters:
            template (str): A filename template string containing a single `{}` placeholder for the timestamp.
            dt (datetime.datetime): The reference datetime used to fill in the timestamp in the template.
            use_hour (bool): Ignored parameter for backwards compatibility; GFS filenames always include the hour. 

        Returns:
            str: The formatted filename with the timestamp filled in, e.g., `gfs.0p25.2023111500.f000.grib2`.
        """
        return template.format(dt.strftime('%Y%m%d%H'))

    def build_intvar_descriptors(self: "InputSpecGFS", 
                                 isobaric: bool = True, 
                                 dt: Optional[datetime.datetime] = None) -> List[Dict[str, Any]]:
        """
        This method builds a list of variable descriptor dictionaries based on the default variable templates defined for the 'isobaric' and 'common' groups. The `isobaric` parameter determines whether to include variables from the 'isobaric' group in addition to the 'common' group. If a reference datetime `dt` is provided, the method also formats the expected GFS filename for each variable using the corresponding template and includes it in the descriptor under the key `GFSfile`. The resulting list of descriptors can be used to manage variable extraction and file handling logic in downstream processing. 

        Parameters:
            isobaric (bool): If True, include variables from the 'isobaric' group; otherwise include only 'common' variables.
            dt (datetime.datetime or None): Optional reference datetime to resolve expected GFS filenames; if None, the `GFSfile` key will not be included in the descriptors.

        Returns:
            List[Dict[str, Any]]: A list of variable descriptor dictionaries, each containing keys such as `outVarName`, `ERA5name`, `IFSname`, `template`, `group`, and optionally `GFSfile` when `dt` is provided. 
        """
        variable_descriptor_list: List[Dict[str, Any]] = []
        selected_group_names = ['isobaric', 'common'] if isobaric else ['common']

        for group_name in selected_group_names:
            for wps_name, filter_key, filename_template in self.default_intvar_templates.get(group_name, []):
                descriptor: Dict[str, Any] = {
                    'outVarName': wps_name,
                    'ERA5name': filter_key,
                    'IFSname': filter_key,
                    'template': filename_template,
                    'group': group_name,
                }
                if dt is not None:
                    descriptor['GFSfile'] = self.format_template(filename_template, dt)
                variable_descriptor_list.append(descriptor)
        return variable_descriptor_list

    def locate_gfs_file(self: "InputSpecGFS", 
                        relative: str, 
                        return_candidates: bool = False, 
                        group: Optional[str] = None) -> Optional[str] | List[str]:
        """
        This method attempts to locate a GFS file on the filesystem based on a given relative filename and an optional logical group hint. It constructs a list of candidate absolute paths to check for the file's existence, considering various directory structures such as those managed by a `file_manager` (with YYYYMMDD subdirectories) and flat input directories under a specified `base_dir`. The method returns the first existing file path if found, or `None` if no file is found. If `return_candidates` is True, it returns the full list of candidate paths without checking for their existence. 

        Parameters:
            relative (str): The relative filename to locate, e.g., `gfs.0p25.2023111500.f000.grib2`.
            return_candidates (bool): If True, return the list of candidate paths without checking for existence; if False, return the first existing path or None.
            group (str or None): Optional logical group hint (e.g., 'isobaric', 'common') that may influence the candidate paths considered; currently not used in path construction but included for potential future use. 

        Returns:
            str or None or List[str]: If `return_candidates` is False, returns the first existing file path as a string or `None` if no file is found. If `return_candidates` is True, returns a list of candidate paths as strings without checking for their existence. 
        """
        candidates: List[str] = []

        basename = os.path.basename(relative)

        # Extract YYYYMMDD and HH from the filename pattern gfs.0p25.YYYYMMDDHH.f000.grib2
        filename_match = re.search(r'gfs\.0p25[b]?\.(\d{8})(\d{2})\.f\d+\.grib2', basename)
        yyyymmdd = filename_match.group(1) if filename_match else None
        hh = filename_match.group(2) if filename_match else None

        effective_base = self.base_dir

        if effective_base is None and self._file_manager is not None:
            effective_base = getattr(self._file_manager, 'base_dir', None)

        if self._file_manager is not None:
            # Primary layout: input/gfs/YYYYMMDD/{HH}z/ (download script output)
            gfs_input_directory = self._file_manager.source_dir('gfs')
            if yyyymmdd:
                date_dir = os.path.join(gfs_input_directory, yyyymmdd)
                if hh:
                    candidates.append(os.path.join(date_dir, f'{hh}z', basename))
                candidates.append(os.path.join(date_dir, basename))
            candidates.append(os.path.join(gfs_input_directory, basename))

            # Backward-compat: input/gfs/{pl,sfc}/YYYYMMDD/{HH}z/ (old layout)
            if yyyymmdd:
                for gfs_data_type in ('pl', 'sfc'):
                    type_directory = self._file_manager.type_dir('gfs', gfs_data_type)
                    date_subdirectory = os.path.join(type_directory, yyyymmdd)
                    if hh:
                        candidates.append(os.path.join(date_subdirectory, f'{hh}z', basename))
                    candidates.append(os.path.join(date_subdirectory, basename))
        elif effective_base:
            # No file_manager: treat effective_base as root and derive input/gfs/ from it
            gfs_input_directory = os.path.join(effective_base, 'input', 'gfs')
            if yyyymmdd:
                date_dir = os.path.join(gfs_input_directory, yyyymmdd)
                if hh:
                    candidates.append(os.path.join(date_dir, f'{hh}z', basename))
                candidates.append(os.path.join(date_dir, basename))
            candidates.append(os.path.join(gfs_input_directory, basename))

        if effective_base:
            candidates.append(os.path.join(effective_base, relative))

        if return_candidates:
            return candidates

        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate

        return None

    def build_time_variable_dictionary(self: "InputSpecGFS",
                                       datetimes: List[datetime.datetime],
                                       verbose: bool = False,
                                       groups: Optional[List[str]] = None,) -> Dict[datetime.datetime, Dict[str, List[Dict[str, Any]]]]:
        """
        This method builds a nested dictionary mapping reference datetimes to variable availability information for specified groups of variables. For each datetime, it checks the availability of each variable defined in the default templates for the specified groups by formatting the expected filename and attempting to locate the corresponding GFS file on the filesystem. The resulting dictionary structure allows users to easily query which variables are available for each datetime and group, along with their associated metadata such as the template used and the resolved file path if available. 

        Parameters:
            datetimes (List[datetime.datetime]): A list of reference datetimes for which to check variable availability.
            verbose (bool): If True, print detailed information about the availability checks; if False, operate silently.
            groups (List[str] or None): Optional list of group names to include in the availability check; if None, defaults to ['isobaric', 'common']. 

        Returns:
            Dict[datetime.datetime, Dict[str, List[Dict[str, Any]]]]: A nested dictionary where the keys are reference datetimes and the values are dictionaries mapping group names to lists of variable availability entries. Each variable availability entry is a dictionary containing keys such as `outVarName`, `template`, `available`, and `path`.
        """
        if groups is None:
            groups = ['isobaric', 'common']

        availability_by_datetime: Dict[datetime.datetime, Dict[str, List[Dict[str, Any]]]] = {}

        for dt in datetimes:
            availability_by_group: Dict[str, List[Dict[str, Any]]] = {}
            for group_name in groups:
                variable_availability_entries: List[Dict[str, Any]] = []
                for wps_name, filter_key, filename_template in self.default_intvar_templates.get(group_name, []):
                    formatted_filename = self.format_template(filename_template, dt)
                    resolved_file_path = self.locate_gfs_file(formatted_filename, group=group_name)
                    variable_availability_entries.append({
                        'outVarName': wps_name,
                        'template': filename_template,
                        'available': resolved_file_path is not None,
                        'path': resolved_file_path or '',
                    })
                availability_by_group[group_name] = variable_availability_entries
            availability_by_datetime[dt] = availability_by_group
        return availability_by_datetime
