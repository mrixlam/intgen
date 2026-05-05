#!/usr/bin/env python3

"""
IntGen Core Module: Canonical File Manager for Downloaded Data Management and Intermediate Output Organization

This module defines the `FileManager` class, which serves as a centralized utility for managing file paths and directory structures related to downloaded input data and intermediate outputs in the IntGen project. The `FileManager` provides methods for constructing standardized paths for different data sources (e.g., ERA5, IFS, GFS) and data types (e.g., model-level, pressure-level, surface), as well as methods for ensuring the existence of necessary directories and locating specific downloaded files based on inferred short parameter names. This class is designed to promote consistency in file management across various components of the IntGen workflow, facilitating organized storage and retrieval of data files while abstracting away filesystem details from other parts of the codebase. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import re
from typing import Optional, List, Dict


class FileManager:
    """ Canonical file-location manager for download, validation & processing. """

    DEFAULT_BASE = '~/intgenData'

    _LAYOUT: Dict[str, List[str]] = {
        'era5': ['ml', 'pl', 'sfc'],
        'ifs':  ['ml', 'pl', 'sfc'],
        'gfs':  ['pl', 'sfc'],
    }

    def __init__(self: "FileManager", 
                 base_dir: Optional[str] = None) -> None:
        """ 
        This method initializes a `FileManager` instance with an optional `base_dir` parameter that specifies the root directory for file management. If `base_dir` is not provided, it defaults to a predefined path (`~/intgenData`). The method expands the user home directory symbol (`~`) in the provided `base_dir` using `os.path.expanduser` to ensure that the resulting path is absolute and correctly resolved on the filesystem. The initialized `base_dir` is stored as an instance attribute for use by other methods in the class when constructing paths for input data and output files. This method does not perform any file system operations such as creating directories; it simply sets up the internal state of the `FileManager` instance based on the provided or default base directory. 

        Parameters:
            base_dir (str or None): An optional string specifying the base directory for file management. If `None`, it defaults to `~/intgenData`. The provided path can include the user home directory symbol (`~`), which will be expanded to the absolute path of the user's home directory. 

        Returns:
            None
        """
        self.base_dir: str = os.path.expanduser(base_dir or self.DEFAULT_BASE)

    def source_dir(self: "FileManager", 
                   source: str) -> str:
        """
        This method constructs the absolute path to the input directory for a specific data source under the base directory. It takes a `source` name (e.g., 'era5', 'ifs', 'gfs') as an argument and appends it to the base directory path along with the 'input' subdirectory, following the convention `{base_dir}/input/{source}`. The method does not check for the existence of the directory or create it; it simply provides the expected location based on the established layout. This method is commonly used by other methods that need to construct paths for specific sources under the input directory. 

        Parameters:
            source (str): The name of the data source (e.g., 'era5', 'ifs', 'gfs') for which to construct the source directory path. 

        Returns:
            str: The absolute path to the input directory for the specified source, following the convention `{base_dir}/input/{source}`. 
        """
        return os.path.join(self.base_dir, 'input', source)

    def type_dir(self: "FileManager", 
                 source: str, 
                 dtype: str) -> str:
        """
        This method constructs the absolute path to the directory for a specific data type under a given source in the input directory. It takes a `source` name (e.g., 'era5', 'ifs', 'gfs') and a `dtype` identifier (e.g., 'ml', 'pl', 'sfc') as arguments and appends both to the base directory path along with the 'input' subdirectory, following the convention `{base_dir}/input/{source}/{dtype}`. The method does not check for the existence of the directory or create it; it simply provides the expected location based on the established layout. This method is typically used by other methods that need to construct paths for specific data types under a given source in the input directory. 

        Parameters:
            source (str): The name of the data source (e.g., 'era5', 'ifs', 'gfs') for which to construct the type directory path. 
            dtype (str): The data type identifier (e.g., 'ml', 'pl', 'sfc') that specifies the subdirectory under the source.

        Returns:
            str: The absolute path to the directory for the specified data type under the given source in the input directory, following the convention `{base_dir}/input/{source}/{dtype}`. 
        """
        return os.path.join(self.base_dir, 'input', source, dtype)

    def download_dir(self: "FileManager", 
                     source: str, 
                     dtype: str, 
                     yyyymmdd: str) -> str:
        """
        This method constructs the absolute path to the download directory for a specific data source, data type, and date under the input directory. It takes a `source` name (e.g., 'era5', 'ifs', 'gfs'), a `dtype` identifier (e.g., 'ml', 'pl', 'sfc'), and a `yyyymmdd` date string as arguments. The method appends these components to the base directory path along with the 'input' subdirectory, following the convention `{base_dir}/input/{source}/{dtype}/{yyyymmdd}`. The method ensures that this download directory exists by creating it if necessary using `os.makedirs` with `exist_ok=True`. Finally, it returns the absolute path to the download directory as a string. This method is typically used by download scripts to determine where to save downloaded files for specific sources, data types, and dates. 

        Parameters:
            source (str): The name of the data source (e.g., 'era5', 'ifs', 'gfs') for which to construct the download directory path. 
            dtype (str): The data type identifier (e.g., 'ml', 'pl', 'sfc') that specifies the subdirectory under the source.
            yyyymmdd (str): A date string containing at least the year, month, and day in YYYYMMDD format; only the first 8 characters are used to determine the date-based subdirectory. 

        Returns:
            str: The absolute path to the download directory for the specified source, data type, and date under the input directory, following the convention `{base_dir}/input/{source}/{dtype}/{yyyymmdd}`. The directory is created if it does not already exist. 
        """
        directory_path = os.path.join(self.type_dir(source, dtype), str(yyyymmdd)[:8])
        os.makedirs(directory_path, exist_ok=True)
        return directory_path

    def output_dir(self: "FileManager") -> str:
        """
        This method constructs the absolute path to the output directory under the base directory. It appends the 'output' subdirectory to the base directory path, following the convention `{base_dir}/output`. The method ensures that this output directory exists by creating it if necessary using `os.makedirs` with `exist_ok=True`. Finally, it returns the absolute path to the output directory as a string. This method is typically used by processing scripts to determine where to save intermediate outputs or final results generated by the IntGen workflow. 

        Parameters:
            None

        Returns:
            str: The absolute path to the output directory under the base directory, following the convention `{base_dir}/output`. The directory is created if it does not already exist. 
        """
        directory_path = os.path.join(self.base_dir, 'output')
        os.makedirs(directory_path, exist_ok=True)
        return directory_path

    def ensure_tree(self: "FileManager", 
                    source: Optional[str] = None) -> None:
        """
        This method ensures that the directory tree for the specified source(s) and their associated data types exists under the input directory, as well as the top-level output directory. If a specific `source` is provided, it only ensures the directory tree for that source; if `None`, it ensures the directory trees for all known sources defined in `_LAYOUT`. For each source and its associated data types, it constructs the expected directory paths using the `type_dir` method and creates them if they do not already exist using `os.makedirs` with `exist_ok=True`. Finally, it also ensures that the top-level output directory exists. This method is intended to be called before any file operations to guarantee that the necessary directory structure is in place, preventing errors related to missing directories when saving downloaded files or outputs. It does not return any value but performs side effects by creating directories on the filesystem as needed. 

        Parameters:
            source (str or None): If provided, only ensure the directory tree for this specific source; if `None`, ensure the directory trees for all known sources defined in `_LAYOUT`.

        Returns:
            None
        """
        sources_to_process = [source] if source else list(self._LAYOUT)

        for source_name in sources_to_process:
            for data_type_key in self._LAYOUT.get(source_name, []):
                os.makedirs(self.type_dir(source_name, data_type_key), exist_ok=True)

        os.makedirs(os.path.join(self.base_dir, 'output'), exist_ok=True)

    @staticmethod
    def extract_param_short_name(filename: str) -> Optional[str]:
        """
        This method attempts to extract a short parameter name from a given filename based on common naming patterns used in the dataset files. It first checks for a specific pattern associated with GFS GRIB2 files, which are identified by a naming convention that includes 'gfs', grid resolution, date, and forecast hour. If this pattern is matched, it returns the sentinel value 'gfs' as the short name. If the GFS pattern is not matched, the method then looks for a segment in the filename that precedes known structural tokens (such as 'regn' or 'll') and tokenizes this segment on periods and underscores. It filters out known structural tokens and numeric tokens to isolate potential short parameter name candidates. If any non-structural name tokens are found, it returns the last one in lowercase as the inferred short parameter name; otherwise, it returns `None`, indicating that no valid short name could be extracted from the filename. This method is useful for inferring parameter names from filenames when explicit metadata is not available, allowing for more flexible file handling based on naming conventions. 

        Parameters:
            filename (str): The filename or path from which to extract the short parameter name. 

        Returns:
            Optional[str]: The extracted short parameter name in lowercase if a valid name can be inferred from the filename; otherwise, `None` if no valid short name could be extracted. For GFS GRIB2 files that match the specific pattern, it returns the sentinel value 'gfs'. 
        """
        filename_basename = os.path.basename(filename)

        # GFS GRIB2: multi-variable file — return 'gfs' sentinel
        if re.match(r'gfs\.0p25[b]?\.\d{10}\.f\d+\.grib2', filename_basename):
            return 'gfs'

        # Isolate everything before the grid-tag segment (.regn* or .ll*)
        prefix_match = re.match(r'(.+?)\.(?:regn|ll)\w*\.', filename_basename)

        if not prefix_match:
            return None

        filename_prefix = prefix_match.group(1)
        # Tokenize on . and _ ; discard known structural tokens
        filename_tokens = re.split(r'[._]', filename_prefix)

        _STRUCTURAL = frozenset({
            'e5', 'era5', 'ec', 'oper', 'an', 'fc',
            'ml', 'pl', 'sfc', '128',
        })

        non_structural_name_tokens = [
            token for token in filename_tokens
            if token and not token.isdigit() and token not in _STRUCTURAL
        ]

        return non_structural_name_tokens[-1].lower() if non_structural_name_tokens else None

    @staticmethod
    def infer_dtype(filename: str) -> Optional[str]:
        """
        This method attempts to infer the data type (e.g., 'ml', 'pl', 'sfc') from a given filename based on specific patterns commonly found in dataset file naming conventions. It checks for the presence of substrings such as '.ml.', '.pl.', and '.sfc.' in the basename of the filename to identify model-level, pressure-level, and surface data types, respectively. If any of these patterns are found, it returns the corresponding data type identifier. Additionally, it checks for a specific pattern associated with GFS GRIB2 files, which are identified by a naming convention that includes 'gfs', grid resolution, date, and forecast hour; if this pattern is matched, it returns 'pl' as the inferred data type since GFS GRIB2 files typically contain pressure-level data. If none of the patterns are matched, the method returns `None`, indicating that the data type could not be inferred from the filename. This method is useful for categorizing files based on their names when explicit metadata is not available. 

        Parameters:
            filename (str): The filename or path from which to infer the data type. 

        Returns:
            Optional[str]: The inferred data type ('ml', 'pl', or 'sfc') based on filename patterns, or `None` if the data type cannot be determined. For GFS GRIB2 files that match the specific pattern, it returns 'pl' as the inferred data type. 
        """
        filename_basename = os.path.basename(filename)

        if '.ml.' in filename_basename:
            return 'ml'

        if '.pl.' in filename_basename:
            return 'pl'

        if '.sfc.' in filename_basename:
            return 'sfc'

        if re.match(r'gfs\.0p25[b]?\.\d{10}\.f\d+\.grib2', filename_basename):
            return 'pl'

        return None

    def locate_downloaded(self: "FileManager",
                          source: str,
                          dtype: str,
                          short_name: str,
                          yyyymmdd: str,) -> Optional[str]:
        """
        This method attempts to locate a downloaded file that matches the specified `source`, `dtype`, `short_name`, and `yyyymmdd` criteria within the relevant directories under the input directory. It constructs the search directory path based on the provided `source`, `dtype`, and date (using only the first 8 characters of `yyyymmdd` to determine the date-based subdirectory). The method first checks if the search directory exists; if it does not, it returns `None`. If the search directory exists, it iterates through its contents, including any immediate subdirectories, to find candidate files. For each candidate file, it extracts a short parameter name using the `extract_param_short_name` method and compares it to the target `short_name` (case-insensitive). It also checks if the date string is present in the candidate filename. If a matching file is found that satisfies both conditions, it returns the absolute path to that file. If no matching file is found after searching all relevant directories, it returns `None`. This method is useful for retrieving specific downloaded files based on inferred parameter names and dates when explicit metadata may not be available. 

        Parameters:
            source (str): The name of the data source (e.g., 'era5', 'ifs', 'gfs') to search within. 
            dtype (str): The data type identifier (e.g., 'ml', 'pl', 'sfc') that specifies the subdirectory under the source to search within.
            short_name (str): The short parameter name to match against extracted names from candidate filenames; the comparison is case-insensitive.
            yyyymmdd (str): A date string containing at least the year, month, and day in YYYYMMDD format; only the first 8 characters are used to determine the date-based subdirectory to search within. 

        Returns:
            Optional[str]: The absolute path to the located file that matches the specified criteria if found; otherwise, `None` if no matching file could be located. 
        """
        yyyymmdd_str = str(yyyymmdd)[:8]

        search_dir = os.path.join(self.type_dir(source, dtype), yyyymmdd_str)

        if not os.path.isdir(search_dir):
            return None

        dirs_to_search = [search_dir]

        try:
            for entry in sorted(os.listdir(search_dir)):
                sub = os.path.join(search_dir, entry)
                if os.path.isdir(sub):
                    dirs_to_search.append(sub)
        except Exception:
            pass

        lowercase_target_short_name = short_name.lower()

        for directory in dirs_to_search:
            try:
                for candidate_filename in sorted(os.listdir(directory)):
                    extracted_short_name = self.extract_param_short_name(candidate_filename)
                    if (extracted_short_name
                            and extracted_short_name == lowercase_target_short_name
                            and yyyymmdd_str in candidate_filename):
                        return os.path.join(directory, candidate_filename)
            except Exception:
                continue

        return None

    def print_tree(self: "FileManager", 
                   source: Optional[str] = None) -> None:
        """
        This method prints a visual representation of the directory tree structure under the base directory, specifically focusing on the input directory and its subdirectories for different sources and data types, as well as the output directory. If a specific `source` is provided, it only displays the directory tree for that source; if `None`, it displays the directory trees for all known sources defined in `_LAYOUT`. For each source and its associated data types, it indicates whether the corresponding directories exist on disk using checkmarks (✓) for existing directories and crosses (✗) for non-existing directories. It also counts and displays the number of files present in each data type subdirectory. Finally, it checks for the existence of the top-level output directory and indicates its status as well. This method provides a quick overview of the current state of the file management structure, allowing users to identify which directories are present and how many files they contain without needing to navigate the filesystem manually. It does not return any value but prints the directory tree to standard output. 

        Parameters:
            source (str or None): If provided, only display the directory tree for this specific source; if `None`, display the directory trees for all known sources defined in `_LAYOUT`. 

        Returns:
            None
        """
        print(f'FileManager root: {self.base_dir}')
        print('  input/')
        sources_to_display = [source] if source else list(self._LAYOUT)
        for source_name in sources_to_display:
            print(f'    {source_name}/')
            for data_type_key in self._LAYOUT.get(source_name, []):
                type_directory = self.type_dir(source_name, data_type_key)
                type_dir_existence_marker = '✓' if os.path.isdir(type_directory) else '✗'
                subdirectory_file_count = 0
                if os.path.isdir(type_directory):
                    for _root, _dirs, walked_files in os.walk(type_directory):
                        subdirectory_file_count += len(walked_files)
                print(f'      {data_type_key}/ {type_dir_existence_marker} ({subdirectory_file_count} files)')
        output_directory = os.path.join(self.base_dir, 'output')
        output_dir_existence_marker = '✓' if os.path.isdir(output_directory) else '✗'
        print(f'  output/ {output_dir_existence_marker}')

    def __repr__(self: "FileManager") -> str:
        """
        This method returns a string representation of the `FileManager` instance, which includes the class name and the value of the `base_dir` attribute. The representation is formatted as `FileManager(base_dir='...')`, where the ellipsis is replaced with the actual value of `base_dir`. This method is useful for debugging and logging purposes, allowing developers to quickly see the configuration of a `FileManager` instance when it is printed or included in logs. It does not take any parameters and returns a string that describes the instance. 

        Parameters:
            None 

        Returns:
            str: A string representation of the `FileManager` instance, formatted as `FileManager(base_dir='...')`, where the ellipsis is replaced with the actual value of the `base_dir` attribute. 
        """
        return f'FileManager(base_dir={self.base_dir!r})'
