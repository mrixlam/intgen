#!/usr/bin/env python3

"""
IntGen Core Module: Input Directory Specification and Management 

This module defines the `InputDirectorySpec` class which manages mappings from logical data-type keys to filesystem directories. It supports loading from environment variables, normalizing paths, and validating existence. This abstraction centralizes input directory management for the IntGen system, allowing flexible configuration and robust path handling across different deployment environments. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Type

from intgen.utils import add_trailing_slash


class InputDirectorySpec:
    """ Manage mappings from logical data-type keys to filesystem directories. """

    def __init__(self: "InputDirectorySpec", 
                 mappings: Optional[Dict[str, str]] = None, 
                 default_root: Optional[str] = None) -> None:
        """
        This constructor initializes the `InputDirectorySpec` with optional mappings and a default root directory. The `mappings` parameter allows callers to provide an initial set of data-type to directory path associations, while `default_root` serves as a base for composing fallback paths when explicit mappings are not found. The constructor normalizes paths to ensure consistent trailing slashes and stores the mappings in a case-insensitive manner by lower-casing the keys. This design allows for flexible configuration while maintaining predictable path resolution behavior. 

        Parameters:
            mappings (Optional[Dict[str, str]]): Initial mapping of data_type keys to directory paths.
            default_root (Optional[str]): Optional default root directory for fallback path composition. 

        Returns:
            None
        """
        self._path_map: Dict[str, str] = {}

        if mappings:
            for key, value in mappings.items():
                self.set_directory(key, value)

        self.fallback_root = add_trailing_slash(default_root) if default_root else None

    def set_directory(self: "InputDirectorySpec", 
                      data_type: str, 
                      path: str) -> None:
        """
        This method associates a logical data-type key with a filesystem directory path. The `data_type` parameter is treated as a case-insensitive key, and the provided `path` is normalized to ensure it ends with a trailing slash for consistency. This method updates the internal mapping in-place, allowing callers to dynamically configure or override directory associations at runtime. It also includes type checks to ensure that both parameters are strings, providing early feedback on incorrect usage. 

        Parameters:
            data_type (str): Logical data type key to associate with the directory.
            path (str): Filesystem directory path to associate with the data type. 

        Returns:
            None
        """
        if not isinstance(data_type, str):
            raise TypeError('data_type must be a string')

        if not isinstance(path, str):
            raise TypeError('path must be a string')

        normalized = add_trailing_slash(path) or path
        self._path_map[data_type.lower()] = normalized

    def get_directory(self: "InputDirectorySpec", 
                      data_type: str, 
                      require_exists: bool = False) -> Optional[str]:
        """
        This method retrieves the directory path associated with a given logical data-type key. It first attempts to resolve the path from the internal mapping using a case-insensitive lookup. If no explicit mapping is found and a `fallback_root` is configured, it composes a fallback path by joining the `fallback_root` with the lower-cased data type key. The method also includes an optional `require_exists` parameter which, when set to `True`, will cause the method to return `None` if the resolved path does not exist on disk. This allows callers to enforce that only valid, existing paths are returned, which can be useful for validation and error handling in downstream processing. 

        Parameters:
            data_type (str): Logical data type key for which to retrieve the directory path.
            require_exists (bool): If `True`, return `None` if the resolved path does not exist on disk (default `False`). 

        Returns:
            Optional[str]: The resolved directory path associated with the data type, or `None` if not found or if existence is required but the path does not exist. 
        """
        lowercase_data_type_key = data_type.lower()
        resolved_directory_path = self._path_map.get(lowercase_data_type_key)

        if resolved_directory_path is None and self.fallback_root:
            resolved_directory_path = add_trailing_slash(os.path.join(self.fallback_root, lowercase_data_type_key))

        if require_exists and resolved_directory_path is not None and not os.path.exists(resolved_directory_path):
            return None

        return resolved_directory_path

    def load_from_environment(self: "InputDirectorySpec", 
                              prefix: str = 'INTGEN_INPUT_') -> None:
        """
        This method populates the internal directory mapping by inspecting environment variables that start with a specified prefix. It iterates over all environment variables, and for those that match the prefix, it extracts the data-type key by removing the prefix and lower-casing the remainder of the variable name. The value of the environment variable is treated as the directory path associated with that data type key. This allows for dynamic configuration of input directories through environment variables, which is particularly useful in containerized or cloud environments where configuration is often provided via environment settings. The method updates the internal mapping in-place, allowing it to be called multiple times if needed to refresh or override existing mappings. 

        Parameters:
            prefix (str): The prefix to filter environment variables (default 'INTGEN_INPUT_'). Only variables that start with this prefix will be considered for mapping. 

        Returns:
            None
        """
        for env_var_name, env_var_value in os.environ.items():
            if not env_var_name.startswith(prefix):
                continue
            data_type_key = env_var_name[len(prefix):].lower()
            if env_var_value:
                self.set_directory(data_type_key, env_var_value)

    def as_dict(self: "InputDirectorySpec") -> Dict[str, str]:
        """
        This method provides a copy of the internal mapping of data-type keys to directory paths. It returns a new dictionary that contains the same key-value pairs as the internal mapping, allowing callers to inspect or utilize the mapping without risking unintended modifications to the internal state of the object. This is useful for debugging, logging, or any scenario where a snapshot of the current configuration is needed. 

        Parameters:
            None

        Returns:
            Dict[str, str]: A copy of the internal mapping of data-type keys to directory paths. 
        """
        return dict(self._path_map)

    def validate_paths(self: "InputDirectorySpec") -> Dict[str, bool]:
        """
        This method checks the existence of each directory path in the internal mapping and returns a dictionary indicating whether each path exists on disk. It iterates over all entries in the mapping, using `os.path.exists` to verify the presence of each configured directory. If a `fallback_root` is configured, it also checks the existence of the fallback path for completeness. The resulting dictionary maps each data-type key to a boolean value that indicates whether the corresponding directory path exists, providing a quick way to validate the configuration before attempting to use the paths for processing. 

        Parameters:
            None

        Returns:
            Dict[str, bool]: A mapping of data-type keys to boolean values indicating the existence of each configured directory path. 
        """
        path_existence_map: Dict[str, bool] = {}

        for data_type_key, configured_path in self._path_map.items():
            path_existence_map[data_type_key] = os.path.exists(configured_path)

        if self.fallback_root is not None:
            try:
                path_existence_map['_fallback_root'] = os.path.exists(self.fallback_root)
            except Exception:
                path_existence_map['_fallback_root'] = False

        return path_existence_map

    @classmethod
    def from_mapping(cls: Type["InputDirectorySpec"], 
                     config: Dict[str, str], 
                     default_root: Optional[str] = None) -> "InputDirectorySpec":
        """
        This class method provides a convenient way to create an instance of `InputDirectorySpec` from a given mapping of data-type keys to directory paths. It takes a dictionary as input, where the keys represent logical data types and the values represent the corresponding directory paths. The method also accepts an optional `default_root` parameter that can be used to set a fallback root directory for path resolution. By calling this method, users can easily construct an `InputDirectorySpec` instance without needing to manually instantiate the class and call `set_directory` for each entry, streamlining the creation process when a complete mapping is already available. 

        Parameters:
            config (Dict[str, str]): A dictionary mapping logical data-type keys to directory paths.
            default_root (Optional[str]): Optional default root directory for fallback path composition. 

        Returns:
            InputDirectorySpec: An instance of `InputDirectorySpec` initialized with the provided mapping and optional default root. 
        """
        return cls(mappings=config, default_root=default_root)


__all__ = ['InputDirectorySpec']
