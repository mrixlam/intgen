#!/usr/bin/env python3

"""
Input-directory specification and mapping helpers.

This module implements `InputDirectorySpec`, a small utility for mapping
logical data types (for example `hourly`, `monthly`, `surface`,
`model-level`, and `pressure-level`) to concrete filesystem locations.
It normalizes paths (ensuring trailing slashes), allows loading overrides
from environment variables, composes fallback paths relative to an
optional `default_root`, and provides validation helpers to test path
existence. Centralizing this behavior simplifies higher-level code and
makes directory configuration straightforward to mock in unit tests.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import os
from typing import Dict, Optional

from intgen.utils import add_trailing_slash


class InputDirectorySpec:
    """
    Manage mappings from data-type keys to input directories.

    Features:
    - Store per-data-type paths with automatic trailing slash normalization.
    - Load mappings from environment variables using a configurable prefix.
    - Provide a default root to compose paths for unspecified types.
    - Validate that paths exist on disk when requested.
    """

    def __init__(self, mappings: Optional[Dict[str, str]] = None, default_root: Optional[str] = None) -> None:
        """
        The constructor stores an optional initial `mappings` dict and an
        optional `default_root` used to compose fallback paths. Paths are
        normalized to include a trailing slash to simplify later composition
        and lookup logic used by callers.

        Parameters:
            mappings (Optional[Dict[str, str]]): Optional initial mapping of data_type -> directory path.
            default_root (Optional[str]): Optional default root directory used to compose fallback paths.

        Returns:
            None: Initializes internal state in-place.
        """
        self._path_map: Dict[str, str] = {}

        if mappings:
            for key, value in mappings.items():
                self.set_directory(key, value)

        self.fallback_root = add_trailing_slash(default_root) if default_root else None

    def set_directory(self, data_type: str, path: str) -> None:
        """
        The method lower-cases `data_type`, validates argument types, and
        normalizes `path` to include a trailing slash before storing it in
        the internal mapping. This provides consistent behavior when later
        resolving directories for processing or validation.

        Parameters:
            data_type (str): Logical data type key (e.g. 'hourly').
            path (str): Filesystem directory path to associate with the key.

        Returns:
            None: Updates the internal mapping in-place.
        """
        if not isinstance(data_type, str):
            raise TypeError('data_type must be a string')

        if not isinstance(path, str):
            raise TypeError('path must be a string')

        normalized = add_trailing_slash(path) or path
        self._path_map[data_type.lower()] = normalized

    def get_directory(self, data_type: str, require_exists: bool = False) -> Optional[str]:
        """
        If an explicit mapping exists the stored path is returned. Otherwise,
        when `default_root` is configured the method composes
        `default_root/<data_type>/` as a candidate. When `require_exists` is
        True the returned path is validated to exist on disk and `None` is
        returned if it does not.

        Parameters:
            data_type (str): Logical data type key to retrieve.
            require_exists (bool): If True, return `None` when the resolved path does not exist on disk.

        Returns:
            Optional[str]: Configured or composed directory path with trailing slash, or `None`.
        """
        key = data_type.lower()
        path = self._path_map.get(key)

        if path is None and self.fallback_root:
            path = add_trailing_slash(os.path.join(self.fallback_root, key))

        if require_exists and path is not None and not os.path.exists(path):
            return None

        return path

    def load_from_environment(self, prefix: str = 'INTGEN_INPUT_') -> None:
        """
        Environment variables whose names begin with `prefix` are interpreted
        as data_type mappings where the suffix (lower-cased) is the key and
        the variable value is the directory path. This provides a convenient
        mechanism for runtime configuration without code changes.

        Parameters:
            prefix (str): Environment variable prefix to inspect (default 'INTGEN_INPUT_').

        Returns:
            None: Updates the internal mapping in-place.
        """
        for name, val in os.environ.items():
            if not name.startswith(prefix):
                continue
            typ = name[len(prefix):].lower()
            if val:
                self.set_directory(typ, val)

    def as_dict(self) -> Dict[str, str]:
        """
        The returned dictionary is a copy of the internal mapping and maps
        lower-cased data-type keys to normalized directory paths. Callers may
        safely mutate the returned dict without affecting the internal state.

        Parameters:
            None

        Returns:
            Dict[str, str]: Copy of the internal mapping.
        """
        return dict(self._path_map)

    def validate_paths(self) -> Dict[str, bool]:
        """
        The method iterates stored mappings and verifies filesystem existence
        for each configured path. When `default_root` is present it is also
        checked and included under the key '_default_root' in the returned
        summary. This is useful for startup health checks and diagnostics.

        Parameters:
            None

        Returns:
            Dict[str, bool]: Mapping of data_type keys to booleans indicating whether each path exists.
        """
        result: Dict[str, bool] = {}
        for k, v in self._path_map.items():
            result[k] = os.path.exists(v)
        if self.fallback_root is not None:
            try:
                result['_fallback_root'] = os.path.exists(self.fallback_root)
            except Exception:
                result['_fallback_root'] = False
        return result

    @classmethod
    def from_mapping(cls, config: Dict[str, str], default_root: Optional[str] = None) -> 'InputDirectorySpec':
        """
        This classmethod is a convenience factory that initializes a new
        instance using `config` and an optional `default_root`, delegating
        normalization and storage to the primary constructor.

        Parameters:
            config (Dict[str, str]): Mapping of data_type keys to directory paths.
            default_root (Optional[str]): Optional default root directory.

        Returns:
            InputDirectorySpec: Newly constructed instance populated from the provided configuration.
        """
        return cls(mappings=config, default_root=default_root)


__all__ = ['InputDirectorySpec']
