#!/usr/bin/env python3

"""
IntGen Package Initialization Module: Utility Helpers for Timestamps, Paths, and I/O

This module provides a collection of utility functions and classes that support common operations across the `intgen` package, including timestamp formatting, path manipulation, intermediate data writing, debug logging, and variable name matching. These helpers centralize logic for handling datetime conversions, ensuring consistent path formatting, preparing data for intermediate MET file output, managing debug output based on environment variables or in-process flags, and heuristically matching intermediate field names to NetCDF variable names. By consolidating these utilities in a single module, we promote code reuse and maintainability across the package while providing a clear interface for common tasks that arise in various components of the `intgen` workflow.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

import os
import datetime
from types import SimpleNamespace
from typing import Optional, Any, Tuple, List

_INTGEN_DEBUG: Optional[bool] = None


def intdate_to_string(utc_int: int) -> str:
    """
    This wrapper calls `SpecDateTime.intdate_to_string` and returns the project's canonical compact timestamp used for filenames and matching operations. The function accepts an integer timestamp formatted as YYYYMMDDHH and returns a formatted datetime string in the form 'YYYY-MM-DD_HH:00:00'. Callers should ensure that the input integer is properly formatted and represents a valid date and time. The function does not perform timezone normalization, so callers should handle timezone considerations as needed before invoking this helper. 

    Parameters:
        utc_int (int): Integer timestamp in the format YYYYMMDDHH representing a UTC datetime. 

    Returns:
        str: Formatted string 'YYYY-MM-DD_HH:00:00' corresponding to the input integer timestamp. 
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.intdate_to_string(utc_int)


def datetime_to_string(dt: datetime.datetime) -> str:
    """
    This wrapper calls `SpecDateTime.datetime_to_string` and returns the project's canonical compact timestamp used for filenames and matching operations. The function accepts a `datetime.datetime` object and returns a formatted string in the form 'YYYY-MM-DD_HH', which is commonly used for intermediate file naming and matching operations within the `intgen` workflow. Callers should ensure that the input `datetime` object is timezone-aware or normalized to UTC as needed before invoking this helper, as the function does not perform timezone adjustments. 

    Parameters:
        dt (datetime.datetime): A `datetime` object representing the date and time to be formatted. The function expects this to be in UTC or appropriately normalized by the caller. 

    Returns:
        str: Formatted string 'YYYY-MM-DD_HH' corresponding to the input `datetime` object.  
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.datetime_to_string(dt)


def string_to_yyyymmddhh(s: str) -> Tuple[int, int, int, int]:
    """
    This wrapper calls `SpecDateTime.parse_compact_to_components` and converts a compact timestamp string into its constituent components. The function accepts a string formatted as 'YYYY-MM-DD_HH' or similar compact forms and returns a tuple containing the year, month, day, and hour as integers. Callers should ensure that the input string is properly formatted and represents a valid date and time; otherwise, the function may raise an error or return unexpected results. The function does not perform timezone normalization, so callers should handle timezone considerations as needed before invoking this helper. 

    Parameters:
        s (str): A compact timestamp string in the format 'YYYY-MM-DD_HH' or similar, representing a date and time. The function expects this to be in UTC or appropriately normalized by the caller. 

    Returns:
        Tuple[int, int, int, int]: A tuple containing the year, month, day, and hour as integers extracted from the input string. The order of the tuple is (year, month, day, hour).  
    """
    from intgen.core.spec_datetime import SpecDateTime

    return SpecDateTime.parse_compact_to_components(s)


def add_trailing_slash(s: Optional[str]) -> Optional[str]:
    """
    This helper ensures that a given path string ends with a trailing slash ('/'), which is important for consistent path handling across the codebase. If the input string `s` is `None`, the function returns `None` unchanged. If `s` is a non-`None` string, the function checks if it already ends with a slash; if it does, it returns the string as-is, and if it does not, it appends a slash to the end of the string before returning it. This utility is commonly used to normalize directory paths and ensure that subsequent path concatenation operations behave predictably without needing to check for slashes at each call site. 

    Parameters:
        s (Optional[str]): A string representing a path that may or may not end with a slash. If `None`, the function will return `None` without modification. 

    Returns:
        Optional[str]: The input string with a trailing slash if it was not already present, or `None` if the input was `None`.  
    """
    if s is None:
        return None
    path_string: str = s
    return path_string if path_string.endswith('/') else path_string + '/'


def write_intermediate_data(intermediate_file: Any, 
                            data_slab: Any, 
                            vertical_level: float, 
                            projection: Any, 
                            output_var_name: str, 
                            header_date: str, 
                            units: str, 
                            map_source: str, 
                            description: str) -> None:
    """
    This helper prepares a 2-D data slab for writing to an intermediate MET file by filling masked values, extracting projection parameters with graceful fallbacks, and invoking the `write_next_met_field` method on the provided intermediate writer. It accepts a data slab that may be a masked array and attempts to fill any masked values with a specified missing value sentinel. The function also handles cases where the projection object may be `None` or may not have all expected attributes by providing default values and fallbacks. Finally, it calls the `write_next_met_field` method on the `intermediate_file` object with the prepared data and metadata, facilitating the writing of intermediate fields in the `intgen` workflow. 

    Parameters:
        intermediate_file (Any): An object that provides a `write_next_met_field` method for writing data to an intermediate MET file. The function will call this method with the prepared data and metadata.
        data_slab (Any): A 2-D array-like object representing the data slab to be written. This may be a masked array, in which case masked values will be filled with a specified missing value.
        vertical_level (float): The vertical level associated with the data slab, which will be passed to the intermediate writer.
        projection (Any): An object containing projection parameters. The function will attempt to extract expected attributes from this object, providing defaults when attributes are missing or when the object is `None`.
        output_var_name (str): The name of the variable being written, which will be passed to the intermediate writer.
        header_date (str): A string representing the date to be included in the header of the intermediate file, which will be passed to the intermediate writer.
        units (str): A string representing the units of the data being written, which will be passed to the intermediate writer.
        map_source (str): A string describing the source of the map or data, which will be passed to the intermediate writer.
        description (str): A string providing a description of the field being written, which will be passed to the intermediate writer.

    Returns:
        None
    """
    missing_value = -1.0e30
    try:
        slab_filled = data_slab.filled(missing_value)
    except Exception:
        slab_filled = data_slab

    if projection is None:
        # Provide a minimal projection object with the new descriptive
        # attribute names only. Legacy short names have been removed.
        projection = SimpleNamespace(
            proj_code=0,
            startlat=0.0,
            startlon=0.0,
            start_i_index=0,
            start_j_index=0,
            delta_latitude=0.0,
            delta_longitude=0.0,
            grid_spacing_x=0.0,
            grid_spacing_y=0.0,
            central_longitude=0.0,
            standard_parallel_1=0.0,
            standard_parallel_2=0.0,
            earth_radius=6371229.0,
        )

    # Collect values with graceful fallbacks between new descriptive
    # attribute names and older legacy names to preserve runtime
    # compatibility with external scripts and callers.
    projection_input = getattr(projection, 'proj_code', 0)
    start_latitude = getattr(projection, 'startlat', 0.0)
    start_longitude = getattr(projection, 'startlon', 0.0)
    start_i_index = getattr(projection, 'start_i_index', 0)
    start_j_index = getattr(projection, 'start_j_index', 0)
    delta_latitude = getattr(projection, 'delta_latitude', 0.0)
    delta_longitude = getattr(projection, 'delta_longitude', 0.0)
    grid_dx = getattr(projection, 'grid_spacing_x', 0.0)
    grid_dy = getattr(projection, 'grid_spacing_y', 0.0)
    central_longitude = getattr(projection, 'central_longitude', 0.0)
    true_lat1 = getattr(projection, 'standard_parallel_1', 0.0)
    true_lat2 = getattr(projection, 'standard_parallel_2', 0.0)
    earth_radius = getattr(projection, 'earth_radius', 6371229.0)

    intermediate_file.write_next_met_field(
        5,
        data_slab.shape[1],
        data_slab.shape[0],
        projection_input,
        0.0,
        vertical_level,
        start_latitude,
        start_longitude,
        start_i_index,
        start_j_index,
        delta_latitude,
        delta_longitude,
        grid_dx,
        grid_dy,
        central_longitude,
        true_lat1,
        true_lat2,
        earth_radius,
        0,
        output_var_name,
        header_date,
        units,
        map_source,
        description,
        slab_filled,
    )


def debug(msg: str, 
          *args: Any) -> None:
    """
    This helper function manages debug output for the `intgen` package based on an in-process flag and the `INTGEN_DEBUG` environment variable. When called, it checks if debug output is enabled by first looking at the module-level `_INTGEN_DEBUG` variable, which can be set by the `set_debug` function. If `_INTGEN_DEBUG` is `None`, it falls back to checking the `INTGEN_DEBUG` environment variable, interpreting common truthy values ('1', 'true', 'yes') as enabling debug output. If debug output is enabled, the function formats the provided message with any additional arguments (if formatting fields are present) and prints it to standard output prefixed with '[intgen-debug]'. This allows for flexible control over debug logging without requiring changes to code that calls this function, enabling developers to toggle debug output on and off as needed during development and troubleshooting. 

    Parameters:
        msg (str): The debug message to be printed. This string may contain formatting fields (e.g., '{}') that will be filled with the additional arguments provided. 

    Returns:
        None
    """
    global _INTGEN_DEBUG

    if _INTGEN_DEBUG is None:
        val = os.getenv('INTGEN_DEBUG', '')
        enabled = bool(val and val.lower() in ('1', 'true', 'yes'))
    else:
        enabled = bool(_INTGEN_DEBUG)

    if enabled:
        if args:
            try:
                msg = msg.format(*args)
            except Exception:
                pass
        print('[intgen-debug] ' + msg)


def set_debug(flag: bool) -> None:
    """
    This helper function allows in-process control over debug output for the `intgen` package by setting the module-level `_INTGEN_DEBUG` variable. When called with a boolean `flag`, it updates `_INTGEN_DEBUG` to reflect the desired debug state. If `flag` is `True`, debug output will be enabled, and if `flag` is `False`, debug output will be disabled. This function provides a programmatic way to control debug logging without relying solely on environment variables, allowing developers to toggle debug output on and off as needed during runtime for development and troubleshooting purposes. 

    Parameters:
        flag (bool): A boolean value indicating whether to enable (`True`) or disable (`False`) debug output for the `intgen` package. 

    Returns:
        None
    """
    global _INTGEN_DEBUG
    _INTGEN_DEBUG = bool(flag)


class VarNameMatcher:
    """ This class provides a heuristic mechanism for matching intermediate field identifiers to variable names in a NetCDF dataset."""

    COMMON = {
        'GEOPT': 'z',
        'SPECHUMD': 'q',
        'TT': 't2m',
        'UU': 'var_10u',
        'VV': 'var_10v',
        'PSFC': 'sp',
        'PMSL': 'msl',
        'SST': 'sstk',
        'SKINTEMP': 'skt',
        'SM000007': 'swvl1',
        'SM007028': 'swvl2',
        'SM028100': 'swvl3',
        'SM100289': 'swvl4',
        'ST000007': 'stl1',
        'ST007028': 'stl2',
        'ST028100': 'stl3',
        'ST100289': 'stl4',
        'SEAICE': 'ci',
        'DEWPT': 'var_2d',
        'SNOW_DEN': 'rsn',
        'SNOW_EC': 'sd',
        'LANDSEA': 'lsm',
        'SOILGEO': 'z',
    }

    def __init__(self: 'VarNameMatcher', 
                 nc_dataset: Any) -> None:
        """
        This constructor initializes the `VarNameMatcher` with a NetCDF dataset, which is expected to be an object that exposes a `variables` mapping compatible with netCDF4. The dataset is stored on the instance for use in variable name matching operations. This class provides methods to heuristically match intermediate field identifiers to variable names in the dataset based on common naming conventions and attributes. 

        Parameters:
            nc_dataset (Any): A NetCDF dataset object that contains a `variables` mapping. This dataset will be used for variable name matching operations within the class. The function does not perform validation on the dataset, so callers should ensure that it is properly formatted and compatible with netCDF4 conventions before instantiating this class.

        Returns:
            None
        """
        self.nc: Any = nc_dataset


    def _get_var_attr(self: 'VarNameMatcher', 
                      var: Any, 
                      attr: str) -> Optional[Any]:
        """
        This helper method attempts to retrieve an attribute value from a NetCDF variable-like object, checking both direct attributes and NetCDF attributes. It first checks if the variable has the specified attribute as a direct attribute (using `hasattr`), and if so, it returns that value. If not, it attempts to retrieve the attribute using the `getncattr` method, which is common for NetCDF variables. If neither method succeeds or if an exception occurs during retrieval, the function returns `None`. This utility provides a robust way to access variable attributes without assuming a specific structure of the variable object, allowing for flexible handling of different types of variable-like objects that may be encountered in NetCDF datasets. 

        Parameters:
            var (Any): A variable-like object from which to retrieve the attribute. This could be a NetCDF variable or any object that may have the specified attribute either as a direct attribute or as a NetCDF attribute.
            attr (str): The name of the attribute to retrieve from the variable. The function will check for this attribute as a direct attribute and then as a NetCDF attribute. 

        Returns:
            Optional[Any]: The value of the specified attribute if found, or `None` if the attribute is not present or if an error occurs during retrieval. The return type is `Optional[Any]` to reflect that the function may return any type of value depending on the attribute, or `None` if the attribute is not found.   
        """
        try:
            return getattr(var, attr) if hasattr(var, attr) else var.getncattr(attr)
        except Exception:
            return None

    def _match_by_name_or_attr(self: 'VarNameMatcher', 
                               varnames: List[str], 
                               tokens: List[str]) -> Optional[str]:
        """
        This helper method implements a heuristic matching mechanism that checks for matches between a list of variable names and a list of lowercase tokens. It first looks for exact matches between the variable names (converted to lowercase) and the tokens. If no exact match is found, it then checks if any token is a substring of the variable names. If still no match is found, it inspects the attributes of each variable (specifically 'standard_name', 'long_name', and 'units') to see if any token is a substring of those attribute values. The function returns the first variable name that matches any of these criteria or `None` if no match is found. This method provides a flexible way to match intermediate field identifiers to variable names in a NetCDF dataset based on common naming conventions and attributes, allowing for robust handling of different datasets with varying naming schemes. 

        Parameters:
            varnames (List[str]): A list of variable names to check for matches against the provided tokens. These are typically the variable names from a NetCDF dataset.
            tokens (List[str]): A list of lowercase tokens that represent the intermediate field identifiers or keywords to match against the variable names and their attributes. 

        Returns:
            Optional[str]: The first variable name from `varnames` that matches any of the tokens based on the exact name match, substring match, or attribute match criteria. If no match is found, the function returns `None`. The return type is `Optional[str]` to reflect that the function may return a string (the matched variable name) or `None` if no match is found. 
        """
        # tokens: sequence of lowercase tokens to check
        if not tokens:
            return None
        # exact name match
        for var_name in varnames:
            if var_name.lower() in tokens:
                return var_name
        # substring match
        for var_name in varnames:
            name = var_name.lower()
            if any(t in name for t in tokens):
                return var_name
        # attribute match (inline attribute-inspection to avoid single-use helper)
        for var_name in varnames:
            nc_variable = self.nc.variables[var_name]
            if not tokens:
                continue
            for attr in ('standard_name', 'long_name', 'units'):
                attr_value = self._get_var_attr(nc_variable, attr)
                if not attr_value:
                    continue
                attr_value_lower = str(attr_value).lower()
                if any(t in attr_value_lower for t in tokens):
                    return var_name
        return None

    def _level_heuristic_match(self: 'VarNameMatcher', 
                               varnames: List[str], 
                               lvl: Optional[float]) -> Optional[str]:
        """
        This helper method implements level-aware heuristics for matching variable names based on the provided intermediate level. It checks for specific level ranges and applies corresponding heuristics to identify likely variable names that represent surface fields, 2m/10m fields, or pressure/level fields. For surface-like levels (greater than or equal to 200000), it looks for variable names and attributes that contain keywords related to surface conditions. For levels that are exactly 2 or 10, it looks for variable names and attributes that indicate 2m or 10m fields. For levels between 20 and 2000, it looks for variable names and attributes that suggest pressure levels. The function returns the first variable name that matches any of these heuristics or `None` if no match is found. This method provides a way to leverage the vertical level information to improve the accuracy of variable name matching in cases where naming conventions may be inconsistent but the level information can provide a strong clue about the nature of the variable. 

        Parameters:
            varnames (List[str]): A list of variable names to check for matches against the level-based heuristics. These are typically the variable names from a NetCDF dataset.
            lvl (Optional[float]): The intermediate level value that will be used to apply heuristics for matching variable names. This may represent a pressure level, a height level, or a special sentinel value indicating surface conditions. The function will apply different heuristics based on the value of `lvl` to identify likely variable names that correspond to the specified level. 

        Returns:
            Optional[str]: The first variable name from `varnames` that matches any of the level-based heuristics. If no match is found, the function returns `None`. The return type is `Optional[str]` to reflect that the function may return a string (the matched variable name) or `None` if no match is found. 
        """
        if lvl is None:
            return None
        # surface-like
        if lvl >= 200000:
            surface_keys = ('surface', 'sfc', 'sea', 'sst', 'skin', 'sea_surface', 'landsea')
            for var_name in varnames:
                name = var_name.lower()
                if any(k in name for k in surface_keys):
                    return var_name
                nc_variable = self.nc.variables[var_name]
                for attr in ('long_name', 'standard_name'):
                    attr_value = self._get_var_attr(nc_variable, attr)
                    if attr_value and any(k in str(attr_value).lower() for k in surface_keys):
                        return var_name

        # meter keys for 2m/10m
        try:
            level_as_integer = int(lvl)
        except Exception:
            level_as_integer = None
        if level_as_integer in (2, 10):
            meter_keys = (f"{level_as_integer}m", f"{level_as_integer}_m", f"_{level_as_integer}m", f"{level_as_integer}metre")
            for var_name in varnames:
                name = var_name.lower()
                if any(k in name for k in meter_keys):
                    return var_name
                nc_variable = self.nc.variables[var_name]
                for attr in ('long_name', 'standard_name'):
                    attr_value = self._get_var_attr(nc_variable, attr)
                    if attr_value and any(k in str(attr_value).lower() for k in meter_keys):
                        return var_name

        # pressure/level heuristics
        if 20 < (lvl or 0) <= 2000:
            level_keys = ('level', 'plev', 'hpa', 'mb', 'pa', 'pressure')
            for var_name in varnames:
                name = var_name.lower()
                if any(k in name for k in level_keys):
                    return var_name
                nc_variable = self.nc.variables[var_name]
                for attr in ('long_name', 'standard_name'):
                    attr_value = self._get_var_attr(nc_variable, attr)
                    if attr_value and any(k in str(attr_value).lower() for k in level_keys):
                        return var_name

        return None

    def _match_special_tuv(self: "VarNameMatcher", 
                           key: str, 
                           int_level: Optional[float], 
                           varnames: List[str]) -> Optional[str]:
        """
        This helper method implements special heuristics for matching the intermediate field keys 'TT', 'UU', and 'VV' to variable names in the NetCDF dataset, taking into account the provided intermediate level. For 'TT', it looks for variable names and attributes that indicate 2m temperature fields when the level suggests surface conditions, and more general temperature fields otherwise. For 'UU' and 'VV', it similarly looks for 10m wind components when the level suggests surface conditions, and more general wind components otherwise. The function returns the first variable name that matches these heuristics or `None` if no match is found. This method provides a targeted way to handle common intermediate field identifiers that have well-known associations with certain types of variables, improving the accuracy of matching for these specific cases. 

        Parameters:
            key (str): The intermediate field key to match, expected to be one of 'TT', 'UU', or 'VV'. The function will apply specific heuristics based on this key to identify likely variable names in the NetCDF dataset.
            int_level (Optional[float]): The intermediate level value that will be used to apply heuristics for matching variable names. This may represent a pressure level, a height level, or a special sentinel value indicating surface conditions. The function will use this level information to determine which heuristics to apply when matching variable names for the specified key.
            varnames (List[str]): A list of variable names from the NetCDF dataset to check for matches against the heuristics associated with the specified key and level. 

        Returns:
            Optional[str]: The first variable name from `varnames` that matches the heuristics for the specified key and level. If no match is found, the function returns `None`. The return type is `Optional[str]` to reflect that the function may return a string (the matched variable name) or `None` if no match is found. 
        """
        if key not in ('TT', 'UU', 'VV'):
            return None

        lvl = None
        if int_level is not None:
            try:
                lvl = float(int_level)
            except Exception:
                lvl = None

        is_surface = False
        if lvl is not None:
            if lvl >= 200000 or int(lvl) in (2, 10):
                is_surface = True

        if key == 'TT':
            candidates = ['t2m', 't_2m', '2t', 'temp2m', 'air_temperature', 'tas', 't2'] if is_surface else ['t', 'temp', 'air_temperature', 'tas']
        elif key == 'UU':
            candidates = ['u10', 'u_10', 'var_10u', '10u', 'u10m'] if is_surface else ['u', 'ua', 'uwind']
        else:  # VV
            candidates = ['v10', 'v_10', 'var_10v', '10v', 'v10m'] if is_surface else ['v', 'va', 'vwind']

        tokens = [c.lower() for c in candidates]
        found = self._match_by_name_or_attr(varnames, tokens)

        if found:
            return found

        # Fall back to level heuristics if candidate matching failed
        return self._level_heuristic_match(varnames, lvl)

    def match(self: "VarNameMatcher", 
              int_field: str, 
              int_level: Optional[float] = None, 
              preferred: Optional[str] = None) -> Optional[str]:
        """
        This method implements a comprehensive heuristic matching mechanism to identify the best-matching variable name in the NetCDF dataset for a given intermediate field identifier. It first checks for a preferred explicit variable name if provided, then applies special heuristics for common intermediate fields like 'TT', 'UU', and 'VV' that take into account the intermediate level. If no match is found through these specific heuristics, it falls back to a common mapping of intermediate fields to typical variable names, followed by exact case-insensitive matches, substring matches, and finally attribute-based matches. If the intermediate level is provided, it also applies level-aware heuristics to further refine the search. The function returns the best-matching variable name based on these criteria or `None` if no match is found. This method provides a robust and flexible way to match intermediate field identifiers to variable names in a NetCDF dataset, accommodating various naming conventions and leveraging both naming patterns and metadata attributes.    

        Parameters:
            int_field (str): The intermediate field identifier to match, such as 'TT', 'UU', 'VV', or other field keys. This is the primary input that the function will use to identify the corresponding variable name in the NetCDF dataset.
            int_level (Optional[float]): An optional intermediate level value that can be used to apply level-aware heuristics during the matching process. This may represent a pressure level, a height level, or a special sentinel value indicating surface conditions. Providing this information can improve the accuracy of matching by allowing the function to apply different heuristics based on the level.
            preferred (Optional[str]): An optional preferred variable name that, if provided, will be checked first for an exact case-insensitive match against the variable names in the dataset. This allows callers to specify a desired variable name that should take precedence over heuristic matching if it is present in the dataset. If the preferred name is not found, the function will proceed with the heuristic matching process as described. 

        Returns:
            Optional[str]: The best-matching variable name from the NetCDF dataset based on the provided intermediate field identifier, level, and preferred name. If no match is found through any of the matching criteria, the function returns `None`. The return type is `Optional[str]` to reflect that the function may return a string (the matched variable name) or `None` if no match is found. 
        """
        if not int_field:
            return None

        varnames = list(self.nc.variables.keys())

        # 1) Preferred explicit name
        if preferred:
            pref_lower = preferred.lower()
            for var_name in varnames:
                if var_name.lower() == pref_lower:
                    return var_name

        field_key = int_field.strip()
        found = self._match_special_tuv(field_key, int_level, varnames)

        if found:
            return found

        # 2) Common map
        if field_key in self.COMMON:
            common_guess = self.COMMON[field_key]
            for var_name in varnames:
                if var_name.lower() == common_guess.lower():
                    return var_name

        # 3) Exact case-insensitive match
        field_key_lower = field_key.lower()
        for var_name in varnames:
            if var_name.lower() == field_key_lower:
                return var_name

        # 4) Substring match
        for var_name in varnames:
            name = var_name.lower()
            if field_key_lower in name or name in field_key_lower:
                return var_name

        # 5) Inspect attributes like long_name or standard_name
        for var_name in varnames:
            nc_variable = self.nc.variables[var_name]
            for attr in ('standard_name', 'long_name', 'units'):
                attr_value = self._get_var_attr(nc_variable, attr)
                if not attr_value:
                    continue
                if field_key_lower in str(attr_value).lower():
                    return var_name

        # 6) Level heuristics
        if int_level is not None:
            try:
                level_float = float(int_level)
            except Exception:
                level_float = None
            found = self._level_heuristic_match(varnames, level_float)
            if found:
                return found

        return None
