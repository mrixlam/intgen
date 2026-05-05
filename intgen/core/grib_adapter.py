#!/usr/bin/env python3

"""
IntGen Core Module: GRIB2 Dataset Adapter for pygrib 

This module defines the `GribDataset` class, which wraps `pygrib` to provide a minimal dataset-like API for reading GRIB2 files. The adapter indexes GRIB messages by composite keys derived from `shortName` and `typeOfLevel`, supports optional filtering, and exposes coordinate accessors for latitudes, longitudes, and pressure levels. The design allows the rest of the processing code to interact with GRIB2 files in a manner similar to NetCDF datasets, abstracting away the complexities of GRIB message handling while still providing access to the necessary metadata and data arrays. The module also includes helper classes and functions to manage dimensions and variable access patterns consistent with the expected usage in the broader codebase. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations
import pygrib
import datetime
import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Tuple


GFS_SOIL_LAYERS: List[Tuple[float, float]] = [
    (0.00, 0.10),
    (0.10, 0.40),
    (0.40, 1.00),
    (1.00, 2.00),
]


def _soil_depth(msg: Any) -> Optional[Tuple[float, float]]:
    """
    This helper function extracts the top and bottom soil layer depths in meters from a GRIB message. It uses the `scaleFactorOfFirstFixedSurface`, `scaledValueOfFirstFixedSurface`, `scaleFactorOfSecondFixedSurface`, and `scaledValueOfSecondFixedSurface` attributes of the message to compute the actual depths. The function returns a tuple of (top_depth_m, bottom_depth_m) rounded to 4 decimal places. If any required attributes are missing or an error occurs during extraction, the function returns `None` to indicate that soil depth information is not available for the given message. 

    Parameters:
        msg (Any): A pygrib message-like object that may contain soil layer depth information.

    Returns:
        Optional[Tuple[float, float]]: A tuple containing the top and bottom soil layer depths in meters, or `None` if extraction fails. 
    """
    try:
        scale_factor_top = msg.scaleFactorOfFirstFixedSurface
        scaled_value_top = msg.scaledValueOfFirstFixedSurface
        scale_factor_bottom = msg.scaleFactorOfSecondFixedSurface
        scaled_value_bottom = msg.scaledValueOfSecondFixedSurface
        depth_top_m = scaled_value_top / (10 ** scale_factor_top) if scale_factor_top else float(scaled_value_top)
        depth_bottom_m = scaled_value_bottom / (10 ** scale_factor_bottom) if scale_factor_bottom else float(scaled_value_bottom)
        return (round(depth_top_m, 4), round(depth_bottom_m, 4))
    except Exception:
        return None


class _Dimension:
    """ Lightweight dimension object mimicking a subset of `netCDF4.Dimension` interface. """

    __slots__ = ('_name', 'size')

    def __init__(self: "_Dimension", 
                 name: str, 
                 size: int) -> None:
        """
        This class represents a dimension in the dataset, storing its name and size. The constructor takes the name of the dimension (e.g., 'latitude', 'longitude', 'isobaricInhPa') and its size (e.g., number of latitudes, longitudes, or pressure levels) and initializes the corresponding attributes. This lightweight dimension object allows for consistent access to dimension information throughout the dataset, mimicking a subset of the interface provided by `netCDF4.Dimension` while being tailored for the specific needs of the GRIB dataset adapter. 

        Parameters:
            name (str): The name of the dimension (e.g., 'latitude', 'longitude', 'isobaricInhPa').
            size (int): The length of the dimension (e.g., number of latitudes, longitudes, or pressure levels).

        Returns:
            None   
        """
        self._name = name
        self.size = size

    def __len__(self: "_Dimension") -> int:
        """ 
        This method returns the size of the dimension when `len()` is called on a `_Dimension` instance. It simply returns the `size` attribute, allowing users to easily retrieve the length of the dimension using standard Python conventions. This mimics the behavior of dimensions in libraries like `netCDF4`, where the length of a dimension can be obtained using `len()`. 

        Parameters:
            None

        Returns:
            int: The size of the dimension.
        """
        return self.size


class _GribVariable:
    """ Lightweight variable wrapper around one or more GRIB messages, mimicking a subset of `netCDF4.Variable` interface. """

    def __init__(self: "_GribVariable", 
                 messages: List[Any], 
                 name: str) -> None:
        """
        This class represents a variable in the GRIB dataset, wrapping one or more GRIB messages that share the same composite key (e.g., shortName:typeOfLevel). The constructor takes a list of GRIB messages and a name for the variable. It initializes internal state by storing the messages and extracting attributes such as `units`, `long_name`, and determining the number of dimensions based on the number of messages. The 2-D shape of the variable is derived from the latitude and longitude grids of the first message, which is assumed to be representative of all messages in the group. This class also implements a `__getitem__` method to allow for array-like access to the variable's data, supporting both full field retrieval and slicing based on expected indexing patterns. 

        Parameters:
            messages (List[Any]): A list of pygrib message-like objects that belong to the same variable group.
            name (str): The name of the variable, typically a composite key derived from the GRIB message attributes. 

        Returns:
            None
        """
        self._messages = messages
        self.name = name
        first_grib_message = messages[0]
        self.units: str = getattr(first_grib_message, 'units', '')
        self.long_name: str = getattr(first_grib_message, 'name', '')
        self.ndim: int = 3 if len(messages) > 1 else 2
        latitude_grid, longitude_grid = first_grib_message.latlons()
        self._shape_2d = latitude_grid.shape 
        self.shape_2d = longitude_grid.shape

    @property
    def shape(self: "_GribVariable") -> Tuple[int, ...]:
        """
        This property returns the shape of the variable's data array. For 3-D variables (e.g., isobaric levels), the shape is returned as a tuple with the number of messages (representing the vertical levels) followed by the 2-D shape of each level (nlat, nlon). For 2-D variables, only the 2-D shape is returned. This allows users to understand the dimensionality of the variable's data when accessing it. 

        Parameters:
            None

        Returns:
            Tuple[int, ...]: The shape of the variable's data array, either (nlevels, nlat, nlon) for 3-D variables or (nlat, nlon) for 2-D variables.  
        """
        if self.ndim == 3:
            return (len(self._messages), *self._shape_2d)
        return self._shape_2d

    def __getitem__(self: "_GribVariable", 
                    key: Any) -> np.ndarray:
        """
        This method allows for array-like access to the variable's data using indexing. The method supports both simple integer indexing (e.g., `var[0]` to retrieve the full field) and tuple indexing (e.g., `var[0, :]` for 3-D variables to retrieve a specific level or `var[0, :]` for 2-D variables). The method handles the expected indexing patterns based on the variable's dimensionality and returns the appropriate 2-D or 3-D NumPy array containing the data values from the GRIB messages. If an unsupported indexing pattern is used, it defaults to returning the full array. 

        Parameters:
            key (Any): The indexing key used to access the variable's data. This can be an integer index or a tuple of indices depending on the variable's dimensionality. 

        Returns:
            numpy.ndarray: The data array corresponding to the requested index, either a 2-D slab for a specific level or the full 3-D cube for all levels. 
        """
        if isinstance(key, (int, np.integer)):
            if self.ndim == 3:
                return np.stack([m.values for m in self._messages], axis=0)
            return self._messages[0].values

        if isinstance(key, tuple):
            if len(key) >= 2:
                if self.ndim == 3:
                    if isinstance(key[1], (int, np.integer)):
                        return self._messages[int(key[1])].values
                    return np.stack([m.values for m in self._messages], axis=0)
                return self._messages[0].values
            return self._messages[0].values

        if self.ndim == 3:
            return np.stack([m.values for m in self._messages], axis=0)
        return self._messages[0].values

    def __len__(self: "_GribVariable") -> int: 
        """
        This method returns the number of GRIB messages associated with this variable, which corresponds to the number of vertical levels for 3-D variables or simply 1 for 2-D variables. This allows users to determine how many levels are available for a given variable when it is accessed as a collection of messages.

        Parameters:
            None

        Returns:
            int: The number of GRIB messages (levels) associated with this variable. 
        """
        return len(self._messages)


class GribDataset:
    """ Adapter class to read GRIB2 files using `pygrib` and present a dataset-like interface. """

    def __init__(self: "GribDataset", 
                 filepath: str, 
                 filter_keys: Optional[Sequence[str]] = None) -> None:
        """
        This class serves as an adapter to read GRIB2 files using `pygrib` and present a dataset-like interface. The constructor takes the file path to the GRIB2 file and an optional sequence of filter keys to select specific variables. It initializes the internal state by opening the GRIB file, reading all messages, and parsing metadata such as valid date and coordinate grids. The messages are indexed by composite keys derived from their attributes, and variables are constructed as `_GribVariable` instances. The class also builds a dimensions mapping based on the available variables. If `pygrib` is not installed, an `ImportError` is raised to inform the user of the missing dependency. 

        Parameters:
            filepath (str): The path to the GRIB2 file to be read.
            filter_keys (Optional[Sequence[str]]): An optional sequence of composite filter keys to select specific variables from the GRIB messages. If provided, only messages matching these keys will be included in the dataset.

        Returns:
            None
        """
        if pygrib is None:
            raise ImportError('pygrib is required to read GRIB2 files — install with: pip install pygrib')

        self._filepath = filepath
        self._grbs = pygrib.open(filepath)      # type: ignore[attr-defined]
        self._all_msgs = self._grbs.read()

        # Parse the valid date from the first message
        first_grib_message = self._all_msgs[0] if self._all_msgs else None
        self._valid_date: Optional[datetime.datetime] = getattr(first_grib_message, 'validDate', None) if first_grib_message else None
        self._data_date: Optional[int] = getattr(first_grib_message, 'dataDate', None) if first_grib_message else None
        self._data_time: Optional[int] = getattr(first_grib_message, 'dataTime', None) if first_grib_message else None

        # Build lat/lon from the first message
        if first_grib_message is not None:
            latitude_grid, longitude_grid = first_grib_message.latlons()
            self._latitudes = latitude_grid[:, 0]   # 1-D
            self._longitudes = longitude_grid[0, :]  # 1-D
            self._nlat = latitude_grid.shape[0]
            self._nlon = longitude_grid.shape[1] if longitude_grid.ndim == 2 else longitude_grid.shape[0]
        else:
            self._latitudes = np.array([])
            self._longitudes = np.array([])
            self._nlat = 0
            self._nlon = 0

        self.variables: Dict[str, _GribVariable] = {}
        self._build_variable_index(filter_keys)

        self.dimensions: Dict[str, _Dimension] = self._build_dimensions()

    def _msg_matches_filter(self: "GribDataset", 
                            msg: Any, 
                            filter_keys: Sequence[str]) -> Optional[str]:
        """
        This helper function checks if a given GRIB message matches any of the provided composite filter keys. Each filter key is expected to be in the format `shortName:typeOfLevel` or `shortName:typeOfLevel:depthTop-depthBottom` for soil layers. The function extracts the `shortName` and `typeOfLevel` from the message and compares them against each filter key. For soil layer messages, it also checks if the depth range matches within a small tolerance. If a match is found, the corresponding filter key string is returned; otherwise, `None` is returned to indicate no match. 

        Parameters:
            msg (Any): A pygrib message-like object to be checked against the filter keys.
            filter_keys (Sequence[str]): A sequence of composite filter key strings to match against the message attributes. 

        Returns:
            Optional[str]: The matching filter key string if a match is found, or `None` if no match is found. 
        """
        short_name = msg.shortName
        type_of_level = msg.typeOfLevel
        for filter_key in filter_keys:
            filter_key_parts = filter_key.split(':')
            if len(filter_key_parts) == 2:
                filter_short_name, filter_type_of_level = filter_key_parts
                if short_name == filter_short_name and type_of_level == filter_type_of_level:
                    return filter_key
            elif len(filter_key_parts) == 3:
                filter_short_name, filter_type_of_level, filter_depth_range = filter_key_parts
                if short_name == filter_short_name and type_of_level == filter_type_of_level:
                    depth = _soil_depth(msg)
                    if depth is not None:
                        depth_top_m, depth_bottom_m = (float(x) for x in filter_depth_range.split('-'))
                        if abs(depth[0] - depth_top_m) < 0.01 and abs(depth[1] - depth_bottom_m) < 0.01:
                            return filter_key
        return None

    def _build_variable_index(self: "GribDataset", 
                              filter_keys: Optional[Sequence[str]]) -> None:
        """
        This method builds the variable index by grouping GRIB messages based on composite keys derived from their attributes. It iterates through all GRIB messages, constructs a composite key for each message based on its `shortName` and `typeOfLevel`, and optionally checks against provided filter keys to include only matching messages. For soil layer messages, it also incorporates depth information into the composite key. The grouped messages are then used to create `_GribVariable` instances, which are stored in the `self.variables` dictionary with the composite key as the variable name. This indexing allows for efficient access to variables based on their attributes while supporting optional filtering. 

        Parameters:
            filter_keys (Optional[Sequence[str]]): An optional sequence of composite filter keys to select specific variables. If provided, only messages matching these keys will be included in the variable index. 

        Returns:
            None
        """
        message_groups_by_composite_key: Dict[str, List[Any]] = {}

        for msg in self._all_msgs:
            short_name = msg.shortName
            type_of_level = msg.typeOfLevel

            if filter_keys:
                composite_variable_key = self._msg_matches_filter(msg, filter_keys)
                if composite_variable_key is None:
                    continue
            else:
                depth = _soil_depth(msg) if type_of_level == 'depthBelowLandLayer' else None
                if depth is not None:
                    composite_variable_key = f'{short_name}:{type_of_level}:{depth[0]}-{depth[1]}'
                else:
                    composite_variable_key = f'{short_name}:{type_of_level}'

            message_groups_by_composite_key.setdefault(composite_variable_key, []).append(msg)

        # Sort isobaric groups by pressure level (ascending)
        for composite_variable_key, grouped_messages in message_groups_by_composite_key.items():
            if 'isobaricInhPa' in composite_variable_key:
                grouped_messages.sort(key=lambda grib_msg: grib_msg.level)
            self.variables[composite_variable_key] = _GribVariable(grouped_messages, composite_variable_key)

    def _build_dimensions(self: "GribDataset") -> Dict[str, _Dimension]:
        """
        This method constructs the dimensions mapping for the dataset based on the available variables. It always includes 'latitude' and 'longitude' dimensions derived from the lat/lon grids of the first GRIB message. If any variable represents isobaric levels, an additional 'isobaricInhPa' dimension is added with a size corresponding to the number of levels. The resulting dimensions are stored in a dictionary mapping dimension names to `_Dimension` instances, which can be used for consistent access to dimension sizes throughout the dataset. 

        Parameters:
            None

        Returns:
            Dict[str, _Dimension]: A dictionary mapping dimension names (e.g., 'latitude', 'longitude', 'isobaricInhPa') to `_Dimension` instances containing their sizes. 
        """
        dimensions: Dict[str, _Dimension] = {
            'latitude': _Dimension('latitude', self._nlat),
            'longitude': _Dimension('longitude', self._nlon),
        }
        # Check for any isobaric variable to determine level count
        for variable_key, grib_variable in self.variables.items():
            if 'isobaricInhPa' in variable_key and grib_variable.ndim == 3:
                dimensions['isobaricInhPa'] = _Dimension('isobaricInhPa', len(grib_variable._messages))
                break
        return dimensions

    def get_latitudes(self: "GribDataset") -> np.ndarray:
        """
        This method returns the 1-D latitude coordinate array for the dataset. The array is derived from the first GRIB message's lat/lon grid and represents the latitude values corresponding to each row in the 2-D field data. The returned NumPy array has shape ``(nlat,)``, providing the latitude coordinates in degrees for the dataset. 

        Parameters:
            None

        Returns:
            numpy.ndarray: 1-D array of latitude values in degrees. 
        """
        return self._latitudes

    def get_longitudes(self: "GribDataset") -> np.ndarray:
        """
        This method returns the 1-D longitude coordinate array for the dataset. The array is derived from the first GRIB message's lat/lon grid and represents the longitude values corresponding to each column in the 2-D field data. The returned NumPy array has shape ``(nlon,)``, providing the longitude coordinates in degrees for the dataset. 

        Parameters:
            None

        Returns:
            numpy.ndarray: 1-D array of longitude values in degrees.
        """
        return self._longitudes

    def get_pressure_levels(self: "GribDataset") -> Optional[np.ndarray]:
        """
        This method returns the 1-D array of pressure levels in hPa for any isobaric variables present in the dataset. It checks the indexed variables for any that represent isobaric levels (identified by 'isobaricInhPa' in their composite key) and extracts the pressure level from each associated GRIB message. The resulting array contains the pressure levels corresponding to each vertical level of the isobaric variable. If no isobaric variables are found, the method returns `None` to indicate that pressure level information is not available. 

        Parameters:
            None

        Returns:
            Optional[numpy.ndarray]: 1-D array of pressure levels in hPa if isobaric variables are present, or `None` if not available. 
        """
        for variable_key, grib_variable in self.variables.items():
            if 'isobaricInhPa' in variable_key and grib_variable.ndim == 3:
                return np.array([float(grib_msg.level) for grib_msg in grib_variable._messages])
        return None

    @property
    def valid_date(self: "GribDataset") -> Optional[datetime.datetime]:
        """
        This property returns the valid datetime in UTC for the dataset, as reported by the first GRIB message. The valid date represents the time for which the forecast or analysis data is valid. If the valid date is not present in the GRIB messages, this property will return `None`. The returned value is a `datetime.datetime` object in UTC timezone, allowing for consistent time handling across the dataset. 

        Parameters:
            None 

        Returns:
            Optional[datetime.datetime]: The valid datetime in UTC, or `None` if not available. 
        """
        return self._valid_date

    @property
    def data_date(self: "GribDataset") -> Optional[int]:
        """
        This property returns the dataset's `dataDate` integer as reported by the first GRIB message. The `dataDate` typically represents the date when the data was generated or analyzed, formatted as an integer in the form YYYYMMDD. If the `dataDate` is not present in the GRIB messages, this property will return `None`. This metadata integer can be useful for tracking the generation time of the data and for organizing datasets based on their analysis dates. 

        Parameters:
            None

        Returns:
            Optional[int]: Integer representing the data date (e.g., 20231101) or `None` if not available. 
        """
        return self._data_date

    @property
    def data_time(self: "GribDataset") -> Optional[int]:
        """
        This property returns the dataset's `dataTime` integer as reported by the first GRIB message. The `dataTime` typically represents the time when the data was generated or analyzed, formatted as an integer in the form HHMM (e.g., 0, 600, 1200). If the `dataTime` is not present in the GRIB messages, this property will return `None`. This metadata integer can be useful for tracking the generation time of the data and for organizing datasets based on their analysis times. 

        Parameters:
            None

        Returns:
            Optional[int]: Integer representing the data time (e.g., 0, 600, 1200) or `None` if not available.
        """
        return self._data_time

    def __enter__(self: "GribDataset") -> "GribDataset":
        """
        This method allows the `GribDataset` to be used as a context manager. When entering the context, it simply returns the instance itself, allowing users to work with the dataset within a `with` block. The context manager protocol ensures that resources are properly managed, and the corresponding `__exit__` method will handle cleanup when exiting the context. 

        Parameters:
            None 

        Returns:
            GribDataset: The instance of the dataset adapter to be used within the context.
        """
        return self

    def __exit__(self: "GribDataset", 
                 *exc: Any) -> None:
        """
        This method is called when exiting the context of a `with` block. It ensures that the underlying pygrib file handle is closed properly by calling the `close()` method. Any exceptions raised during the close operation are suppressed to allow for safe cleanup without propagating errors during finalization. This makes the context manager usage of `GribDataset` robust and ensures that resources are released even if an error occurs within the block. 

        Parameters:
            exc (Any): Exception information if an exception was raised within the context block. This is ignored in this implementation as we want to ensure cleanup regardless of exceptions. 

        Returns:
            None
        """
        self.close()

    def close(self: "GribDataset") -> None:
        """
        This method explicitly closes the underlying pygrib file handle to release resources. It attempts to call the `close()` method on the pygrib object, and any exceptions that occur during this process are caught and ignored to ensure that the method does not raise errors during cleanup. This allows users to safely call `close()` without needing to handle potential exceptions, making it easier to manage resources when working with GRIB datasets. 

        Parameters:
            None

        Returns:
            None
        """
        try:
            self._grbs.close()
        except Exception:
            pass

    def __repr__(self: "GribDataset") -> str:
        """
        This method returns a human-readable string representation of the `GribDataset` instance. It includes the file path of the GRIB2 file and the number of variables indexed in the dataset. This representation provides a concise summary of the dataset's contents and can be useful for debugging and logging purposes when working with GRIB datasets. 

        Parameters:
            None

        Returns:
            str: Human-readable adapter representation.
        """
        return f'GribDataset({self._filepath!r}, nvars={len(self.variables)})'
