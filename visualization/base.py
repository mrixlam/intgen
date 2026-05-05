#!/usr/bin/env python3

"""
IntGen Data Visualization Module: Base visualization utilities for intgen.

This module provides foundational functions and a base class for creating visualizations of meteorological data processed by intgen. It includes utilities for formatting latitude and longitude values, parsing timestamps, detecting file endianness, and safely handling geographic projections when creating plots. The `BaseVisualizer` class serves as a starting point for more specialized visualizers that can be built on top of it, providing common functionality such as figure creation and extent setting while gracefully degrading in environments without Cartopy support. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, BinaryIO, Dict
import numpy as np
import matplotlib.pyplot as plt
import struct
import re

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None

SENTINEL_THRESHOLD = 1e10


def convert_to_float(input_value: Any) -> Optional[float]:
    """
    This function attempts to convert the given input value to a float. It handles various types of input, including `None`, strings, and numeric types. If the input is `None`, it returns `None`. If the input can be successfully converted to a float, it returns the converted value. If any exception occurs during the conversion process (such as a `ValueError` when trying to convert a non-numeric string), the function catches the exception and returns `None` instead. This allows for robust handling of different input types while ensuring that invalid inputs do not cause unhandled exceptions in the calling code. 

    Parameters:
        input_value (Any): The value to be converted to a float. This can be of any type, including `None`, strings, integers, or floats. The function will attempt to convert it to a float if possible. 

    Returns:
        Optional[float]: The converted float value if the conversion is successful, or `None` if the input is `None` or if any exception occurs during conversion. This allows the calling code to easily check for valid float values while gracefully handling invalid inputs. 
    """
    try:
        if input_value is None:
            return None
        return float(input_value)
    except Exception:
        return None


def format_latitude(value: float, 
                    pos: Any) -> str:
    """
    This function formats a latitude value for axis tick labels by appending an N (North) or S (South) suffix based on the sign of the input value. It takes a floating-point latitude value and a position index (which is not used in the formatting logic but is included for compatibility with matplotlib's formatter API). The function returns a string representation of the latitude with one decimal place followed by the appropriate directional suffix, making it suitable for use as tick labels on a plot. For example, an input of 45.0 would return "45.0°N", while an input of -12.3 would return "12.3°S". 

    Parameters:
        value (float): The latitude value in degrees that needs to be formatted. Positive values indicate north latitude, while negative values indicate south latitude.
        pos (Any): A position index provided by matplotlib's formatter API, which is not utilized in this function but is required for compatibility with the expected signature of a formatter function. 

    Returns:
        str: A formatted string representing the latitude value with one decimal place and an N or S suffix to indicate the direction. For example, "45.0°N" for a positive value and "12.3°S" for a negative value. 
    """
    direction = 'N' if value >= 0 else 'S'
    return f"{abs(value):.1f}°{direction}"


def format_longitude(value: float, 
                     pos: Any) -> str:
    """
    This function formats a longitude value for axis tick labels by appending an E (East) or W (West) suffix based on the sign of the input value. It takes a floating-point longitude value and a position index (which is not used in the formatting logic but is included for compatibility with matplotlib's formatter API). The function returns a string representation of the longitude with one decimal place followed by the appropriate directional suffix, making it suitable for use as tick labels on a plot. For example, an input of 45.0 would return "45.0°E", while an input of -12.3 would return "12.3°W". 

    Parameters:
        value (float): The longitude value in degrees that needs to be formatted. Positive values indicate east longitude, while negative values indicate west longitude.
        pos (Any): A position index provided by matplotlib's formatter API, which is not utilized in this function but is required for compatibility with the expected signature of a formatter function. 

    Returns:
        str: A formatted string representing the longitude value with one decimal place and an E or W suffix to indicate the direction. For example, "45.0°E" for a positive value and "12.3°W" for a negative value. 
    """
    direction = 'E' if value >= 0 else 'W'
    return f"{abs(value):.1f}°{direction}"


def format_timestamp_yyyymmddThh(ts: Any) -> str:
    """
    This function attempts to parse and format a timestamp from various input formats into a standardized `yyyymmddThh` string format. It uses regular expressions to identify patterns in the input that correspond to year, month, day, and hour components. If a recognizable pattern is found, it constructs the output string accordingly. If no valid pattern can be extracted, it falls back to a best-effort approach by removing colons and replacing spaces with underscores in the original input string. This allows for flexible handling of different timestamp formats while still providing a consistent output when possible. 

    Parameters:
        ts (Any): The input timestamp value, which can be in various formats such as a string, datetime object, or numeric representation. The function will attempt to parse this input to extract date and time components for formatting. 

    Returns:
        str: A string representing the formatted timestamp in `yyyymmddThh` format if parsing is successful, or a modified version of the original input with colons replaced by underscores and spaces replaced by underscores if parsing fails. 
    """
    if not ts:
        return ''
    timestamp_string = str(ts)
    timestamp_match = re.search(r"(\d{4})[-]?(\d{2})[-]?(\d{2})[T_\s-]?(\d{2})", timestamp_string)
    if timestamp_match:
        return f"{timestamp_match.group(1)}{timestamp_match.group(2)}{timestamp_match.group(3)}T{timestamp_match.group(4)}"
    timestamp_match = re.search(r"(\d{8}).*?(\d{2})", timestamp_string)
    if timestamp_match:
        return f"{timestamp_match.group(1)}T{timestamp_match.group(2)}"
    digit_sequence = ''.join(re.findall(r"\d+", timestamp_string))
    if len(digit_sequence) >= 10:
        return digit_sequence[:8] + 'T' + digit_sequence[8:10]
    if len(digit_sequence) >= 8:
        return digit_sequence[:8] + 'T00'
    return timestamp_string.replace(':', '_').replace(' ', '_')


def detect_endian(f: BinaryIO) -> str:
    """
    This function attempts to determine the endianness of a binary file by reading the first four bytes and interpreting them as both big-endian and little-endian integers. It checks if either interpretation yields a plausible value (between 1 and 100) that could represent a valid grid dimension or parameter. If the big-endian interpretation is valid, it returns '>'; if the little-endian interpretation is valid, it returns '<'. If neither interpretation is valid or if there are issues reading the bytes, it defaults to returning '>' for big-endian. This heuristic approach allows for a best-effort guess at the file's endianness based on common patterns in binary data structures used in meteorological datasets. 

    Parameters:
        f (BinaryIO): A file-like object opened in binary mode, positioned at the beginning of the file. The function will read the first four bytes from this file to analyze the endianness. 

    Returns:
        str: A string indicating the detected endianness of the file. It returns '>' for big-endian, '<' for little-endian, or defaults to '>' if detection is inconclusive. 
    """
    file_position = f.tell()
    first_four_bytes = f.read(4)
    f.seek(file_position)
    if not first_four_bytes or len(first_four_bytes) < 4:
        return '>'
    try:
        big_endian_value = struct.unpack('>' + 'i', first_four_bytes)[0]
        little_endian_value = struct.unpack('<' + 'i', first_four_bytes)[0]
        if 0 < big_endian_value <= 100:
            return '>'
        if 0 < little_endian_value <= 100:
            return '<'
    except Exception:
        pass
    return '>'


def read_start_location(p: bytes) -> str:
    """
    This function attempts to read the starting location string from the first 8 bytes of the provided projection payload. It decodes the bytes using UTF-8 encoding, replacing any invalid byte sequences with a placeholder character. After decoding, it strips any trailing whitespace from the resulting string. If any exceptions occur during this process (such as decoding errors or if the payload is too short), the function catches the exception and returns an empty string instead. This allows for robust handling of projection payloads that may not conform to expected formats while still providing a best-effort attempt to extract the starting location information when available. 

    Parameters:
        p (bytes): The raw bytes representing the projection payload, from which the starting location string is to be extracted. The function expects that the first 8 bytes of this payload may contain the starting location information encoded in UTF-8 format. 

    Returns:
        str: The decoded starting location string with trailing whitespace removed. If the payload is invalid or an error occurs during decoding, an empty string is returned instead. 
    """
    try:
        return p[0:8].decode('utf-8', 'replace').rstrip()
    except Exception:
        return ''


def parse_proj(payload: bytes, 
               iproj: int, 
               endian: str = '>') -> Dict[str, Any]:
    """
    This function parses the raw projection payload bytes from an intermediate file record based on the provided projection index code (`iproj`) and byte-order marker (`endian`). It attempts to extract relevant projection parameters such as starting location, latitude, longitude, grid spacing, and earth radius according to the expected layout for each `iproj` value. If the payload is empty or does not conform to the expected structure for the given `iproj`, the function returns a dictionary containing the raw payload under the key 'raw'. Otherwise, it returns a dictionary mapping parameter names to their parsed values, which can be used for further processing or visualization. 

    Parameters:
        payload (bytes): The raw bytes representing the projection parameters from the intermediate file record.
        iproj (int): The projection index code that determines how to interpret the payload structure and which parameters to extract.
        endian (str): A string indicating the byte order ('>' for big-endian or '<' for little-endian) to use when unpacking the binary data. The default is '>' for big-endian. 

    Returns:
        Dict[str, Any]: A dictionary containing the parsed projection parameters based on the `iproj` code. If parsing fails or the payload is invalid, the dictionary will contain a single key 'raw' with the original payload bytes as its value. Otherwise, it will include keys such as 'startloc', 'startlat', 'startlon', 'delta_latitude', 'delta_longitude', 'grid_spacing_x', 'grid_spacing_y', 'central_longitude', 'standard_parallel_1', 'standard_parallel_2', and 'earth_radius' with their corresponding parsed values. 
    """
    if not payload:
        return {}

    parsed_values: Dict[str, Any] = {}

    try:
        if iproj in (0, 4):
            if len(payload) < 8 + 5 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            unpacked_floats = struct.unpack(endian + '5f', payload[8:8 + 5 * 4])
            parsed_values.update(startloc=startloc, startlat=unpacked_floats[0], startlon=unpacked_floats[1], delta_latitude=unpacked_floats[2], delta_longitude=unpacked_floats[3], earth_radius=unpacked_floats[4])
        elif iproj == 3:
            if len(payload) < 8 + 6 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            unpacked_floats = struct.unpack(endian + '6f', payload[8:8 + 6 * 4])
            parsed_values.update(startloc=startloc, startlat=unpacked_floats[0], startlon=unpacked_floats[1], grid_spacing_x=unpacked_floats[2], grid_spacing_y=unpacked_floats[3], standard_parallel_1=unpacked_floats[4], earth_radius=unpacked_floats[5])
        elif iproj == 1:
            if len(payload) < 8 + 8 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            unpacked_floats = struct.unpack(endian + '8f', payload[8:8 + 8 * 4])
            parsed_values.update(startloc=startloc, startlat=unpacked_floats[0], startlon=unpacked_floats[1], grid_spacing_x=unpacked_floats[2], grid_spacing_y=unpacked_floats[3], central_longitude=unpacked_floats[4], standard_parallel_1=unpacked_floats[5], standard_parallel_2=unpacked_floats[6], earth_radius=unpacked_floats[7])
        elif iproj == 2:
            if len(payload) < 8 + 7 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            unpacked_floats = struct.unpack(endian + '7f', payload[8:8 + 7 * 4])
            parsed_values.update(startloc=startloc, startlat=unpacked_floats[0], startlon=unpacked_floats[1], grid_spacing_x=unpacked_floats[2], grid_spacing_y=unpacked_floats[3], central_longitude=unpacked_floats[4], standard_parallel_1=unpacked_floats[5], earth_radius=unpacked_floats[6])
        else:
            return {'raw': payload}
    except Exception:
        return {'raw': payload}

    try:
        from intgen.projection import projection_mapping

        projection_object = projection_mapping(
            iproj,
            parsed_values.get('startloc', ''),
            parsed_values.get('startlat', 0.0),
            parsed_values.get('startlon', 0.0),
            parsed_values.get('delta_latitude', 0.0),
            parsed_values.get('delta_longitude', 0.0),
            parsed_values.get('grid_spacing_x', 0.0),
            parsed_values.get('grid_spacing_y', 0.0),
            parsed_values.get('central_longitude', 0.0),
            parsed_values.get('standard_parallel_1', 0.0),
            parsed_values.get('standard_parallel_2', 0.0),
            parsed_values.get('earth_radius', 0.0),
        )
    except Exception:
        return parsed_values

    output_params: Dict[str, Any] = {}
    
    try:
        startloc_value = getattr(projection_object, 'startloc', None)
        if startloc_value is None:
            output_params['startloc'] = ''
        elif hasattr(startloc_value, 'value'):
            output_params['startloc'] = startloc_value.value
        else:
            output_params['startloc'] = str(startloc_value)
    except Exception:
        pass

    for key in ('startlat', 'startlon', 'delta_latitude', 'delta_longitude', 'grid_spacing_x', 'grid_spacing_y', 'central_longitude', 'standard_parallel_1', 'standard_parallel_2', 'earth_radius'):
        if hasattr(projection_object, key):
            try:
                output_params[key] = getattr(projection_object, key)
            except Exception:
                pass

    return output_params


class BaseVisualizer:
    """ Base class for visualization utilities in intgen. """

    def __init__(self: "BaseVisualizer", 
                 figsize: Tuple[int, int] = (16, 10)) -> None:
        """ 
        This constructor initializes the `BaseVisualizer` instance with a specified figure size for plotting. The `figsize` parameter is a tuple that defines the width and height of the figure in inches, and it defaults to (16, 10) if not provided. This allows for consistent sizing of visualizations across different plots created using this base class. The constructor does not perform any additional setup beyond storing the `figsize` attribute for use in figure creation methods. 

        Parameters:
            figsize (Tuple[int, int]): A tuple specifying the width and height of the figure in inches. The default value is (16, 10), which provides a reasonably large canvas for visualizations while maintaining a common aspect ratio. Users can customize this value when instantiating the `BaseVisualizer` to suit their specific visualization needs or preferences.

        Returns:
            None 
        """
        self.figsize = figsize

    def _create_figure(self: "BaseVisualizer", 
                       use_cartopy: bool = True):
        """
        This method creates a matplotlib figure and axes object, optionally using a Cartopy projection if the library is available and `use_cartopy` is set to `True`. It checks for the presence of Cartopy and creates a GeoAxes with a Plate Carree projection if possible; otherwise, it falls back to creating a standard Axes. The method returns the created figure and axes objects for use in plotting. 

        Parameters:
            use_cartopy (bool): A flag indicating whether to attempt to use Cartopy for creating a GeoAxes. If `True` and Cartopy is available, the axes will be created with a Plate Carree projection. If `False` or if Cartopy is not available, a standard Axes will be created without any geographic projection. 

        Returns:
            Tuple[Any, Any]: A tuple containing the created figure and axes objects. The type of the axes object may vary depending on whether Cartopy is used, but it will be compatible with standard matplotlib plotting functions. 
        """
        if use_cartopy and ccrs is not None:
            fig, ax = plt.subplots(figsize=self.figsize, subplot_kw={"projection": ccrs.PlateCarree()})
        else:
            fig, ax = plt.subplots(figsize=self.figsize)
        return fig, ax

    def _safe_coastlines(self: "BaseVisualizer", 
                         ax: Any) -> None:
        """
        This method attempts to draw coastlines on the provided axes object if it supports the `coastlines` method, which is typically available on Cartopy GeoAxes. It first checks if the `coastlines` method exists and is callable on the axes object. If so, it tries to call `coastlines` with a specified resolution of "110m" for better performance, and if that raises a `TypeError` (indicating that the method does not accept a resolution argument), it falls back to calling `coastlines()` without arguments. Any exceptions raised during these calls are caught and suppressed to ensure that the absence of Cartopy support or issues with drawing coastlines do not cause the visualization process to fail. 

        Parameters:
            ax (Any): The axes object on which to attempt drawing coastlines. 

        Returns:
            None
        """
        coastlines_method = getattr(ax, "coastlines", None)
        if callable(coastlines_method):
            try:
                coastlines_method(resolution="110m")
            except TypeError:
                try:
                    coastlines_method()
                except Exception:
                    pass
            except Exception:
                pass

    def _safe_set_extent(self: "BaseVisualizer", 
                         ax: Any, 
                         extent: Sequence[float], 
                         dlon: Optional[float] = None, 
                         dlat: Optional[float] = None) -> None:
        """
        This method attempts to set the geographic extent of the provided axes object using the given extent and optional grid spacing parameters. It first checks if the axes object has a callable `set_extent` method, and if so, it tries to parse the extent values as floats. If the longitude or latitude range is very small (less than 1e-9), it applies a small expansion to ensure that the extent is visible on the plot. Finally, it calls `set_extent` with the calculated bounds, specifying the coordinate reference system if Cartopy is available. Any exceptions raised during this process are caught and suppressed to allow for graceful degradation in environments without Cartopy support or when extent values are invalid.

        Parameters:
            ax (Any): The axes object on which to set the extent.
            extent (Sequence[float]): A sequence of four float values representing the geographic extent in the order (west, east, south, north).
            dlon (Optional[float]): Optional longitude spacing used to determine expansion if the longitude range is very small.
            dlat (Optional[float]): Optional latitude spacing used to determine expansion if the latitude range is very small. 

        Returns:
            None
        """
        set_extent_fn = getattr(ax, "set_extent", None)
        if not callable(set_extent_fn):
            return
        try:
            west_bound, east_bound, south_bound, north_bound = map(float, extent)
        except Exception:
            return

        try:
            longitude_expansion_epsilon = float(abs(dlon)) if (dlon is not None and not np.isnan(dlon) and abs(dlon) > 0) else 0.01
        except Exception:
            longitude_expansion_epsilon = 0.01
        try:
            latitude_expansion_epsilon = float(abs(dlat)) if (dlat is not None and not np.isnan(dlat) and abs(dlat) > 0) else 0.01
        except Exception:
            latitude_expansion_epsilon = 0.01

        if abs(east_bound - west_bound) < 1e-9:
            expansion_amount = max(longitude_expansion_epsilon * 0.5, 0.005)
            west_bound -= expansion_amount
            east_bound += expansion_amount
        if abs(north_bound - south_bound) < 1e-9:
            expansion_amount = max(latitude_expansion_epsilon * 0.5, 0.005)
            south_bound -= expansion_amount
            north_bound += expansion_amount

        try:
            if ccrs is not None:
                try:
                    set_extent_fn([west_bound, east_bound, south_bound, north_bound], crs=ccrs.PlateCarree())
                except TypeError:
                    set_extent_fn([west_bound, east_bound, south_bound, north_bound])
            else:
                set_extent_fn([west_bound, east_bound, south_bound, north_bound])
        except Exception:
            pass

    def _extract_grid_params(self: "BaseVisualizer",
                             header: Dict[str, Any],
                             arr: np.ndarray,) -> Tuple[Optional[float], Optional[float],Optional[float], Optional[float],int, int,Optional[Tuple[float, float, float, float]],]:
        """
        This method extracts grid parameters from the provided header dictionary and data array. It attempts to retrieve the starting longitude, starting latitude, grid spacing in longitude and latitude, and the number of grid points in each direction. If any of the required parameters are missing from the header, it uses fallback values based on the shape of the data array. If sufficient information is available to determine the grid extent, it calculates the geographic bounds (west, east, south, north) based on the starting location and grid spacing. The method returns a tuple containing all extracted parameters along with the calculated extent if possible. 

        Parameters:
            header (Dict[str, Any]): A dictionary containing metadata about the grid, which may include keys such as "startlon", "startlat", "delta_longitude", "delta_latitude", "nx", and "ny".
            arr (np.ndarray): The data array representing the grid values, which can be used to infer dimensions if not explicitly provided in the header. 

        Returns:
            Tuple[Optional[float], Optional[float], Optional[float], Optional[float], int, int, Optional[Tuple[float, float, float, float]]]: A tuple containing the starting longitude, starting latitude, grid spacing in longitude, grid spacing in latitude, number of grid points in longitude, number of grid points in latitude, and the calculated extent (west, east, south, north) if sufficient information is available; otherwise, the extent will be `None`. 
        """
        dlon = convert_to_float(header.get("delta_longitude"))
        dlat = convert_to_float(header.get("delta_latitude"))
        start_lon = convert_to_float(header.get("startlon"))
        start_lat = convert_to_float(header.get("startlat"))
        nx = int(header.get("nx") or arr.shape[1])
        ny = int(header.get("ny") or arr.shape[0])
        extent = None
        if all(v is not None for v in (start_lon, start_lat, dlon, dlat)):
            startloc = header.get("startloc") or ""
            if startloc.upper().startswith("SW"):
                west = start_lon
                east = start_lon + dlon * nx
                south = start_lat
                north = start_lat + dlat * ny
            else:
                west = start_lon - 0.5 * dlon
                east = start_lon + (nx - 0.5) * dlon
                south = start_lat - 0.5 * dlat
                north = start_lat + (ny - 0.5) * dlat
            lat_min = south if south <= north else north
            lat_max = north if south <= north else south
            extent = (west, east, lat_min, lat_max)
        return start_lon, start_lat, dlon, dlat, nx, ny, extent

    def _build_grid_edges(self: "BaseVisualizer",
                          start_lon: float,
                          start_lat: float,
                          dlon: float,
                          dlat: float,
                          nx: int,
                          ny: int,
                          startloc: str,) -> Tuple[np.ndarray, np.ndarray]:
        """
        This method builds the longitude and latitude edge arrays for a grid based on the provided starting location, grid spacing, number of grid points, and starting location convention. It checks the `startloc` parameter to determine whether the starting point represents the southwest corner of the grid (cell corner convention) or the center of the first cell (cell center convention). Based on this, it calculates the longitude and latitude edges accordingly using NumPy's `arange` function to generate evenly spaced values. The resulting edge arrays can be used for plotting or further analysis of the grid data. 

        Parameters:
            start_lon (float): The starting longitude of the grid, which serves as a reference point for calculating the longitude edges.
            start_lat (float): The starting latitude of the grid, which serves as a reference point for calculating the latitude edges.
            dlon (float): The grid spacing in longitude, which determines how far apart the longitude edges are spaced.
            dlat (float): The grid spacing in latitude, which determines how far apart the latitude edges are spaced.
            nx (int): The number of grid points in the longitude direction, which is used to calculate the total extent of the grid in longitude.
            ny (int): The number of grid points in the latitude direction, which is used to calculate the total extent of the grid in latitude.
            startloc (str): A string indicating the starting location convention. If it starts with "SW", it indicates that the starting point represents the southwest corner of the grid; otherwise, it indicates that the starting point represents the center of the first cell. 

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing two NumPy arrays: the first array represents the longitude edges of the grid, and the second array represents the latitude edges of the grid. The edges are calculated based on the starting location and grid spacing according to the specified convention. 
        """
        if startloc.upper().startswith("SW"):
            lon_edges = start_lon + dlon * np.arange(0, nx + 1)
            lat_edges = start_lat + dlat * np.arange(0, ny + 1)
        else:
            lon_edges = (start_lon - 0.5 * dlon) + dlon * np.arange(0, nx + 1)
            lat_edges = (start_lat - 0.5 * dlat) + dlat * np.arange(0, ny + 1)
        return lon_edges, lat_edges

    def _add_colorbar(self: "BaseVisualizer", 
                      fig: Any, 
                      ax: Any, 
                      artist: Any, 
                      units: str) -> None:
        """
        This method adds a horizontal colorbar to the provided axes based on the given mappable artist (such as an image or contour set) and labels it with the specified units. It uses the `fig.colorbar()` function to create the colorbar, specifying the orientation, fraction, and padding to ensure it is well-positioned relative to the main plot. The method then sets the label of the colorbar to the provided `units` string for clarity. This helper is designed to be called after plotting data on the axes, allowing for consistent and informative colorbars across different visualizations. 

        Parameters:
            fig (Any): The matplotlib figure object to which the colorbar will be added.
            ax (Any): The axes object that the colorbar will be associated with.
            artist (Any): The mappable artist (e.g., image or contour set) that the colorbar will represent.
            units (str): The label for the colorbar indicating the units of the data being visualized.

        Returns:
            None
        """
        colorbar = fig.colorbar(artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
        colorbar.set_label(units)

    def _save_figure(self: "BaseVisualizer", 
                     fig: Any, 
                     output_file_path: str) -> None:
        """ 
        This method attempts to save a matplotlib figure to the specified file path while applying layout adjustments to ensure the figure is well-formatted. It first tries to call `fig.tight_layout()` with a specific rectangle to adjust the layout, and if that fails, it falls back to calling `plt.tight_layout()`. It also attempts to adjust the subplot parameters to set the top margin. Finally, it saves the figure using `plt.savefig()` with a specified DPI and closes the figure to free resources. The method is designed to be robust against exceptions that may arise during layout adjustments, ensuring that the figure is saved even if some layout operations fail.

        Parameters:
            fig (Any): The matplotlib figure object to be saved.
            output_file_path (str): The file path where the figure should be saved.

        Returns:
            None
        """
        try:
            fig.tight_layout(rect=(0, 0, 1, 0.92))
        except Exception:
            try:
                plt.tight_layout()
            except Exception:
                pass
        try:
            fig.subplots_adjust(top=0.92)
        except Exception:
            pass
        plt.savefig(output_file_path, dpi=150)
        plt.close()
