#!/usr/bin/env python3

"""
Intermediate-file processing helpers.

Provides functions/classes to read Fortran-style intermediate files
and yield (array, header) tuples. This keeps file I/O and parsing
separate from plotting responsibilities.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from typing import Iterator, Tuple, BinaryIO, Optional, Dict, Any, Iterable
import numpy as np
import struct
from netCDF4 import Dataset

from .base import parse_proj, SENTINEL_THRESHOLD, convert_to_float


class IntermediateProcessor:
    """Processor for WPS-style intermediate binary files.

    Use `iterate_fields(path)` to iterate (arr, header) for each field.
    """

    @staticmethod
    def detect_endian(f: BinaryIO) -> str:
        """
        Detect the byte-order (endianness) of a binary intermediate file.

        Reads 4 bytes at the current file cursor and attempts to interpret the
        bytes as a 32-bit integer in both big-endian and little-endian formats.
        The method restores the file cursor before returning, so callers can
        safely use it without repositioning. Returns '>' for big-endian or
        '<' for little-endian when a plausible size marker is detected.

        Parameters:
            f (BinaryIO): Open binary file object positioned where endianness check should begin.

        Returns:
            str: Endianness marker '>' (big-endian) or '<' (little-endian).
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

    @staticmethod
    def read_record(f: BinaryIO, 
                    endian: str) -> Optional[bytes]:
        """
        Read a single Fortran-style record from a binary file.

        Reads the leading 4-byte unsigned length, reads the payload of that
        size, verifies the trailing 4-byte length matches the leading one,
        and returns the payload bytes. Raises EOFError on truncated reads or
        ValueError on mismatched length markers.

        Parameters:
            f (BinaryIO): Open binary file object positioned at the start of a record.
            endian (str): Byte-order marker ('<' or '>') used to interpret the length markers.

        Returns:
            Optional[bytes]: The record payload bytes, or None when EOF is reached.
        """
        length_header_bytes = f.read(4)
        if not length_header_bytes:
            return None
        if len(length_header_bytes) < 4:
            raise EOFError('Unexpected EOF reading record length')
        record_size = struct.unpack(endian + 'I', length_header_bytes)[0]
        payload = f.read(record_size)
        if len(payload) != record_size:
            raise EOFError('Truncated record payload')
        trailing_length_bytes = f.read(4)
        if len(trailing_length_bytes) < 4:
            raise EOFError('Truncated record trailing length')
        trailing_size = struct.unpack(endian + 'I', trailing_length_bytes)[0]
        if trailing_size != record_size:
            raise ValueError('Record length markers do not match')
        return payload

    @staticmethod
    def parse_primary(payload: bytes, 
                      endian: str) -> Dict[str, Any]:
        """
        Parse the primary header payload from an intermediate file record.

        Extracts date, forecast lead, mapping source, field name, units,
        description, vertical level, grid dimensions, and projection index
        from the primary header payload bytes. Raises ValueError if the
        payload is too short to contain the expected header.

        Parameters:
            payload (bytes): Raw primary header payload as bytes.
            endian (str): Byte-order marker used to unpack numeric fields.

        Returns:
            Dict[str, Any]: Dictionary with parsed primary header fields:
                `hdate`, `xfcst`, `map_source`, `field`, `units`, `desc`,
                `xlvl`, `nx`, `ny`, `iproj`.
        """
        if payload is None or len(payload) < 156:
            raise ValueError('Primary header too short')
        hdate = payload[0:24].decode('utf-8', 'replace').rstrip()
        xfcst = struct.unpack(endian + 'f', payload[24:28])[0]
        map_source = payload[28:60].decode('utf-8', 'replace').rstrip()
        field = payload[60:69].decode('utf-8', 'replace').rstrip()
        units = payload[69:94].decode('utf-8', 'replace').rstrip()
        desc = payload[94:140].decode('utf-8', 'replace').rstrip()
        xlvl = struct.unpack(endian + 'f', payload[140:144])[0]
        nx = struct.unpack(endian + 'i', payload[144:148])[0]
        ny = struct.unpack(endian + 'i', payload[148:152])[0]
        iproj = struct.unpack(endian + 'i', payload[152:156])[0]
        return {
            'hdate': hdate,
            'xfcst': xfcst,
            'map_source': map_source,
            'field': field,
            'units': units,
            'desc': desc,
            'xlvl': xlvl,
            'nx': nx,
            'ny': ny,
            'iproj': iproj,
        }

    @staticmethod
    def iterate_fields(path: str, 
                       mask_sentinel: bool = True) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """
        Yield (array, header) for each field in the intermediate file.

        Iterates through Fortran-style records in the specified intermediate
        file, parsing primary headers, optional projection headers and binary
        slabs. When `mask_sentinel` is True, sentinel values above the
        configured threshold are converted to NaN. Skips malformed records
        defensively to allow robust iteration across partially corrupted files.

        Parameters:
            path (str): Path to the intermediate binary file.
            mask_sentinel (bool): Whether to convert sentinel values to NaN.

        Returns:
            Iterator[Tuple[np.ndarray, Dict[str, Any]]]: Yields tuples of the
            2-D float array (shape ny x nx) and the parsed primary header dict.
        """
        with open(path, 'rb') as f:
            endian = IntermediateProcessor.detect_endian(f)

            # consume possible version record
            first_record_bytes = IntermediateProcessor.read_record(f, endian)
            if first_record_bytes is None:
                return
            try:
                _version_flag = struct.unpack(endian + 'i', first_record_bytes)[0]
            except Exception:
                # not a version record, rewind
                f.seek(0)

            while True:
                primary_record_bytes = IntermediateProcessor.read_record(f, endian)
                if primary_record_bytes is None:
                    break

                if len(primary_record_bytes) == 4:
                    try:
                        _inline_version_flag = struct.unpack(endian + 'i', primary_record_bytes)[0]
                        primary_record_bytes = IntermediateProcessor.read_record(f, endian)
                        if primary_record_bytes is None:
                            break
                    except Exception:
                        pass

                try:
                    primary = IntermediateProcessor.parse_primary(primary_record_bytes, endian)
                except Exception:
                    # skip malformed primary header
                    continue

                # projection header
                proj_record_bytes = IntermediateProcessor.read_record(f, endian)
                proj_info = None
                if proj_record_bytes is not None:
                    try:
                        proj_info = parse_proj(proj_record_bytes, primary['iproj'], endian) or {'raw': proj_record_bytes}
                    except Exception:
                        proj_info = {'raw': proj_record_bytes}

                # wind flag
                wind_flag_record_bytes = IntermediateProcessor.read_record(f, endian)
                if wind_flag_record_bytes is None:
                    break

                # slab
                slab_record_bytes = IntermediateProcessor.read_record(f, endian)
                if slab_record_bytes is None:
                    break

                try:
                    slab_array = np.frombuffer(slab_record_bytes, dtype=np.dtype(endian + 'f4'))
                    slab_array = slab_array.reshape((primary['ny'], primary['nx']), order='C')
                    if mask_sentinel and SENTINEL_THRESHOLD is not None:
                        slab_array = slab_array.copy()
                        slab_array[slab_array > SENTINEL_THRESHOLD] = np.nan
                except Exception:
                    # skip malformed slab
                    continue

                if proj_info and isinstance(proj_info, dict):
                    primary.update(proj_info)

                yield slab_array, primary

    @staticmethod
    def is_surface(primary: dict) -> bool:
        """
        Determine whether a primary header describes a surface field.

        Checks numeric and integer interpretations of the `xlvl` header field
        to decide if the record corresponds to a surface-level variable. The
        method tolerates strings and missing values by attempting conversion
        and falling back gracefully.

        Parameters:
            primary (dict): Parsed primary header dictionary.

        Returns:
            bool: True when the header represents a surface field, False otherwise.
        """
        try:
            xlvl_float = convert_to_float(primary.get('xlvl'))
        except Exception:
            xlvl_float = None
        try:
            if xlvl_float is not None and xlvl_float >= 200000:
                return True
        except Exception:
            pass
        try:
            xlvl_int = int(float(primary.get('xlvl', 0)))
            if xlvl_int in (2, 10):
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def is_modlevel(primary: dict) -> bool:
        """
        Determine whether a primary header represents a model/vertical level.

        Similar to `is_surface` but tests whether the `xlvl` field falls
        within the model-level range or matches known integer codes. Handles
        missing or malformed values gracefully.

        Parameters:
            primary (dict): Parsed primary header dictionary.

        Returns:
            bool: True when the header represents a model/vertical level, False otherwise.
        """
        try:
            xlvl_float = convert_to_float(primary.get('xlvl'))
        except Exception:
            xlvl_float = None
        try:
            if xlvl_float is not None and 0 < xlvl_float < 200000:
                return True
        except Exception:
            pass
        try:
            xlvl_int = int(float(primary.get('xlvl', 0)))
            if xlvl_int in (2, 10):
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def load_intermediate_field(int_path: str, 
                                target_field: str, 
                                target_level: Optional[float] = None, 
                                prefer_group: Optional[str] = None) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Convenience loader to locate and return a specific field from an intermediate file.

        Scans the given intermediate file for records matching `target_field`. If
        `target_level` is provided, an exact numeric match is returned when found.
        The `prefer_group` parameter can bias selection towards 'surface' or
        'modlevel' groups; otherwise a sensible default ordering is applied.
        Returns (None, None) when no matching field is found.

        Parameters:
            int_path (str): Path to the intermediate file to search.
            target_field (str): Field name to locate in the file.
            target_level (Optional[float]): Optional numeric vertical level to match.
            prefer_group (Optional[str]): Prefer 'surface' or 'modlevel' selection group.

        Returns:
            Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]: Tuple of the array
            and the associated primary header dictionary, or (None, None) if not found.
        """
        field_processor = IntermediateProcessor()
        matches = []

        for slab_array, primary in field_processor.iterate_fields(int_path, mask_sentinel=True):
            if primary.get('field') != target_field:
                continue
            if target_level is not None:
                try:
                    xlvl_value = primary.get('xlvl')
                    if xlvl_value is not None and abs(float(xlvl_value) - float(target_level)) < 1e-6:
                        return slab_array, primary
                except Exception:
                    pass
            matches.append((slab_array, primary))

        if not matches:
            return None, None

        if prefer_group == 'surface':
            for predicate_fn in (IntermediateProcessor.is_surface, (lambda p: True)):
                for slab_array, candidate_header in matches:
                    try:
                        if predicate_fn(candidate_header):
                            return slab_array, candidate_header
                    except Exception:
                        continue
            return matches[0]

        if prefer_group == 'modlevel':
            for predicate_fn in (IntermediateProcessor.is_modlevel, (lambda p: True)):
                for slab_array, candidate_header in matches:
                    try:
                        if predicate_fn(candidate_header):
                            return slab_array, candidate_header
                    except Exception:
                        continue
            return matches[0]

        for predicate_fn in (IntermediateProcessor.is_surface, IntermediateProcessor.is_modlevel, (lambda p: True)):
            for slab_array, candidate_header in matches:
                try:
                    if predicate_fn(candidate_header):
                        return slab_array, candidate_header
                except Exception:
                    continue
        return matches[0]



class NetCDFProcessor:
    """Simple NetCDF processing helper for the visualization module.

    Provides small convenience methods that plotting code can use to
    extract coordinate arrays and read variable slices (time/level).

    Example:
        with NetCDFProcessor(path) as nc:
            coords = nc.extract_coord_vars('sst')
            data, meta = nc.read_variable('sst', time_index=0)
    """

    def __init__(self: "NetCDFProcessor", 
                 path: str) -> None:
        """
        Initialize the NetCDFProcessor with the given dataset path.

        Parameters:
            path (str): Filesystem path to the NetCDF file to open.
        """
        self.path = path
        self.ds = Dataset(path)

    def close(self: "NetCDFProcessor") -> None:
        """
        Close the underlying NetCDF dataset if open.

        Silently ignores exceptions to make close safe to call multiple times.

        Returns:
            None
        """
        try:
            self.ds.close()
        except Exception:
            pass

    def __enter__(self: "NetCDFProcessor") -> "NetCDFProcessor":
        """
        Enter the context manager returning this processor.

        Returns:
            NetCDFProcessor: Self for use with `with` statements.
        """
        return self

    def __exit__(self: "NetCDFProcessor", 
                 exc_type: Optional[type], 
                 exc: Optional[BaseException], 
                 tb: Optional[Any]) -> None:
        """
        Exit the context manager and close the underlying dataset.

        Parameters:
            exc_type (Optional[type]): Exception type if raised, otherwise None.
            exc (Optional[BaseException]): Exception instance if raised, otherwise None.
            tb (Optional[Any]): Traceback object if an exception was raised.

        Returns:
            None
        """
        self.close()

    @staticmethod
    def _find_variable(ds: Dataset, 
                       candidates: Iterable[str]) -> Optional[str]:
        """
        Find the first variable name in the dataset matching candidate names.

        Iterates candidate names and returns the first one that exists in the
        dataset's `variables` mapping. Returns `None` if no candidates match.

        Parameters:
            ds (Dataset): Open NetCDF dataset.
            candidates (Iterable[str]): Candidate variable names to search for.

        Returns:
            Optional[str]: The first matching variable name or `None`.
        """
        for candidate_name in candidates:
            if candidate_name in ds.variables:
                return candidate_name
        return None

    def extract_coord_vars(self: "NetCDFProcessor", 
                           varname: str) -> Dict[str, Any]:
        """
        Extract coordinate arrays and metadata for a variable in the NetCDF dataset.

        Attempts to detect common coordinate variable names (longitude/latitude,
        time and vertical level) and reads their arrays if present. Returns a
        mapping containing coordinate arrays (or `None` when missing) along with
        the target `varname` and its declared dimensions.

        Parameters:
            varname (str): Name of the variable to inspect in the dataset.

        Returns:
            Dict[str, Any]: Mapping with keys `lon`, `lat`, `time`, `level`,
            `varname`, `dimensions`, and the detected coordinate variable names.
        """
        ds = self.ds
        # common candidate names
        lon_cands = ('lon', 'longitude', 'lons', 'nav_lon')
        lat_cands = ('lat', 'latitude', 'lats', 'nav_lat')
        time_cands = ('time', 'times')
        level_cands = ('level', 'levels', 'lev', 'plev', 'level_height')

        lon_name = self._find_variable(ds, lon_cands)
        lat_name = self._find_variable(ds, lat_cands)
        time_name = self._find_variable(ds, time_cands)
        level_name = self._find_variable(ds, level_cands)

        def read_coord_if_present(coord_name: Optional[str]) -> Optional[np.ndarray]:
            """
            This helper attempts to read a coordinate variable as a NumPy array, returning None on failure.

            Parameters:
                coord_name (Optional[str]): The name of the coordinate variable to read.    

            Returns:
                Optional[np.ndarray]: The coordinate array if successfully read, or None if the variable is missing or cannot be read.
            """
            try:
                return np.array(ds.variables[coord_name][:]) if coord_name else None
            except Exception:
                return None

        lon = read_coord_if_present(lon_name)
        lat = read_coord_if_present(lat_name)
        time = read_coord_if_present(time_name)
        level = read_coord_if_present(level_name)

        target_variable = ds.variables.get(varname)
        target_dimensions = getattr(target_variable, 'dimensions', None)

        return {
            'lon': lon,
            'lat': lat,
            'time': time,
            'level': level,
            'varname': varname,
            'dimensions': target_dimensions,
            'lon_name': lon_name,
            'lat_name': lat_name,
            'time_name': time_name,
            'level_name': level_name,
        }

    def read_variable(self: "NetCDFProcessor", 
                      varname: str, 
                      time_index: Optional[int] = None, 
                      level_index: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        """
        Read a variable from the dataset applying optional time/level indices.

        Constructs a slicing tuple by matching dimension name hints (time/level)
        and applying provided integer indices where applicable. The returned data
        is coerced to a NumPy array when possible and accompanied by metadata
        describing dimensions, shape and dtype.

        Parameters:
            varname (str): Variable name to read from the dataset.
            time_index (Optional[int]): Optional integer index for the time dimension.
            level_index (Optional[int]): Optional integer index for the vertical/level dimension.

        Returns:
            Tuple[Any, Dict[str, Any]]: (data_array, meta_dict) where `meta_dict` contains
            `dimensions`, `shape`, and `dtype`.
        """
        ds = self.ds
        if varname not in ds.variables:
            raise KeyError(f"Variable '{varname}' not found in {self.path}")
        nc_variable = ds.variables[varname]
        variable_dimensions = nc_variable.dimensions

        # build slice object for each dimension
        dim_slices = [slice(None)] * len(variable_dimensions)

        # helper to match dimension name hints
        def find_dim_index(names):
            for i, d in enumerate(variable_dimensions):
                dim_name_lower = d.lower()
                for hint in names:
                    if hint in dim_name_lower:
                        return i
            return None

        if time_index is not None:
            time_dim_index = find_dim_index(('time',))
            if time_dim_index is not None:
                dim_slices[time_dim_index] = time_index

        if level_index is not None:
            level_dim_index = find_dim_index(('level', 'lev', 'plev', 'height'))
            if level_dim_index is not None:
                dim_slices[level_dim_index] = level_index

        raw_data = nc_variable[tuple(dim_slices)]
        # coerce to numpy array for downstream code
        try:
            output_array = np.array(raw_data)
        except Exception:
            output_array = raw_data

        variable_metadata = {'dimensions': variable_dimensions, 'shape': getattr(output_array, 'shape', None), 'dtype': getattr(output_array, 'dtype', None)}
        return output_array, variable_metadata


# Backwards-compatible module-level aliases for older imports
load_intermediate_field = IntermediateProcessor.load_intermediate_field
is_surface = IntermediateProcessor.is_surface
is_modlevel = IntermediateProcessor.is_modlevel


