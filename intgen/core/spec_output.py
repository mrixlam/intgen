#!/usr/bin/env python3

"""
IntGen Core Module: Specification and Output Utilities for Intermediate MET Files

This module provides functions and classes to write intermediate output files in the WPS binary format. It includes low-level utilities for packing data into Fortran-style unformatted records, as well as a `BinaryWriter` class that manages an open file and provides a method to write MET fields with the appropriate headers and metadata. The module also includes a factory function to obtain writer instances and a function to set the global output directory for intermediate files. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import math
import struct
import numpy as np
from enum import Enum
from numpy.typing import NDArray
from typing import Any, Iterable, Sequence, Optional, Union, BinaryIO

from ..projection import Projection


class StructFormats(Enum):
    """ Define struct format codes for packing data into Fortran-style unformatted records."""

    NULL = "x"
    CHAR = "c"
    SCHAR = "b"
    UCHAR = "B"
    BOOL = "?"
    INT16 = "h"
    UINT16 = "H"
    INT32 = "i"
    UINT32 = "I"
    INT64 = "q"
    UINT64 = "Q"
    FP16 = "e"
    FP32 = "f"
    FP64 = "d"
    ARRCHAR = "s"
    PCHAR = "p"

    def to_dtype(self: "StructFormats") -> Optional[str]:
        """
        This method maps the struct format code to a corresponding NumPy dtype suffix for numeric types. It checks if the format name indicates an integer or floating-point type and extracts the bit width to construct the appropriate dtype string (e.g., 'i4' for INT32, 'f4' for FP32). For non-numeric formats such as character types, it returns `None` since they do not have a direct NumPy dtype representation in this context. 

        Parameters:
            None

        Returns:
            Optional[str]: A string representing the NumPy dtype suffix for numeric formats (e.g., 'i4', 'f4'), or `None` for non-numeric formats. 
        """
        if "INT" in self.name or "FP" in self.name:
            if self.name.startswith("FP"):
                bits = int(self.name[2:])
                return 'f' + str(int(bits / 8))
            if self.name.startswith("INT"):
                bits = int(self.name[3:])
                return 'i' + str(int(bits / 8))
        return None


class StructEndian(Enum):
    """ Define endianness codes for struct packing. """
    BIG = ">"
    LITTLE = "<"


def fortran_record_size(data: Union[Sequence[Any], NDArray[Any]], 
                        fmt: Union[StructFormats, Sequence[StructFormats]]) -> int:
    """
    This helper function calculates the total number of bytes required to represent a given sequence of data elements when packed according to specified struct format codes. It supports both scalar formats (where a single format code applies to all elements) and per-element format lists (where each element has its own format code). For character formats, it accounts for the length of the string to determine the byte size. The function also handles numpy arrays by using their size and the appropriate dtype mapping when calculating the total byte count. 

    Parameters:
        data (Union[Sequence[Any], NDArray[Any]]): The sequence of data elements (or a numpy array) for which to calculate the packed byte size.
        fmt (Union[StructFormats, Sequence[StructFormats]]): The struct format code(s) describing how each element in `data` will be packed. This can be a single `StructFormats` value applied to all elements or a sequence of `StructFormats` values corresponding to each element. 

    Returns:
        int: The total number of bytes that will be required to pack the provided data according to the specified format(s). 
    """
    total_bytes = 0
    is_iterable = isinstance(fmt, Iterable)
    fmt_code: Optional[str] = None

    if is_iterable:
        if len(fmt) != len(data):
            raise Exception("Mismatch size of struct format and data")
    else:
        fmt_code = fmt.value

    if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value or is_iterable:
        for format_index, data_element in enumerate(data):
            if is_iterable:
                fmt_code = fmt[format_index].value

            char_field_width = ""

            if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value:
                char_field_width = str(len(data_element))

            total_bytes += struct.calcsize(char_field_width + (fmt_code or ''))
    else:
        total_element_count = len(data)

        if np is not None and isinstance(data, np.ndarray):
            total_element_count = data.size

        if not fmt_code:
            raise ValueError("Invalid format code for scalar data")

        total_bytes += struct.calcsize(fmt_code) * total_element_count

    return total_bytes


def write_fortran_unformatted_record(data: Union[Sequence[Any], NDArray[Any]],
                                     filename: Optional[str] = None,
                                     file: Optional[BinaryIO] = None,
                                     endian: StructEndian = StructEndian.BIG,
                                     fmt: Union[StructFormats, Sequence[StructFormats]] = StructFormats.INT32,
                                     append: bool = True,) -> int:
    """
    This function writes a sequence of data elements to a file in the style of Fortran unformatted records, which consist of a leading record size, the packed data payload, and a trailing record size. The function calculates the payload size based on the provided data and struct format(s), packs the data accordingly, and writes it to the specified file or filename. It supports both scalar formats and per-element format lists, as well as character fields with appropriate length handling. The function also allows for appending to existing files when a filename is provided. If a file handle is provided directly, it will be used for writing without opening or closing it within the function. The function returns a status code indicating success or failure of the write operation. 

    Parameters:
        data (Union[Sequence[Any], NDArray[Any]]): The sequence of data elements (or a numpy array) to be written as a Fortran unformatted record.
        filename (Optional[str]): The name of the file to write to. If `None`, a file handle must be provided.
        file (Optional[BinaryIO]): An open binary file handle to write to. If `None`, a filename must be provided.
        endian (StructEndian): The endianness to use for packing the data (default is big-endian).
        fmt (Union[StructFormats, Sequence[StructFormats]]): The struct format code(s) describing how each element in `data` will be packed. This can be a single `StructFormats` value applied to all elements or a sequence of `StructFormats` values corresponding to each element (default is `INT32`).
        append (bool): Whether to append to the file if a filename is provided (default is `True`). This parameter is ignored if a file handle is provided. 

    Returns:
        int: 0 on success, non-zero on failure (e.g., if neither filename nor file handle is provided). 
    """
    if filename is not None:
        file = open(filename, ("a" if append else "w") + "b")
    elif file is None:
        raise ValueError("No filename or file handle provided")

    payload_size = fortran_record_size(data, fmt)

    file.write(struct.pack(endian.value + StructFormats.UINT32.value, payload_size))
    is_iterable = isinstance(fmt, Iterable)
    fmt_code: Optional[str] = None

    if not is_iterable:
        fmt_code = fmt.value

    if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value or is_iterable:
        for record_index, record_element in enumerate(data):
            if is_iterable:
                fmt_code = fmt[record_index].value

            current_format_code: str = fmt_code if fmt_code is not None else ''

            if isinstance(record_element, str):
                pack_format_string = endian.value + str(len(record_element)) + current_format_code
                file.write(struct.pack(pack_format_string, record_element.encode('utf-8')))
            else:
                file.write(struct.pack(endian.value + current_format_code, record_element))
    else:
        if np is not None and isinstance(data, np.ndarray):
            numpy_dtype_suffix = fmt.to_dtype()

            if not numpy_dtype_suffix:
                raise ValueError('Format does not map to a numpy dtype')

            assert numpy_dtype_suffix is not None

            numpy_dtype_suffix_str: str = numpy_dtype_suffix
            numpy_dtype_string = endian.value + numpy_dtype_suffix_str
            packed_array_bytes = np.asfortranarray(data, dtype=numpy_dtype_string).tobytes()
            file.write(packed_array_bytes)
        else:
            if not fmt_code:
                raise ValueError('Invalid format code for packing scalar sequence')

            assert fmt_code is not None

            fmt_code_str: str = fmt_code
            packed_struct = struct.Struct(endian.value + str(len(data)) + fmt_code_str)
            file.write(packed_struct.pack(*data))

    file.write(struct.pack(endian.value + StructFormats.UINT32.value, payload_size))

    if filename is not None:
        file.close()
    return 0


class BinaryWriter:
    """ Define a writer class for intermediate binary output files in WPS format. """

    def __init__(self: "BinaryWriter", 
                 prefix: str, 
                 datestr: str, 
                 outdir: Optional[str] = None) -> None:
        """
        This constructor initializes a `BinaryWriter` instance by constructing the output filename from the provided prefix and date string, optionally placing it in a specified output directory. It ensures that the output directory exists by creating it if necessary, and then opens a file handle for writing in binary mode. The constructed filename follows the convention of combining the prefix and date string with a colon separator. The file handle is stored as an instance variable for use in subsequent write operations. 

        Parameters:
            prefix (str): The prefix to use in the output filename, typically indicating the type of data or field being written.
            datestr (str): The date string to include in the output filename, often representing the timestamp of the data.
            outdir (Optional[str]): An optional directory path where the output file should be placed. If `None`, the file will be created in the current working directory.

        Returns:
            None
        """
        self.prefix = prefix
        self.datestr = datestr
        output_filepath = prefix.strip() + ":" + datestr.strip()

        if outdir:
            os.makedirs(outdir, exist_ok=True)
            output_filepath = os.path.join(outdir, os.path.basename(output_filepath))

        self.file_handle = open(output_filepath, "wb")

    def close(self: "BinaryWriter") -> None:
        """
        This method closes the underlying file handle associated with the `BinaryWriter` instance. It is designed to be called when the writer is no longer needed to ensure that system resources are properly released. The method includes error handling to silently ignore any exceptions that may occur during the close operation, which can be useful in cases where the file may have already been closed or if there are issues with the file system. 

        Parameters:
            None

        Returns:
            None
        """
        try:
            self.file_handle.close()
        except Exception:
            pass

    def write_next_met_field(self: "BinaryWriter",
                             version: int,
                             nx: int,
                             ny: int,
                             projection_input: object,
                             forecast_lead: float,
                             level_value: float,
                             start_latitude: float,
                             start_longitude: float,
                             start_i_index: float,
                             start_j_index: float,
                             delta_latitude: float,
                             delta_longitude: float,
                             grid_dx: float,
                             grid_dy: float,
                             central_longitude: float,
                             true_latitude1: float,
                             true_latitude2: float,
                             earth_radius: float,
                             wind_grid_relative_flag: int,
                             field_code: str,
                             header_date: str,
                             units: str,
                             map_source: str,
                             description: str,
                             data_slab: Any,) -> int:
        """
        This method writes a single MET field to the output file in the WPS binary format, including the necessary headers and metadata. It takes a comprehensive set of parameters that describe the grid dimensions, projection information, forecast lead time, vertical level, starting location, grid spacing, field code, header information, and the data slab itself. The method constructs the appropriate headers based on the provided parameters, handles projection details using the `Projection` class when necessary, and writes the data slab as a Fortran unformatted record. It also includes error handling for unrecognized format versions and ensures that the file is properly flushed after writing. 

        Parameters:
            version (int): The format version to use for writing the field (e.g., 5).
            nx (int): The number of grid points in the x-direction.
            ny (int): The number of grid points in the y-direction.
            projection_input (object): The input describing the projection, which can be a `Projection` instance or other supported formats.
            forecast_lead (float): The forecast lead time associated with the field.
            level_value (float): The vertical level value for the field.
            start_latitude (float): The starting latitude of the grid.
            start_longitude (float): The starting longitude of the grid.
            start_i_index (float): The starting i-index for the grid (used to determine start location).
            start_j_index (float): The starting j-index for the grid (used to determine start location).
            delta_latitude (float): The latitude spacing between grid points.
            delta_longitude (float): The longitude spacing between grid points.
            grid_dx (float): The grid spacing in the x-direction.
            grid_dy (float): The grid spacing in the y-direction.
            central_longitude (float): The central longitude for certain projections.
            true_latitude1 (float): The first true latitude for certain projections.
            true_latitude2 (float): The second true latitude for certain projections.
            earth_radius (float): The radius of the Earth to use for certain projections.
            wind_grid_relative_flag (int): Flag indicating whether wind components are relative to the grid.
            field_code (str): A code representing the type of field being written (e.g., "GHT" for geopotential height).
            header_date (str): A string representing the date to include in the header, typically in a specific format and length.
            units (str): A string representing the units of the field, to be included in the header.
            map_source (str): A string representing the source of the map or data, to be included in the header.
            description (str): A string providing a description of the field, to be included in the header.
            data_slab (Any): The actual data array or slab containing the field values to be written.

        Returns:
            int: 0 on success, non-zero on failure (e.g., unrecognized format version). 
        """
        write_fortran_unformatted_record([version], fmt=StructFormats.INT32, file=self.file_handle)

        if field_code == "GHT":
            field_code = "HGT"

        if version == 5:
            from ..projection import projection_mapping

            if isinstance(projection_input, Projection):
                projection_object = projection_input
            else:
                inferred_start_location = "SWCORNER" if math.isclose(start_i_index, 1.0) and math.isclose(start_j_index, 1.0) else "CENTER  "
                projection_object = projection_mapping(
                    projection_input,
                    inferred_start_location,
                    start_latitude,
                    start_longitude,
                    delta_latitude,
                    delta_longitude,
                    grid_dx,
                    grid_dy,
                    central_longitude,
                    true_latitude1,
                    true_latitude2,
                    earth_radius,
                )

            projection_code = getattr(projection_object, 'proj_code', 0)

            primary_header_args = [
                header_date.ljust(24)[0:24],
                forecast_lead,
                map_source.ljust(32)[0:32],
                field_code.ljust(9)[0:9],
                units.ljust(25)[0:25],
                description.ljust(46)[0:46],
                level_value,
                nx,
                ny,
                projection_code,
            ]

            primary_header_formats = (
                [StructFormats.ARRCHAR]
                + [StructFormats.FP32]
                + [StructFormats.ARRCHAR] * 4
                + [StructFormats.FP32]
                + [StructFormats.INT32] * 3
            )

            write_fortran_unformatted_record(primary_header_args, fmt=primary_header_formats, file=self.file_handle)

            projection_arg_values, projection_arg_formats = projection_object.proj_args()
            converted_projection_formats = []

            for format_entry in projection_arg_formats:
                if isinstance(format_entry, str):
                    try:
                        converted_projection_formats.append(StructFormats[format_entry])
                    except KeyError:
                        raise ValueError(f'Unknown format token from projection: {format_entry}')
                else:
                    converted_projection_formats.append(format_entry)

            from intgen.utils import debug
            debug('writing proj_args ({}): {}', projection_object.__class__.__name__, projection_arg_values)
            write_fortran_unformatted_record(projection_arg_values, fmt=converted_projection_formats, file=self.file_handle)

            wind_rotation_args = [wind_grid_relative_flag]

            write_fortran_unformatted_record(wind_rotation_args, fmt=StructFormats.INT32, file=self.file_handle)
            write_fortran_unformatted_record(data_slab, fmt=StructFormats.FP32, file=self.file_handle)

            try:
                if os.getenv('INTGEN_SAFE_WRITE', '').lower() in ('1', 'true', 'yes'):
                    self.file_handle.flush()
                    os.fsync(self.file_handle.fileno())
            except Exception:
                pass
            return 0
        else:
            print("Didn't recognize format number " + str(version))
            return 1


_OUTDIR = './out'


def set_output_dir(path: str) -> None:
    """
    This function sets the global output directory for intermediate files generated by the writers in this module. It updates the module-level variable `_OUTDIR` to the specified path and ensures that the directory exists by creating it if necessary. This allows other functions and classes in the module to reference `_OUTDIR` when determining where to write output files, providing a centralized way to manage the output location for all intermediate data. 

    Parameters:
        path (str): The path to the directory where intermediate output files should be written. The function will create this directory if it does not already exist. 

    Returns:
        None: Sets the global output directory and ensures it exists, without returning any value. 
    """
    global _OUTDIR
    _OUTDIR = path
    os.makedirs(_OUTDIR, exist_ok=True)


def get_intermediate_writer(kind: str = 'binary', 
                            *args, 
                            outdir: Optional[str] = None, 
                            **kwargs) -> Any:
    """
    This factory function returns an instance of the requested intermediate writer type based on the provided `kind` parameter. Currently, it supports only the 'binary' kind, which creates and returns an instance of the `BinaryWriter` class. The function accepts additional positional and keyword arguments that are forwarded to the constructor of the writer class, allowing for flexible instantiation based on specific needs. If an unknown `kind` is requested, the function raises a `ValueError` to indicate that the requested writer type is not recognized. 

    Parameters:
        kind (str): A string indicating the type of writer to create (default is 'binary'). Currently supported values include 'binary' for `BinaryWriter`.
        *args: Additional positional arguments to be passed to the writer's constructor.
        outdir (Optional[str]): An optional output directory to be passed to the writer's constructor, allowing the writer to place its output files in a specific location.
        **kwargs: Additional keyword arguments to be passed to the writer's constructor.

    Returns:
        Any: An instance of the requested writer type (e.g., `BinaryWriter`) initialized with the provided arguments. 
    """
    if kind != 'binary':
        raise ValueError(f"Unknown intermediate writer kind: {kind}")

    if outdir is not None:
        return BinaryWriter(*args, outdir=outdir, **kwargs)

    return BinaryWriter(*args, **kwargs)


__all__ = [
    'StructFormats',
    'StructEndian',
    'fortran_record_size',
    'write_fortran_unformatted_record',
    'BinaryWriter',
    'set_output_dir',
    'get_intermediate_writer',
]
