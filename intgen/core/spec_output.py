#!/usr/bin/env python3

"""
Intermediate output writer utilities and Fortran-style packing helpers.

This module provides the binary/text writer helpers used to emit the
project's intermediate MET files. It includes utilities for packing and
writing Fortran-style unformatted records (`write_fortran_unformatted_record`),
an opinionated `BinaryWriter` implementation that exposes
`write_next_met_field`, and small factory functions (`set_output_dir`,
`get_intermediate_writer`) used by the CLI and processor to obtain
writers configured for the desired output directory and format. The
helpers here are focused on low-level packing and file layout; higher
level metadata assembly is performed by the caller before calling the
writer APIs.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import os
import math
import struct
import numpy as np
from enum import Enum
from numpy.typing import NDArray
from typing import Any, Iterable, Sequence, Optional, Union, BinaryIO

from ..projection import Projection, StartLocation


class StructFormats(Enum):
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

    def to_dtype(self) -> Optional[str]:
        """
        For integer and floating-point enum members this helper returns a
        numpy dtype suffix such as 'f4' or 'i8' that can be combined with an
        endianness prefix when creating arrays. For non-numeric formats the
        function returns `None`.

        Returns:
            Optional[str]: Numpy dtype suffix like 'f4' or 'i8', or `None`.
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
    BIG = ">"
    LITTLE = "<"


def fortran_record_size(data: Union[Sequence[Any], NDArray[Any]], fmt: Union[StructFormats, Sequence[StructFormats]]) -> int:
    """
    The function accepts either a single `StructFormats` value or a
    parallel sequence of format codes. It correctly handles variable-length
    character fields and numpy arrays when calculating the total number of
    bytes that will be written for the payload.

    Parameters:
        data (Sequence): Sequence of data elements or a single sequence (e.g. numpy array) to measure.
        fmt (Union[StructFormats, Sequence[StructFormats]]): Single format code or a sequence of format codes matching `data`.

    Returns:
        int: Total number of bytes required to represent the payload.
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
        for i, element in enumerate(data):
            if is_iterable:
                fmt_code = fmt[i].value

            count = ""

            if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value:
                count = str(len(element))

            total_bytes += struct.calcsize(count + (fmt_code or ''))
    else:
        total_elems = len(data)

        if np is not None and isinstance(data, np.ndarray):
            total_elems = data.size

        if not fmt_code:
            raise ValueError("Invalid format code for scalar data")

        total_bytes += struct.calcsize(fmt_code) * total_elems

    return total_bytes


def write_fortran_unformatted_record(
    data: Union[Sequence[Any], NDArray[Any]],
    filename: Optional[str] = None,
    file: Optional[BinaryIO] = None,
    endian: StructEndian = StructEndian.BIG,
    fmt: Union[StructFormats, Sequence[StructFormats]] = StructFormats.INT32,
    append: bool = True,
) -> int:
    """
    This helper packs `data` according to `fmt`, writes a leading 4-byte
    length marker, the packed payload and a trailing length marker to
    either an opened file-like object or to a path specified by
    `filename`. It supports scalar formats, per-element format lists and
    variable-length character sequences.

    Parameters:
        data (Sequence): Sequence of values (or a numpy array) to write.
        filename (Optional[str]): Path to open for writing (if provided).
        file (Optional[BinaryIO]): Open file-like object to write into.
        endian (StructEndian): Endianness to use for struct packing.
        fmt (Union[StructFormats, Sequence[StructFormats]]): Format code(s) describing how to pack `data`.
        append (bool): If True and `filename` is provided, open in append mode; otherwise overwrite.

    Returns:
        int: Status code (0 on success, non-zero on failure).
    """
    if filename is not None:
        file = open(filename, ("a" if append else "w") + "b")
    elif file is None:
        raise ValueError("No filename or file handle provided")

    payload_size = fortran_record_size(data, fmt)

    try:
        fmt_repr = fmt if isinstance(fmt, Iterable) else fmt.value
    except Exception:
        fmt_repr = str(fmt)

    # print(f'[intgen-debug] write_fortran_unformatted_record: payload_size={payload_size} fmt={fmt_repr}')

    file.write(struct.pack(endian.value + StructFormats.UINT32.value, payload_size))
    is_iterable = isinstance(fmt, Iterable)
    fmt_code: Optional[str] = None

    if not is_iterable:
        fmt_code = fmt.value

    if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value or is_iterable:
        for i, element in enumerate(data):
            if is_iterable:
                fmt_code = fmt[i].value

            current_fmt: str = fmt_code if fmt_code is not None else ''

            if isinstance(element, str):
                pack_fmt = endian.value + str(len(element)) + current_fmt
                file.write(struct.pack(pack_fmt, element.encode('utf-8')))
            else:
                file.write(struct.pack(endian.value + current_fmt, element))
    else:
        if np is not None and isinstance(data, np.ndarray):
            dtype_sub = fmt.to_dtype()

            if not dtype_sub:
                raise ValueError('Format does not map to a numpy dtype')

            assert dtype_sub is not None

            dtype_sub_str: str = dtype_sub
            dtype_str = endian.value + dtype_sub_str
            arr_bytes = np.asfortranarray(data, dtype=dtype_str).tobytes()
            file.write(arr_bytes)
        else:
            if not fmt_code:
                raise ValueError('Invalid format code for packing scalar sequence')

            assert fmt_code is not None

            fmt_code_str: str = fmt_code
            base_struct = struct.Struct(endian.value + str(len(data)) + fmt_code_str)
            file.write(base_struct.pack(*data))

    file.write(struct.pack(endian.value + StructFormats.UINT32.value, payload_size))

    if filename is not None:
        file.close()
    return 0


class BinaryWriter:
    """
    The `BinaryWriter` manages an open output file and provides
    `write_next_met_field` to append fields in the WPS binary format. It
    centralizes file handling and Fortran-style record writing so callers
    only need to supply field metadata and the data slab.
    """

    def __init__(self, prefix: str, datestr: str, outdir: Optional[str] = None) -> None:
        """
        The constructor composes a filename from `prefix` and `datestr` and
        opens a writable binary file handle. When `outdir` is provided the
        directory is created if necessary and the file is placed there. The
        caller is responsible for calling `close()` when finished.

        Parameters:
            prefix (str): Prefix used to construct the output filename.
            datestr (str): Date string component for the filename.
            outdir (Optional[str]): Optional directory to place the output file in; directory will be created if it does not exist.

        Returns:
            None: Initializes and opens the underlying file handle.
        """
        self.prefix = prefix
        self.datestr = datestr
        out_filename = prefix.strip() + ":" + datestr.strip()

        if outdir:
            os.makedirs(outdir, exist_ok=True)
            out_filename = os.path.join(outdir, os.path.basename(out_filename))

        self.file_handle = open(out_filename, "wb")

    def close(self) -> None:
        """
        This method attempts to close the open file and suppresses any
        exceptions raised during close to make shutdown sequences robust.

        Parameters:
            None

        Returns:
            None: Closes the underlying file handle if possible.
        """
        try:
            self.file_handle.close()
        except Exception:
            pass

    def write_next_met_field(
        self,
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
        data_slab: Any,
    ) -> int:
        """
        This method composes the WPS primary header and projection-specific
        metadata and writes them together with the provided data slab using
        Fortran-style unformatted records. The function supports multiple
        projection types and delegates the low-level packing to
        `write_fortran_unformatted_record`.

        Parameters:
            version (int): WPS binary format version (e.g. 5).
            nx (int): Number of grid points in x-direction.
            ny (int): Number of grid points in y-direction.
            projection_input (object): Either a `Projection` instance or a legacy
                numeric/enum code (int/str) which will be mapped to a
                `Projection` via `projection_mapping`.
            forecast_lead (float): Forecast lead time value.
            level_value (float): Vertical level value.
            start_latitude (float): Starting latitude for the grid/projection.
            start_longitude (float): Starting longitude for the grid/projection.
            start_i_index (float): Starting I index (1.0 for SW corner semantics).
            start_j_index (float): Starting J index.
            delta_latitude (float): Latitude increment.
            delta_longitude (float): Longitude increment.
            grid_dx (float): Grid spacing in x for projected grids.
            grid_dy (float): Grid spacing in y for projected grids.
            central_longitude (float): Central longitude used by some projections.
            true_latitude1 (float): First true latitude parameter.
            true_latitude2 (float): Second true latitude parameter.
            earth_radius (float): Earth radius used for projection math.
            wind_grid_relative_flag (int): Wind grid relative flag.
            field_code (str): Field code (e.g. 'GHT').
            header_date (str): Header date string.
            units (str): Units string for the field.
            map_source (str): Map source string.
            description (str): Description string for the field.
            data_slab (Any): Data slab (sequence or numpy array) to write.

        Returns:
            int: 0 on success, non-zero on unrecognized format.
        """
        write_fortran_unformatted_record([version], fmt=StructFormats.INT32, file=self.file_handle)

        if field_code == "GHT":
            field_code = "HGT"

        if version == 5:
            from ..projection import projection_mapping

            if isinstance(projection_input, Projection):
                proj = projection_input
            else:
                startloc_str = "SWCORNER" if math.isclose(start_i_index, 1.0) and math.isclose(start_j_index, 1.0) else "CENTER  "
                proj = projection_mapping(
                    projection_input,
                    startloc_str,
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

            proj_code = getattr(proj, 'proj_code', 0)

            startloc = None

            if math.isclose(start_i_index, 1.0) and math.isclose(start_j_index, 1.0):
                startloc = "SWCORNER"
            else:
                startloc = "CENTER  "

            primary_args = [
                header_date.ljust(24)[0:24],
                forecast_lead,
                map_source.ljust(32)[0:32],
                field_code.ljust(9)[0:9],
                units.ljust(25)[0:25],
                description.ljust(46)[0:46],
                level_value,
                nx,
                ny,
                proj_code,
            ]

            primary_fmt = (
                [StructFormats.ARRCHAR]
                + [StructFormats.FP32]
                + [StructFormats.ARRCHAR] * 4
                + [StructFormats.FP32]
                + [StructFormats.INT32] * 3
            )

            write_fortran_unformatted_record(primary_args, fmt=primary_fmt, file=self.file_handle)

            vals, fmts = proj.proj_args()
            conv_fmts = []

            for f in fmts:
                if isinstance(f, str):
                    try:
                        conv_fmts.append(StructFormats[f])
                    except KeyError:
                        raise ValueError(f'Unknown format token from projection: {f}')
                else:
                    conv_fmts.append(f)

            print(f'[intgen-debug] writing proj_args ({proj.__class__.__name__}): {vals}')
            write_fortran_unformatted_record(vals, fmt=conv_fmts, file=self.file_handle)

            wind_args = [wind_grid_relative_flag]

            write_fortran_unformatted_record(wind_args, fmt=StructFormats.INT32, file=self.file_handle)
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
    The function updates the internal `_OUTDIR` variable and ensures the
    path exists by creating directories as necessary. It is used by the
    `get_intermediate_writer` factory when constructing writers.

    Parameters:
        path (str): Path to use as the global output directory.

    Returns:
        None: Updates module-level state.
    """
    global _OUTDIR
    _OUTDIR = path
    os.makedirs(_OUTDIR, exist_ok=True)


def get_intermediate_writer(kind: str = 'binary', *args, outdir: Optional[str] = None, **kwargs) -> Any:
    """
    Currently only the 'binary' writer (implemented by `BinaryWriter`) is
    supported. Positional and keyword arguments are forwarded to the
    writer constructor; when `outdir` is supplied it is forwarded to place
    files in the requested directory.

    Parameters:
        kind (str): Type of writer to create (only 'binary' is supported).
        *args: Positional arguments forwarded to the writer constructor.
        outdir (Optional[str]): Optional output directory for binary writer.
        **kwargs: Keyword arguments forwarded to the writer constructor.

    Returns:
        Any: Instance of the requested writer (`BinaryWriter`).

    Raises:
        ValueError: When an unknown `kind` is requested.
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
