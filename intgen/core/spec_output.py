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
import struct
import math
import numpy as np
from enum import Enum
from typing import Any, Iterable, Sequence, Optional, Union, BinaryIO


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


def fortran_record_size(data: Sequence, fmt: Union[StructFormats, Sequence[StructFormats]]) -> int:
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
    sizeBytes = 0
    isIter = isinstance(fmt, Iterable)
    fmt_code: Optional[str] = None

    if isIter:
        if len(fmt) != len(data):
            raise Exception("Mismatch size of struct format and data")
    else:
        fmt_code = fmt.value

    if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value or isIter:
        for i, elem in enumerate(data):
            if isIter:
                fmt_code = fmt[i].value

            count = ""
            if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value:
                count = str(len(elem))

            sizeBytes += struct.calcsize(count + (fmt_code or ''))
    else:
        totalElems = len(data)
        if np is not None and isinstance(data, np.ndarray):
            totalElems = data.size
        if not fmt_code:
            raise ValueError("Invalid format code for scalar data")
        sizeBytes += struct.calcsize(fmt_code) * totalElems

    return sizeBytes


def write_fortran_unformatted_record(
    data: Sequence,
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

    sizeBytes = fortran_record_size(data, fmt)
    file.write(struct.pack(endian.value + StructFormats.UINT32.value, sizeBytes))
    isIter = isinstance(fmt, Iterable)
    fmt_code = None

    if not isIter:
        fmt_code = fmt.value

    if fmt_code == StructFormats.ARRCHAR.value or fmt_code == StructFormats.PCHAR.value or isIter:
        for i, elem in enumerate(data):
            if isIter:
                fmt_code = fmt[i].value

            if isinstance(elem, str):
                fmt_str = endian.value + str(len(elem)) + (fmt_code or '')
                file.write(struct.pack(fmt_str, elem.encode('utf-8')))
            else:
                file.write(struct.pack(endian.value + (fmt_code or ''), elem))
    else:
        if np is not None and isinstance(data, np.ndarray):
            dtype_sub = fmt.to_dtype()
            if not dtype_sub:
                raise ValueError('Format does not map to a numpy dtype')
            dtype_str = endian.value + dtype_sub
            arr_bytes = np.asfortranarray(data, dtype=dtype_str).tobytes()
            file.write(arr_bytes)
        else:
            if not fmt_code:
                raise ValueError('Invalid format code for packing scalar sequence')
            baseStruct = struct.Struct(endian.value + str(len(data)) + fmt_code)
            file.write(baseStruct.pack(*data))

    file.write(struct.pack(endian.value + StructFormats.UINT32.value, sizeBytes))

    if filename is not None:
        file.close()
    return 0


class Projections(Enum):
    LATLON = 0
    LC = 1
    PS = 2
    PS_WGS84 = 102
    MERC = 3
    GAUSS = 4
    CYL = 5
    CASSINI = 6
    ALBERS_NAD83 = 105
    ROTLL = 203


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
        filename = prefix.strip() + ":" + datestr.strip()
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            filename = os.path.join(outdir, os.path.basename(filename))
        self.file = open(filename, "wb")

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
            self.file.close()
        except Exception:
            pass

    def write_next_met_field(
        self,
        version: int,
        nx: int,
        ny: int,
        iproj: Projections,
        xfcst: float,
        xlvl: float,
        startlat: float,
        startlon: float,
        starti: float,
        startj: float,
        deltalat: float,
        deltalon: float,
        dx: float,
        dy: float,
        xlonc: float,
        truelat1: float,
        truelat2: float,
        earth_radius: float,
        is_wind_grid_rel: int,
        field: str,
        hdate: str,
        units: str,
        map_source: str,
        desc: str,
        slab: Any,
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
            iproj (Projections): Projection enum indicating grid type.
            xfcst (float): Forecast lead time value.
            xlvl (float): Vertical level value.
            startlat (float): Starting latitude for the grid/projection.
            startlon (float): Starting longitude for the grid/projection.
            starti (float): Starting I index (1.0 for SW corner semantics).
            startj (float): Starting J index.
            deltalat (float): Latitude increment.
            deltalon (float): Longitude increment.
            dx (float): Grid spacing in x for projected grids.
            dy (float): Grid spacing in y for projected grids.
            xlonc (float): Central longitude used by some projections.
            truelat1 (float): First true latitude parameter.
            truelat2 (float): Second true latitude parameter.
            earth_radius (float): Earth radius used for projection math.
            is_wind_grid_rel (int): Wind grid relative flag.
            field (str): Field code (e.g. 'GHT').
            hdate (str): Header date string.
            units (str): Units string for the field.
            map_source (str): Map source string.
            desc (str): Description string for the field.
            slab (Any): Data slab (sequence or numpy array) to write.

        Returns:
            int: 0 on success, non-zero on unrecognized format.
        """
        write_fortran_unformatted_record([version], fmt=StructFormats.INT32, file=self.file)

        if field == "GHT":
            field = "HGT"

        if version == 5:
            if not isinstance(iproj, Projections):
                try:
                    iproj = Projections(int(iproj))
                except Exception:
                    iproj = Projections.LATLON

            startloc = None

            if math.isclose(starti, 1.0) and math.isclose(startj, 1.0):
                startloc = "SWCORNER"
            else:
                startloc = "CENTER  "

            primary_args = [
                hdate.ljust(24)[0:24],
                xfcst,
                map_source.ljust(32)[0:32],
                field.ljust(9)[0:9],
                units.ljust(25)[0:25],
                desc.ljust(46)[0:46],
                xlvl,
                nx,
                ny,
                iproj.value,
            ]
            primary_fmt = (
                [StructFormats.ARRCHAR]
                + [StructFormats.FP32]
                + [StructFormats.ARRCHAR] * 4
                + [StructFormats.FP32]
                + [StructFormats.INT32] * 3
            )
            write_fortran_unformatted_record(primary_args, fmt=primary_fmt, file=self.file)

            if iproj == Projections.LATLON or iproj == Projections.GAUSS:
                proj_args = [
                    startloc.ljust(8)[0:8],
                    startlat,
                    startlon,
                    deltalat,
                    deltalon,
                    earth_radius,
                ]
                proj_fmt = [StructFormats.ARRCHAR] + [StructFormats.FP32] * 5
                write_fortran_unformatted_record(proj_args, fmt=proj_fmt, file=self.file)
            elif iproj == Projections.MERC:
                proj_args = [
                    startloc.ljust(8)[0:8],
                    startlat,
                    startlon,
                    dx,
                    dy,
                    truelat1,
                    earth_radius,
                ]
                proj_fmt = [StructFormats.ARRCHAR] + [StructFormats.FP32] * 6
                write_fortran_unformatted_record(proj_args, fmt=proj_fmt, file=self.file)
            elif iproj == Projections.LC:
                proj_args = [
                    startloc.ljust(8)[0:8],
                    startlat,
                    startlon,
                    dx,
                    dy,
                    xlonc,
                    truelat1,
                    truelat2,
                    earth_radius,
                ]
                proj_fmt = [StructFormats.ARRCHAR] + [StructFormats.FP32] * 8
                write_fortran_unformatted_record(proj_args, fmt=proj_fmt, file=self.file)
            elif iproj == Projections.PS:
                proj_args = [
                    startloc.ljust(8)[0:8],
                    startlat,
                    startlon,
                    dx,
                    dy,
                    xlonc,
                    truelat1,
                    earth_radius,
                ]
                proj_fmt = [StructFormats.ARRCHAR] + [StructFormats.FP32] * 7
                write_fortran_unformatted_record(proj_args, fmt=proj_fmt, file=self.file)

            wind_args = [is_wind_grid_rel]
            write_fortran_unformatted_record(wind_args, fmt=StructFormats.INT32, file=self.file)
            write_fortran_unformatted_record(slab, fmt=StructFormats.FP32, file=self.file)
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
    'Projections',
    'BinaryWriter',
    'set_output_dir',
    'get_intermediate_writer',
]
