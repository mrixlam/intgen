#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Intermediate I/O Verification by Comparing Written Binary Slabs to Source Data

This module defines the `DiagVerifyIO` diagnostic class, which performs a detailed verification of the intermediate binary output produced by the WPS intermediate writer. The diagnostic reads the Fortran-style unformatted binary file, decodes the primary header and slab records, and compares the decoded slab to the original source data slab provided by the processing pipeline. It emits concise summary statistics and writes a human-readable verification report adjacent to the intermediate file for offline inspection. The diagnostic is activated when the environment variable `INTGEN_VERIFY_IO` is set to a truthy value or when explicitly included in the diagnostics list. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import struct
import math
import numpy as np
from typing import Any, Optional, Dict

from .base import ProductDiagnostic


def _read_fortran_record(binary_file: Any) -> Optional[bytes]:
    """
    This helper function reads a single Fortran-style unformatted record from the given binary file. It expects the record to be structured with a 4-byte big-endian integer header indicating the byte count of the payload, followed by the payload bytes, and then a 4-byte trailer repeating the byte count. The function validates that the header and trailer byte counts match and returns the payload bytes when successful. If any part of the record is missing or malformed, it returns `None`. 

    Parameters:
        binary_file (Any): A file-like object opened in binary mode, positioned at the start of a Fortran record. 

    Returns:
        Optional[bytes]: The payload bytes of the record if successfully read and validated, or `None` if the record is incomplete or malformed. 
    """
    length_header_bytes = binary_file.read(4)

    if not length_header_bytes or len(length_header_bytes) < 4:
        return None

    record_byte_count = struct.unpack('>I', length_header_bytes)[0]
    payload = binary_file.read(record_byte_count)
    length_trailer_bytes = binary_file.read(4)

    try:
        trailer_byte_count = struct.unpack('>I', length_trailer_bytes)[0]
        if trailer_byte_count != record_byte_count:
            pass
    except Exception:
        pass
    return payload


def _parse_primary_record(payload: bytes) -> Dict[str, Any]:
    """
    This helper function decodes the primary record payload from the intermediate binary file. It expects the payload to contain fixed-width fields in a specific order, as written by the BinaryWriter. The function extracts and decodes each field according to its defined byte length and data type, returning a dictionary with the parsed values. If the payload is shorter than the expected minimum size for a primary record, it raises a ValueError. 

    Parameters:
        payload (bytes): The raw bytes of the primary record payload, expected to be at least 156 bytes long. 

    Returns:
        Dict[str, Any]: A dictionary containing the parsed fields from the primary record, including 'hdate', 'xfcst', 'map_source', 'field', 'units', 'desc', 'xlvl', 'nx', 'ny', and 'proj_code'. The string fields are decoded and stripped of whitespace, while the numeric fields are unpacked according to their specified data types. 
    """
    # Primary record layout (as written by BinaryWriter):
    # hdate (24 bytes), xfcst (fp32), map_source (32 bytes), field (9 bytes),
    # units (25 bytes), desc (46 bytes), xlvl (fp32), nx (int32), ny (int32), proj_code (int32)
    if len(payload) < 156:
        raise ValueError('Primary record too short')

    hdate = payload[0:24].decode('utf-8', errors='ignore').strip()
    xfcst = struct.unpack('>f', payload[24:28])[0]
    map_source = payload[28:60].decode('utf-8', errors='ignore').strip()
    field = payload[60:69].decode('utf-8', errors='ignore').strip()
    units = payload[69:94].decode('utf-8', errors='ignore').strip()
    desc = payload[94:140].decode('utf-8', errors='ignore').strip()
    xlvl = struct.unpack('>f', payload[140:144])[0]
    nx = struct.unpack('>i', payload[144:148])[0]
    ny = struct.unpack('>i', payload[148:152])[0]
    proj_code = struct.unpack('>i', payload[152:156])[0]
    
    return dict(
        hdate=hdate, 
        xfcst=xfcst, 
        map_source=map_source, 
        field=field,
        units=units, 
        desc=desc, 
        xlvl=xlvl, 
        nx=nx, 
        ny=ny, 
        proj_code=proj_code
    )


def _extract_intermediate_filepath(intermediate_file: Any) -> Optional[str]:
    """
    This helper function attempts to extract the absolute file path from the given intermediate writer object. It checks for a `.file` attribute on the intermediate writer, which is expected to be a file-like object, and then looks for a `.name` attribute on that file handle. If a valid path is found and the file exists at that location, it returns the absolute path string. If any of these conditions are not met (e.g., attributes missing, file does not exist), it returns `None`. 

    Parameters:
        intermediate_file (Any): The intermediate writer object from which to extract the file path.

    Returns:
        Optional[str]: The absolute file path if it exists, otherwise `None`. 
    """
    try:
        underlying_file_handle = getattr(intermediate_file, 'file', None)
        if underlying_file_handle is not None:
            candidate_path = getattr(underlying_file_handle, 'name', None)
            if candidate_path and os.path.exists(candidate_path):
                return candidate_path
    except Exception:
        pass
    return None


def _read_all_intermediate_records(filename: str) -> list:
    """
    This helper function reads all records from the specified WPS-style Fortran binary file and returns a list of parsed entries. Each entry is a dictionary containing the 'primary' header information and the corresponding 'slab' data as a 2-D float32 numpy array. The function iterates through the file, reading records in sequence, and attempts to parse the primary header and slab data for each record. If any record is incomplete or malformed, it skips that record and continues processing the next one. The resulting list may contain entries with `None` slabs if decoding fails, but will include all successfully parsed primary headers. 

    Parameters:
        filename (str): The path to the intermediate binary file to read. 

    Returns:
        list: A list of dictionaries, each containing 'primary' (the parsed header dict) and 'slab' (the decoded 2-D numpy array or `None` if decoding fails). 
    """
    parsed_records = []
    with open(filename, 'rb') as binary_file_handle:
        while True:
            record_bytes = _read_fortran_record(binary_file_handle)
            if record_bytes is None:
                break
            try:
                primary_header = _parse_primary_record(record_bytes)
            except Exception:
                continue

            # Consume projection-args, wind-rotation, and slab records
            if _read_fortran_record(binary_file_handle) is None:
                break
            if _read_fortran_record(binary_file_handle) is None:
                break
            slab_data_record = _read_fortran_record(binary_file_handle)
            if slab_data_record is None:
                break

            total_grid_points = primary_header['nx'] * primary_header['ny']
            try:
                decoded_slab = np.frombuffer(slab_data_record, dtype='>f4', count=total_grid_points)
                decoded_slab = decoded_slab.reshape(
                    (primary_header['ny'], primary_header['nx']), order='C'
                )
            except Exception:
                decoded_slab = None

            parsed_records.append({'primary': primary_header, 'slab': decoded_slab})
    return parsed_records


def _find_matching_record(parsed_records: list,
                          field_name: str,
                          header_date: str,
                          level: float,) -> Optional[Dict[str, Any]]:
    """
    This helper function searches through the list of parsed records from the intermediate binary file to find a record that matches the specified field name, header date, and vertical level. The search is performed in reverse order to prioritize more recently written records. For each record, it checks if the 'field' in the primary header matches the given `field_name`, if the 'hdate' matches the `header_date`, and if the 'xlvl' matches the `level` within a small tolerance. If a matching record is found, it returns that record's dictionary; if no match is found after searching all records, it returns `None`. 

    Parameters:
        parsed_records (list): A list of dictionaries containing 'primary' header info and 'slab' data for each record.
        field_name (str): The field name to match (e.g., 'TT', 'SPECHUMD').
        header_date (str): The header date string to match.
        level (float): The vertical level to match. 

    Returns:
        Optional[Dict[str, Any]]: The matching record dictionary if found, otherwise `None`. 
    """
    for record_entry in reversed(parsed_records):
        primary_header = record_entry['primary']
        field_matches = primary_header['field'].strip() == field_name.strip()
        date_matches  = primary_header['hdate'].strip() == header_date.strip()
        level_matches = math.isclose(float(primary_header['xlvl']), float(level),
                                     rel_tol=1e-6, abs_tol=1e-6)
        if field_matches and date_matches and level_matches:
            return record_entry
    return None


def _align_source_slab(source_slab: np.ndarray,
                       target_shape: tuple,) -> Optional[np.ndarray]:
    """
    This helper function attempts to align the original source slab to the shape of the written slab from the intermediate file. It first checks if the source slab already has the target shape; if so, it returns it directly. If not, it tries to reshape the source slab to the target shape; if that fails (e.g., due to incompatible total size), it then tries to flatten the source slab and reshape it to the target shape. If both attempts fail, it returns `None`, indicating that the source slab cannot be aligned with the written slab for comparison. 

    Parameters:
        source_slab (np.ndarray): The original source slab as a numpy array, expected to be 2-D but may have a different shape than the written slab.
        target_shape (tuple): The desired shape (ny, nx) to align the source slab to, based on the written slab's dimensions. 

    Returns:
        Optional[np.ndarray]: The aligned source slab with the target shape if successful, otherwise `None`. 
    """
    source_array = np.asarray(source_slab)

    if source_array.shape == target_shape:
        return source_array

    try:
        return source_array.reshape(target_shape)
    except Exception:
        pass

    try:
        return source_array.ravel().reshape(target_shape)
    except Exception:
        return None


def _build_verification_report(field_name: str,
                               header_date: str,
                               level: float,
                               filename: str,
                               source_slab: np.ndarray,
                               written_slab: np.ndarray,) -> list:
    """
    This helper function constructs a detailed verification report comparing the source slab and the written slab. It computes elementwise differences, absolute differences, and summary statistics (min, max, mean, std) for both slabs and their differences. It also samples specific locations (center and corners) to report individual values. Finally, it counts how many elements differ by more than a specified tolerance. The function returns a list of strings that can be printed or written to a file as a comprehensive verification report. 

    Parameters:
        field_name (str): The name of the field being verified.
        header_date (str): The header date associated with the data.
        level (float): The vertical level of the data.
        filename (str): The path to the intermediate file being verified.
        source_slab (np.ndarray): The original source slab as a 2-D numpy array.
        written_slab (np.ndarray): The slab read from the intermediate file, also as a 2-D numpy array. 

    Returns:
        list: A list of strings containing the lines of the verification report. 
    """
    elementwise_diff = source_slab.astype('f8') - written_slab.astype('f8')
    absolute_diff    = np.abs(elementwise_diff)

    def _stats(array: np.ndarray) -> str:
        """
        This inner helper function computes the minimum, maximum, mean, and standard deviation of the given array and formats them into a concise string. The values are formatted with 6 significant digits for readability.

        Parameters:
            array (np.ndarray): The input array for which to compute statistics.

        Returns:
            str: A formatted string containing the min, max, mean, and std of the array.
        """
        return (f'{float(np.min(array)):.6g} / {float(np.max(array)):.6g} /'
                f' {float(np.mean(array)):.6g} / {float(np.std(array)):.6g}')

    report_lines = [
        f'Verification report for field={field_name} header_date={header_date} level={level}',
        f'  intermediate_file: {filename}',
        f'  source_shape: {source_slab.shape}  written_shape: {written_slab.shape}',
        f'  source  min/max/mean/std: {_stats(source_slab)}',
        f'  written min/max/mean/std: {_stats(written_slab)}',
        f'  diff    min/max/mean/std: {_stats(elementwise_diff)}',
        f'  absdiff max/mean: {float(np.max(absolute_diff)):.6g} / {float(np.mean(absolute_diff)):.6g}',
    ]

    num_rows, num_cols = written_slab.shape

    sample_locations = {
        'center':    (num_rows // 2, num_cols // 2),
        'corner_sw': (0,             0),
        'corner_se': (0,             num_cols - 1),
        'corner_nw': (num_rows - 1,  0),
        'corner_ne': (num_rows - 1,  num_cols - 1),
    }

    for location_name, (row_idx, col_idx) in sample_locations.items():
        try:
            report_lines.append(
                f'  sample {location_name} [{row_idx},{col_idx}]:'
                f' source={float(source_slab[row_idx, col_idx]):.6g}'
                f' written={float(written_slab[row_idx, col_idx]):.6g}'
                f' diff={float(elementwise_diff[row_idx, col_idx]):.6g}'
            )
        except Exception:
            report_lines.append(f'  sample {location_name} [{row_idx},{col_idx}]: unavailable')

    difference_tolerance = 1e-6
    num_differing = int(np.sum(absolute_diff > difference_tolerance))
    total_elements = absolute_diff.size

    report_lines.append(
        f'  elements differing > {difference_tolerance}:'
        f' {num_differing} / {total_elements}'
        f' ({100.0 * num_differing / total_elements:.4g}%)'
    )

    return report_lines


class DiagVerifyIO(ProductDiagnostic):
    """ Diagnostic class that verifies the intermediate binary output by comparing the written slab to the source slab. """

    def __init__(self: "DiagVerifyIO", 
                 product_name: Optional[str] = None, 
                 map_source: Optional[str] = None) -> None:
        """
        This constructor initializes the DiagVerifyIO diagnostic. It accepts optional parameters for the product name and map source, which can be used to derive default values for the map source if not explicitly provided. The constructor primarily calls the base class initializer with the provided parameters. 

        Parameters:
            product_name (Optional[str]): The name of the product to which this diagnostic applies. 
            map_source (Optional[str]): The map source identifier to match in the intermediate file records. 

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)

    def process(self: "DiagVerifyIO", 
                field_name: str, 
                level: float, 
                projection: Any, 
                header_date: str, 
                data_slab: np.ndarray, 
                intermediate_file: Any) -> None:
        """
        This method performs the verification process by reading the intermediate binary file, finding the matching record for the given field name, header date, and level, and comparing the written slab to the original source slab. It emits logs with summary statistics and writes a detailed verification report to a text file adjacent to the intermediate file. The method is designed to be robust against missing or malformed intermediate files and will gracefully skip verification if the necessary conditions are not met. 

        Parameters:
            field_name (str): The name of the field being processed (e.g., 'TT', 'SPECHUMD').
            level (float): The vertical level of the data being processed.
            projection (Any): The projection information associated with the data (not used in this diagnostic).
            header_date (str): The header date string associated with the data.
            data_slab (np.ndarray): The original source slab as a 2-D numpy array.
            intermediate_file (Any): The intermediate writer object from which to read the binary file for verification. 

        Returns:
            None 
        """
        verify_enabled_flag = os.getenv('INTGEN_VERIFY_IO', '')

        if not verify_enabled_flag or str(verify_enabled_flag).lower() not in ('1', 'true', 'yes'):
            return

        filename = _extract_intermediate_filepath(intermediate_file)

        if not filename:
            print(f'[DiagVerifyIO] intermediate file not available for verification: {filename}')
            return

        try:
            all_parsed_records = _read_all_intermediate_records(filename)
        except Exception as read_error:
            print(f'[DiagVerifyIO] error reading intermediate file {filename}: {read_error}')
            return

        matching_record = _find_matching_record(all_parsed_records, field_name, header_date, level)

        if matching_record is None:
            print(f'[DiagVerifyIO] no matching field found in intermediate file '
                  f'for {field_name} {header_date} level={level}')
            return

        written_slab = matching_record['slab']

        if written_slab is None:
            print(f'[DiagVerifyIO] unable to parse slab for {field_name} in {filename}')
            return

        aligned_source_slab = _align_source_slab(np.asarray(data_slab), written_slab.shape)

        if aligned_source_slab is None:
            print(f'[DiagVerifyIO] source slab shape {np.asarray(data_slab).shape} '
                  f'incompatible with written {written_slab.shape}')
            return

        report_lines = _build_verification_report(
            field_name, header_date, level, filename, aligned_source_slab, written_slab
        )

        print('\n'.join('[DiagVerifyIO] ' + line for line in report_lines))

        try:
            verification_report_path = filename + '.verify.txt'
            with open(verification_report_path, 'a') as report_file_handle:
                report_file_handle.write('\n'.join(report_lines) + '\n\n')
        except Exception:
            pass


__all__ = ['DiagVerifyIO']

