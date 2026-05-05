#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Base Class for Derived Field Computation from Data Slabs

This module defines the `FileManager` class, which serves as a canonical file-location manager for downloading, validating, and processing meteorological data from various sources such as ERA5, IFS, and GFS. The `FileManager` provides methods for constructing standardized directory paths for input data and output files based on a configurable base directory. It also includes functionality to ensure the necessary directory structure exists, extract short parameter names from filenames, infer data types from filenames, locate downloaded files based on specified criteria, and print a visual representation of the directory tree. This class is designed to facilitate organized storage and retrieval of data files in the context of meteorological diagnostics workflows. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from typing import Optional, Any, Union

from intgen.utils import write_intermediate_data


class ProductDiagnostic:
    """ Base class for product-specific diagnostics that compute derived fields from data slabs. """

    def __init__(self: "ProductDiagnostic", 
                 product_name: Optional[str] = None, 
                 map_source: Optional[str] = None) -> None:
        """
        This initializer sets the `map_source` attribute based on the provided `map_source` or constructs a default value using the `product_name`. The `map_source` is intended to be included in metadata when writing output data, ensuring that the provenance of the data is clearly documented. 

        Parameters:
            product_name (Optional[str]): Name of the product (e.g., 'ERA5', 'IFS') to use in constructing a default `map_source` if one is not explicitly provided.
            map_source (Optional[str]): Explicit string to use as the `map_source` in output metadata. If provided, this value takes precedence over any constructed default. 

        Returns:
            None
        """
        if map_source:
            self.map_source = map_source
        elif product_name:
            self.map_source = f'{product_name} reanalysis grid'
        else:
            self.map_source = 'reanalysis grid'

    def write_result(self: "ProductDiagnostic", 
                     intermediate_file: Any, 
                     data_slab: Any, 
                     level: Union[float, int], 
                     projection: Any,
                     out_var_name: str, 
                     header_date: str, 
                     units: str, 
                     description: str) -> None:
        """
        This method writes the computed diagnostic result to an intermediate file or file-like object. It takes in the data slab containing the field values, along with metadata such as the vertical level, projection information, variable name, header date, units, and a human-readable description. The method utilizes the `write_intermediate_data` utility function to handle the actual writing process, ensuring that the output is properly formatted and includes all relevant metadata for traceability. 

        Parameters:
            intermediate_file (Any): A file path or file-like object where the output data should be written.
            data_slab (Any): The data slab containing the computed diagnostic field values to be written.
            level (Union[float, int]): The vertical level associated with the data slab, which may be used in metadata or for organizing output files.
            projection (Any): Projection information that may be necessary for correctly georeferencing the output data.
            out_var_name (str): The name of the variable to be used in the output file, which should be descriptive of the diagnostic being computed.
            header_date (str): A string representing the date to be included in the header of the output file, providing temporal context for the data.
            units (str): The units of the computed diagnostic field, which should be included in the metadata for clarity and proper interpretation of the results.
            description (str): A human-readable description of the diagnostic being computed, which can be included in metadata to provide additional context for users of the output data. 

        Returns:
            None
        """
        write_intermediate_data(intermediate_file, data_slab, level, projection, out_var_name, header_date, units, self.map_source, description)


__all__ = ['ProductDiagnostic']
