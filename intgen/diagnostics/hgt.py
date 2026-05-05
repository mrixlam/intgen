#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Derived Height Computation from Geopotential Slabs

This module defines the `DiagHGT` class, which processes geopotential-like input variables (e.g., `GEOPT`, `SOILGEO`) to compute corresponding height fields (`GHT`, `SOILHGT`). The class inherits from `ProductDiagnostic` and implements a `process` method that performs unit conversion from geopotential (m^2/s^2) to height (m) by dividing by gravitational acceleration (9.81 m/s^2). The resulting height fields are written using the base class's `write_result` method, ensuring consistent metadata and output formatting. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

from typing import Any, Union
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagHGT(ProductDiagnostic):
    """ Diagnostic class for computing height fields from geopotential slabs. """

    def process(self: "DiagHGT", 
                field_name: str, 
                level: Union[float, int], 
                projection: Any, 
                header_date: str, 
                data_slab: Any, 
                intermediate_file: Any) -> None:
        """
        This method computes height fields from geopotential slabs based on the input field name. It supports both `GEOPT` for general geopotential and `SOILGEO` for soil geopotential, converting them to `GHT` and `SOILHGT` respectively. It uses the `write_result` method from the base class to output the computed height fields with appropriate metadata. 

        Parameters:
            field_name (str): The name of the input field (e.g., 'GEOPT', 'SOILGEO').
            level (Union[float, int]): The vertical level associated with the data slab.
            projection (Any): The spatial projection information for the output data.
            header_date (str): The date string to be included in the output metadata.
            data_slab (Any): The input data slab containing geopotential values.
            intermediate_file (Any): A reference to an intermediate file for storing results. 

        Returns:
            None
        """
        if field_name == 'GEOPT':
            print('Computing GHT at', level)
            self.write_result(intermediate_file, data_slab / 9.81, level, projection, 'GHT', header_date, 'm', 'Geopotential height')

        elif field_name == 'SOILGEO':
            print('Computing SOILHGT')
            self.write_result(intermediate_file, data_slab / 9.81, SURFACE_SENTINEL, projection, 'SOILHGT', header_date, 'm', 'Geopotential height')

        else:
            return
