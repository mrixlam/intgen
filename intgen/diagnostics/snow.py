#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Derived Snow Products from Surface Snow Density and Effective Concentration Slabs

This module defines the `DiagSnow` class, a diagnostic that computes water-equivalent snow mass and physical snow depth from buffered surface snow density and effective concentration slabs. The class listens for specific field and level combinations, buffers the relevant data, and performs the necessary calculations to derive the snow products. The results are written using a shared helper to ensure consistent metadata across outputs. The diagnostic is designed to be compact and deterministic, facilitating unit testing and reuse. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

import math
import numpy as np
from typing import Any, Optional
from intgen.diagnostics.base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagSnow(ProductDiagnostic):
    """ Diagnostic for computing derived snow products from surface snow density and effective concentration slabs. """

    def __init__(self: 'DiagSnow', 
                 product_name: str | None = None, 
                 map_source: str | None = None) -> None:
        """
        This constructor initializes the diagnostic, optionally deriving a default map source from the product name. It sets up internal buffers for surface snow density and effective concentration slabs, which will be populated during processing. 

        Parameters:
            product_name (str | None): Optional name of the product, used for metadata and default map source derivation.
            map_source (str | None): Optional explicit map source identifier. If not provided, it may be derived from the product name. 

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)
        self.snow_den: Optional[np.ndarray] = None
        self.snow_ec: Optional[np.ndarray] = None

    def process(self: 'DiagSnow', 
                field_name: str, 
                level: float, 
                projection: Any, 
                header_date: str, 
                data_slab: np.ndarray, 
                intermediate_file: Any) -> None:
        """
        This method processes incoming data slabs for surface snow density and effective concentration fields at the specified level. It buffers the relevant slabs until both are available, at which point it computes the water-equivalent snow mass and physical snow depth. The computed products are then written to the intermediate file with appropriate metadata. After processing, the internal buffers are reset to await the next set of inputs. 

        Parameters:
            field_name (str): The name of the field being processed (e.g., 'SNOW_DEN' for snow density, 'SNOW_EC' for effective concentration).
            level (float): The vertical level associated with the data slab, expected to be the surface sentinel value for this diagnostic.
            projection (Any): The spatial projection information associated with the data slab, used for output metadata.
            header_date (str): The date string from the data header, used for output metadata.
            data_slab (np.ndarray): The actual data array for the field being processed.
            intermediate_file (Any): A file-like object or handler where the computed snow products will be written. 

        Returns:
            None
        """
        if field_name == 'SNOW_DEN' and math.isclose(level, SURFACE_SENTINEL):
            self.snow_den = data_slab
        elif field_name == 'SNOW_EC' and math.isclose(level, SURFACE_SENTINEL):
            self.snow_ec = data_slab
        else:
            return

        if self.snow_den is not None and self.snow_ec is not None:
            print('Computing SNOWH and SNOW')
            # Convert effective concentration (kg m^-3) to water-equivalent
            # mass (kg m^-2) by scaling and then compute physical depth (m).
            water_equivalent_mass = self.snow_ec * 1000.0
            snow_depth = water_equivalent_mass / self.snow_den

            self.write_result(intermediate_file, water_equivalent_mass, SURFACE_SENTINEL, projection,
                              'SNOW', header_date, 'kg m**-2', 'Water equivalent snow mass')
            self.write_result(intermediate_file, snow_depth, SURFACE_SENTINEL, projection,
                              'SNOWH', header_date, 'm', 'Physical snow depth')

            # Clear buffers for the next timestep
            self.snow_den = None
            self.snow_ec = None
