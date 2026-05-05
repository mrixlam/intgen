#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Two-Meter Relative Humidity Computation from Temperature and Dew-Point Slabs

This module defines the `DiagRH2m` class, a diagnostic that computes two-meter relative humidity (RH) from buffered temperature and dew-point slabs. The class listens for specific field and level combinations, buffers the relevant data, and performs the RH calculation using an exponential Clausius–Clapeyron-based relation. The resulting RH percentage field is written using a shared helper to ensure consistent metadata across outputs. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

import math
import numpy as np
from typing import Any, Optional
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagRH2m(ProductDiagnostic):
    """ Diagnostic for computing two-meter relative humidity (RH) from temperature and dew-point slabs. """

    def __init__(self: 'DiagRH2m', 
                 product_name: str | None = None, 
                 map_source: str | None = None) -> None:
        """
        This constructor initializes the diagnostic, optionally deriving a default map source from the product name. It sets up internal buffers for temperature and dew-point slabs, which will be populated during processing. 

        Parameters:
            product_name (str | None): Optional name of the product, used for metadata and default map source derivation.
            map_source (str | None): Optional explicit map source identifier. If not provided, it may be derived from the product name. 

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)

        self.temperature_2m: Optional[np.ndarray] = None
        self.dewpoint_2m: Optional[np.ndarray] = None

    def process(self: 'DiagRH2m', 
                field_name: str, 
                level: float, 
                projection: Any, 
                header_date: str, 
                data_slab: np.ndarray, 
                intermediate_file: Any) -> None:
        """
        This method processes incoming data slabs for temperature and dew-point fields at the specified level. It buffers the relevant slabs until both are available, at which point it computes the two-meter relative humidity using an exponential relation based on the Clausius–Clapeyron equation. The computed RH percentage is then written to the intermediate file with appropriate metadata. After processing, the internal buffers are reset to await the next set of inputs. 

        Parameters:
            field_name (str): The name of the field being processed (e.g., 'TT' for temperature, 'DEWPT' for dew-point).
            level (float): The vertical level associated with the data slab, expected to be the surface sentinel value for this diagnostic.
            projection (Any): The spatial projection information associated with the data slab, used for output metadata.
            header_date (str): The date string from the data header, used for output metadata.
            data_slab (np.ndarray): The actual data array for the field being processed.
            intermediate_file (Any): A file-like object or handler where the computed RH field will be written.

        Returns:
            None
        """
        if field_name == 'TT' and math.isclose(level, SURFACE_SENTINEL):
            self.temperature_2m = data_slab
        elif field_name == 'DEWPT' and math.isclose(level, SURFACE_SENTINEL):
            self.dewpoint_2m = data_slab
        else:
            return

        if self.temperature_2m is not None and self.dewpoint_2m is not None:
            print(f'Computing RH at {SURFACE_SENTINEL}')

            latent_heat = 2.5e6
            gas_constant_vapor = 461.5
            rh_percent = np.exp(latent_heat / gas_constant_vapor * (1.0 / self.temperature_2m - 1.0 / self.dewpoint_2m)) * 1.0e2

            self.write_result(intermediate_file, rh_percent, SURFACE_SENTINEL, projection, 'RH', header_date, '%', 'Relative humidity')

            self.temperature_2m = None
            self.dewpoint_2m = None
