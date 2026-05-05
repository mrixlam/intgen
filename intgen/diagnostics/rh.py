#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Relative Humidity Computation from Temperature and Specific Humidity Slabs

This module defines the `DiagRH` class, a diagnostic that computes relative humidity (RH) from buffered temperature and specific humidity slabs at various vertical levels. It implements the Murphy & Koop (2005) formulation for saturation vapor pressure, applies a numerical safety clip to ensure physical realism, and writes RH results with consistent metadata attribution. The diagnostic buffers incoming slabs keyed by vertical level and only computes RH when all necessary fields (temperature, specific humidity, and pressure) are available for that level. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

import math
import numpy as np
from typing import Any, Dict, Tuple, Union
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagRH(ProductDiagnostic):
    """ Diagnostic to compute relative humidity (RH) from temperature and specific humidity slabs. """

    def __init__(self: "DiagRH", 
                 product_name: str | None = None, 
                 map_source: str | None = None) -> None:
        """
        This constructor initializes the DiagRH instance, setting up an internal buffer to store incoming temperature, specific humidity, and pressure slabs keyed by vertical level. It accepts optional parameters for product naming and provenance metadata, which are passed to the base ProductDiagnostic constructor. The buffered storage is implemented as a dictionary that maps tuples of (field type, vertical level) to their corresponding 2-D NumPy arrays. 

        Parameters:
            product_name (str | None): Optional name for the diagnostic product, used for metadata attribution in output files. If None, a default name based on the class name will be used.
            map_source (str | None): Optional string indicating the source of the mapping or projection information, used for metadata attribution in output files. If None, a default value will be used. 

        Returns:
            None 
        """
        super().__init__(product_name=product_name, map_source=map_source)
        self.buffered_level_slabs: Dict[Tuple[str, float], np.ndarray] = {}

    def compute_saturation_mixing_ratio(self: "DiagRH", 
                                        temperature_kelvin: np.ndarray, 
                                        ambient_pressure_pa: Union[float, np.ndarray]) -> np.ndarray:
        """
        This method computes the saturation mixing ratio (kg/kg) given temperature in Kelvin and ambient pressure in Pascals using the Murphy & Koop (2005) formulation for saturation vapor pressure over liquid water. It applies a numerical safety clip to ensure that the computed saturation vapor pressure does not exceed 99% of the ambient pressure, thus avoiding unphysical values and ensuring numerical stability when computing relative humidity. The method is fully vectorized to handle both scalar and array inputs for temperature and pressure, returning an array of saturation mixing ratios with the same shape as the input temperature array. 

        Parameters:
            temperature_kelvin (np.ndarray): Temperature in Kelvin, can be a scalar or a 2-D array (latitude x longitude).
            ambient_pressure_pa (float | np.ndarray): Ambient pressure in Pascals, can be a scalar or a 2-D array matching the shape of `temperature_kelvin`. 

        Returns:
            np.ndarray: Saturation mixing ratio in kg/kg, with the same shape as `temperature_kelvin`. 
        """
        # ensure numpy arrays for vectorized operations
        temperature_array = np.asarray(temperature_kelvin, dtype=float)
        pressure_array = np.asarray(ambient_pressure_pa, dtype=float)

        # Murphy & Koop (2005) formulation for saturation vapor pressure
        # over liquid water (ln(e) with e in Pa)
        # ln(e) = A + B/T + C*ln(T) + D*T + tanh(E*(T - F)) * (G + H/T + I*ln(T) + J*T)
        # coefficients below follow Murphy & Koop (2005).
        log_temperature = np.log(temperature_array)
        base_log_saturation_term = 54.842763 - 6763.22 / temperature_array - 4.21 * log_temperature + 0.000367 * temperature_array
        tanh_correction_term = np.tanh(0.0415 * (temperature_array - 218.8)) * (
            53.878 - 1331.22 / temperature_array - 9.44523 * log_temperature + 0.014025 * temperature_array
        )
        log_saturation_vapor_pressure = base_log_saturation_term + tanh_correction_term

        # saturation vapor pressure in Pascals
        saturation_vapor_pressure_pa = np.exp(log_saturation_vapor_pressure)

        # safety clip: ensure saturation vapor pressure is strictly less than ambient
        # pressure to avoid division-by-zero or negative denominators; use 0.99 factor
        # to preserve physical realism while guarding numerics.
        clipped_saturation_vapor_pressure = np.minimum(saturation_vapor_pressure_pa, 0.99 * pressure_array)

        # mixing ratio (epsilon = 0.622, the ratio of molecular weights of water vapour and dry air)
        vapor_pressure_ratio_epsilon = 0.622
        saturation_mixing_ratio_result = vapor_pressure_ratio_epsilon * clipped_saturation_vapor_pressure / (pressure_array - clipped_saturation_vapor_pressure)
        return saturation_mixing_ratio_result

    def process(self: 'DiagRH', 
                field_name: str, 
                level: float, 
                projection: Any, 
                header_date: str, 
                data_slab: np.ndarray, 
                intermediate_file: Any) -> None:
        """
        This method processes incoming field slabs for temperature (TT), specific humidity (SPECHUMD), and pressure (PRESSURE) at various vertical levels. It buffers the slabs keyed by field type and vertical level, and only computes relative humidity when all three necessary fields are available for a given level. The method uses the actual pressure field (not the xlvl label) when computing saturation mixing ratio, ensuring accurate RH calculations. Once computed, it writes the RH results with appropriate metadata attribution and cleans up the buffered slabs for that level to free memory. 

        Parameters:
            field_name (str): Name of the incoming field (e.g., 'TT', 'SPECHUMD', 'PRESSURE').
            level (float): Vertical level of the incoming slab, used for buffering and matching fields.
            projection (Any): Projection information for the slab, used for metadata attribution in output files.
            header_date (str): Date string from the input file header, used for metadata attribution in output files.
            data_slab (np.ndarray): 2-D array containing the field data for the given level and field name.
            intermediate_file (Any): File handle or object representing the intermediate output file where results should be written. 

        Returns:
            None
        """
        if field_name == 'SPECHUMD':
            self.buffered_level_slabs[('q', level)] = data_slab
        elif field_name == 'PRESSURE':
            # Buffer the actual 3D pressure field (not xlvl label)
            self.buffered_level_slabs[('p', level)] = data_slab
        elif field_name == 'TT' and not math.isclose(level, SURFACE_SENTINEL):
            self.buffered_level_slabs[('tt', level)] = data_slab
        else:
            return

        # Compute RH ONLY when we have temperature, specific humidity, AND pressure
        # Do NOT compute prematurely - PRESSURE arrives after TT/SPECHUMD from DiagPRES
        if ('tt', level) in self.buffered_level_slabs and ('q', level) in self.buffered_level_slabs and ('p', level) in self.buffered_level_slabs:
            print(f'  Computing RH at level {level:.1f}')
            # Use the actual pressure field, not the xlvl label
            pressure_field = self.buffered_level_slabs[('p', level)]
            saturation_mixing_ratio = self.compute_saturation_mixing_ratio(self.buffered_level_slabs[('tt', level)], pressure_field)
            actual_water_vapor_mixing_ratio = self.buffered_level_slabs[('q', level)] / (1.0 - self.buffered_level_slabs[('q', level)])
            relative_humidity_percent = 100.0 * actual_water_vapor_mixing_ratio / saturation_mixing_ratio

            # Clip RH to physically realistic range [0, 105%] for numerical stability
            # relative_humidity_percent = np.clip(relative_humidity_percent, 0.0, 105.0)

            self.write_result(intermediate_file, relative_humidity_percent, level, projection, 'RH', header_date, '%', 'Relative humidity')

            del self.buffered_level_slabs[('tt', level)]
            del self.buffered_level_slabs[('q', level)]
            del self.buffered_level_slabs[('p', level)]
