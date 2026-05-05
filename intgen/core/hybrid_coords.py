#!/usr/bin/env python3

"""
IntGen Core Module: Hybrid Coordinate System Utilities for ECMWF L137 Model

This module provides functions to load ECMWF L137 hybrid coefficients and compute pressures at full model levels based on surface pressure. The hybrid coordinate system is defined by coefficients A and B that relate surface pressure to pressures at half levels, which are then averaged to obtain full-level pressures. The module includes error handling for missing coefficient files and invalid model level requests, and it caches the coefficients for efficient repeated use. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import os
import numpy as np
from typing import Tuple


def load_ecmwf_l137_coeffs() -> Tuple[np.ndarray, np.ndarray]:
    """
    This function loads the ECMWF L137 hybrid coefficients from a text file and returns them as two separate NumPy arrays. The coefficients are expected to be in a file named `L137_model_levels.txt` located in the `ecmwf_coeffs` directory relative to this module. The function reads the file, parses the level numbers and corresponding A and B coefficients, and returns them as arrays. It includes error handling for missing files and invalid formats. 

    Parameters:
        None

    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple containing two NumPy arrays: the first array contains the A coefficients and the second array contains the B coefficients for the half levels of the ECMWF L137 model. Each array will have a length corresponding to the number of half levels defined in the coefficient file. 
    """
    # Find coefficient file relative to this module
    module_dir = os.path.dirname(__file__)
    coeff_file = os.path.join(module_dir, '..', '..', 'ecmwf_coeffs', 'L137_model_levels.txt')
    
    if not os.path.exists(coeff_file):
        raise FileNotFoundError(f"ECMWF coefficient file not found: {coeff_file}")
    
    parsed_level_numbers = []
    a_coeffs = []
    b_coeffs = []
    
    with open(coeff_file, 'r') as coeff_file_handle:
        for line in coeff_file_handle:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            line_parts = line.split()
            if len(line_parts) != 3:
                continue
            
            try:
                parsed_level_number = int(line_parts[0])
                half_level_a_value = float(line_parts[1])
                half_level_b_value = float(line_parts[2])
                parsed_level_numbers.append(parsed_level_number)
                a_coeffs.append(half_level_a_value)
                b_coeffs.append(half_level_b_value)
            except (ValueError, IndexError):
                continue
    
    if len(a_coeffs) == 0:
        raise ValueError(f"No valid coefficients found in {coeff_file}")
    
    return np.array(a_coeffs), np.array(b_coeffs)


def compute_full_level_pressure(surface_pressure: float, 
                                model_level: int) -> float:
    """
    This function computes the pressure at a specified full model level for the ECMWF L137 model using the hybrid coordinate system. It takes the surface pressure and the desired model level as inputs, loads the A and B coefficients for the half levels, and calculates the pressures at the adjacent half levels. The full-level pressure is then obtained by averaging these two half-level pressures. The function includes error handling for invalid model level requests. 

    Parameters:
        surface_pressure (float): The surface pressure in Pascals (Pa).
        model_level (int): The full model level number (1 to 137) for which to compute the pressure. 

    Returns:
        float: The computed pressure at the specified full model level in Pascals (Pa). 
    """
    a_coeffs, b_coeffs = load_ecmwf_l137_coeffs()
    
    if model_level < 1 or model_level > 137:
        raise ValueError(f"Model level {model_level} out of range [1, 137]")
    
    # Full level k uses half-levels k and k+1 (0-indexed: k-1 and k)
    idx_lower = model_level - 1  # Half-level below
    idx_upper = model_level      # Half-level above
    
    if idx_upper >= len(a_coeffs):
        idx_upper = len(a_coeffs) - 1
    
    # Compute pressure at half-levels
    half_level_pressure_below = a_coeffs[idx_lower] + b_coeffs[idx_lower] * surface_pressure
    half_level_pressure_above = a_coeffs[idx_upper] + b_coeffs[idx_upper] * surface_pressure
    
    # Full-level pressure is average of adjacent half-levels
    return (half_level_pressure_below + half_level_pressure_above) / 2.0


def compute_all_full_level_pressures(surface_pressure: np.ndarray) -> np.ndarray:
    """
    This function computes the pressures at all full model levels for the ECMWF L137 model given an array of surface pressures. It loads the A and B coefficients for the half levels, computes the pressures at all half levels for each surface pressure, and then averages adjacent half-level pressures to obtain the full-level pressures. The function is designed to handle both scalar and array inputs for surface pressure, returning an array of pressures at all 137 full levels. 

    Parameters:
        surface_pressure (np.ndarray): An array of surface pressures in Pascals (Pa). This can be a scalar or an array of any shape. 

    Returns:
        np.ndarray: An array of pressures at all 137 full model levels in Pascals (Pa). The shape of the output will be (137,) if the input is scalar, or (137, ...) matching the shape of the input surface pressure array if it is not scalar. 
    """
    a_coeffs, b_coeffs = load_ecmwf_l137_coeffs()
    
    surface_pressure_array = np.asarray(surface_pressure)
    
    # Compute half-level pressures: P_half = A + B * PS
    # Broadcasting: a_coeffs[:, None] * surface_pressure_array[None, ...] if surface_pressure_array is multidim
    if surface_pressure_array.ndim == 0:
        half_level_pressures = a_coeffs + b_coeffs * surface_pressure_array
        # Full level k is average of half-levels k and k+1
        full_level_pressures = (half_level_pressures[:-1] + half_level_pressures[1:]) / 2.0
        return full_level_pressures[:137]  # Return first 137 full levels
    else:
        # Array of surface pressures
        # Expand dims for broadcasting
        surface_pressure_expanded = surface_pressure_array.reshape((1,) + surface_pressure_array.shape)  # (1, ...)
        a_coefficients_expanded = a_coeffs.reshape((-1,) + (1,) * surface_pressure_array.ndim)  # (138, 1, 1, ...)
        b_coefficients_expanded = b_coeffs.reshape((-1,) + (1,) * surface_pressure_array.ndim)  # (138, 1, 1, ...)
        
        half_level_pressures = a_coefficients_expanded + b_coefficients_expanded * surface_pressure_expanded  # (138, ...)
        full_level_pressures = (half_level_pressures[:-1] + half_level_pressures[1:]) / 2.0  # (137, ...)
        return full_level_pressures


# Cache the coefficients after first load
_CACHED_COEFFS = None


def get_cached_coeffs() -> Tuple[np.ndarray, np.ndarray]:
    """
    This function returns the cached ECMWF L137 hybrid coefficients. If the coefficients have not been loaded yet, it calls `load_ecmwf_l137_coeffs()` to load and cache them. This allows for efficient repeated access to the coefficients without needing to read the file multiple times. 

    Parameters:
        None

    Returns:
        Tuple[np.ndarray, np.ndarray]: Cached `(a_coeffs, b_coeffs)` arrays.
    """
    global _CACHED_COEFFS

    if _CACHED_COEFFS is None:
        _CACHED_COEFFS = load_ecmwf_l137_coeffs()

    return _CACHED_COEFFS
