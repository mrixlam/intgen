#!/usr/bin/env python3

"""
IntGen Core Module: Centralized Constants and Sentinel Values

This module provides a single source of truth for sentinel values and default isobaric levels, ensuring consistency across different components of the intgen package. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
# Sentinel values for different variables
SURFACE_SENTINEL: float = 200100.0
SOILGEO_SENTINEL: float = 1.0
PMSL_SENTINEL: float = 201300.0

# Default isobaric levels in hPa, converted to Pa for internal use 
DEFAULT_ISOBARIC_LEVELS = [p * 100.0 for p in (1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10)]

# Expose constants in the module's namespace
__all__ = [
    'SURFACE_SENTINEL', 
    'SOILGEO_SENTINEL', 
    'PMSL_SENTINEL', 
    'DEFAULT_ISOBARIC_LEVELS'
]
