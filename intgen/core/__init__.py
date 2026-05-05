#!/usr/bin/env python3

"""
IntGen Core Module: Package Shim and Public Exports

This module serves as the central point for importing and exposing the core components of the IntGen package. It imports the necessary functions and classes from the internal core module and makes them available for users of the package. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
# Import core components for public API
from intgen.core import (
    spec_input, 
    spec_output, 
    spec_datetime, 
    era5_spec, 
    ifs_spec, 
    processor, 
    spec_vars
)

# Expose the imported components in the module's namespace
__all__ = [
    'spec_input',
    'spec_datetime',
    'era5_spec',
    'ifs_spec',
    'spec_output',
    'processor',
    'spec_vars',
]

