#!/usr/bin/env python3

"""
IntGen Diagnostics Module: Package Shim and Public Exports

This module serves as the public interface for the diagnostics subpackage of the IntGen project. It provides a centralized location for importing and managing the various components related to diagnostics, including file management, data validation, and processing utilities. The `FileManager` class is defined here to handle all file-related operations, such as constructing directory paths, ensuring directory structures, and locating downloaded files based on specified criteria. This module also includes static methods for extracting parameter short names and inferring data types from filenames, which are essential for organizing and categorizing downloaded data files. By centralizing these functionalities in a single module, we aim to simplify the import process for users of the diagnostics package and provide a clear entry point for accessing diagnostic tools and utilities. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

from intgen.diagnostics.snow import DiagSnow
from intgen.diagnostics.rh2m import DiagRH2m
from intgen.diagnostics.rh import DiagRH
from intgen.diagnostics.hgt import DiagHGT
from intgen.diagnostics.pres import DiagPRES

__all__ = [
    'DiagSnow', 
    'DiagRH2m', 
    'DiagRH', 
    'DiagHGT',
    'DiagPRES'
]
