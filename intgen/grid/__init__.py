#!/usr/bin/env python3

"""
IntGen Grid Management Module: Package Shim and Public Exports

This module serves as the primary interface for grid management within the IntGen package. It provides a unified access point for all grid-related classes and functions, allowing users to easily import and utilize the grid functionalities without needing to navigate the internal structure of the package. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from .base import Grid, detect_grid
from .base import ModelLevelGrid, IsobaricGrid, SurfaceGrid

__all__ = [
    "Grid", 
    "ModelLevelGrid", 
    "IsobaricGrid", 
    "SurfaceGrid", 
    "detect_grid"
]

