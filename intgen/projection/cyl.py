#!/usr/bin/env python3

"""
IntGen Projection Management Module: Cylindrical Projection Class

This module defines the `Cylindrical` class, a dataclass representing simple cylindrical projections for use in legacy binary writers. The class includes parameters specific to cylindrical projections, such as grid spacing and central meridian, and implements the `proj_args()` method to produce the ordered argument values and formats required for binary emission. The `validate()` method ensures that the projection parameters are consistent and valid before emission. This class is designed to be used in conjunction with the base `Projection` class and other projection types defined in the `intgen.projection` package. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any, Dict

from .base import Projection


@dataclass
class Cylindrical(Projection):
    """ Cylindrical projection parameters for legacy binary writers. """

    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0
    central_longitude: float = 0.0

    proj_code: int = 5

    def proj_args(self: "Cylindrical") -> Tuple[List[Any], List[Any]]:
        """
        This method produces the ordered list of argument values and corresponding format specifiers required for emitting the cylindrical projection parameters in a binary format. The values are derived from the instance attributes, and the formats indicate how each value should be serialized by the writer (e.g., 'ARRCHAR' for character arrays and 'FP32' for 32-bit floating-point numbers). The method first validates the projection parameters before constructing the output lists. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: A tuple containing two lists: the first list contains the projection argument values, and the second list contains the corresponding format specifiers. The order of values should match the order of formats for correct mapping during emission.  
        """
        self.validate()
        startloc_str = ''
        if getattr(self, 'startloc', None) is not None and hasattr(self.startloc, 'value'):
            startloc_str = self.startloc.value
        elif getattr(self, 'startloc', None) is not None:
            startloc_str = str(self.startloc)
        vals = [
            startloc_str.ljust(8)[0:8],
            self.startlat,
            self.startlon,
            self.grid_spacing_x,
            self.grid_spacing_y,
            self.central_longitude,
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 6
        return vals, fmts

    def to_wps_params(self: "Cylindrical") -> Dict[str, Any]:
        """
        This method converts the cylindrical projection parameters into a dictionary format suitable for use in WPS (Weather Prediction System) configurations. The returned dictionary includes key-value pairs that represent the necessary parameters for configuring the cylindrical projection in a WPS-based application, such as the map projection type, reference latitude and longitude, grid spacing, and central longitude. This structured representation allows for easy integration with WPS-based applications and ensures that the necessary projection information is readily available for model configuration and execution. 

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the cylindrical projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', 'dy', and 'stand_lon', with corresponding values derived from the instance attributes of the Cylindrical class.
        """
        return {
            'map_proj': 'cylindrical',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.grid_spacing_x,
            'dy': self.grid_spacing_y,
            'stand_lon': self.central_longitude,
        }
