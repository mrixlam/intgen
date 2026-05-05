#!/usr/bin/env python3

"""
IntGen Projection Management Module: Gaussian Projection Class

This module defines the `Gauss` class, a dataclass representing Gaussian (reduced) latitude-longitude grids for use in legacy binary writers. The class includes parameters specific to Gaussian grids, such as latitude and longitude spacing, and implements the `proj_args()` method to produce the ordered argument values and formats required for binary emission. The `validate()` method ensures that the projection parameters are consistent and valid before emission. This class is designed to be used in conjunction with the base `Projection` class and other projection types defined in the `intgen.projection` package. 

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
class Gauss(Projection):
    """ Gaussian (reduced) latitude-longitude grid parameters for legacy binary writers. """

    delta_latitude: float = 0.0
    delta_longitude: float = 0.0

    proj_code: int = 4

    def proj_args(self: "Gauss") -> Tuple[List[Any], List[Any]]:
        """
        This method produces the ordered list of argument values and corresponding format specifiers required for emitting the Gaussian projection parameters in a binary format. The values are derived from the instance attributes, and the formats indicate how each value should be serialized by the writer (e.g., 'ARRCHAR' for character arrays and 'FP32' for 32-bit floating-point numbers). The method first validates the projection parameters before constructing the output lists. 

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

        vals = [startloc_str.ljust(8)[0:8], self.startlat, self.startlon, self.delta_latitude, self.delta_longitude, self.earth_radius]
        fmts = ['ARRCHAR', 'FP32', 'FP32', 'FP32', 'FP32', 'FP32']
        return vals, fmts

    def to_wps_params(self: "Gauss") -> Dict[str, Any]:
        """
        This method converts the Gaussian projection parameters into a dictionary format suitable for WPS (Weather Research and Forecasting Preprocessing System) configurations. The method extracts relevant attributes from the Gauss instance and maps them to the expected keys used in WPS configuration files. This allows for seamless integration of the Gaussian projection parameters into WPS workflows, ensuring that the necessary information is correctly formatted and accessible for preprocessing tasks.

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the Gaussian projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', and 'dy', with corresponding values derived from the instance attributes of the Gauss class.
        """
        return {
            'map_proj': 'lat-lon',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.delta_longitude,
            'dy': self.delta_latitude,
        }
