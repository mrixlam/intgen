#!/usr/bin/env python3

"""
IntGen Projection Management Module: Mercator (Cylindrical) Projection Class

This module defines the `Mercator` dataclass, a specific implementation of the `Projection` base class for Mercator (cylindrical) grids. It encapsulates the parameters necessary to describe a Mercator grid and provides a method to generate the appropriate argument values and format tokens for binary emission. 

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
class Mercator(Projection):
    """ Mercator (Cylindrical) Projection Class for Mercator grids. """

    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0
    standard_parallel_1: float = 0.0
    central_longitude: float = 0.0

    proj_code: int = 3

    def proj_args(self: "Mercator") -> Tuple[List[Any], List[Any]]:
        """
        This method generates the argument values and format tokens for binary emission based on the Mercator projection parameters. It validates the parameters and constructs a list of values and corresponding format tokens that can be used for binary encoding. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: `(values, formats)` for binary emission.
        """
        self.validate()
        startloc_str = ''
        if getattr(self, 'startloc', None) is not None and hasattr(self.startloc, 'value'):
            startloc_str = self.startloc.value
        elif getattr(self, 'startloc', None) is not None:
            startloc_str = str(self.startloc)
        vals = [startloc_str.ljust(8)[0:8], self.startlat, self.startlon, self.grid_spacing_x, self.grid_spacing_y, self.standard_parallel_1, self.earth_radius]
        fmts = ['ARRCHAR'] + ['FP32'] * 6
        return vals, fmts

    def to_wps_params(self: "Mercator") -> Dict[str, Any]:
        """
        This method converts the Mercator projection parameters into a dictionary format suitable for WPS (Weather Research and Forecasting Preprocessing System) configurations. The method extracts relevant attributes from the Mercator instance and maps them to the expected keys used in WPS configuration files. This allows for seamless integration of the Mercator projection parameters into WPS workflows, ensuring that the necessary information is correctly formatted and accessible for preprocessing tasks.

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the Mercator projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', 'dy', and 'truelat1', with corresponding values derived from the instance attributes of the Mercator class.
        """
        return {
            'map_proj': 'mercator',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.grid_spacing_x,
            'dy': self.grid_spacing_y,
            'truelat1': self.standard_parallel_1,
        }
