#!/usr/bin/env python3

"""
IntGen Projection Management Module: Polar Stereographic Projection Class

This module defines the `PolarStereographic` dataclass, a specific implementation of the `Projection` base class for polar stereographic grids. It encapsulates the parameters necessary to describe a polar stereographic grid and provides a method to generate the appropriate argument values and format tokens for binary emission. This class is intended for datasets that do not assume WGS84 geodesy by default, allowing users to specify a custom earth radius if needed. For datasets that assume WGS84 geodesy by default, users should utilize the `PolarStereographicWGS84` subclass, which configures a WGS84-consistent earth radius when no explicit radius is provided. This design allows for flexibility in handling different geodetic assumptions while maintaining a clear separation of concerns between the base polar stereographic implementation and the WGS84-specific configuration. 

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
class PolarStereographic(Projection):
    """ Polar Stereographic Projection Class for polar stereographic grids. """

    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0
    central_longitude: float = 0.0
    standard_parallel_1: float = 0.0

    proj_code: int = 2

    def proj_args(self: "PolarStereographic") -> Tuple[List[Any], List[Any]]:
        """
        This method generates the argument values and format tokens for binary emission based on the polar stereographic projection parameters. It validates the parameters and constructs a list of values and corresponding format tokens that can be used for binary encoding. 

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
        vals = [
            startloc_str.ljust(8)[0:8],
            self.startlat,
            self.startlon,
            self.grid_spacing_x,
            self.grid_spacing_y,
            self.central_longitude,
            self.standard_parallel_1,
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 7
        return vals, fmts

    def to_wps_params(self: "PolarStereographic") -> Dict[str, Any]:
        """
        This method converts the Polar Stereographic projection parameters into a dictionary format suitable for WPS (Weather Research and Forecasting Preprocessing System) configurations. The method extracts relevant attributes from the PolarStereographic instance and maps them to the expected keys used in WPS configuration files. This allows for seamless integration of the Polar Stereographic projection parameters into WPS workflows, ensuring that the necessary information is correctly formatted and accessible for preprocessing tasks.

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the Polar Stereographic projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', 'dy', 'stand_lon', and 'truelat1', with corresponding values derived from the instance attributes of the PolarStereographic class.
        """
        return {
            'map_proj': 'polar',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.grid_spacing_x,
            'dy': self.grid_spacing_y,
            'stand_lon': self.central_longitude,
            'truelat1': self.standard_parallel_1,
        }
