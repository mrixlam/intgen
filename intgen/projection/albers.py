#!/usr/bin/env python3

"""
IntGen Projection Management Module: Albers Equal-Area Conic (NAD83) Projection Class

This module defines the `AlbersNAD83` dataclass, which encapsulates the parameters and metadata for the Albers Equal-Area Conic projection using the NAD83 datum. The class inherits from the base `Projection` class and implements the `proj_args` method to produce a structured representation of the projection parameters suitable for binary emission by writer utilities. The class includes fields for central longitude, standard parallels, grid spacing, and an optional start location. Validation of parameters is handled by the inherited `validate` method, ensuring that the projection metadata is consistent and complete before use. 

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
class AlbersNAD83(Projection):
    """ Albers Equal-Area Conic Projection with NAD83 Datum Parameters """

    central_longitude: float = 0.0
    standard_parallel_1: float = 0.0
    standard_parallel_2: float = 0.0
    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0

    proj_code: int = 105

    def proj_args(self: "AlbersNAD83") -> Tuple[List[Any], List[Any]]:
        """
        This method generates the projection metadata values and their corresponding format tokens for binary emission. It first validates the projection parameters using the inherited `validate` method, then constructs a list of values including the start location (if available) and the specific parameters of the Albers projection. The format tokens indicate how each value should be represented in binary form, with the start location as an array of characters and the numerical parameters as 32-bit floating-point values. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: A tuple containing a list of projection parameter values and a corresponding list of format tokens for binary emission. 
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
            self.standard_parallel_2,
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 8
        return vals, fmts

    def to_wps_params(self: "AlbersNAD83") -> Dict[str, Any]:
        """
        This method converts the AlbersNAD83 projection parameters into a dictionary format suitable for use in WPS (Weather Prediction System) configurations. It includes the map projection type, reference latitude and longitude, grid spacing, standard parallels, and other relevant parameters. This structured representation allows for easy integration with WPS-based applications and ensures that the necessary projection information is readily available for model configuration and execution.

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the AlbersNAD83 projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', 'dy', 'stand_lon', 'truelat1', and 'truelat2', with corresponding values derived from the instance attributes of the AlbersNAD83 class. 
        """
        return {
            'map_proj': 'albers_nad83',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.grid_spacing_x,
            'dy': self.grid_spacing_y,
            'stand_lon': self.central_longitude,
            'truelat1': self.standard_parallel_1,
            'truelat2': self.standard_parallel_2,
        }
