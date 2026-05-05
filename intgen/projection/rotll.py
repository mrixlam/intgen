#!/usr/bin/env python3

"""
IntGen Projection Management Module: Rotated Latitude-Longitude Projection Class

This module defines the `RotatedLatLon` dataclass, a specific implementation of the `Projection` base class for rotated latitude–longitude grids. It encapsulates the parameters necessary to describe a rotated latitude–longitude grid, including the rotated pole coordinates. It is a simple container used by writer and validation routines to assemble projection argument lists for binary output. The rotation parameters describe how the native grid is oriented relative to geographic coordinates. This class is intended for datasets that utilize a rotated latitude–longitude grid, which is commonly used in regional climate modeling to optimize grid orientation and resolution over specific areas of interest. 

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
class RotatedLatLon(Projection):
    """ Rotated Latitude-Longitude Projection Class for rotated latitude–longitude grids. """

    delta_latitude: float = 0.0
    delta_longitude: float = 0.0
    rot_pole_lat: float = 0.0
    rot_pole_lon: float = 0.0

    proj_code: int = 203

    def proj_args(self: "RotatedLatLon") -> Tuple[List[Any], List[Any]]:
        """
        This method generates the argument values and format tokens for binary emission based on the rotated latitude–longitude projection parameters. It validates the parameters and constructs a list of values and corresponding format tokens that can be used for binary encoding. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: `(values, formats)` suitable for emission.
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
            self.delta_latitude,
            self.delta_longitude,
            self.rot_pole_lat,
            self.rot_pole_lon,
            self.earth_radius,
        ]

        fmts = ['ARRCHAR'] + ['FP32'] * 7
        return vals, fmts

    def to_wps_params(self: "RotatedLatLon") -> Dict[str, Any]:
        """
        This method converts the Rotated Latitude-Longitude projection parameters into a dictionary format suitable for WPS (Weather Research and Forecasting Preprocessing System) configurations. The method extracts relevant attributes from the RotatedLatLon instance and maps them to the expected keys used in WPS configuration files. This allows for seamless integration of the Rotated Latitude-Longitude projection parameters into WPS workflows, ensuring that the necessary information is correctly formatted and accessible for preprocessing tasks.

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the Rotated Latitude-Longitude projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', 'dy', 'pole_lat', and 'pole_lon', with corresponding values derived from the instance attributes of the RotatedLatLon class.
        """
        return {
            'map_proj': 'rotated_ll',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.delta_longitude,
            'dy': self.delta_latitude,
            'pole_lat': self.rot_pole_lat,
            'pole_lon': self.rot_pole_lon,
        }
