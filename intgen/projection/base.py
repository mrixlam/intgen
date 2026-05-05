#!/usr/bin/env python3

"""
IntGen Projection Management Module: Base Projection Class and Factory

This module defines the base `Projection` class and a factory function `projection_mapping` that maps legacy projection codes and parameters to typed `Projection` instances. The `Projection` class serves as an abstract base for specific projection implementations, while the factory function centralizes the logic for interpreting legacy inputs and producing the appropriate projection objects. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Any, Dict


class StartLocation(Enum):
    SWCORNER = 'SWCORNER'
    CENTER = 'CENTER  '


@dataclass
class Projection:
    """ Base class for grid projections in IntGen. """

    startloc: StartLocation
    startlat: float
    startlon: float
    earth_radius: float = 6371229.0

    proj_code: int = 0

    def proj_args(self: "Projection") -> Tuple[List[Any], List[Any]]:
        """
        This method should be overridden by subclasses to return the specific projection arguments required for emission. The returned tuple should contain two lists: the first list contains the argument values, and the second list contains the corresponding argument names. The order of values should match the order of names for correct mapping during emission. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: A tuple containing two lists: the first list contains the projection argument values, and the second list contains the corresponding argument names. The order of values should match the order of names for correct mapping during emission. 
        """
        raise NotImplementedError()

    @classmethod
    def from_spec(cls, 
                  spec: Any) -> "Projection":
        """
        This class method should be overridden by subclasses to create an instance of the projection from a given specification object. The specification object may contain various parameters that define the projection, and the method should extract these parameters and use them to instantiate the appropriate `Projection` subclass.

        Parameters:
            spec (Any): A spec object containing projection parameters.

        Returns:
            Projection: A Projection instance built from the spec.
        """
        raise NotImplementedError(f"{cls.__name__} does not implement from_spec")

    def to_wps_params(self: "Projection") -> Dict[str, Any]:
        """
        This method should be overridden by subclasses to convert the projection parameters into a dictionary format suitable for use in WPS (Weather Prediction System) configurations. The returned dictionary should contain key-value pairs that represent the necessary parameters for configuring the projection in a WPS-based application.

        Parameters:
            None

        Returns:
            Dict[str, Any]: WPS namelist parameters for this projection.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement to_wps_params")

    def validate(self: "Projection") -> None:
        """
        This method can be overridden by subclasses to perform validation of the projection parameters. It should raise appropriate exceptions if any parameters are invalid or inconsistent. The base implementation checks that the `startloc` parameter is a valid `StartLocation` enum member. 

        Parameters:
            None

        Returns:
            None
        """
        if not isinstance(self.startloc, StartLocation):
            raise ValueError('startloc must be a StartLocation enum')


def projection_mapping(projection_input: Any,
                       start_location_str: str,
                       start_latitude: float,
                       start_longitude: float,
                       delta_latitude: float,
                       delta_longitude: float,
                       grid_dx: float,
                       grid_dy: float,
                       central_longitude: float,
                       standard_parallel_1: float,
                       standard_parallel_2: float,
                       earth_radius: float,) -> Projection:
    """
    This factory function maps legacy projection identifiers and parameters to typed `Projection` instances. It takes a variety of inputs that may represent the projection type (such as integers, strings, Enums, or objects convertible to integers) and uses them to determine which specific `Projection` subclass to instantiate. The function also processes the start location string to determine the appropriate `StartLocation` enum member. The mapping logic is based on the legacy projection codes and their corresponding projection types. If the input code does not match any known projection, the function defaults to returning a `LatLon` projection instance. 

    Parameters:
        projection_input (Any): The input that identifies the projection type. This can be an integer, string, Enum, or any object that can be converted to an integer. The function will attempt to interpret this input to determine the projection code.
        start_location_str (str): A string indicating the starting location of the grid. It should start with 'SW' for southwest corner or 'CENTER' for center. The function will convert this string to the corresponding `StartLocation` enum member.
        start_latitude (float): The starting latitude of the grid.
        start_longitude (float): The starting longitude of the grid.
        delta_latitude (float): The latitude increment between grid points.
        delta_longitude (float): The longitude increment between grid points.
        grid_dx (float): The grid spacing in the x-direction (used for certain projections).
        grid_dy (float): The grid spacing in the y-direction (used for certain projections).
        central_longitude (float): The central longitude for projections that require it.
        standard_parallel_1 (float): The first standard parallel for projections that require it.
        standard_parallel_2 (float): The second standard parallel for projections that require it.
        earth_radius (float): The radius of the Earth to be used in the projection calculations.    

    Returns:
        Projection: An instance of a subclass of `Projection` that corresponds to the identified projection type based on the input parameters. If the input code does not match any known projection, a `LatLon` projection instance will be returned by default. 
    """
    from .latlon import LatLon
    from .gauss import Gauss
    from .mercator import Mercator
    from .lc import LambertConformal
    from .ps import PolarStereographic
    from .ps_wgs84 import PolarStereographicWGS84
    from .cyl import Cylindrical
    from .cassini import Cassini
    from .albers import AlbersNAD83
    from .rotll import RotatedLatLon

    start_location_enum = StartLocation.SWCORNER if str(start_location_str).strip().upper().startswith('SW') else StartLocation.CENTER
    code = 0

    if isinstance(projection_input, Enum):
        try:
            code = int(projection_input.value)
        except Exception:
            code = 0
    elif isinstance(projection_input, int):
        code = int(projection_input)
    elif isinstance(projection_input, str):
        try:
            code = int(projection_input)
        except Exception:
            code = 0
    else:
        try:
            if hasattr(projection_input, '__int__'):
                code = int(projection_input)
        except Exception:
            code = 0

    if code == 0:
        return LatLon(startloc=start_location_enum, 
                      startlat=start_latitude, 
                      startlon=start_longitude, 
                      delta_latitude=delta_latitude, 
                      delta_longitude=delta_longitude, 
                      earth_radius=earth_radius)
    if code == 4:
        return Gauss(startloc=start_location_enum, 
                     startlat=start_latitude, 
                     startlon=start_longitude, 
                     delta_latitude=delta_latitude, 
                     delta_longitude=delta_longitude, 
                     earth_radius=earth_radius)
    if code == 3:
        return Mercator(startloc=start_location_enum, 
                        startlat=start_latitude, 
                        startlon=start_longitude, 
                        grid_spacing_x=grid_dx, 
                        grid_spacing_y=grid_dy, 
                        standard_parallel_1=standard_parallel_1, 
                        earth_radius=earth_radius)
    if code == 1:
        return LambertConformal(startloc=start_location_enum, 
                                startlat=start_latitude, 
                                startlon=start_longitude, 
                                grid_spacing_x=grid_dx, 
                                grid_spacing_y=grid_dy, 
                                central_longitude=central_longitude, 
                                standard_parallel_1=standard_parallel_1, 
                                standard_parallel_2=standard_parallel_2, 
                                earth_radius=earth_radius)
    if code == 2:
        return PolarStereographic(startloc=start_location_enum, 
                                  startlat=start_latitude, 
                                  startlon=start_longitude, 
                                  grid_spacing_x=grid_dx, 
                                  grid_spacing_y=grid_dy, 
                                  central_longitude=central_longitude, 
                                  standard_parallel_1=standard_parallel_1, 
                                  earth_radius=earth_radius)
    if code == 102:
        return PolarStereographicWGS84(startloc=start_location_enum, 
                                       startlat=start_latitude, 
                                       startlon=start_longitude, 
                                       grid_spacing_x=grid_dx, 
                                       grid_spacing_y=grid_dy, 
                                       central_longitude=central_longitude, 
                                       standard_parallel_1=standard_parallel_1)
    if code == 5:
        return Cylindrical(startloc=start_location_enum, 
                           startlat=start_latitude, 
                           startlon=start_longitude, 
                           grid_spacing_x=grid_dx, 
                           grid_spacing_y=grid_dy, 
                           central_longitude=central_longitude, 
                           earth_radius=earth_radius)
    if code == 6:
        return Cassini(startloc=start_location_enum, 
                       startlat=start_latitude, 
                       startlon=start_longitude, 
                       grid_spacing_x=grid_dx, 
                       grid_spacing_y=grid_dy, 
                       central_longitude=central_longitude, 
                       standard_parallel_1=standard_parallel_1, 
                       earth_radius=earth_radius)
    if code == 105:
        return AlbersNAD83(startloc=start_location_enum, 
                           startlat=start_latitude, 
                           startlon=start_longitude, 
                           grid_spacing_x=grid_dx, 
                           grid_spacing_y=grid_dy,
                           central_longitude=central_longitude,
                           standard_parallel_1=standard_parallel_1,
                           standard_parallel_2=standard_parallel_2,
                           earth_radius=earth_radius)
    if code == 203:
        return RotatedLatLon(startloc=start_location_enum, 
                             startlat=start_latitude, 
                             startlon=start_longitude, 
                             delta_latitude=delta_latitude, 
                             delta_longitude=delta_longitude, 
                             rot_pole_lat=standard_parallel_1, 
                             rot_pole_lon=central_longitude, 
                             earth_radius=earth_radius)

    return LatLon(startloc=start_location_enum, 
                  startlat=start_latitude, 
                  startlon=start_longitude, 
                  delta_latitude=delta_latitude, 
                  delta_longitude=delta_longitude, 
                  earth_radius=earth_radius)


