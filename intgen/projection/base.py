from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Sequence, Any, Optional


class StartLocation(Enum):
    SWCORNER = 'SWCORNER'
    CENTER = 'CENTER  '


@dataclass
class Projection:
    """
    Base projection class.

    Subclasses should provide `proj_code` (numeric code used historically
    in the writer) and implement `proj_args()` which returns a tuple of
    (values_list, formats_list) suitable for `write_fortran_unformatted_record`.

    The base class provides simple validation helpers and documentation
    for commonly used fields.
    """

    startloc: StartLocation
    startlat: float
    startlon: float
    earth_radius: float = 6371229.0

    proj_code: int = 0

    def proj_args(self) -> Tuple[List[Any], List[Any]]:
        """
        Return (values, formats) for the projection-specific record.

        Values is a list of python objects (strings or numbers) and
        formats is a parallel list of format kinds (left generic here).
        Subclasses override this method.
        """
        raise NotImplementedError()

    def validate(self) -> None:
        """Basic validation performed for all projections."""
        if not isinstance(self.startloc, StartLocation):
            raise ValueError('startloc must be a StartLocation enum')


def projection_mapping(
    projection_input: Any,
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
    earth_radius: float,
) -> Projection:
    """
    Factory that maps legacy numeric/enum projection codes to the
    new Projection subclass instances. This centralizes legacy-format
    assembly so callers (e.g., `spec_output`) do not need bespoke
    packing logic per projection.

    Parameters mirror the legacy writer arguments.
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


