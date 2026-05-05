#!/usr/bin/env python3

"""
IntGen Diagnostics Module: ECMWF Model-Level Pressure and Geopotential Diagnostics

This diagnostic computes 3D pressure fields from ECMWF model-level data using the hybrid A and B coefficients, then optionally interpolates to standard isobaric levels. It also computes geopotential height from temperature, specific humidity, and pressure when enabled. The implementation closely follows the logic of the WPS calc_ecmwf_p.exe utility, ensuring compatibility with MPAS initialization requirements. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import warnings
import numpy as np
from typing import Any, Dict, Tuple, Optional, List
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL, DEFAULT_ISOBARIC_LEVELS
from intgen.core.hybrid_coords import get_cached_coeffs


class DiagPRES(ProductDiagnostic):
    """ Diagnostic for computing pressure fields from ECMWF model-level data. """
    
    def __init__(self: "DiagPRES", 
                 product_name: Optional[str] = None, 
                 map_source: Optional[str] = None,
                 interp_to_isobaric: bool = True,
                 isobaric_levels: Optional[List[float]] = None,
                 coeff_file: Optional[str] = None, 
                 downstream_diagnostics: Optional[List[Any]] = None,
                 compute_ght: bool = True, ) -> None:
        """
        This diagnostic computes 3D pressure fields from ECMWF model-level data using the hybrid A and B coefficients, then optionally interpolates to standard isobaric levels. It also computes geopotential height from temperature, specific humidity, and pressure when enabled. The implementation closely follows the logic of the WPS calc_ecmwf_p.exe utility, ensuring compatibility with MPAS initialization requirements. 

        Parameters:
            product_name (Optional[str]): Name of the product this diagnostic belongs to.
            map_source (Optional[str]): Source identifier for mapping metadata.
            interp_to_isobaric (bool): Whether to interpolate model-level fields to isobaric levels.
            isobaric_levels (Optional[List[float]]): List of target isobaric levels in Pa; defaults to standard levels if None.
            coeff_file (Optional[str]): Path to ECMWF hybrid coefficient file; ignored since coefficients are now cached internally.
            downstream_diagnostics (Optional[List[Any]]): List of diagnostics to notify with computed pressure fields.
            compute_ght (bool): Whether to compute geopotential height from temperature and humidity. 

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)
        
        self.interp_to_isobaric = interp_to_isobaric
        self.isobaric_levels = isobaric_levels or DEFAULT_ISOBARIC_LEVELS
        self.downstream_diagnostics = downstream_diagnostics or []
        self.compute_ght = compute_ght
        
        # Buffer for model-level fields: key = (field_name, level), value = 2D slab
        self.ml_buffer: Dict[Tuple[str, float], np.ndarray] = {}
        
        # Buffer for surface pressure and metadata
        self.surface_pressure: Optional[np.ndarray] = None
        self.surface_geopotential: Optional[np.ndarray] = None  # SOILGEO for terrain elevation
        self.projection: Optional[Any] = None
        self.header_date: Optional[str] = None
        
        # Model level tracking
        self.ml_levels: set = set()
        self.tt_levels: set = set()  # Track TT levels separately
        self.q_levels: set = set()   # Track SPECHUMD levels separately  
        self.expected_ml_count = 137  # ECMWF L137
        self.processing_complete = False  # Flag to prevent re-processing after buffers cleared
        
        # Load ECMWF hybrid coefficients from centralized module
        self.hybrid_a, self.hybrid_b = get_cached_coeffs()
        
    def _compute_3d_pressure(self: "DiagPRES", 
                             surface_pressure: np.ndarray) -> np.ndarray:
        """
        This method computes the 3D pressure field on model levels from the surface pressure and ECMWF hybrid A and B coefficients. 

        ECMWF defines pressure on half-levels (interfaces):
            P_half(k) = A(k) + B(k) * PS

        Full-level (model-level) pressure is the average of adjacent half-levels:
            P_full(k) = 0.5 * [P_half(k-1) + P_half(k)]
                      = 0.5 * [A(k-1) + A(k)] + 0.5 * [B(k-1) + B(k)] * PS

        With 138 half-levels (0..137), this produces 137 full model levels (1..137).
        The result is ordered top-to-bottom: index 0 = model level 1 (TOA),
        index 136 = model level 137 (near surface).

        Parameters:
            surface_pressure (np.ndarray): 2D array of surface pressure in Pa, shape (nlat, nlon).

        Returns:
            np.ndarray: 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom (TOA at index 0).
        """
        print("\n=== Computing 3D pressure field ===")
        nlat, nlon = surface_pressure.shape
        n_half_levels = len(self.hybrid_a)  # 138 half-levels
        nlevels = n_half_levels - 1          # 137 full model levels
        print(f"  Surface pressure shape: {surface_pressure.shape}")
        print(f"  Number of half-levels: {n_half_levels}")
        print(f"  Number of full model levels: {nlevels}")
        
        # Validate surface pressure
        surface_pressure_has_nan = np.any(np.isnan(surface_pressure))
        surface_pressure_has_inf = np.any(np.isinf(surface_pressure))
        if surface_pressure_has_nan:
            print("  WARNING: Surface pressure contains NaN values!")
            num_nan = int(np.sum(np.isnan(surface_pressure)))
            print(f"     {num_nan} of {nlat*nlon} grid points are NaN")
        if surface_pressure_has_inf:
            print("  WARNING: Surface pressure contains Inf values!")

        # Initialize 3D pressure array for full model levels
        pressure_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)

        # Compute full-level pressure by averaging adjacent half-levels
        # This matches the ERA5toINT / calc_ecmwf_p.exe approach:
        #   P_full(k) = 0.5 * (A[k-1] + A[k]) + 0.5 * (B[k-1] + B[k]) * PS
        with np.errstate(invalid='ignore'):
            for level_index in range(nlevels):
                mean_a_coefficient = 0.5 * (self.hybrid_a[level_index] + self.hybrid_a[level_index + 1])
                mean_b_coefficient = 0.5 * (self.hybrid_b[level_index] + self.hybrid_b[level_index + 1])
                pressure_3d[level_index, :, :] = mean_a_coefficient + mean_b_coefficient * surface_pressure
        
        # Apply minimum pressure floor to avoid exact zeros at model top
        # The topmost full level (avg of half-levels 0 and 1) may still be very small
        pressure_3d = np.maximum(pressure_3d, 1.0)
        
        # Validate 3D pressure field
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning, message='All-NaN')
            pressure_3d_min = float(np.nanmin(pressure_3d))
            pressure_3d_max = float(np.nanmax(pressure_3d))
        pressure_3d_has_nan = np.any(np.isnan(pressure_3d))
        pressure_3d_has_inf = np.any(np.isinf(pressure_3d))
        
        print("  3D pressure statistics:")
        print(f"    Min:  {pressure_3d_min:.2f} Pa")
        print(f"    Max:  {pressure_3d_max:.2f} Pa")
        if pressure_3d_has_nan:
            num_nan = int(np.sum(np.isnan(pressure_3d)))
            print(f"    ⚠️  Contains {num_nan} NaN values!")
        if pressure_3d_has_inf:
            num_inf = int(np.sum(np.isinf(pressure_3d)))
            print(f"    ⚠️  Contains {num_inf} Inf values!")
        print("  ✓ 3D pressure field computed\n")

        return pressure_3d
    
    def _compute_geopotential_from_temp_and_humidity(self: "DiagPRES", 
                                                     temp_3d: np.ndarray, 
                                                     q_3d: np.ndarray, 
                                                     pressure_3d: np.ndarray,
                                                     surface_geopotential: Optional[np.ndarray] = None) -> np.ndarray:
        """
        This method computes the 3D geopotential height field on model levels from the 3D temperature, specific humidity, and pressure fields using the hypsometric equation.

        To compute geopotential height at each model level, we integrate upward from the surface using the hypsometric equation in its layer-mean form:
            dZ = (R_d * T_v / g) * d(ln p)
        where T_v is virtual temperature and g is standard gravity.

        Parameters:
            temp_3d (np.ndarray): 3D temperature field in K, shape (nlevels, nlat, nlon).
            q_3d (np.ndarray): 3D specific humidity field in kg/kg, shape (nlevels, nlat, nlon).
            pressure_3d (np.ndarray): 3D pressure field in Pa, shape (nlevels, nlat, nlon), indexed top-to-bottom.
            surface_geopotential (Optional[np.ndarray]): 2D array of surface geopotential in m²/s² for terrain elevation; if None, assumes sea level. 

        Returns:
            np.ndarray: 3D array of geopotential height in meters on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom (TOA at index 0). 
        """
        # Physical constants
        R_d = 287.05        # Gas constant for dry air (J/kg/K)
        g = 9.80665         # Standard gravitational acceleration (m/s²)
        epsilon = 0.622     # Ratio of molecular weights (Rd/Rv)
        
        nlevels, nlat, nlon = temp_3d.shape
        geopotential_3d = np.zeros_like(temp_3d, dtype=np.float32)
        
        # Initialize surface geopotential height
        if surface_geopotential is None:
            surface_z = np.zeros((nlat, nlon), dtype=np.float32)
        else:
            # Convert geopotential (m²/s²) to geopotential height (m)
            surface_z = (surface_geopotential / g).astype(np.float32)
        
        print("  Computing 3D geopotential height from T, Q, and P using hypsometric integration")
        print(f"    Using standard gravity g = {g} m/s²")
        
        # Ensure data is ordered bottom-to-top (surface first)
        # Check if pressure decreases with index (bottom-to-top is correct)
        if pressure_3d[0, nlat//2, nlon//2] < pressure_3d[-1, nlat//2, nlon//2]:
            # Data is top-to-bottom, need to flip
            temp_3d = np.flip(temp_3d, axis=0).copy()
            q_3d = np.flip(q_3d, axis=0).copy()
            pressure_3d = np.flip(pressure_3d, axis=0).copy()
            arrays_were_flipped = True
            print("    Flipped arrays from top-to-bottom to bottom-to-top ordering")
        else:
            arrays_were_flipped = False
        
        # Integrate upward from surface
        # Level 0 is the surface or lowest model level
        for level_index in range(nlevels):
            if level_index == 0:
                # At surface, use surface geopotential height
                geopotential_3d[level_index, :, :] = surface_z
            else:
                # Compute virtual temperature at both levels
                # T_v = T * (1 + (1/epsilon - 1) * q)
                temp_lower: np.ndarray = temp_3d[level_index - 1, :, :]
                temp_upper: np.ndarray = temp_3d[level_index, :, :]
                q_lower: np.ndarray = q_3d[level_index - 1, :, :]
                q_upper: np.ndarray = q_3d[level_index, :, :]
                
                virtual_temp_lower = temp_lower * (1.0 + (1.0/epsilon - 1.0) * q_lower)
                virtual_temp_upper = temp_upper * (1.0 + (1.0/epsilon - 1.0) * q_upper)
                
                # Mean virtual temperature in layer
                mean_virtual_temperature = 0.5 * (virtual_temp_lower + virtual_temp_upper)
                
                # Pressure at both levels
                p_lower = pressure_3d[level_index - 1, :, :]
                p_upper = pressure_3d[level_index, :, :]
                
                # Geopotential height at lower level
                geopotential_height_lower = geopotential_3d[level_index - 1, :, :]
                
                # Hypsometric equation with constant gravity:
                # dZ = (R_d * T_v / g) * ln(p_lower / p_upper)
                log_p_ratio = np.log(np.maximum(p_lower, 1e-10) / np.maximum(p_upper, 1e-10))
                geopotential_height_increment = (R_d * mean_virtual_temperature / g) * log_p_ratio
                
                # Integrate: Z(k) = Z(k-1) + delta_Z
                geopotential_3d[level_index, :, :] = geopotential_height_lower + geopotential_height_increment
        
        # If we flipped for computation, flip back to original orientation
        if arrays_were_flipped:
            geopotential_3d = np.flip(geopotential_3d, axis=0).copy()
        
        print(f"    Computed geopotential height: min={np.min(geopotential_3d):.1f} m, max={np.max(geopotential_3d):.1f} m")
        print(f"    (max height corresponds to model top at ~{np.max(geopotential_3d)/1000:.1f} km)")
        
        return geopotential_3d
    
    def _interpolate_to_isobaric(self: "DiagPRES", 
                                 field_ml: np.ndarray, 
                                 pressure_ml: np.ndarray,
                                 target_levels: List[float],
                                 field_name: str) -> Dict[float, np.ndarray]:
        """
        This method performs vertical interpolation of a model-level field to specified isobaric levels using logarithmic pressure as the vertical coordinate. It handles both top-to-bottom and bottom-to-top ordered input data, ensuring that the x-coordinate for interpolation is monotonically increasing as required by numpy's interpolation functions. 

        Parameters:
            field_ml (np.ndarray): 3D array of the model-level field to interpolate, shape (nlevels, nlat, nlon), indexed top-to-bottom.
            pressure_ml (np.ndarray): 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom.
            target_levels (List[float]): List of target isobaric levels in Pa to interpolate to.
            field_name (str): Name of the field being interpolated (for logging purposes). 

        Returns:
            Dict[float, np.ndarray]: Dictionary mapping each target isobaric level (in Pa) to its corresponding 2D interpolated slab (shape (nlat, nlon)). 
        """
        nlevels, nlat, nlon = field_ml.shape
        interpolated_slabs_by_pressure = {}

        # np.interp requires the x-coordinate array (log-pressure) to be
        # monotonically INCREASING.  IFS/ERA5 pressure_3d is indexed
        # TOA-first (pressure_ml[0] ≈ 1 Pa, pressure_ml[-1] ≈ 101325 Pa),
        # so log-pressure is already increasing — no flip needed.
        # We only flip when the caller passes surface-first data
        # (pressure_ml[0] > pressure_ml[-1]) to convert it to TOA-first.
        if pressure_ml[0, 0, 0] > pressure_ml[-1, 0, 0]:
            # Levels are surface-first (bottom-to-top); flip to TOA-first
            # so log-pressure becomes monotonically increasing for np.interp.
            field_ml = np.flip(field_ml, axis=0)
            pressure_ml = np.flip(pressure_ml, axis=0)
            print(f"  Flipped {field_name} from bottom-to-top to top-to-bottom ordering")

        # Log-pressure for stable interpolation (now monotonically increasing)
        log_pressure_model_levels = np.log(pressure_ml)
        
        for target_p in target_levels:
            log_target_pressure = np.log(target_p)
            
            # Initialize output array
            interpolated_horizontal_slab = np.zeros((nlat, nlon), dtype=np.float32)
            
            # Interpolate at each grid point
            for lat_index in range(nlat):
                for lon_index in range(nlon):
                    # Get vertical profile at this point
                    log_pressure_vertical_profile = log_pressure_model_levels[:, lat_index, lon_index]
                    field_vertical_profile = field_ml[:, lat_index, lon_index]
                    
                    # Check if target is within bounds
                    if log_target_pressure < log_pressure_vertical_profile[0] or log_target_pressure > log_pressure_vertical_profile[-1]:
                        # Extrapolate (use nearest value)
                        if log_target_pressure < log_pressure_vertical_profile[0]:
                            interpolated_horizontal_slab[lat_index, lon_index] = field_vertical_profile[0]
                        else:
                            interpolated_horizontal_slab[lat_index, lon_index] = field_vertical_profile[-1]
                    else:
                        # Interpolate
                        interpolated_horizontal_slab[lat_index, lon_index] = np.interp(log_target_pressure, log_pressure_vertical_profile, field_vertical_profile)
            
            interpolated_slabs_by_pressure[target_p] = interpolated_horizontal_slab
            print(f"  Interpolated {field_name} to {target_p/100:.1f} hPa")
        
        return interpolated_slabs_by_pressure
    
    # ------------------------------------------------------------------
    # Private helpers for process
    # ------------------------------------------------------------------

    _HANDLED_FIELDS = frozenset(
        ('PSFC', 'SP', 'TT', 'T', 'SPECHUMD', 'Q', 'GEOPT', 'Z', 'PRESSURE', 'SOILGEO')
    )

    _FIELD_NAME_ALIASES: Dict[str, str] = {'Q': 'SPECHUMD', 'T': 'TT', 'Z': 'GEOPT'}

    def _validate_and_buffer_surface_pressure(self: "DiagPRES", 
                                              field_name: str, 
                                              data_slab: np.ndarray) -> None:
        """
        This method validates the incoming surface pressure slab for NaN, Inf, and negative values, emits a diagnostic summary, and stores it in the buffer for later use in pressure computation. It also checks if the mean surface pressure is suspiciously low (indicating possible logarithmic input) and applies an exponential conversion if needed. 

        Parameters:
            field_name (str): Name of the surface pressure field (e.g., 'PSFC' or 'SP').
            data_slab (np.ndarray): 2D array of surface pressure values in Pa, shape (nlat, nlon). 

        Returns:
            None
        """
        print('\n=== DiagPRES: Processing surface pressure ===')
        print(f'  Field name: {field_name}')
        print(f'  Data shape: {data_slab.shape}')

        num_nan = int(np.sum(np.isnan(data_slab)))
        num_inf = int(np.sum(np.isinf(data_slab)))
        num_neg = int(np.sum(data_slab < 0)) if not np.all(np.isnan(data_slab)) else 0

        if num_nan > 0:
            print(f'  ⚠️  CRITICAL: Found {num_nan} NaN values in surface pressure!')
            print('     This will cause MPAS initialization to fail')
        if num_inf > 0:
            print(f'  ⚠️  CRITICAL: Found {num_inf} Inf values in surface pressure!')
        if num_neg > 0:
            print(f'  ⚠️  WARNING: Found {num_neg} negative values in surface pressure!')

        self.surface_pressure = np.asarray(data_slab, dtype=np.float32)

        def _print_stats(label: str) -> None:
            ps_min  = float(np.nanmin(self.surface_pressure))
            ps_max  = float(np.nanmax(self.surface_pressure))
            ps_mean = float(np.nanmean(self.surface_pressure))
            print(f'  {label}')
            print(f'    Min:  {ps_min:.2f} Pa')
            print(f'    Max:  {ps_max:.2f} Pa')
            print(f'    Mean: {ps_mean:.2f} Pa')

        _print_stats('Surface pressure statistics:')
        ps_mean = float(np.nanmean(self.surface_pressure))

        if ps_mean < 20.0:  # ln(100000) ≈ 11.5 → likely LNSP
            print('  ⚠️  WARNING: Surface pressure appears logarithmic (ln(P)) — converting via exp()')
            self.surface_pressure = np.exp(self.surface_pressure)
            _print_stats('After conversion:')
        elif ps_mean < 1000.0:
            print(f'  ⚠️  WARNING: Surface pressure unusually low — expected ~100000 Pa, got {ps_mean:.2f} Pa')
            print('     Check your input data units and field names')

        print(f'  ✓ Buffered {field_name} for ECMWF pressure diagnostic')
        print(f'  ✓ Note: {field_name} already written by processor (not duplicating)\n')

    def _handle_soilgeo(self: "DiagPRES", 
                        data_slab: np.ndarray) -> None:
        """
        This method processes the incoming SOILGEO slab, which contains surface geopotential values representing terrain elevation. It stores the slab for later use in geopotential height computation and emits a diagnostic summary of the terrain elevation range and mean. 

        Parameters:
            data_slab (np.ndarray): 2D array of surface geopotential values in m²/s², shape (nlat, nlon). 

        Returns:
            None
        """
        self.surface_geopotential = np.asarray(data_slab, dtype=np.float32)
        geopt_min  = float(np.nanmin(self.surface_geopotential))
        geopt_max  = float(np.nanmax(self.surface_geopotential))
        geopt_mean = float(np.nanmean(self.surface_geopotential))
        print('  Received SOILGEO (surface geopotential for terrain elevation)')
        print(f'    Range: {geopt_min:.1f} to {geopt_max:.1f} m²/s²')
        print(f'    Mean terrain elevation: {geopt_mean / 9.80665:.1f} m')
        print('    This will be used as base elevation for HGT computation')

    def _buffer_model_level_field(self: "DiagPRES", 
                                  field_name: str, 
                                  level: float, 
                                  data_slab: np.ndarray) -> None:
        """
        This method buffers incoming model-level fields (e.g., TT, SPECHUMD, GEOPT) for later use in pressure and geopotential height computation. It normalizes field names using aliases, checks if the field is relevant for buffering, and stores it in the buffer with its associated level. It also tracks which levels have been received for temperature and humidity to determine when the buffer is ready for processing. 

        Parameters:
            field_name (str): Name of the incoming field (e.g., 'TT', 'SPECHUMD', 'GEOPT').
            level (float): Vertical level identifier for this slab (e.g., model level or surface sentinel).
            data_slab (np.ndarray): 2D array of the field data for this slab, shape (nlat, nlon). 

        Returns:
            None
        """
        normalized_name = self._FIELD_NAME_ALIASES.get(field_name, field_name)

        is_geopt = normalized_name == 'GEOPT'
        needs_buffer = is_geopt or (self.interp_to_isobaric or self.compute_ght)

        if needs_buffer:
            print(f'  → Buffering {normalized_name} at level {level:.1f}')
            self.ml_buffer[(normalized_name, level)] = np.asarray(data_slab, dtype=np.float32)
            if normalized_name == 'TT':
                self.tt_levels.add(level)
            elif normalized_name == 'SPECHUMD':
                self.q_levels.add(level)

        self.ml_levels.add(level)

    # ------------------------------------------------------------------

    def process(self: "DiagPRES", 
                field_name: str, 
                level: float, 
                projection: Any, 
                header_date: str, 
                data_slab: np.ndarray, 
                intermediate_file: Any) -> None:
        """
        This method processes incoming data slabs for the DiagPRES diagnostic. It handles surface pressure fields by validating and buffering them, and it buffers model-level fields (temperature, specific humidity, geopotential) for later use in pressure and geopotential height computation. When all required data is available, it computes the 3D pressure field, optionally computes geopotential height, interpolates to isobaric levels if enabled, writes results to the intermediate file, and notifies downstream diagnostics. 

        Parameters:
            field_name (str): Name of the incoming field (e.g., 'PSFC', 'TT', 'SPECHUMD').
            level (float): Vertical level identifier for this slab (e.g., model level or surface sentinel).
            projection (Any): Spatial projection metadata associated with this slab.
            header_date (str): Date string from the data header for this slab.
            data_slab (np.ndarray): 2D array of the field data for this slab, shape (nlat, nlon).
            intermediate_file (Any): Writer used by `write_result` to output results.

        Returns:
            None
        """
        if field_name not in self._HANDLED_FIELDS:
            return

        if self.projection is None:
            self.projection  = projection
            self.header_date = header_date

        is_surface_pressure = (
            field_name == 'PSFC'
            or (field_name == 'SP' and abs(level - SURFACE_SENTINEL) < 1.0)
        )

        if is_surface_pressure:
            self._validate_and_buffer_surface_pressure(field_name, data_slab)
            self._try_process_buffer(intermediate_file)
        elif field_name == 'SOILGEO':
            self._handle_soilgeo(data_slab)
        elif field_name in ('TT', 'SPECHUMD', 'GEOPT', 'Q', 'T', 'Z') and abs(level - SURFACE_SENTINEL) > 1.0:
            self._buffer_model_level_field(field_name, level, data_slab)
            self._try_process_buffer(intermediate_file)
    
    # ------------------------------------------------------------------
    # Private helpers for _try_process_buffer
    # ------------------------------------------------------------------

    def _is_buffer_ready(self: "DiagPRES") -> bool:
        """
        This method checks if all conditions are met to proceed with pressure computation and downstream processing. It verifies that surface pressure is available, that model levels have been received, that metadata is present, and that if geopotential height computation or isobaric interpolation is enabled, the required temperature and humidity levels are also buffered. 

        Parameters:
            None

        Returns:
            bool: True if all conditions are met and processing can proceed; False otherwise. 
        """
        if self.processing_complete:
            print('     → SKIP: Processing already completed (buffers cleared)')
            return False
        if self.surface_pressure is None:
            print('     → SKIP: No surface pressure yet')
            return False
        if len(self.ml_levels) == 0:
            print('     → SKIP: No model levels yet')
            return False
        if self.projection is None or self.header_date is None:
            print('     → SKIP: Missing metadata')
            return False
        if self.compute_ght or self.interp_to_isobaric:
            if len(self.tt_levels) < self.expected_ml_count:
                print(f'     → SKIP: TT {len(self.tt_levels)}/{self.expected_ml_count} (waiting for all TT)')
                return False
            if len(self.q_levels) < self.expected_ml_count:
                print(f'     → SKIP: SPECHUMD {len(self.q_levels)}/{self.expected_ml_count} (waiting for all Q)')
                return False
        elif len(self.ml_levels) < self.expected_ml_count:
            print(f'     → SKIP: {len(self.ml_levels)}/{self.expected_ml_count} levels (waiting for all)')
            return False
        print(f'     → PROCESSING: All conditions met! (TT={len(self.tt_levels)}, Q={len(self.q_levels)} levels)')
        return True

    def _write_pressure_fields(self: "DiagPRES", 
                               pressure_3d: np.ndarray, 
                               intermediate_file: Any) -> None:
        """
        This method writes the computed 3D pressure field on model levels to the intermediate file, along with the surface pressure and geopotential height at the surface. It iterates over each model level, writes the pressure slab for that level, and notifies downstream diagnostics with the new pressure data. 

        Parameters:
            pressure_3d (np.ndarray): 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom.
            intermediate_file (Any): Writer used by `write_result` to output results. 

        Returns:
            None
        """
        surface_ght_slab = np.zeros_like(self.surface_pressure)

        if self.surface_geopotential is not None:
            surface_ght_slab = self.surface_geopotential / 9.81

        self.write_result(intermediate_file, self.surface_pressure, SURFACE_SENTINEL,
                          self.projection, 'PRESSURE', self.header_date, 'Pa', 'Pressure')

        self.write_result(intermediate_file, surface_ght_slab, SURFACE_SENTINEL,
                          self.projection, 'GHT', self.header_date, 'm', 'Geopotential height')

        print(f'  Wrote surface PRESSURE and GHT at xlvl={SURFACE_SENTINEL}')

        for level_index, model_level in enumerate(sorted(self.ml_levels)):
            if level_index >= pressure_3d.shape[0]:
                continue
            pressure_slab = pressure_3d[level_index, :, :]
            self.write_result(intermediate_file, pressure_slab, model_level,
                              self.projection, 'PRESSURE', self.header_date,
                              'Pa', 'Pressure (computed from ECMWF hybrid coordinates)')
            for diag in self.downstream_diagnostics:
                diag.process('PRESSURE', model_level, self.projection,
                             self.header_date, pressure_slab, intermediate_file)

        print(f'  ✓ Wrote PRESSURE for {len(self.ml_levels)} model levels')
        print(f'  ✓ Notified {len(self.downstream_diagnostics)} downstream diagnostics')

    def _write_ght_from_geopt(self: "DiagPRES", 
                              intermediate_file: Any) -> None:
        """
        This method writes geopotential height (GHT) on model levels to the intermediate file by converting buffered GEOPT values. It iterates over all buffered GEOPT levels, converts the geopotential (in m²/s²) to geopotential height (in m) by dividing by standard gravity, and writes the result for each level. 

        Parameters:
            intermediate_file (Any): Writer used by `write_result` to output results. 

        Returns:
            None
        """
        geopt_levels = sorted(lev for name, lev in self.ml_buffer if name == 'GEOPT')
        for lev in geopt_levels:
            ght_slab = self.ml_buffer[('GEOPT', lev)] / 9.80665
            self.write_result(intermediate_file, ght_slab, lev, self.projection,
                              'GHT', self.header_date, 'm',
                              'Geopotential height (from GEOPT)')
        print(f'  ✓ Wrote GHT for {len(geopt_levels)} model levels (converted from GEOPT)')

    def _compute_geopt_from_temp_humidity(self: "DiagPRES", 
                                          pressure_3d: np.ndarray) -> bool:
        """
        This method computes the geopotential (GEOPT) on model levels from buffered temperature (TT) and specific humidity (SPECHUMD) fields using the hypsometric equation. It identifies the common model levels for which both TT and SPECHUMD are available, stacks them into 3D arrays, and calls the computation method. If successful, it stores the computed GEOPT values in the buffer for later writing. It returns True if GEOPT was successfully computed and buffered, or False if there was any failure (e.g., insufficient levels, grid mismatch, exception). 

        Parameters:
            pressure_3d (np.ndarray): 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom. This is used as input for the geopotential computation. 

        Returns:
            bool: True if GEOPT was successfully computed and buffered; False otherwise. 
        """
        temp_levels   = sorted(lev for name, lev in self.ml_buffer if name == 'TT')
        q_levels      = sorted(lev for name, lev in self.ml_buffer if name == 'SPECHUMD')
        
        common_levels_set = set(temp_levels) & set(q_levels)
        common_levels = sorted(common_levels_set)

        if len(common_levels) < 50:
            return False

        temp_3d         = np.stack([self.ml_buffer[('TT',       lev)] for lev in common_levels], axis=0)
        q_3d            = np.stack([self.ml_buffer[('SPECHUMD', lev)] for lev in common_levels], axis=0)
        pressure_subset = pressure_3d[:len(common_levels), :, :]

        if temp_3d.shape[1:] != self.surface_pressure.shape:
            print(f'  ⚠️  Grid mismatch: T/Q {temp_3d.shape[1:]}, '
                  f'surface pressure {self.surface_pressure.shape}')
            print('     Cannot compute geopotential — all fields must be on the same grid')
            return False

        try:
            geopt_3d = self._compute_geopotential_from_temp_and_humidity(
                temp_3d, q_3d, pressure_subset, surface_geopotential=self.surface_geopotential
            )
            # _compute_geopotential_from_temp_and_humidity returns heights in METERS.
            # _write_ght_from_geopt expects geopotential in m²/s² (it divides by g to
            # produce the final GHT in metres), so multiply by g here to convert m → m²/s².
            g = 9.80665
            for level_index, model_level in enumerate(common_levels):
                self.ml_buffer[('GEOPT', model_level)] = geopt_3d[level_index, :, :] * g
            print(f'  ✓ Computed GEOPT for {len(common_levels)} model levels')
            return True
        except Exception as e:
            print(f'  ✗ ERROR computing geopotential: {e}')
            import traceback
            traceback.print_exc()
            return False

    def _write_model_level_ght(self: "DiagPRES", 
                               pressure_3d: np.ndarray, 
                               intermediate_file: Any) -> None:
        """
        This method writes geopotential height (GHT) on model levels to the intermediate file. It first checks if GEOPT is already buffered; if so, it converts and writes GHT directly. If GEOPT is not available but temperature and humidity are buffered and GHT computation is enabled, it attempts to compute GEOPT from T and Q, and then writes GHT. If neither condition is met, it logs a warning that GHT cannot be written due to missing data. 

        Parameters:
            pressure_3d (np.ndarray): 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom. This is used as input for the geopotential computation if needed.
            intermediate_file (Any): Writer used by `write_result` to output results. 

        Returns:
            None
        """
        has_geopt = any(name == 'GEOPT'   for name, _ in self.ml_buffer)
        has_temp  = any(name == 'TT'      for name, _ in self.ml_buffer)
        has_q     = any(name == 'SPECHUMD' for name, _ in self.ml_buffer)

        if has_geopt:
            print('  GEOPT available on model levels — converting to geopotential height')
            self._write_ght_from_geopt(intermediate_file)
        elif self.compute_ght and has_temp and has_q:
            print('  GEOPT not available — computing GHT from T and Q')
            if self._compute_geopt_from_temp_humidity(pressure_3d):
                self._write_ght_from_geopt(intermediate_file)
        else:
            print(f'  ⚠️  Cannot write GHT: has_temp={has_temp}, has_q={has_q}, has_geopt={has_geopt}')

    def _interpolate_and_write_field(self: "DiagPRES",
                                     buffered_field_name: str,
                                     pressure_3d: np.ndarray,
                                     intermediate_file: Any,) -> None:
        """
        This method performs interpolation of a buffered model-level field (e.g., TT, SPECHUMD, GEOPT) to specified isobaric levels and writes the results to the intermediate file. It identifies which model levels have the specified field buffered, stacks them into a 3D array, and calls the interpolation method. It then iterates over the resulting isobaric slabs, applies any necessary unit conversions (e.g., for GEOPT to GHT), and writes each slab to the intermediate file with appropriate metadata. 

        Parameters:
            buffered_field_name (str): Name of the buffered field to interpolate (e.g., 'TT', 'SPECHUMD', 'GEOPT').
            pressure_3d (np.ndarray): 3D array of pressure in Pa on model levels, shape (nlevels, nlat, nlon), indexed top-to-bottom. This is used as input for the interpolation.
            intermediate_file (Any): Writer used by `write_result` to output results. 

        Returns:
            None
        """
        field_levels = sorted(lev for name, lev in self.ml_buffer if name == buffered_field_name)

        if not field_levels:
            return

        field_3d        = np.stack([self.ml_buffer[(buffered_field_name, lev)] for lev in field_levels], axis=0)
        pressure_subset = pressure_3d[:len(field_levels), :, :]

        print(f'  Interpolating {buffered_field_name} ({len(field_levels)} levels) '
              f'to {len(self.isobaric_levels)} isobaric levels')

        try:
            isobaric_slabs = self._interpolate_to_isobaric(
                field_3d, pressure_subset, self.isobaric_levels, buffered_field_name
            )
        except Exception as e:
            print(f'  ERROR interpolating {buffered_field_name}: {e}')
            import traceback
            traceback.print_exc()
            return

        output_attrs: Dict[str, Tuple[str, str, str]] = {
            'GEOPT':    ('GHT',      'm',        'Geopotential height (interpolated from ECMWF model levels)'),
            'TT':       ('TT',       'K',        'Temperature (interpolated from ECMWF model levels)'),
            'SPECHUMD': ('SPECHUMD', 'kg kg-1',  'Specific humidity (interpolated from ECMWF model levels)'),
        }

        output_name, units, desc = output_attrs[buffered_field_name]

        for target_pressure_pa, isobaric_slab in isobaric_slabs.items():
            if buffered_field_name == 'GEOPT':
                isobaric_slab = isobaric_slab / 9.81
            self.write_result(intermediate_file, isobaric_slab, target_pressure_pa,
                              self.projection, output_name, self.header_date, units, desc)

        print(f'  Successfully wrote {len(isobaric_slabs)} isobaric levels for {buffered_field_name}')

    def _clear_buffers(self: "DiagPRES") -> None:
        """
        This method clears all internal buffers and resets state after processing is complete. It empties the model-level field buffer, clears the sets tracking which levels have been received, resets the surface pressure and geopotential storage, and marks processing as complete to prevent further processing until new data is received. 

        Parameters:
            None

        Returns:
            None
        """
        self.ml_buffer.clear()
        self.ml_levels.clear()
        self.tt_levels.clear()
        self.q_levels.clear()
        self.surface_pressure  = None
        self.processing_complete = True
        print('  Cleared model-level buffers')

    # ------------------------------------------------------------------

    def _try_process_buffer(self: "DiagPRES", 
                            intermediate_file: Any) -> None:
        """
        This method attempts to process the buffered data when new slabs are added. It first checks if all conditions are met to proceed with processing (e.g., surface pressure is available, model levels are received, metadata is present, and if needed, temperature and humidity levels are buffered). If conditions are not met, it logs which conditions are missing and returns early. If conditions are met, it computes the 3D pressure field, writes the pressure results, optionally computes and writes geopotential height, performs interpolation to isobaric levels if enabled, and finally clears the buffers to mark processing as complete. 

        Parameters:
            intermediate_file (Any): Writer used by `write_result` to output results. This is passed to downstream diagnostics when notifying them of new pressure data. 

        Returns:
            None 
        """
        print("\n  ⚙️  _try_process_buffer called:")
        print(f"     - surface_pressure: {'YES' if self.surface_pressure is not None else 'NO'}")
        print(f"     - ml_levels count: {len(self.ml_levels)}")
        print(f"     - tt_levels count: {len(self.tt_levels)}")
        print(f"     - q_levels count: {len(self.q_levels)}")
        print(f"     - ml_buffer count: {len(self.ml_buffer)}")
        print(f"     - projection: {'YES' if self.projection is not None else 'NO'}")
        print(f"     - header_date: {'YES' if self.header_date is not None else 'NO'}")

        if not self._is_buffer_ready():
            return

        print("\nProcessing ECMWF model-level to pressure-level conversion")
        print(f"  Found {len(self.ml_levels)} model levels")
        print(f"  Surface pressure shape: {self.surface_pressure.shape}")

        try:
            pressure_3d = self._compute_3d_pressure(self.surface_pressure)
            print(f"  Computed 3D pressure field, shape: {pressure_3d.shape}")
        except Exception as e:
            print(f"  ERROR computing 3D pressure: {e}")
            return

        # Write PRESSURE first so downstream diagnostics (e.g. RH) can buffer it
        self._write_pressure_fields(pressure_3d, intermediate_file)

        if not self.interp_to_isobaric:
            print("  Interpolation to isobaric levels is disabled")
            if not self.compute_ght:
                print("  GHT computation from T/Q/P is disabled (saves memory)")
                print("  Tip: Enable with compute_ght=True if you need GHT on model levels")
            self._write_model_level_ght(pressure_3d, intermediate_file)
        else:
            if not any(name == 'GEOPT' for name, _ in self.ml_buffer):
                print("  GEOPT not available on model levels — computing from T and Q")
                self._compute_geopt_from_temp_humidity(pressure_3d)
            for buffered_field_name in ('TT', 'SPECHUMD', 'GEOPT'):
                self._interpolate_and_write_field(buffered_field_name, pressure_3d, intermediate_file)

        self._clear_buffers()
