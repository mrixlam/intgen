#!/usr/bin/env python3

"""
IntGen Test Suite: ECMWF Pressure Interpolation Diagnostic

This module contains unit tests for the `DiagPRES` diagnostic class, which computes 3D pressure fields from surface pressure and hybrid coefficients, and optionally interpolates model-level fields onto specified isobaric levels. The tests cover loading of hybrid coefficients, computation of full-level pressures, buffering of model-level fields and surface pressure, normalization of field names, interpolation logic, and constructor argument handling. The goal is to ensure the diagnostic functions correctly under various scenarios and edge cases, and to catch regressions in interpolation behavior.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import pytest
import numpy as np
from types import SimpleNamespace

from intgen.diagnostics.pres import DiagPRES


def test_compute_3d_pressure() -> None:
    """
    This test verifies the `_compute_3d_pressure` method of the `DiagPRES` diagnostic. Given a 2D surface pressure field, the method should compute a 3D pressure field across all model levels using the hybrid coefficients. The resulting pressure field should have the correct shape (number of full levels x lat x lon), contain physically reasonable values (positive pressures with a minimum floor), and exhibit the expected vertical structure (pressure increasing from top to bottom). Additionally, the computed full-level pressures at key levels (e.g., surface) should match theoretical expectations based on the input surface pressure and hybrid coefficients. 

    Parameters:
        None

    Returns:
        None
    """
    pressure_diagnostic = DiagPRES(interp_to_isobaric=False)
    
    surface_pressure_field = np.full((10, 10), 100000.0, dtype=np.float32)    
    three_d_pressure_field = pressure_diagnostic._compute_3d_pressure(surface_pressure_field)
    n_full_levels = len(pressure_diagnostic.hybrid_a) - 1

    assert three_d_pressure_field.shape == (n_full_levels, 10, 10)    
    assert np.all(three_d_pressure_field >= 1.0)    
    assert np.all(np.diff(three_d_pressure_field[:, 5, 5]) > 0), "Pressure must increase from top (index 0) to surface"
    
    surface_pressure_value = float(three_d_pressure_field[-1, 0, 0])
    assert 95000 < surface_pressure_value < 105000, f"Surface pressure should be ~100000 Pa, got {surface_pressure_value}"
    
    for level_index in [0, 60, 136]:  # Check TOA, mid, surface
        full_level_a_coeff = 0.5 * (pressure_diagnostic.hybrid_a[level_index] + pressure_diagnostic.hybrid_a[level_index + 1])
        full_level_b_coeff = 0.5 * (pressure_diagnostic.hybrid_b[level_index] + pressure_diagnostic.hybrid_b[level_index + 1])
        expected_pressure = max(full_level_a_coeff + full_level_b_coeff * 100000.0, 1.0)
        np.testing.assert_allclose(three_d_pressure_field[level_index, 0, 0], expected_pressure, rtol=1e-5)


def test_buffer_model_level_fields() -> None:
    """
    This test checks that the `DiagPRES` diagnostic correctly buffers model-level fields when processed. When a field is processed with a model level index (e.g., 85.0), the diagnostic should store the field in its internal buffer using a normalized variable name (e.g., 'TT' for temperature) and the corresponding level. The test verifies that the buffered field is present in the diagnostic's internal mapping, that the level is recorded, and that the projection and date information are stored for later use in diagnostics and interpolation. 

    Parameters:
        None

    Returns:
        None
    """
    pressure_diagnostic = DiagPRES(interp_to_isobaric=False)
    mock_projection = SimpleNamespace(proj_code=0)
    mock_intfile = SimpleNamespace()

    mock_data_field = np.random.rand(10, 10).astype(np.float32)
    pressure_diagnostic.process('TT', 85.0, mock_projection, '2025-01-01_00:00:00', mock_data_field, mock_intfile)

    assert ('TT', 85.0) in pressure_diagnostic.ml_buffer
    assert 85.0 in pressure_diagnostic.ml_levels
    assert pressure_diagnostic.projection is not None
    assert pressure_diagnostic.header_date is not None


def test_surface_pressure_buffering() -> None:
    """
    This test ensures that when the `DiagPRES` diagnostic processes a surface pressure field (identified by the 'PSFC' variable name and a sentinel level), it correctly buffers this field for later use in pressure computations. The diagnostic should recognize the surface pressure input, store it in an attribute (e.g., `surface_pressure`), and make it available for the `_compute_3d_pressure` method. The test verifies that after processing a mock surface pressure field, the diagnostic's `surface_pressure` attribute is populated with the correct values. 

    Parameters:
        None

    Returns:
        None
    """
    pressure_diagnostic = DiagPRES(interp_to_isobaric=False)
    mock_projection = SimpleNamespace(proj_code=0)
    mock_intfile = SimpleNamespace()

    surface_pressure_field = np.full((10, 10), 101325.0, dtype=np.float32)

    from intgen.core.constants import SURFACE_SENTINEL
    pressure_diagnostic.process('PSFC', 
                                SURFACE_SENTINEL, 
                                mock_projection, 
                                '2025-01-01_00:00:00', 
                                surface_pressure_field, 
                                mock_intfile)

    assert pressure_diagnostic.surface_pressure is not None
    np.testing.assert_array_equal(pressure_diagnostic.surface_pressure, surface_pressure_field)


def test_field_name_normalization() -> None:
    """
    This test confirms that the `DiagPRES` diagnostic correctly normalizes variable names when processing model-level fields. The diagnostic should map common ECMWF variable names (e.g., 'Q' for specific humidity, 'T' for temperature, 'Z' for geopotential) to standardized names used internally (e.g., 'SPECHUMD', 'TT', 'GEOPT'). When a field is processed with an ECMWF name and a model level index, the diagnostic should store it in the buffer using the normalized name. The test verifies that after processing fields with ECMWF names, the internal buffer contains entries with the expected normalized variable names and levels. 

    Parameters:
        None

    Returns:
        None
    """
    pressure_diagnostic = DiagPRES(interp_to_isobaric=False)
    mock_projection = SimpleNamespace(proj_code=0)
    mock_intfile = SimpleNamespace()
    mock_data_field = np.random.rand(10, 10).astype(np.float32)

    pressure_diagnostic.process('Q', 
                                85.0, 
                                mock_projection, 
                                '2025-01-01_00:00:00', 
                                mock_data_field, 
                                mock_intfile)
    assert ('SPECHUMD', 85.0) in pressure_diagnostic.ml_buffer

    pressure_diagnostic.process('T', 
                                50.0, 
                                mock_projection, 
                                '2025-01-01_00:00:00', 
                                mock_data_field, 
                                mock_intfile)
    assert ('TT', 50.0) in pressure_diagnostic.ml_buffer

    pressure_diagnostic.process('Z', 
                                25.0, 
                                mock_projection, 
                                '2025-01-01_00:00:00', 
                                mock_data_field, 
                                mock_intfile)
    assert ('GEOPT', 25.0) in pressure_diagnostic.ml_buffer


def test_interpolate_to_isobaric() -> None:
    """
    This test validates the `_interpolate_to_isobaric` method of the `DiagPRES` diagnostic, which interpolates model-level fields onto specified isobaric levels. The test constructs synthetic temperature and pressure profiles with known vertical structures, applies the interpolation method, and checks that the resulting isobaric fields have the correct shapes, contain physically reasonable values, and maintain the expected monotonic relationship between temperature and pressure. The test also includes a regression check to ensure that a previous bug related to inverted flipping of pressure levels has been resolved, confirming that surface-level temperatures are correctly interpolated to be warmer than upper-level temperatures. 

    Parameters:
        None

    Returns:
        None
    """
    target_levels = [100000.0, 85000.0, 70000.0, 50000.0, 30000.0]
    isobaric_pressure_diagnostic = DiagPRES(interp_to_isobaric=True, isobaric_levels=target_levels)

    nlevels = 10
    nlat, nlon = 5, 5

    pressure_sf = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    temp_sf     = np.zeros((nlevels, nlat, nlon), dtype=np.float32)

    for k in range(nlevels):
        pressure_sf[k, :, :] = 100000.0 - k * 10000.0  # 100000 → 10000 Pa
        temp_sf[k, :, :]     = 300.0    - k * 5.0       # 300    → 255  K

    result_sf = isobaric_pressure_diagnostic._interpolate_to_isobaric(temp_sf, pressure_sf, target_levels, 'TT')

    assert len(result_sf) == len(target_levels)

    for p, field in result_sf.items():
        assert field.shape == (nlat, nlon)
        assert p in target_levels

    for field in result_sf.values():
        assert np.all(field >= temp_sf.min())
        assert np.all(field <= temp_sf.max())

    t_at_surface = float(result_sf[100000.0].mean())

    assert t_at_surface > 298.0, (
        f"Interpolated T at 100000 Pa = {t_at_surface:.1f} K — expected ~300 K. "
        "Likely caused by inverted flip in _interpolate_to_isobaric."
    )

    assert result_sf[100000.0].mean() > result_sf[50000.0].mean() > result_sf[30000.0].mean()

    pressure_tf = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    temp_tf     = np.zeros((nlevels, nlat, nlon), dtype=np.float32)

    for k in range(nlevels):
        pressure_tf[k, :, :] = 10000.0 + k * 10000.0   # 10000 → 100000 Pa
        temp_tf[k, :, :]     = 255.0   + k * 5.0        # 255   → 300    K

    result_tf = isobaric_pressure_diagnostic._interpolate_to_isobaric(temp_tf, pressure_tf, target_levels, 'TT')

    assert len(result_tf) == len(target_levels)
    for p, field in result_tf.items():
        assert field.shape == (nlat, nlon)

    t_at_surface_tf = float(result_tf[100000.0].mean())

    assert t_at_surface_tf > 298.0, (
        f"TOA-first: interpolated T at 100000 Pa = {t_at_surface_tf:.1f} K — expected ~300 K."
    )

    for p in target_levels:
        np.testing.assert_allclose(result_sf[p], result_tf[p], rtol=1e-4,
                                   err_msg=f"Surface-first and TOA-first disagree at {p} Pa")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
