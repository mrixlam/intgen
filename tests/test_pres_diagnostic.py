#!/usr/bin/env python3

"""
Test ECMWF pressure interpolation diagnostic.

This test verifies that DiagPRES can:
1. Load ECMWF hybrid coefficients
2. Compute 3D pressure fields from surface pressure
3. Buffer model-level fields correctly
4. Interpolate to isobaric levels
5. Handle level ordering properly
"""

import pytest
import numpy as np
from types import SimpleNamespace
from intgen.diagnostics.pres import DiagPRES


def test_load_ecmwf_coefficients():
    """Test that ECMWF coefficients can be loaded (either from file or hardcoded)."""
    diag = DiagPRES(interp_to_isobaric=False)
    
    assert diag.hybrid_a is not None
    assert diag.hybrid_b is not None
    assert len(diag.hybrid_a) > 0
    assert len(diag.hybrid_b) > 0
    assert len(diag.hybrid_a) == len(diag.hybrid_b)
    
    # Check that coefficients are reasonable
    assert diag.hybrid_a[0] == 0.0  # Surface level
    assert diag.hybrid_b[0] == 0.0  # Surface level
    assert np.all(diag.hybrid_a >= 0)  # A coefficients should be non-negative
    assert np.all(diag.hybrid_b >= 0)  # B coefficients should be non-negative


def test_compute_3d_pressure():
    """Test 3D pressure field computation from surface pressure."""
    diag = DiagPRES(interp_to_isobaric=False)
    
    # Create a simple surface pressure field (100 kPa = 100000 Pa)
    ps = np.full((10, 10), 100000.0, dtype=np.float32)
    
    # Compute 3D pressure
    p3d = diag._compute_3d_pressure(ps)
    
    # Check shape
    nlevels = len(diag.hybrid_a)
    assert p3d.shape == (nlevels, 10, 10)
    
    # Check that pressure increases from top to bottom
    # (assuming levels are ordered surface to top)
    # At surface: P should be close to PS
    # At top: P should be close to A[top] since B[top] ≈ 0
    
    # Check that all pressures are non-negative (level 0 may be exactly 0)
    assert np.all(p3d >= 0)
    
    # Check that most pressures are positive (skipping first level which may be zero)
    assert np.all(p3d[1:, :, :] > 0)
    
    # Check that we have increasing pressure as we go from top to surface
    # (at least for the lower levels with significant B coefficients)
    # Find levels with B > 0.5 (near surface)
    near_surface_idx = np.where(diag.hybrid_b > 0.5)[0]
    if len(near_surface_idx) > 0:
        # Check that these levels have pressure close to surface pressure
        for idx in near_surface_idx[-3:]:  # Check last 3 near-surface levels
            expected_p = diag.hybrid_a[idx] + diag.hybrid_b[idx] * 100000.0
            np.testing.assert_allclose(p3d[idx, 0, 0], expected_p, rtol=1e-5)


def test_buffer_model_level_fields():
    """Test that model-level fields are buffered correctly."""
    diag = DiagPRES(interp_to_isobaric=False)
    
    # Create mock projection and intermediate file
    proj = SimpleNamespace(proj_code=0)
    intfile = SimpleNamespace()
    
    # Create mock data
    data = np.random.rand(10, 10).astype(np.float32)
    
    # Process a model-level field
    diag.process('TT', 85000.0, proj, '2025-01-01_00:00:00', data, intfile)
    
    # Check that field was buffered
    assert ('TT', 85000.0) in diag.ml_buffer
    assert 85000.0 in diag.ml_levels
    
    # Check that projection and date were stored
    assert diag.projection is not None
    assert diag.header_date is not None


def test_surface_pressure_buffering():
    """Test that surface pressure is buffered correctly."""
    diag = DiagPRES(interp_to_isobaric=False)
    
    # Create mock projection and intermediate file
    proj = SimpleNamespace(proj_code=0)
    intfile = SimpleNamespace()
    
    # Create mock surface pressure
    ps = np.full((10, 10), 101325.0, dtype=np.float32)
    
    # Process surface pressure (using SURFACE_SENTINEL)
    from intgen.core.constants import SURFACE_SENTINEL
    diag.process('PSFC', SURFACE_SENTINEL, proj, '2025-01-01_00:00:00', ps, intfile)
    
    # Check that surface pressure was buffered
    assert diag.surface_pressure is not None
    np.testing.assert_array_equal(diag.surface_pressure, ps)


def test_field_name_normalization():
    """Test that ERA5 field names are normalized correctly."""
    diag = DiagPRES(interp_to_isobaric=False)
    
    # Create mock objects
    proj = SimpleNamespace(proj_code=0)
    intfile = SimpleNamespace()
    data = np.random.rand(10, 10).astype(np.float32)
    
    # Process with ERA5 names (Q, T, Z)
    diag.process('Q', 85000.0, proj, '2025-01-01_00:00:00', data, intfile)
    assert ('SPECHUMD', 85000.0) in diag.ml_buffer
    
    diag.process('T', 70000.0, proj, '2025-01-01_00:00:00', data, intfile)
    assert ('TT', 70000.0) in diag.ml_buffer
    
    diag.process('Z', 50000.0, proj, '2025-01-01_00:00:00', data, intfile)
    assert ('GEOPT', 50000.0) in diag.ml_buffer


def test_interpolate_to_isobaric():
    """Test interpolation from model levels to isobaric levels."""
    # Create diagnostic with specific target levels
    target_levels = [100000.0, 85000.0, 70000.0, 50000.0, 30000.0]
    diag = DiagPRES(interp_to_isobaric=True, isobaric_levels=target_levels)
    
    # Create synthetic model-level data
    nlevels = 10
    nlat, nlon = 5, 5
    
    # Create pressure field that decreases with height
    pressure_ml = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for k in range(nlevels):
        pressure_ml[k, :, :] = 100000.0 - k * 10000.0  # Decreases from 100000 to 10000 Pa
    
    # Create temperature field that decreases with height
    temp_ml = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for k in range(nlevels):
        temp_ml[k, :, :] = 300.0 - k * 5.0  # Decreases from 300K to 255K
    
    # Interpolate
    result = diag._interpolate_to_isobaric(temp_ml, pressure_ml, target_levels, 'TT')
    
    # Check that we got results for all target levels
    assert len(result) == len(target_levels)
    
    # Check shapes
    for level, field in result.items():
        assert field.shape == (nlat, nlon)
        assert level in target_levels
    
    # Check that interpolated values are reasonable
    # (should be between min and max of input)
    for field in result.values():
        assert np.all(field >= temp_ml.min())
        assert np.all(field <= temp_ml.max())


def test_diagnostic_initialization_with_args():
    """Test that diagnostic can be initialized with various arguments."""
    # With product name
    diag1 = DiagPRES(product_name='ERA5')
    assert diag1.map_source is not None
    
    # With custom map source
    diag2 = DiagPRES(map_source='Custom reanalysis grid')
    assert diag2.map_source == 'Custom reanalysis grid'
    
    # With interpolation disabled
    diag3 = DiagPRES(interp_to_isobaric=False)
    assert diag3.interp_to_isobaric == False
    
    # With custom levels
    custom_levels = [100000.0, 50000.0, 10000.0]
    diag4 = DiagPRES(isobaric_levels=custom_levels)
    assert diag4.isobaric_levels == custom_levels


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
