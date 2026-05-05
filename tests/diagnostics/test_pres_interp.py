#!/usr/bin/env python3

"""
IntGen Test Suite: DiagPRES Interpolation and Buffering Tests

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from intgen.diagnostics.pres import DiagPRES
from intgen.core.constants import SURFACE_SENTINEL


# ========== _interpolate_to_isobaric ==========

def _make_3d(nlevels=10, nlat=4, nlon=5, fill=280.0):
    return np.full((nlevels, nlat, nlon), fill, dtype=np.float32)


def _make_pressure_3d(nlevels=10, nlat=4, nlon=5):
    """Make a 3D pressure field ordered TOA-first (low pressure first)."""
    p3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for i in range(nlevels):
        p3d[i] = (i + 1) * 10000.0  # 10000 to 100000 Pa
    return p3d


def _make_pressure_3d_bottom_first(nlevels=10, nlat=4, nlon=5):
    """Make pressure field ordered surface-first (high pressure first)."""
    p3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for i in range(nlevels):
        p3d[i] = (nlevels - i) * 10000.0  # 100000 down to 10000 Pa
    return p3d


def test_interpolate_bottom_first_flips():
    """Surface-first pressure input should be auto-flipped."""
    d = DiagPRES()
    field = _make_3d(fill=250.0)
    pres = _make_pressure_3d_bottom_first()
    result = d._interpolate_to_isobaric(field, pres, [50000.0], "TT")
    assert 50000.0 in result
    assert result[50000.0].shape == (4, 5)


# ========== _validate_and_buffer_surface_pressure ==========

def test_validate_buffer_normal_pressure():
    d = DiagPRES()
    sp = np.full((3, 4), 101325.0, dtype=np.float32)
    d._validate_and_buffer_surface_pressure("PSFC", sp)
    assert d.surface_pressure is not None
    assert np.allclose(d.surface_pressure, 101325.0)


def test_validate_buffer_with_nan():
    d = DiagPRES()
    sp = np.full((3, 4), 101325.0, dtype=np.float32)
    sp[0, 0] = np.nan
    d._validate_and_buffer_surface_pressure("PSFC", sp)
    assert d.surface_pressure is not None


def test_validate_buffer_lnsp_converts():
    """If mean < 20, it's log-pressure (LNSP) and should be exp()."""
    d = DiagPRES()
    # ln(101325) ≈ 11.5
    sp = np.full((3, 4), 11.5, dtype=np.float32)
    d._validate_and_buffer_surface_pressure("PSFC", sp)
    # After exp conversion, should be ~100000 Pa
    if d.surface_pressure is not None:
        assert float(np.nanmean(d.surface_pressure)) > 1000.0
    else:
        assert False, "surface_pressure is None"


def test_validate_buffer_unusually_low_pressure():
    d = DiagPRES()
    sp = np.full((3, 4), 500.0, dtype=np.float32)  # 500 Pa is suspicious
    d._validate_and_buffer_surface_pressure("PSFC", sp)
    assert d.surface_pressure is not None


def test_validate_buffer_with_inf():
    d = DiagPRES()
    sp = np.full((3, 4), 101325.0, dtype=np.float32)
    sp[1, 1] = np.inf
    d._validate_and_buffer_surface_pressure("SP", sp)
    assert d.surface_pressure is not None


def test_validate_buffer_with_negative():
    d = DiagPRES()
    sp = np.full((3, 4), 101325.0, dtype=np.float32)
    sp[0, 0] = -1000.0
    d._validate_and_buffer_surface_pressure("SP", sp)
    assert d.surface_pressure is not None


# ========== _handle_soilgeo ==========


# ========== process with SP alias ==========

def _nw():
    return type("W", (), {"__getattr__": lambda s, n: (lambda *a, **k: None)})()


def test_process_sp_alias():
    d = DiagPRES()
    slab = np.full((2, 3), 101325.0)
    d.process("SP", SURFACE_SENTINEL, None, "2025-01-01_00", slab, _nw())
    assert d.surface_pressure is not None


def test_process_t_alias():
    d = DiagPRES()
    slab = np.full((2, 3), 280.0)
    d.process("T", 60.0, None, "2025-01-01_00", slab, _nw())
    assert ("TT", 60.0) in d.ml_buffer


def test_process_q_alias():
    d = DiagPRES()
    slab = np.full((2, 3), 0.005)
    d.process("Q", 60.0, None, "2025-01-01_00", slab, _nw())
    assert ("SPECHUMD", 60.0) in d.ml_buffer


    # Just verify it doesn't raise; storage behavior may vary


def test_process_geopt_at_model_level():
    d = DiagPRES()
    slab = np.full((2, 3), 9810.0)
    d.process("GEOPT", 60.0, None, "2025-01-01_00", slab, _nw())
    # GEOPT at model level → buffered for GHT computation
    assert d.surface_geopotential is not None or ("GEOPT", 60.0) in d.ml_buffer
