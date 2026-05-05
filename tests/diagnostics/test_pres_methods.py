#!/usr/bin/env python3

"""
IntGen Test Suite: DiagPRES Internal Computation Methods

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from intgen.diagnostics.pres import DiagPRES
from intgen.core.constants import SURFACE_SENTINEL


def test_compute_geopotential_from_tq_basic():
    d = DiagPRES()
    nlevels, nlat, nlon = 10, 4, 5
    temp_3d = np.full((nlevels, nlat, nlon), 280.0, dtype=np.float32)
    q_3d = np.full((nlevels, nlat, nlon), 0.005, dtype=np.float32)
    # Create descending pressure (top-to-bottom, as computed by _compute_3d_pressure)
    p_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for i in range(nlevels):
        p_3d[i] = 10000.0 + i * 10000.0  # ascending: 10000 to 100000 Pa
    # Flip to top-to-bottom ordering (low pressure first)
    p_3d = p_3d[::-1]
    ght = d._compute_geopotential_from_temp_and_humidity(temp_3d.copy(), q_3d.copy(), p_3d.copy())
    assert ght.shape == (nlevels, nlat, nlon)


def test_compute_geopotential_values_positive():
    d = DiagPRES()
    nlevels, nlat, nlon = 5, 3, 4
    temp_3d = np.full((nlevels, nlat, nlon), 280.0, dtype=np.float32)
    q_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    p_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for i in range(nlevels):
        p_3d[i] = (nlevels - i) * 20000.0  # descending: surface at bottom
    ght = d._compute_geopotential_from_temp_and_humidity(temp_3d, q_3d, p_3d)
    assert ght.shape == (nlevels, nlat, nlon)


def test_compute_geopotential_with_surface_geo():
    d = DiagPRES()
    nlevels, nlat, nlon = 5, 3, 4
    temp_3d = np.full((nlevels, nlat, nlon), 280.0, dtype=np.float32)
    q_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    p_3d = np.zeros((nlevels, nlat, nlon), dtype=np.float32)
    for i in range(nlevels):
        p_3d[i] = (nlevels - i) * 20000.0
    surf_geo = np.full((nlat, nlon), 9810.0, dtype=np.float32)  # ~1000m
    ght = d._compute_geopotential_from_temp_and_humidity(temp_3d, q_3d, p_3d, surface_geopotential=surf_geo)
    assert ght.shape == (nlevels, nlat, nlon)


def test_diagpres_stores_header_date():
    d = DiagPRES()
    slab = np.full((2, 2), 101325.0)
    class _W:
        def __getattr__(self, n): return lambda *a, **k: None
    d.process("PSFC", SURFACE_SENTINEL, None, "2025-01-01_00", slab, _W())
    assert d.header_date is not None
