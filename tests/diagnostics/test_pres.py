#!/usr/bin/env python3

"""
IntGen Test Suite: DiagPRES Tests

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from intgen.diagnostics.pres import DiagPRES
from intgen.core.constants import SURFACE_SENTINEL


def _nw():
    return type("W", (), {"__getattr__": lambda s, n: (lambda *a, **kw: None)})()


def test_diagpres_buffers_psfc(monkeypatch):
    d = DiagPRES()
    slab = np.full((2, 2), 101325.0)
    d.process("PSFC", SURFACE_SENTINEL, None, "2025-01-01_00", slab, _nw())
    assert d.surface_pressure is not None
    assert np.allclose(d.surface_pressure, 101325.0)


def test_diagpres_compute_3d_pressure():
    d = DiagPRES()
    sp = np.full((2, 3), 101325.0)
    p3d = d._compute_3d_pressure(sp)
    assert p3d.shape[0] == 137
    assert p3d.shape[1] == 2
    assert p3d.shape[2] == 3


def test_diagpres_3d_pressure_physical():
    d = DiagPRES()
    sp = np.full((2, 3), 101325.0)
    p3d = d._compute_3d_pressure(sp)
    assert np.all(p3d > 0)
    assert np.all(p3d <= 101325.0 + 10)


def test_diagpres_buffers_tt_ml():
    d = DiagPRES()
    slab = np.full((2, 2), 280.0)
    d.process("TT", 60.0, None, "2025-01-01_00", slab, _nw())
    assert ("TT", 60.0) in d.ml_buffer


def test_diagpres_buffers_spechumd_ml():
    d = DiagPRES()
    slab = np.full((2, 2), 0.005)
    d.process("SPECHUMD", 60.0, None, "2025-01-01_00", slab, _nw())
    assert ("SPECHUMD", 60.0) in d.ml_buffer
