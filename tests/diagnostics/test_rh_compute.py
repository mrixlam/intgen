#!/usr/bin/env python3

"""
IntGen Test Suite: DiagRH Buffering and RH Computation Tests

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from intgen.diagnostics.rh import DiagRH


def _nw():
    """Null writer that silently accepts all method calls."""
    return type("W", (), {"__getattr__": lambda s, n: (lambda *a, **k: None)})()


LEVEL = 50000.0
HDATE = "2025-01-01_00"


def _make_slab(fill=280.0):
    return np.full((3, 4), fill, dtype=np.float32)


# ---- buffering individual fields ----


# ---- full RH computation triggered when all three arrive ----

def test_rh_computed_and_buffers_cleared():
    """When TT, SPECHUMD, and PRESSURE are all present, RH should be computed
    and the buffers for that level should be cleared."""
    d = DiagRH()
    nw = _nw()
    tt_slab = _make_slab(280.0)
    q_slab = _make_slab(0.01)
    p_slab = _make_slab(50000.0)

    d.process("TT", LEVEL, None, HDATE, tt_slab, nw)
    d.process("SPECHUMD", LEVEL, None, HDATE, q_slab, nw)
    d.process("PRESSURE", LEVEL, None, HDATE, p_slab, nw)

    # After PRESSURE arrives, RH should be computed and buffers cleared
    assert ("tt", LEVEL) not in d.buffered_level_slabs
    assert ("q", LEVEL) not in d.buffered_level_slabs
    assert ("p", LEVEL) not in d.buffered_level_slabs


def test_rh_computed_different_arrival_order():
    """Buffers should work regardless of arrival order."""
    d = DiagRH()
    nw = _nw()
    d.process("PRESSURE", LEVEL, None, HDATE, _make_slab(50000.0), nw)
    d.process("SPECHUMD", LEVEL, None, HDATE, _make_slab(0.01), nw)
    # After TT arrives, all three are present → RH computed
    d.process("TT", LEVEL, None, HDATE, _make_slab(280.0), nw)

    assert ("tt", LEVEL) not in d.buffered_level_slabs
    assert ("q", LEVEL) not in d.buffered_level_slabs
    assert ("p", LEVEL) not in d.buffered_level_slabs
