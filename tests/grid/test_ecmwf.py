#!/usr/bin/env python3

"""
IntGen Test Suite: ECMWF Grid Detection Tests

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import numpy as np
from intgen.grid.ecmwf import detect_grid_ecmwf
from intgen.grid.base import ModelLevelGrid


class _FakeVar:
    def __init__(self, data):
        self._d = np.asarray(data)
        self.shape = self._d.shape
    def __getitem__(self, idx):
        return self._d[idx]


class _FakeDS:
    def __init__(self, variables):
        self.variables = variables


def test_n320_gaussian_metadata():
    lat = np.linspace(-90, 90, 640)  # slightly non-uniform to trigger gaussian check
    lat_nonuniform = lat + np.sin(np.linspace(0, np.pi, 640)) * 0.01
    ds = _FakeDS({
        "half_level": _FakeVar(np.arange(1, 139)),
        "latitude": _FakeVar(lat_nonuniform),
        "longitude": _FakeVar(np.linspace(0, 359, 1280)),
    })
    g = detect_grid_ecmwf(dataset=ds)
    assert isinstance(g, ModelLevelGrid)
    assert g.source_grid_name == "N320"
