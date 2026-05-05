#!/usr/bin/env python3

"""
IntGen Test Suite: Basic Configuration and Fixtures

This module provides basic configuration and fixtures for the IntGen test suite. It ensures that the parent directory of the tests is included in the Python path, allowing test modules to import the main IntGen package without issues. This setup is essential for the test suite to function correctly, especially when running tests from the command line or within an IDE. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
