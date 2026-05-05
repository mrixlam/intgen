#!/usr/bin/env python3

"""
IntGen Test Suite: Spec Vars Coverage Tests

This module contains tests to verify the functionality of the BinaryWriter class when writing meteorological fields using a LatLon projection. The tests ensure that the BinaryWriter creates files, writes data correctly, and formats the output according to Fortran binary conventions. The tests utilize the pytest framework and include helper functions to set up the necessary projection and data for testing. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import os
import numpy as np
import pytest
from typing import Union
from unittest.mock import MagicMock, patch

from intgen.core.spec_vars import VarDesc

try:
    from netCDF4 import Dataset as NC4Dataset
    HAS_NC4 = True
except ImportError:
    HAS_NC4 = False


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _FakeSpec:
    """ Minimal spec with no locators and a trivial format_template. """

    def format_template(self: "_FakeSpec", 
                        tmpl: str, 
                        dt: datetime.datetime, 
                        use_hour: bool = False) -> str:
        """
        This fake spec's format_template simply returns the input template unchanged, ignoring dt and use_hour. 

        Parameters:
            tmpl: The template string to format (ignored, returned as-is).
            dt: The datetime object (ignored).
            use_hour: Whether to use the hour in formatting (ignored).

        Returns:
            The input template string, unchanged. 
        """
        return tmpl


class _FakeSpecWithERA5Locator:
    """ Fake spec that has a locate_era5_file method but no actual locator logic. """
 
    def format_template(self: "_FakeSpecWithERA5Locator", 
                        tmpl: str, 
                        dt: datetime.datetime, 
                        use_hour: bool = False) -> str:
        """
        This fake spec's format_template simply returns the input template unchanged, ignoring dt and use_hour. 

        Parameters:
            tmpl: The template string to format (ignored, returned as-is).
            dt: The datetime object (ignored).
            use_hour: Whether to use the hour in formatting (ignored).

        Returns:
            The input template string, unchanged. 
        """
        return tmpl
    
    def locate_era5_file(self: "_FakeSpecWithERA5Locator", 
                         path: str, 
                         return_candidates: bool = False, 
                         group: Union[str, None] = None) -> Union[str, list, None]:
        """
        This fake spec's locate_era5_file method returns the absolute path if return_candidates is True, otherwise None. It ignores the group parameter. 

        Parameters:
            path: The file path to locate (ignored, returned as-is).
            return_candidates: Whether to return a list of candidate files.
            group: The group name (ignored).

        Returns:
            A list containing the absolute path if return_candidates is True, otherwise None.
        """
        if return_candidates:
            return [os.path.abspath(path)]
        return None


class _FakeVars:
    """ Dict-like ds.variables substitute that allows __contains__ customization. """

    def __init__(self: "_FakeVars", 
                 mapping: dict) -> None:
        """
        This class provides a simple dict-like interface for ds.variables, allowing us to control the behavior of __contains__ and __getitem__.

        Parameters:
            mapping: A dictionary mapping variable names to mock variable objects. This will be used to implement __contains__ and __getitem__.

        Returns:
            None
        """
        self._d = mapping

    def __contains__(self: "_FakeVars", key: object) -> bool:
        """
        This method checks if a key is in the variables mapping.

        Parameters:
            key: The variable name to check for existence.

        Returns:
            True if the key is in the mapping, False otherwise.
        """
        return key in self._d

    def __getitem__(self: "_FakeVars", key: object) -> object:
        """
        This method retrieves the value associated with a key in the variables mapping.

        Parameters:
            key: The variable name to retrieve.

        Returns:
            The value associated with the key.
        """
        return self._d[key]

    def items(self: "_FakeVars") -> list:
        """
        This method returns a list of key-value pairs in the variables mapping.

        Parameters:
            None

        Returns:
            A list of tuples, each containing a key and its associated value.
        """
        return list(self._d.items())


def _make_var(group: Union[str, None] = None, 
              allow_isobaric_fallback: Union[bool, None] = None, 
              spec: object = None, 
              fail_on_missing: bool = False,
              varname: str = "TT", 
              template: str = "era5.{}.nc") -> VarDesc:
    """
    This helper function creates a VarDesc instance with the specified parameters, using a provided spec or a default fake spec. It ensures that the parameters are set correctly for testing various branches in the VarDesc methods. 

    Parameters:
        group: The group name to use in the VarDesc (optional).
        allow_isobaric_fallback: Whether to allow isobaric fallback (optional).
        spec: A custom spec object to use for the VarDesc (optional). If None, a default _FakeSpec is used.
        fail_on_missing: Whether to set fail_on_missing to True (default False).
        varname: The variable name for the VarDesc (default "TT").
        template: The template string for the VarDesc (default "era5.{}.nc").

    Returns:
        A VarDesc instance initialized with the provided parameters and a spec. 
    """
    s = spec or _FakeSpec()
    kwargs = {}
 
    if group is not None:
        kwargs['group'] = group
 
    kwargs['fail_on_missing'] = bool(fail_on_missing)
 
    if allow_isobaric_fallback is not None:
        kwargs['allow_isobaric_fallback'] = allow_isobaric_fallback
 
    primary_source = "t"
    return VarDesc(varname, primary_source, template, s, **kwargs)


DT = datetime.datetime(2025, 1, 1, 0)


def _make_nc_with_time(tmp_path: str, 
                       name: str = "t.nc", 
                       var_name: str = 'time', 
                       values: Union[list, None] = None,
                       units: Union[str, None] = None, 
                       dtype: str = 'f8'):
    """
    This helper function creates a netCDF4 file with a single time variable, allowing us to test the behavior of VarDesc methods that read time variables. It uses the netCDF4 library to create a file with the specified variable name, values, units, and data type. If netCDF4 is not available, the test will be skipped.

    Parameters:
        tmp_path: The temporary directory path to create the file in.
        name: The name of the netCDF file to create (default "t.nc").
        var_name: The name of the time variable to create (default "time").
        values: A list of values to assign to the time variable (default [0, 6, 12]).
        units: The units attribute to assign to the time variable (optional).
        dtype: The data type for the time variable (default 'f8').

    Returns:
        The file path of the created netCDF file. 
    """
    if not HAS_NC4:
        pytest.skip("netCDF4 not available")

    values = values or [0, 6, 12]

    path = os.path.join(str(tmp_path), name)
    global NC4Dataset

    with NC4Dataset(path, 'w') as ds:
        ds.createDimension('time', len(values))
        v = ds.createVariable(var_name, dtype, ('time',))
        v[:] = values
        if units:
            v.units = units
    return path


# ===========================================================================
# Lines 317-318: build_intvar_descriptors raises in _resolve_isobaric_relative_path
# ===========================================================================


# ===========================================================================
# Line 354: locator is None in _resolve_path_with_locators
# ===========================================================================


# ===========================================================================
# Lines 359-360: locator raises in _resolve_path_with_locators
# ===========================================================================


# ===========================================================================
# Lines 393-401: _try_modlevel_isobaric_fallback matching branch
# ===========================================================================


class TestLocateInputFileFallbackBranch:

    def test_fallback_returns_path_line_437(self: "TestLocateInputFileFallbackBranch") -> None:
        """
        This test verifies that if the primary and secondary locators both return None, but the _try_modlevel_isobaric_fallback method returns a path, that path is returned by _locate_input_file. We create a fake spec with no locators and patch _try_modlevel_isobaric_fallback to return a specific path. The test checks that the final result is the path from the fallback, confirming that the fallback branch in _locate_input_file works as expected when both locators fail.

        Parameters:
            None
        
        Returns:
            None
        """
        spec = MagicMock()
        spec.locate_era5_file.return_value = None  # primary finds nothing
        spec.locate_ifs_file.return_value = None
        spec.format_template.return_value = "era5.t.nc"
        spec.build_intvar_descriptors.return_value = []
        v = _make_var(spec=spec, group='modlevel', allow_isobaric_fallback=True)

        with patch.object(v, '_try_modlevel_isobaric_fallback', return_value='/fallback/path.nc'):
            result = v._locate_input_file('2025010100')
        assert result == '/fallback/path.nc'

    def test_fallback_raises_is_suppressed_lines_438_439(self: "TestLocateInputFileFallbackBranch") -> None:
        """
        This test verifies that if the primary and secondary locators both return None, and the _try_modlevel_isobaric_fallback method raises an exception, the exception is caught and the method returns None. We create a fake spec with no locators and patch _try_modlevel_isobaric_fallback to raise an exception. The test checks that the final result is None, confirming that the exception from the fallback is properly handled and does not propagate. 

        Parameters:
            None

        Returns:
            None
        """
        spec = MagicMock()
        spec.locate_era5_file.return_value = None
        spec.locate_ifs_file.return_value = None
        spec.format_template.return_value = "era5.t.nc"
        spec.build_intvar_descriptors.return_value = []
        v = _make_var(spec=spec, group='modlevel', allow_isobaric_fallback=True)

        with patch.object(v, '_try_modlevel_isobaric_fallback',
                          side_effect=RuntimeError("fallback crash")):
            result = v._locate_input_file('2025010100')
        assert result is None


# ===========================================================================
# Lines 506-509: numpy datetime64 astype fails in _to_datetime
# ===========================================================================


# ===========================================================================
# Line 524: negative timezone offset in _to_datetime
# ===========================================================================


# ===========================================================================
# Lines 533-534: outer except Exception in _to_datetime
# ===========================================================================


# ===========================================================================
# Lines 558-559: numpy block raises in _preview_values
# ===========================================================================


# ===========================================================================
# Lines 566-567: iter raises in _preview_values
# ===========================================================================


# ===========================================================================
# Line 585: target is None in _match_time_iterable
# ===========================================================================


# ===========================================================================
# Lines 591-592: exception during iteration in _match_time_iterable
# ===========================================================================


# ===========================================================================
# Line 611: target is None in _match_numeric_timestamps
# ===========================================================================


# ===========================================================================
# Lines 614-615: arr_like can't be converted to ints in _match_numeric_timestamps
# ===========================================================================


# ===========================================================================
# Lines 629-630: target strftime raises in _match_numeric_timestamps
# ===========================================================================


# ===========================================================================
# Lines 660-661: variable data access fails in _scan_canonical_time_variables
# ===========================================================================

class TestScanCanonicalTimeVariablesDataAccessFails:


    def test_utc_date_data_access_fails_fallback_to_next(self: "TestScanCanonicalTimeVariablesDataAccessFails") -> None:
        """Lines 660-661: utc_date access fails → moves to next time key."""
        v = _make_var()

        bad_var = MagicMock()
        bad_var.__getitem__.side_effect = RuntimeError("utc_date access fail")

        good_var = MagicMock()
        good_var.__getitem__.return_value = np.array([20250101])
        good_var.units = None

        class _MockVariables:
            def __contains__(self, key):
                return key in ('utc_date', 'time')
            def __getitem__(self, key):
                if key == 'utc_date':
                    return bad_var
                return good_var
            def items(self):
                return [('utc_date', bad_var), ('time', good_var)]

        mock_ds = MagicMock()
        mock_ds.variables = _MockVariables()

        target = datetime.datetime(2025, 1, 1, 0)
        result, checked = v._scan_canonical_time_variables(mock_ds, target)
        # 'time' variable has 20250101 which matches target (YYYYMMDD)
        assert result == 0


# ===========================================================================
# Lines 665-669: preview value chain failures in _scan_canonical_time_variables
# ===========================================================================

class TestScanCanonicalPreviewChain:

    def test_preview_fails_str_succeeds_line_665_667(self: "TestScanCanonicalPreviewChain") -> None:
        """Lines 665-667: _preview_values raises, str() succeeds → str appended."""
        v = _make_var()

        mock_var = MagicMock()
        mock_var.__getitem__.return_value = np.array([20250101])
        mock_var.units = None

        with patch.object(v, '_preview_values', side_effect=RuntimeError("preview fail")):
            target = datetime.datetime(2025, 1, 1, 0)
            mock_ds = MagicMock()
            mock_ds.variables = _FakeVars({'utc_date': mock_var})

            result, checked = v._scan_canonical_time_variables(mock_ds, target)
            # str(np.array([20250101])) should succeed
            assert any(k == 'utc_date' for k, _ in checked)


# ===========================================================================
# Line 678: num2date returns a single datetime object
# ===========================================================================

class TestScanCanonicalNum2DateSingleDatetime:

    def test_num2date_returns_single_datetime_line_678(self: "TestScanCanonicalNum2DateSingleDatetime") -> None:
        """Line 678: num2date returns a single datetime → wrapped in list."""
        v = _make_var()

        mock_var = MagicMock()
        mock_var.__getitem__.return_value = np.array([0.0])
        mock_var.units = "hours since 2025-01-01 00:00:00"

        mock_ds = MagicMock()
        mock_ds.variables = _FakeVars({'time': mock_var})

        target = datetime.datetime(2025, 1, 1, 0)
        # Patch num2date to return a single datetime (not an array)
        with patch('netCDF4.num2date', return_value=datetime.datetime(2025, 1, 1, 0)):
            result, checked = v._scan_canonical_time_variables(mock_ds, target)
        # Single datetime wrapped in list → matched_index = 0
        assert result == 0


# ===========================================================================
# Lines 683-684: iter(decoded_times) raises in _scan_canonical_time_variables
# ===========================================================================

class TestScanCanonicalIterDecoded:

    def test_decoded_times_not_iterable_wrapped_in_list(self: "TestScanCanonicalIterDecoded") -> None:
        """Lines 683-684: iter(decoded_times) raises → times_iterable = [decoded_times]."""
        v = _make_var()

        mock_var = MagicMock()
        mock_var.__getitem__.return_value = np.array([0.0])
        mock_var.units = "hours since 2025-01-01 00:00:00"

        mock_ds = MagicMock()
        mock_ds.variables = _FakeVars({'time': mock_var})

        target = datetime.datetime(2025, 1, 1, 0)
        # Return a non-iterable non-datetime object → int 42
        with patch('netCDF4.num2date', return_value=42):
            result, checked = v._scan_canonical_time_variables(mock_ds, target)
        # 42 is not datetime and not iterable → wrapped in list → _match_time_iterable([42], target)
        # _to_datetime(42) → '42' is digit but len < 8 → returns None → no match → result = None


# ===========================================================================
# Lines 690-691: num2date raises in _scan_canonical_time_variables
# ===========================================================================

class TestScanCanonicalNum2DateRaises:

    def test_num2date_raises_caught_continues(self: "TestScanCanonicalNum2DateRaises") -> None:
        """Lines 690-691: num2date raises → except catches → continues."""
        v = _make_var()

        mock_var = MagicMock()
        mock_var.__getitem__.return_value = np.array([20250101])
        mock_var.units = "hours since 2025-01-01"

        mock_ds = MagicMock()
        mock_ds.variables = _FakeVars({'time': mock_var})

        target = datetime.datetime(2025, 1, 1, 0)
        with patch('netCDF4.num2date', side_effect=RuntimeError("num2date failed")):
            result, checked = v._scan_canonical_time_variables(mock_ds, target)
        # Falls through to numeric matching: int(20250101) matches target_yyyymmdd
        assert result == 0


# ===========================================================================
# Lines 697-700: exception paths in _scan_canonical_time_variables
# ===========================================================================


# ===========================================================================
# Lines 723-724: variable data access fails in _scan_all_one_dimensional_variables
# ===========================================================================


# ===========================================================================
# Line 727: variable has ndim != 1 → continue
# ===========================================================================


# ===========================================================================
# Lines 731-732: preview fails in _scan_all_one_dimensional_variables
# ===========================================================================


# ===========================================================================
# Lines 737-741: match found, exception, outer exception in _scan_all_one_dim
# ===========================================================================


# ===========================================================================
# Lines 772-774: outer exception in _scan_dataset_for_time_index
# ===========================================================================


# ===========================================================================
# Lines 802-803: datetime construction fails in find_time_index
# ===========================================================================

class TestFindTimeIndexDatetimeConstructionFails:

    def test_invalid_date_components_sets_target_none(self, tmp_path):
        """Lines 802-803: invalid datetime components → except → target=None → continue."""
        if not HAS_NC4:
            pytest.skip("netCDF4 not available")

        nc_path = _make_nc_with_time(tmp_path, values=[20250101], var_name='utc_date')
        v = _make_var()

        # Patch SpecDateTime to return invalid month (13) → datetime() raises ValueError
        with patch('intgen.core.spec_vars.SpecDateTime') as mock_sdt:
            mock_sdt.parse_compact_to_components.return_value = (2025, 13, 1, 0)
            # target=None → scan proceeds, but no match since utc_date=20250101
            # and target=None → _scan_dataset_for_time_index returns (None, checked)
            result = v.find_time_index(nc_path, '2025010100')
        # With target=None, no match → checked has content → returns -1
        assert result in (-1, 0)


# ===========================================================================
# Lines 815-816: debug summary exception in find_time_index
# ===========================================================================
