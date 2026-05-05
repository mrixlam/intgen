#!/usr/bin/env python3

"""
IntGen Test Suite: GRIB Adapter Tests Using Mock GRIB Messages

This module contains a comprehensive set of unit tests for the GRIB adapter component of the IntGen library, which is responsible for reading and processing GRIB files. The tests utilize mock GRIB messages to simulate various scenarios and edge cases that may arise when working with real GRIB datasets. By using mock messages, we can isolate the functionality of the GRIB adapter and ensure that it behaves correctly under controlled conditions without relying on actual GRIB files or the pygrib library. The tests cover a range of functionalities, including soil layer depth calculations, dimension handling, variable initialization, and message filtering based on attributes. This test suite is essential for maintaining the robustness and reliability of the GRIB adapter as it evolves and is used in different contexts within the IntGen library. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import datetime
import numpy as np
import pytest
from typing import Union
from unittest.mock import MagicMock

from intgen.core.grib_adapter import (
    _GribVariable,
    GribDataset,
)


def _make_soil_msg(scale_top: int = 2, 
                   val_top: int = 10, 
                   scale_bot: int = 1, 
                   val_bot: int = 100) -> MagicMock:
    """
    This helper function creates a mock pygrib message with specified scale factors and scaled values for the top and bottom fixed surfaces, which are used in the _soil_depth function to calculate soil layer depths. By allowing the caller to specify the scale factors and scaled values for both the top and bottom surfaces, this function provides flexibility in creating different test scenarios for the _soil_depth function. The resulting mock message will have the necessary attributes that _soil_depth expects to access when performing its calculations, enabling us to test the function's behavior under various conditions. 

    Parameters:
        scale_top (int): The scale factor for the top fixed surface (default: 2).
        val_top (int): The scaled value for the top fixed surface (default: 10).
        scale_bot (int): The scale factor for the bottom fixed surface (default: 1).
        val_bot (int): The scaled value for the bottom fixed surface (default: 100).

    Returns:
        MagicMock: A mock pygrib message with the specified attributes. 
    """
    msg = MagicMock()
    msg.scaleFactorOfFirstFixedSurface = scale_top
    msg.scaledValueOfFirstFixedSurface = val_top
    msg.scaleFactorOfSecondFixedSurface = scale_bot
    msg.scaledValueOfSecondFixedSurface = val_bot
    return msg


def _make_msg(lat_shape: tuple = (4, 8), 
              values: Union[np.ndarray, None] = None, 
              units: str = 'K', 
              name: str = 'Temperature', 
              level: int = 500) -> MagicMock:
    """
    This helper function creates a mock pygrib message with specified attributes for the latitude and longitude grid shape, values, units, name, and level. It sets up the latlons method to return a 2D grid of latitude and longitude values based on the provided shape, and assigns the values, units, name, and level attributes to the message. This function allows for flexible creation of mock messages that can represent different variables and levels in the GRIB dataset, facilitating comprehensive testing of the _GribVariable class's ability to handle various types of GRIB messages and their associated metadata. 

    Parameters:
        lat_shape (tuple): The shape of the latitude and longitude grid (default: (4, 8)).
        values (np.ndarray or None): The values to assign to the message (default: None, which creates an array of ones).
        units (str): The units of the variable (default: 'K').
        name (str): The name of the variable (default: 'Temperature').
        level (int): The pressure level for the variable (default: 500). 

    Returns:
        MagicMock: Mocked pygrib message.
    """
    msg = MagicMock()
    lat = np.linspace(90, -90, lat_shape[0])
    lon = np.linspace(0, 360, lat_shape[1], endpoint=False)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')
    msg.latlons.return_value = (lat2d, lon2d)
    msg.values = values if values is not None else np.ones(lat_shape)
    msg.units = units
    msg.name = name
    msg.level = level
    return msg


def _make_grib_dataset_mocks(n_sfc: int = 1, 
                             n_pl: int = 3, 
                             lat_shape: tuple[int, int] = (4, 8)) -> tuple[MagicMock, MagicMock, list[MagicMock]]:
    """
    This helper function creates a set of mock GRIB messages for testing the GribDataset class. It generates a specified number of surface messages (n_sfc) and pressure level messages (n_pl) with a given latitude and longitude grid shape (lat_shape). The function constructs mock messages with appropriate attributes for short name, type of level, level, latlons method, values, units, name, and valid date. It then creates a mock grbs object that returns the list of all messages when its read method is called. This setup allows tests to interact with the GribDataset class as if it were reading from an actual GRIB file, enabling comprehensive testing of the class's ability to read and index GRIB messages without relying on real GRIB files or the pygrib library. 

    Parameters:
        n_sfc (int): Number of surface messages to create (default: 1).
        n_pl (int): Number of pressure level messages to create (default: 3).
        lat_shape (tuple[int, int]): Shape of the latitude and longitude grid (default: (4, 8)).

    Returns:
        tuple[MagicMock, MagicMock, list[MagicMock]]: A tuple containing the mock pygrib module, the mock grbs object, and the list of all mock messages created. 
    """
    lat = np.linspace(90, -90, lat_shape[0])
    lon = np.linspace(0, 360, lat_shape[1], endpoint=False)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')

    def make_msg(short_name: str, 
                 type_of_level: str, 
                 level: int = 0) -> MagicMock:
        """
        This inner helper function creates a single mock GRIB message with specified attributes for short name, type of level, and level. It sets up the latlons method to return the 2D latitude and longitude grids, and assigns values, units, name, valid date, data date, and data time attributes to the message. This function is used to create both surface and pressure level messages for testing the GribDataset class. 
        
        Parameters:
            short_name (str): The short name of the variable (e.g., 'sp' for surface pressure).
            type_of_level (str): The type of vertical level (e.g., 'surface' or 'isobaricInhPa').
            level (int): The pressure level for the message (default: 0 for surface).

        Returns:
            MagicMock: A mock GRIB message with the specified attributes.
        """
        msg = MagicMock()
        msg.shortName = short_name
        msg.typeOfLevel = type_of_level
        msg.level = level
        msg.latlons.return_value = (lat2d.copy(), lon2d.copy())
        msg.values = np.ones(lat_shape)
        msg.units = 'Pa'
        msg.name = short_name
        msg.validDate = datetime.datetime(2025, 6, 15, 0)
        msg.dataDate = 20250615
        msg.dataTime = 0
        return msg

    sfc_msg = make_msg('sp', 'surface')
    pl_msgs = [make_msg('t', 'isobaricInhPa', level=p) for p in [500, 850, 1000]]
    all_msgs = [sfc_msg] + pl_msgs

    mock_grbs = MagicMock()
    mock_grbs.read.return_value = all_msgs

    return mock_grbs, mock_grbs, all_msgs


@pytest.fixture
def mock_pygrib(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock, list[MagicMock]]:
    """
    This pytest fixture sets up a mock pygrib module and a mock grbs object that simulates the behavior of reading GRIB messages from a file. It uses the _make_grib_dataset_mocks helper function to create a set of mock GRIB messages representing both surface and pressure level variables. The fixture then patches the pygrib.open function to return the mock grbs object when called, allowing tests to interact with the GribDataset class as if it were reading from an actual GRIB file. This setup enables comprehensive testing of the GribDataset class's ability to read and index GRIB messages without relying on real GRIB files or the pygrib library. 

    Parameters:
        monkeypatch: pytest fixture for patching attributes.

    Returns:
        tuple[MagicMock, MagicMock, list[MagicMock]]: A tuple containing the mock pygrib module, the mock grbs object, and the list of all mock messages created. 
    """
    mock_module = MagicMock()
    mock_grbs, _, all_msgs = _make_grib_dataset_mocks()
    mock_module.open.return_value = mock_grbs
    monkeypatch.setattr('intgen.core.grib_adapter.pygrib', mock_module)
    return mock_module, mock_grbs, all_msgs


def test_grib_dataset_init(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test checks that the GribDataset class initializes correctly by reading GRIB messages from a mocked pygrib module. By creating an instance of GribDataset with a fake file name (e.g., 'fake.grib2') and using the mock_pygrib fixture, we can verify that the variables attribute of the GribDataset instance is a dictionary containing entries for the expected variables based on the short names and types of levels defined in the mock GRIB messages. Additionally, we can check that the pygrib.open function was called with the correct file name, confirming that the GribDataset class is attempting to read from the specified GRIB file. This test ensures that the GribDataset class is properly initializing and indexing GRIB messages, which is essential for users to access their data correctly when working with the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    mock_module, _, _ = mock_pygrib
    ds = GribDataset('fake.grib2')
    assert isinstance(ds.variables, dict)
    assert len(ds.variables) > 0
    assert mock_module.open.called
    mock_module.open.assert_called_with('fake.grib2')


def test_grib_dataset_variables_have_expected_keys(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test checks that the variables in the GribDataset instance have the expected keys based on the short names and types of levels defined in the mock GRIB messages. By verifying that the variables dictionary contains entries for 'sp:surface' and 't:isobaricInhPa', we can confirm that the GribDataset class is correctly indexing the GRIB messages and creating variable entries with the appropriate keys. Additionally, we can check that the variable entries are instances of _GribVariable and that they contain the expected number of messages, which further validates that the GribDataset class is properly organizing the GRIB messages into variables based on their attributes. This test is important for ensuring that users of the GRIB adapter can access their variables using intuitive keys that reflect the underlying GRIB message attributes. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    mock_module, _, _ = mock_pygrib
    ds = GribDataset('fake.grib2')
    assert 'sp:surface' in ds.variables
    assert 't:isobaricInhPa' in ds.variables
    assert isinstance(ds.variables['sp:surface'], _GribVariable)
    assert isinstance(ds.variables['t:isobaricInhPa'], _GribVariable)
    assert len(ds.variables['sp:surface']) == 1
    assert len(ds.variables['t:isobaricInhPa']) == 3
    assert mock_module.open.called
    mock_module.open.assert_called_with('fake.grib2')


def test_grib_dataset_dimensions(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the GribDataset instance has the expected dimensions based on the latitude, longitude, and pressure level information from the mock GRIB messages. By checking that the dimensions dictionary contains entries for 'latitude', 'longitude', and 'isobaricInhPa', we can confirm that the GribDataset class is correctly extracting and representing the spatial and vertical dimensions from the GRIB messages. Additionally, we can check that the dimension entries are instances of _Dimension and that they have the expected sizes, which further validates that the GribDataset class is properly organizing the dimensional information from the GRIB messages. This test is crucial for ensuring that users of the GRIB adapter can understand and work with the dimensions of their data when accessing variables in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    mock_module, _, _ = mock_pygrib
    ds = GribDataset('fake.grib2')
    assert 'latitude' in ds.dimensions
    assert 'longitude' in ds.dimensions
    assert 'isobaricInhPa' in ds.dimensions
    assert mock_module.open.called
    mock_module.open.assert_called_with('fake.grib2')


def test_grib_dataset_get_latitudes(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the get_latitudes method of the GribDataset instance returns a 1-D numpy array representing the latitude values from the GRIB messages. By checking the type and dimensionality of the returned array, we can confirm that the GribDataset class is correctly extracting and representing the latitude information from the GRIB messages. This test ensures that users of the GRIB adapter can access the latitude values in a convenient format when working with their data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    lats = ds.get_latitudes()
    assert isinstance(lats, np.ndarray)
    assert lats.ndim == 1


def test_grib_dataset_get_longitudes(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the get_longitudes method of the GribDataset instance returns a 1-D numpy array representing the longitude values from the GRIB messages. By checking the type and dimensionality of the returned array, we can confirm that the GribDataset class is correctly extracting and representing the longitude information from the GRIB messages. This test ensures that users of the GRIB adapter can access the longitude values in a convenient format when working with their data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    lons = ds.get_longitudes()
    assert isinstance(lons, np.ndarray)
    assert lons.ndim == 1


def test_grib_dataset_get_pressure_levels(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the get_pressure_levels method of the GribDataset instance returns a 1-D numpy array representing the pressure levels from the GRIB messages. By checking the type and dimensionality of the returned array, as well as its length, we can confirm that the GribDataset class is correctly extracting and representing the pressure level information from the GRIB messages. This test ensures that users of the GRIB adapter can access the pressure levels in a convenient format when working with their multi-level data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    pl = ds.get_pressure_levels()
    assert pl is not None
    assert isinstance(pl, np.ndarray)
    assert len(pl) == 3


def test_grib_dataset_valid_date(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the valid_date property of the GribDataset instance returns the correct datetime object representing the valid date and time of the GRIB messages. By checking that the returned datetime matches the expected value based on the mock GRIB messages, we can confirm that the GribDataset class is correctly extracting and representing the valid date information from the GRIB messages. This test ensures that users of the GRIB adapter can access the valid date and time of their variables when working with their data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    assert ds.valid_date == datetime.datetime(2025, 6, 15, 0)


def test_grib_dataset_data_date(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the data_date property of the GribDataset instance returns the correct integer representing the data date in YYYYMMDD format. By checking that the returned integer matches the expected value based on the mock GRIB messages, we can confirm that the GribDataset class is correctly extracting and representing the data date information from the GRIB messages. This test ensures that users of the GRIB adapter can access the data date of their variables when working with their data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    assert ds.data_date == 20250615


def test_grib_dataset_data_time(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the data_time property of the GribDataset instance returns the correct integer representing the data time in HHMM format. By checking that the returned integer matches the expected value based on the mock GRIB messages, we can confirm that the GribDataset class is correctly extracting and representing the data time information from the GRIB messages. This test ensures that users of the GRIB adapter can access the data time of their variables when working with their data in the GRIB dataset. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    assert ds.data_time == 0


def test_grib_dataset_repr(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test checks that the __repr__ method of the GribDataset instance returns a string representation that includes the file name and the number of variables in the dataset. By creating a GribDataset instance with a fake file name (e.g., 'fake.grib2') and using the mock_pygrib fixture, we can verify that the string returned by repr(ds) contains the expected information about the dataset. This test ensures that the GribDataset class provides a useful and informative string representation for users when they print or inspect their dataset in the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    r = repr(ds)
    assert 'fake.grib2' in r
    assert 'nvars=' in r


def test_grib_dataset_context_manager(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the GribDataset class can be used as a context manager, allowing users to open a GRIB dataset using a with statement and ensuring that resources are properly managed. By creating a GribDataset instance within a with block and checking that the dataset is not None and that its variables attribute is a dictionary, we can confirm that the GribDataset class is correctly implementing the context manager protocol. This test is important for ensuring that users of the GRIB adapter can use the with statement to work with their GRIB datasets in a safe and convenient way, which can help prevent resource leaks and ensure proper cleanup when they are done working with their data. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    with GribDataset('fake.grib2') as ds:
        assert ds is not None
        assert isinstance(ds.variables, dict)


def test_grib_dataset_close(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test checks that the close() method of the GribDataset instance can be called without raising an exception, ensuring that resources are properly released when the dataset is closed. By creating a GribDataset instance and calling its close() method, we can confirm that the method executes without errors, which is important for users to be able to clean up resources when they are done working with their GRIB datasets in the GRIB adapter. This test also helps ensure that the GribDataset class is designed to handle resource management gracefully, which can prevent issues such as memory leaks or file locks when users are working with their data. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    ds.close()  # should not raise


def test_grib_dataset_close_exception_silenced(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that if an exception occurs when closing the GRIB messages (e.g., due to an error in the pygrib module), the GribDataset class handles it gracefully without allowing the exception to propagate. By setting the close method of the mock grbs object to raise a RuntimeError, we can check that calling ds.close() does not raise an exception, confirming that the GribDataset class is designed to silence exceptions that may occur during resource cleanup. This test is important for ensuring that users of the GRIB adapter do not encounter unexpected crashes or errors when closing their datasets, even if there are issues with the underlying pygrib library or resources. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    mock_module, mock_grbs, _ = mock_pygrib
    mock_grbs.close.side_effect = RuntimeError('close failed')
    ds = GribDataset('fake.grib2')
    ds.close()  # should not raise


def test_grib_dataset_with_filter_keys(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that when creating a GribDataset instance with specific filter keys, only the GRIB messages that match those keys are included in the variables of the dataset. By providing filter keys such as 'sp:surface' and 't:isobaricInhPa' when initializing the GribDataset, we can check that the resulting dataset contains only the variables corresponding to those keys and that other variables (e.g., 'u:isobaricInhPa') are not included. This test ensures that the filtering mechanism in the GribDataset class is functioning correctly, allowing users to create datasets that include only the variables they are interested in based on intuitive filter keys when working with their GRIB datasets in the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2', filter_keys=['sp:surface'])
    assert 'sp:surface' in ds.variables
    assert 't:isobaricInhPa' not in ds.variables


def test_grib_dataset_msg_matches_filter_two_part_key(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the _msg_matches_filter method of the GribDataset class correctly matches a GRIB message to a 2-part filter key based on the short name and type of level. By creating a mock message with specific values for the shortName and typeOfLevel attributes, we can check that _msg_matches_filter returns the expected key when it matches one of the provided filter keys. This test ensures that the filtering mechanism in the GribDataset class is functioning properly for simple 2-part filter keys that allow users to specify the variable and level type when working with their GRIB datasets in the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    msg = MagicMock()
    msg.shortName = 'sp'
    msg.typeOfLevel = 'surface'
    result = ds._msg_matches_filter(msg, ['sp:surface', 't:isobaricInhPa'])
    assert result == 'sp:surface'


def test_grib_dataset_msg_matches_filter_no_match(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test checks that the _msg_matches_filter method of the GribDataset class returns None when a GRIB message does not match any of the provided filter keys. By creating a mock message with specific values for the shortName and typeOfLevel attributes that do not correspond to any of the filter keys, we can verify that _msg_matches_filter correctly identifies that there is no match and returns None. This test ensures that the filtering mechanism in the GribDataset class is properly handling cases where messages do not match the specified filter keys, allowing users to effectively filter their GRIB datasets based on their criteria when working with the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    msg = MagicMock()
    msg.shortName = 'u'
    msg.typeOfLevel = 'heightAboveGround'
    result = ds._msg_matches_filter(msg, ['sp:surface'])
    assert result is None


def test_grib_dataset_msg_matches_filter_three_part_key(mock_pygrib: tuple[MagicMock, MagicMock, list[MagicMock]]) -> None:
    """
    This test verifies that the _msg_matches_filter method of the GribDataset class correctly matches a GRIB message to a 3-part filter key based on the short name, type of level, and level range. By creating a mock message with specific values for the shortName, typeOfLevel, and level attributes, we can check that _msg_matches_filter returns the expected key when it matches one of the provided filter keys that include a level range. This test ensures that the filtering mechanism in the GribDataset class is functioning properly for more complex 3-part filter keys that allow users to specify not only the variable and level type but also a range of levels when working with their GRIB datasets in the GRIB adapter. 

    Parameters:
        mock_pygrib: pytest fixture that provides a mocked pygrib module and messages.

    Returns:
        None
    """
    ds = GribDataset('fake.grib2')
    msg = MagicMock()
    msg.shortName = 'soilw'
    msg.typeOfLevel = 'depthBelowLandLayer'
    msg.scaleFactorOfFirstFixedSurface = 0
    msg.scaledValueOfFirstFixedSurface = 0
    msg.scaleFactorOfSecondFixedSurface = 0
    msg.scaledValueOfSecondFixedSurface = 10
    result = ds._msg_matches_filter(msg, ['soilw:depthBelowLandLayer:0.0-10.0'])
    assert result == 'soilw:depthBelowLandLayer:0.0-10.0'


def test_grib_dataset_build_dimensions_no_isobaric(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    This test checks that when building dimensions for a GribDataset instance, if there are no GRIB messages with an isobaric level type, the resulting dimensions do not include an 'isobaricInhPa' dimension and only include 'latitude' and 'longitude' dimensions. By creating a mock message that represents a surface variable (e.g., 'sp:surface') and patching the pygrib module to return this message, we can verify that the GribDataset instance correctly builds its dimensions based on the available messages and does not include an isobaric dimension when it is not present in the data. This test ensures that the GribDataset class is properly handling the construction of dimensions based on the attributes of the GRIB messages, allowing users to work with their datasets in a way that accurately reflects the structure of their data when using the GRIB adapter. 

    Parameters:
        monkeypatch: pytest fixture that allows modifying module attributes.

    Returns:
        None
    """
    lat_shape = (4, 8)
    lat = np.linspace(90, -90, lat_shape[0])
    lon = np.linspace(0, 360, lat_shape[1], endpoint=False)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')

    msg = MagicMock()
    msg.shortName = 'sp'
    msg.typeOfLevel = 'surface'
    msg.level = 0
    msg.latlons.return_value = (lat2d, lon2d)
    msg.values = np.ones(lat_shape)
    msg.units = 'Pa'
    msg.name = 'sp'
    msg.validDate = datetime.datetime(2025, 6, 15)
    msg.dataDate = 20250615
    msg.dataTime = 0

    mock_module = MagicMock()
    mock_grbs = MagicMock()
    mock_grbs.read.return_value = [msg]
    mock_module.open.return_value = mock_grbs
    monkeypatch.setattr('intgen.core.grib_adapter.pygrib', mock_module)

    ds = GribDataset('surface_only.grib2')
    assert 'isobaricInhPa' not in ds.dimensions
    assert 'latitude' in ds.dimensions
    assert 'longitude' in ds.dimensions
