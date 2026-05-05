#!/usr/bin/env python3

"""
IntGen Download Module: Offline ECMWF parameter database.

This module provides functions to access a local database of ECMWF parameters, including their MARS codes, descriptions, and associations with different datasets. The database is stored in a JSON file and loaded into memory when needed. The functions allow users to retrieve parameter information for specific datasets, get descriptions, obtain CDS variable names for ERA5 surface parameters, and access constants defined in the database. This module is essential for preparing MARS retrieval requests and for listing available parameters in a user-friendly way. By centralizing the parameter information in this module, we can ensure consistency across the download scripts and make it easier to maintain and update the parameter database as needed. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import json
from functools import lru_cache
from pathlib import Path

_DB_PATH = Path(__file__).parent / 'ecmwf_params.json'

_MARS_DATASETS = frozenset(
    {'ifs_pl', 'ifs_an_ml', 'ifs_fc_ml', 'ifs_an_sfc', 'ifs_fc_sfc', 'era5_ml'}
)


@lru_cache(maxsize=1)
def _load() -> dict:
    """
    This function loads the ECMWF parameter database from a JSON file and returns it as a dictionary. The database contains information about MARS parameters, their associations with different datasets, descriptions, and constants. The function uses `lru_cache` to cache the loaded database in memory, ensuring that the file is read only once during the program's execution. Subsequent calls to this function will return the cached database, improving performance when accessing parameter information multiple times. This function is a key utility for other functions in this module that need to access the parameter database to retrieve specific information based on dataset and parameter keys. 

    Parameters:
        None

    Returns:
        dict: The loaded parameter database.
    """
    with open(_DB_PATH, encoding='utf-8') as fh:
        return json.load(fh)


def get_params(dataset: str, 
               subset: str = 'all') -> dict:
    """
    This function returns a mapping of parameter short keys to MARS codes for a given dataset and subset. For MARS datasets, it filters the parameters based on their association with the specified dataset and whether they are marked as common. For the ERA5 surface dataset, it returns all parameters defined in the 'era5_sfc_params' section of the database. This function allows users to easily retrieve the relevant MARS codes for parameters associated with their specific dataset and use case, which can be used when preparing MARS retrieval requests or when listing available parameters. The `subset` argument allows users to choose between retrieving all parameters or only those that are common across multiple datasets. 

    Parameters:
        dataset (str): The name of the dataset to query (e.g., 'era5_sfc', 'ifs_an_ml', 'ifs_fc_ml', 'ifs_an_sfc', 'ifs_fc_sfc').
        subset (str): The subset of parameters to return ('all' or 'common').

    Returns:
        dict: A mapping of parameter short keys to MARS codes for the specified dataset and subset.
    """
    db = _load()

    if dataset == 'era5_sfc':
        return {e['key']: e['code'] for e in db['era5_sfc_params']}

    if dataset == 'ifs_sfc_common':
        mp = db['mars_params']
        return {
            code: entry['name']
            for code, entry in mp.items()
            if entry['datasets'].get('ifs_an_sfc', {}).get('common')
            and entry['datasets'].get('ifs_fc_sfc', {}).get('common')
        }

    if dataset not in _MARS_DATASETS:
        raise ValueError(f'Unknown dataset {dataset!r}')

    mp = db['mars_params']
    result = {}

    for code, entry in mp.items():
        ds_info = entry['datasets'].get(dataset)
        if ds_info is None:
            continue
        if subset == 'common' and not ds_info.get('common'):
            continue
        result[code] = entry['name']
    return result


def get_descriptions(dataset: str) -> dict:
    """
    This function returns a mapping of parameter short keys to long descriptions for a given dataset. For MARS datasets, it filters the parameters based on their association with the specified dataset and retrieves their long descriptions. For the ERA5 surface dataset, it returns the long descriptions for all parameters defined in the 'era5_sfc_params' section of the database. This function allows users to easily obtain detailed descriptions of parameters associated with their specific dataset, which can be helpful for understanding the meaning of each parameter and for preparing MARS retrieval requests or when listing available parameters in a user-friendly way. 

    Parameters:
        dataset (str): The name of the dataset to query (e.g., 'era5_sfc', 'ifs_an_ml', 'ifs_fc_ml', 'ifs_an_sfc', 'ifs_fc_sfc').

    Returns:
        dict: A mapping of parameter short keys to long descriptions for the specified dataset. 
    """
    db = _load()

    if dataset == 'era5_sfc':
        return {e['key']: e['long_name'] for e in db['era5_sfc_params']}

    if dataset == 'ifs_ml':
        return _descs_for_datasets(db, {'ifs_an_ml', 'ifs_fc_ml'})

    if dataset == 'ifs_sfc_common':
        dataset_set = {'ifs_an_sfc', 'ifs_fc_sfc'}
        mp = db['mars_params']
        return {
            entry['name']: entry['long_name']
            for entry in mp.values()
            if any(entry['datasets'].get(d, {}).get('common') for d in dataset_set)
        }

    if dataset not in _MARS_DATASETS:
        raise ValueError(f'Unknown dataset {dataset!r}')

    return _descs_for_datasets(db, {dataset})


def _descs_for_datasets(db: dict, 
                        datasets: set) -> dict:
    """
    This helper function returns a mapping of parameter short keys to long descriptions for parameters that are associated with any of the specified datasets. It iterates through the 'mars_params' section of the database and checks if each parameter is associated with any of the datasets in the provided set. If a parameter is associated with at least one of the specified datasets, its short key and long description are included in the result. This function is used by `get_descriptions` to retrieve descriptions for MARS parameters based on their dataset associations. 

    Parameters:
        db (dict): The loaded parameter database.
        datasets (set): A set of dataset names to filter parameters.

    Returns:
        dict: A mapping of parameter short keys to long descriptions for the specified datasets.
    """
    result = {}
    for entry in db['mars_params'].values():
        if any(d in entry['datasets'] for d in datasets):
            result[entry['name']] = entry['long_name']
    return result


def get_cds_names(dataset: str) -> dict:
    """
    This function returns a mapping of parameter short keys to CDS variable names for a given dataset. Currently, it only supports the 'era5_sfc' dataset and retrieves the CDS variable names from the 'era5_sfc_params' section of the database. This function allows users to easily obtain the corresponding CDS variable names for ERA5 surface parameters, which can be useful when preparing requests to the CDS API or when working with ERA5 data in general. By providing a direct mapping from short keys to CDS variable names, this function helps users avoid confusion and ensures that they are using the correct variable names when interacting with the CDS API or when analyzing ERA5 surface data. 

    Parameters:
        dataset (str): The name of the dataset to query (only 'era5_sfc' is supported).

    Returns:
        dict: A mapping of parameter short keys to CDS variable names for the specified dataset.
    """
    if dataset != 'era5_sfc':
        raise ValueError(f'get_cds_names only supports era5_sfc; got {dataset!r}')
    db = _load()
    return {e['key']: e['cds_name'] for e in db['era5_sfc_params']}


def get_groups(dataset: str) -> dict:
    """
    This function returns a mapping of parameter short keys to group names for a given dataset. Currently, only 'era5_sfc' is supported, and it retrieves the group names from the 'era5_sfc_groups' section of the database. This function allows users to easily obtain the groupings of ERA5 surface parameters, which can be useful for organizing parameters when listing them or when preparing requests that may involve grouped parameters. By providing a mapping of parameter keys to group names, this function helps users understand how ERA5 surface parameters are categorized and can assist in selecting parameters based on their groups for analysis or retrieval. 

    Parameters:
        dataset (str): The name of the dataset to query (only 'era5_sfc' is supported).

    Returns:
        dict: A mapping of parameter short keys to group names for the specified dataset.
    """
    if dataset != 'era5_sfc':
        raise ValueError(f'get_groups only supports era5_sfc; got {dataset!r}')
    return _load()['era5_sfc_groups']


def get_constant(dataset: str, 
                 key: str) -> str:
    """
    This function returns the value of a constant defined in the database for a given dataset and key. It looks up the 'constants' section of the database for the specified dataset and retrieves the value associated with the provided key. This function allows users to access predefined constants that may be relevant for MARS retrieval requests or for understanding parameter associations with datasets. By centralizing these constants in the database and providing a function to access them, we can ensure that all parts of the download module have consistent access to important values that may be needed when preparing MARS requests or when working with parameter information. 

    Parameters:
        dataset (str): The name of the dataset to query (e.g., 'era5_sfc', 'ifs_an_ml', 'ifs_fc_ml', 'ifs_an_sfc', 'ifs_fc_sfc').
        key (str): The key of the constant to retrieve. 

    Returns:
        str: The value of the constant for the specified dataset and key. 
    """
    db = _load()
    try:
        return db['constants'][dataset][key]
    except KeyError:
        raise KeyError(f'No constant {key!r} for dataset {dataset!r}')
