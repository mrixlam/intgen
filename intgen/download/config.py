#!/usr/bin/env python3

"""
IntGen Download Module: Shared download utilities.

This module provides shared utility functions and classes for the various download scripts in the `intgen.download` package. It includes functions for building standardized argument parsers, handling ECMWF MARS errors with user-friendly messages, parsing date ranges, warning about old dates, resolving parameter selections based on CLI flags, and running the main download loop over specified dates and parameters. By centralizing these common functionalities in a single module, we can ensure consistency across the different download scripts while also reducing code duplication and improving maintainability. Each function is designed to be flexible and adaptable to the specific needs of the different datasets and parameters being downloaded by the various scripts. This module also includes a check for the presence of the `ecmwf-api-client` library, which is required for accessing the ECMWF MARS archive. If the library is not installed, it sets `ECMWFService` to None, allowing the download scripts to handle this case gracefully and inform the user about the missing dependency when they attempt to use MARS-related functionality. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import argparse
from typing import Callable, Union
from datetime import datetime, timedelta
from pathlib import Path

try:
    from ecmwfapi import ECMWFService
except ImportError:
    ECMWFService = None  # type: ignore[assignment]


def print_parameter_table(params: dict,
                          title: str,
                          descriptions: dict,
                          show_all: bool = False,
                          hint: str = '',
                          width: int = 80,
                          code_width: int = 15,
                          name_width: int = 12,) -> None:
    """
    This function prints a formatted table of parameters with their codes, short names, and descriptions. It is designed to provide a clear and organized display of available parameters, which can be useful for users when selecting parameters for download or analysis. The table includes a header with the specified title, followed by rows for each parameter that show the code, short name, and description. The function also includes options to control the formatting of the table, such as the total width of the separator lines and the column widths for the code and name fields. Additionally, it can display a footer indicating the total number of parameters listed, along with an optional hint if not all parameters are shown. This utility is intended to enhance user experience by providing an easy-to-read summary of available parameters in a consistent format across different download scripts.

    Parameters:
        params (dict): A dictionary mapping parameter codes to their short names. For example: `{'130.128': '2t', '131.128': '10u', ...}`.
        title (str): The title to display at the top of the table, describing the category of parameters being listed.
        descriptions (dict): A dictionary mapping short names to their descriptions. For example: `{'2t': '2m temperature', '10u': '10m u-component of wind', ...}`.
        show_all (bool): If True, indicates that all parameters are being shown; if False, a hint can be provided to indicate that only a subset is displayed.
        hint (str): An optional string to display in the footer if not all parameters are shown, providing additional context or instructions to the user.
        width (int): The total width of the separator lines in the table for formatting purposes.
        code_width (int): The width allocated for the parameter code column in the table.
        name_width (int): The width allocated for the parameter name column in the table.

    Returns:
        None
    """
    print('\n' + '=' * width)
    print(title)
    print('=' * width)
    print(f"{'Code':<{code_width}} {'Name':<{name_width}} Description")
    print('-' * width)

    for code, name in sorted(params.items()):
        print(f"{code:<{code_width}} {name:<{name_width}} {descriptions.get(name, '')}")
    print('=' * width)

    if show_all:
        suffix = ' available'
    elif hint:
        suffix = f' {hint}'
    else:
        suffix = ''

    print(f'Total: {len(params)} parameters{suffix}\n')


def handle_ecmwf_error(param_name: str,
                       e: Exception,
                       is_forecast: bool = False) -> None:
    """
    This function handles exceptions raised during ECMWF MARS data retrievals, providing user-friendly error messages that include the parameter name and specific guidance based on the nature of the error. It checks the content of the exception message to determine if the issue is related to data availability (e.g., "Expected ... got 0"), request specification issues (e.g., "MARS_EXPECTED_FIELDS"), or format/grid issues (e.g., mentions of "format" or "grid"). Based on these checks, it prints tailored messages to inform the user about potential reasons for the failure and suggests actions they can take, such as trying a more recent date or checking their request specification. This function is intended to improve the user experience by providing clear and actionable feedback when MARS retrievals encounter issues, helping users understand what went wrong and how they might resolve it.

    Parameters:
        param_name (str): The name of the parameter that was being retrieved when the error occurred, used for contextualizing the error message.
        e (Exception): The exception object that was raised during the MARS retrieval attempt, which contains information about the error that occurred.
        is_forecast (bool): A flag indicating whether the retrieval attempt was for forecast data (True) or for analysis/reanalysis data (False), which can influence the interpretation of certain error messages related to data availability.

    Returns:
        None
    """
    error_str = str(e)
    print(f'  ✗ Failed to download {param_name}: {e}')
    if 'Expected' in error_str and 'got 0' in error_str:
        if is_forecast:
            print('     → Forecast data not available for this date/time/step combination')
        else:
            print('     → Data not available for this date/time combination')
        print('     → Try a more recent date (within last 60-90 days)')
    elif 'MARS_EXPECTED_FIELDS' in error_str:
        print('     → Data retrieval issue - check request specification')
    elif 'format' in error_str.lower() or 'grid' in error_str.lower():
        print('     → Format/grid issue - netcdf requires grid parameter')


def parse_date_range(start_str: str,
                     end_str: Union[str, None] = None) -> tuple:
    """
    This function parses the provided start and end date strings, validates their format, and generates a list of date strings for all dates in the specified range. It checks that the start and end dates are in the correct 'YYYY-MM-DD' format and that the end date is not earlier than the start date. If the end date is not provided, it defaults to the same value as the start date, resulting in a single-date range. The function returns a tuple containing the parsed start datetime object, end datetime object, and a list of date strings in 'YYYY-MM-DD' format for each date in the range. This utility is essential for handling user input related to date selection in the download scripts, ensuring that the dates are valid and providing a convenient list of dates to iterate over during the download process.

    Parameters:
        start_str (str): The start date as a string in 'YYYY-MM-DD' format.
        end_str (str or None): The end date as a string in 'YYYY-MM-DD' format. If None, it defaults to the same value as start_str.

    Returns:
        tuple: A tuple containing the start datetime object, end datetime object, and a list of date strings for each date in the range.
    """
    try:
        start_dt = datetime.strptime(start_str, '%Y-%m-%d')
        end_dt   = datetime.strptime(end_str,   '%Y-%m-%d') if end_str else start_dt
    except ValueError:
        raise ValueError('Dates must be in YYYY-MM-DD format')

    if end_dt < start_dt:
        raise ValueError('--end-date must be >= --start-date')

    date_list, cur = [], start_dt

    while cur <= end_dt:
        date_list.append(cur.strftime('%Y-%m-%d'))
        cur += timedelta(days=1)
    return start_dt, end_dt, date_list


def warn_if_old(start_dt: datetime,
                days_limit: int,
                warning_msg: str) -> None:
    """
    This function checks if the provided start date is older than a specified number of days from the current date and prints a warning message if it is. This is useful for alerting users when they are attempting to retrieve data for dates that may no longer be available in the ECMWF MARS archive, especially for operational forecast data which typically has a limited availability window (e.g., 60-90 days). By providing a clear warning with the number of days and a custom message, users can be informed about potential issues with data availability and can adjust their date selection accordingly. 

    Parameters:
        start_dt (datetime): The start date to check.
        days_limit (int): The number of days to use as the threshold for the warning.
        warning_msg (str): The warning message to display if the threshold is exceeded.

    Returns:
        None
    """
    days_ago = (datetime.now() - start_dt).days
    if days_ago > days_limit:
        print(f'\n⚠️  WARNING: Start date is {days_ago} days old.')
        print(f'   {warning_msg}\n')


def resolve_params(args_params: Union[list, None],
                   args_all_params: bool,
                   all_params: dict,
                   common_params: Union[dict, None] = None) -> Union[dict, None]:
    """
    This function resolves the parameter selection based on the command-line arguments provided by the user. It takes into account specific parameters listed via `args_params`, whether the user has requested all parameters with `args_all_params`, and a set of common parameters that can be used as a default if no specific parameters are selected. The function filters the available parameters based on the user's input and returns a dictionary of parameters to download. If specific parameters are provided, it filters the `all_params` dictionary to include only those that match either the code or the name specified in `args_params`. If the `--all-params` flag is set, it returns the entire `all_params` dictionary. If neither specific parameters nor the all-params flag is set, it returns the `common_params` if it is provided; otherwise, it defaults to returning all parameters. This utility helps streamline the parameter selection process in the download scripts, allowing for flexible user input while ensuring that valid parameters are returned for use in the download requests. 

    Parameters:
        args_params (list or None): List of parameters specified via CLI.
        args_all_params (bool): Flag indicating whether all parameters should be selected.
        all_params (dict): Dictionary of all available parameters.
        common_params (dict or None): Dictionary of common parameters to use if no specific parameters are selected.

    Returns:
        dict or None: Filtered dictionary of parameters based on CLI flags, or None if no parameters matched.
    """
    if args_params:
        filtered = {k: v for k, v in all_params.items()
                    if k in args_params or v in args_params}
        return filtered if filtered else None
    
    if args_all_params:
        return all_params
    
    return common_params if common_params is not None else all_params


def confirm_proceed(yes_flag: bool,
                    prompt: str = 'Proceed with the download? [y/N]: ') -> bool:
    """
    This function prompts the user for confirmation to proceed with the download, unless the `yes_flag` is set to True, in which case it returns True immediately without prompting. This allows for a convenient way to skip the confirmation step when running the download scripts in a non-interactive mode or when the user is confident about proceeding. If the `yes_flag` is False, it displays the provided prompt message and waits for the user's input. The function returns True if the user confirms by entering 'y' (case-insensitive), and False otherwise. This utility helps ensure that users have a chance to review their selections and confirm before initiating potentially large downloads, while also providing flexibility for automated or scripted use cases. 

    Parameters:
        yes_flag (bool): If True, skip the prompt and return True immediately.
        prompt (str): The prompt message to display when asking for confirmation.

    Returns:
        bool: True if the user confirms to proceed (or if yes_flag is True), False otherwise.
    """
    if yes_flag:
        return True
    return input(prompt).strip().lower() == 'y'


def run_download_loop(date_list: list,
                      hh: str,
                      outdir: Union[str, Path],
                      params_to_download: dict,
                      outfile_fn: Callable[[Path, str, str, str, object], Path],
                      retrieve_fn: Callable[[str, object, str, Path], bool]) -> tuple:
    """
    This function runs the main download loop over the specified list of dates and parameters. For each date, it creates a subdirectory in the output directory based on the date and hour, and then iterates over the parameters to download. For each parameter, it determines the output file path using the provided `outfile_fn`, checks if the file already exists (and skips downloading if it does), and then calls the `retrieve_fn` to perform the actual download. The function keeps track of the number of successful and failed downloads, which it returns as a tuple at the end. This utility centralizes the logic for iterating over dates and parameters, managing output directories, and handling the download process, allowing for consistent behavior across different download scripts while also providing flexibility through the use of callback functions for determining output file paths and performing retrievals. 

    Parameters:
        date_list (list): List of date strings (YYYY-MM-DD) to process.
        hh (str): Hour string (e.g. '00') for the time subdirectory.
        outdir (str or Path): Base output directory where data will be saved.
        params_to_download (dict): Dictionary of parameters to download, where keys are parameter codes and values are short names.
        outfile_fn (callable): Function that takes (time_subdir, yyyymmdd, hh, key, val) and returns the Path to the output file for that parameter and date.
        retrieve_fn (callable): Function that takes (key, val, date_str, outfile) and performs the download, returning True on success and False on failure.

    Returns:
        tuple: (success_count, fail_count) where success_count is the number of successful downloads and fail_count is the number of failed downloads.
    """
    success_count = fail_count = 0
    for date_str in date_list:
        yyyymmdd = date_str.replace('-', '')
        time_subdir = Path(outdir) / yyyymmdd / f'{hh}z'
        time_subdir.mkdir(parents=True, exist_ok=True)
        print(f'\n{"="*60}')
        print(f'Date: {date_str}')
        print(f'{"="*60}')
        for key, val in params_to_download.items():
            outfile = outfile_fn(time_subdir, yyyymmdd, hh, key, val)
            if outfile.exists():
                print(f'\n  [SKIP] {val} ({key}) — file exists: {outfile.name}')
                continue
            ok = retrieve_fn(key, val, date_str, outfile)
            if ok:
                success_count += 1
            else:
                fail_count += 1
    return success_count, fail_count


def build_arg_parser(description: str,
                     epilog: str = '',
                     *,
                     default_start_date: str = '2020-01-01',
                     default_outdir: str = 'era5_data',
                     default_format: str = 'netcdf',
                     default_time: str = '00:00:00',
                     start_date_required: bool = False,
                     single_date: bool = False,
                     raw_formatter: bool = False,
                     with_format: bool = True,
                     with_grid: bool = True,
                     with_params: bool = True,
                     with_all_params: bool = False,
                     with_list_all_params: bool = False,
                     with_expver: bool = False,
                     with_levelist: Union[str, None] = None,
                     with_levtype: bool = False,
                     with_step: Union[str, None] = None,
                     with_test: bool = False,
                     with_test_surface: bool = False,
                     with_discover: bool = False,
                     with_group: Union[list, None] = None,) -> argparse.ArgumentParser:
    """
    This function builds and returns a standardized argument parser for the download scripts, with configurable options to include various arguments based on the needs of the specific script. It allows for flexibility in defining the required and optional arguments, as well as customizing the description and epilog text. The function can include arguments for date selection, output directory, output format, grid specification, parameter selection, ECMWF experiment version, level type and list, forecast step selection, test modes, and parameter discovery. By using this function to create the argument parser in each download script, we can ensure a consistent user interface while also allowing for customization based on the specific requirements of each dataset and use case. 

    Parameters:
        description (str): Main description text for the parser.
        epilog (str): Additional text shown after the argument help.
        default_start_date (str): Default date for --start-date or --date.
        default_outdir (str): Default output directory.
        default_format (str): Default output format (e.g. 'netcdf').
        default_time (str): Default time string for --time.
        start_date_required (bool): If True, --start-date is required; otherwise it has a default.
        single_date (bool): If True, use --date instead of --start-date and --end-date.
        raw_formatter (bool): If True, use RawDescriptionHelpFormatter to preserve formatting in description and epilog.
        with_format (bool): If True, include --format argument.
        with_grid (bool): If True, include --grid argument.
        with_params (bool): If True, include --params argument for selecting parameters to download.
        with_all_params (bool): If True, include --all-params flag to select all parameters.
        with_list_all_params (bool): If True, include --list-all-params flag to list all parameters and exit.
        with_expver (bool): If True, include --expver argument for ECMWF experiment version.
        with_levelist (str or None): If not None, include --levelist argument with this default value.
        with_levtype (bool): If True, include --levtype argument for level type selection.
        with_step (str or None): If not None, include --step argument for forecast step selection with this default value.
        with_test (bool): If True, include --test flag for test mode.
        with_test_surface (bool): If True, include --test-surface flag for surface level test mode.
        with_discover (bool): If True, include --discover flag for discovering available parameters.
        with_group (list or None): If not None, include --group argument for selecting pre-defined parameter groups with these choices.

    Returns:
        argparse.ArgumentParser: Configured argument parser for the download scripts.
    """
    if raw_formatter:
        parser = argparse.ArgumentParser(
            description=description, epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    else:
        parser = argparse.ArgumentParser(description=description, epilog=epilog)

    if single_date:
        parser.add_argument(
            '--date', default=default_start_date,
            help=f'Initialization date YYYY-MM-DD (default: {default_start_date})')
    else:
        if start_date_required:
            parser.add_argument(
                '--start-date', required=True, metavar='YYYY-MM-DD',
                help='First date YYYY-MM-DD')
        else:
            parser.add_argument(
                '--start-date', default=default_start_date,
                help=f'Start date YYYY-MM-DD (default: {default_start_date})')
        parser.add_argument(
            '--end-date', default=None,
            help='End date YYYY-MM-DD (defaults to --start-date)')

    parser.add_argument(
        '--time', default=default_time,
        help=f'Time (default: {default_time})')

    if with_step is not None:
        parser.add_argument(
            '--step', default=with_step,
            help=f'Forecast step(s), e.g. 0, 0/12/24, or 0/to/240/by/6 (default: {with_step})')

    parser.add_argument(
        '--outdir', default=default_outdir,
        help=f'Output directory (default: {default_outdir})')

    if with_expver:
        parser.add_argument(
            '--expver', default='1',
            help='ECMWF experiment version (default: 1)')

    if with_levtype:
        parser.add_argument(
            '--levtype', default='ml',
            help='Level type (default: ml)')

    if with_levelist is not None:
        parser.add_argument(
            '--levelist', default=with_levelist,
            help=f'Level list (default: {with_levelist})')

    if with_format:
        parser.add_argument(
            '--format', default=default_format, choices=['grib', 'netcdf'],
            help=f'Output format (default: {default_format})')

    if with_grid:
        parser.add_argument(
            '--grid', default='0.25/0.25',
            help='Grid for interpolation lat/lon (default: 0.25/0.25)')

    if with_params:
        parser.add_argument(
            '--params', nargs='+',
            help='Specific parameters to download by code or name')
        if with_all_params:
            parser.add_argument(
                '--all-params', action='store_true',
                help='Download all available parameters')
        if with_group is not None:
            parser.add_argument(
                '--group', choices=with_group,
                help='Pre-defined parameter group (overridden by --params)')

    if with_test:
        parser.add_argument(
            '--test', action='store_true',
            help='Test mode: download minimal data to verify access')
    if with_test_surface:
        parser.add_argument(
            '--test-surface', action='store_true',
            help='Test mode: download surface level data instead of model levels')
    if with_discover:
        parser.add_argument(
            '--discover', action='store_true',
            help='Discover available parameters from ECMWF (experimental)')

    if with_params:
        parser.add_argument(
            '--list-params', action='store_true',
            help='List available parameters and exit')
        if with_list_all_params:
            parser.add_argument(
                '--list-all-params', action='store_true',
                help='List all available parameters and exit')

    parser.add_argument(
        '--yes', action='store_true',
        help='Skip confirmation prompt')

    return parser
