#!/usr/bin/env python3

"""
IntGen Download Module: ECMWF IFS Pressure-Level Forecast Data Retrieval from MARS Archive

This script allows users to download IFS pressure-level forecast data from the ECMWF MARS archive. It provides a command-line interface for specifying the date range, parameters, output format, and other options for the download. The script retrieves data for each specified parameter and date, saving the output in an organized manner. It also includes functionality to list available parameters and handle errors related to data availability and MARS request issues. The script is designed to be flexible and user-friendly, making it easier for researchers and analysts to access the IFS pressure-level forecast data they need for their work. Note that operational forecast data (class=od, type=fc) is typically only available for recent 7-14 days. For older dates, users should use ERA5 reanalysis instead that is publicly available for free. A special ECMWF subscription is required to access the MARS archive. 

Requirements:
    - ecmwf-api-client (provides `ecmwfapi`)

Filename Convention: 
    ec.oper.fc.pl.{param_code}.{param_name}.regn1280sc.{YYYYMMDD}T{HH}.{ext}

Usage Examples:

    1) Single init date, default steps, common parameters (interactive):
    python ifs_fc_pl.py --date 2026-01-20 --time 00:00:00 --step 0/12/24

    2) Download specific parameters, non-interactive:
    python ifs_fc_pl.py --date 2026-01-20 --time 00:00:00 --step 24 --params t u v --yes

    3) Download all available pressure-level parameters:
    python ifs_fc_pl.py --date 2026-01-20 --time 00:00:00 --step 0/12/24 --all-params --yes

    4) Custom pressure levels (upper atmosphere):
    python ifs_fc_pl.py --date 2026-01-20 --time 00:00:00 --step 0/12/24 --levelist 250/200/150/100/50/10 --yes

    5) Request NetCDF output with custom grid:
    python ifs_fc_pl.py --date 2026-01-20 --time 00:00:00 --step 0/12/24 --format netcdf --grid 0.5/0.5 --yes

    6) Request GRIB output:    
     python ifs_fc_pl.py --date 2026-01-20 --format grib --time 00:00:00 --step 0/12/24 --yes

    7) List available parameters and exit:
    python ifs_fc_pl.py --list-params
    python ifs_fc_pl.py --list-all-params

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

import sys
from pathlib import Path

from .paramdb import get_params, get_descriptions
from .config import ECMWFService, print_parameter_table, handle_ecmwf_error, build_arg_parser, parse_date_range, warn_if_old, resolve_params, confirm_proceed, run_download_loop

PRESSURE_LEVEL_PARAMETERS        = get_params('ifs_pl')
COMMON_PRESSURE_LEVEL_PARAMETERS = get_params('ifs_pl', 'common')
PRESSURE_LEVEL_DESCRIPTIONS      = get_descriptions('ifs_pl')


def list_available_parameters(show_all=False) -> None:
    """
    This function lists the available parameters for the IFS pressure-level forecast dataset in a human-readable format. It uses the `print_parameter_table` utility to display the parameters along with their codes and descriptions. The `show_all` flag determines whether to list all available parameters or only the common subset. This allows users to easily see which parameters are available for download and understand their meanings before making requests to the MARS archive. The function does not return any value but prints the parameter information directly to the console. 

    Parameters:
        show_all (bool): If True, show all available parameters. If False, show only the common subset. Default is False.

    Returns:
        None
    """
    params = PRESSURE_LEVEL_PARAMETERS if show_all else COMMON_PRESSURE_LEVEL_PARAMETERS
    title = f"{'All' if show_all else 'Available'} IFS Pressure-Level Forecast Parameters"
    print_parameter_table(params, title, PRESSURE_LEVEL_DESCRIPTIONS, show_all=show_all,
                          hint='(use --all-params to see all available parameters)')


def retrieve_single_variable(param_code: str, 
                             param_name: str, 
                             date: str, 
                             time: str, 
                             step: str, 
                             outpath: str, 
                             expver: str = '1', 
                             levelist: str = '1/2/3/5/7/10/20/30/50/70/100/150/200/250/300/400/500/600/700/800/850/900/925/950/1000',
                             output_format: str = 'netcdf', 
                             grid: str = '0.25/0.25') -> bool:
    """
    This function retrieves a single variable from the ECMWF MARS archive based on the specified parameters. It constructs a MARS request with the given parameter code, date, time, and other options such as experiment version, level type, level list, output format, and grid interpolation. The function handles special cases, such as skipping geopotential on model levels due to its unavailability in the archive. It submits the request to the MARS service and saves the output to the specified path. If the retrieval is successful, it returns True; otherwise, it handles any exceptions that occur during the retrieval process and returns False. This utility is essential for downloading individual variables from the MARS archive while providing flexibility in terms of output format and grid specifications. 
    
    Parameters:
        param_code (str): ECMWF parameter code (e.g., '130.128' for temperature).
        param_name (str): Short name for the parameter (e.g., 't' for temperature).
        date (str): Initialization date in YYYY-MM-DD format.
        time (str): Initialization time in HH:MM:SS format (e.g., '00:00:00').
        step (str): Forecast step(s) to retrieve (e.g., '0', '0/12/24', or '0/to/240/by/6').
        outpath (str): Path to save the retrieved file.
        expver (str): ECMWF experiment version (default: '1').
        levelist (str): List of pressure levels in hPa (default: comprehensive 25-level set).
        output_format (str): Output format, either 'grib' or 'netcdf' (default: 'netcdf').
        grid (str): Grid interpolation for netcdf format (e.g., '0.25/0.25' for 0.25° lat/lon). Required for netcdf (default: '0.25/0.25').

    Returns:
        bool: True if retrieval was successful, False otherwise.
    """
    server = ECMWFService('mars')

    request = {
        'stream': 'oper',
        'levtype': 'pl',
        'levelist': levelist,
        'param': param_code,
        'step': step,
        'expver': expver,
        'time': time,
        'date': date,
        'type': 'fc',
        'class': 'od',
    }
    
    # Add format and grid interpolation
    # Note: grid parameter is required for netcdf format
    if output_format == 'netcdf':
        request['format'] = 'netcdf'
        request['grid'] = grid
    else:
        # For GRIB, grid is optional
        if grid and grid != '0.25/0.25':  # Only add if explicitly set to non-default
            request['grid'] = grid
    
    print(f'\nSubmitting {param_name} ({param_code}) retrieval to MARS...')
    print(f'  Init date: {date}, Init time: {time}')
    print(f'  Forecast step(s): {step}')
    print(f'  Format: {output_format}')
    print('  Level type: pressure')
    print(f'  Pressure levels (hPa): {levelist}')
    print(f'  Grid: {grid}')
    print(f'  Output: {outpath}')

    try:
        server.execute(request, str(outpath))
        print(f'  ✓ Download complete: {param_name}')
        return True
    except Exception as e:
        handle_ecmwf_error(param_name, e, is_forecast=True)
        return False


def main() -> int:
    """
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of IFS pressure-level forecast data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process. The function supports various command-line options for customizing the download, including date range, output format, grid interpolation, and non-interactive execution. It ensures that users are informed of any issues that may arise during the MARS retrieval process and provides a clear summary of the download results. 

    Parameters:
        None

    Returns:
        0 if successful, 1 for input errors, 2 if some downloads failed
    """
    parser = build_arg_parser(
        'Download IFS pressure-level forecast (one file per variable)',
        epilog=('NOTE: Operational data (class=od) is only available for recent 60-90 days. '
                'For older dates, use ERA5 reanalysis instead.'),
        default_start_date='2026-01-20',
        default_outdir='ifs_data',
        single_date=True,
        with_step='0/12/24/36/48',
        with_expver=True,
        with_levelist='1/2/3/5/7/10/20/30/50/70/100/150/200/250/300/400/500/600/700/800/850/900/925/950/1000',
        with_all_params=True,
        with_list_all_params=True,
    )

    args = parser.parse_args()

    if args.list_params:
        list_available_parameters(show_all=False)
        return 0
    if args.list_all_params:
        list_available_parameters(show_all=True)
        return 0

    try:
        init_dt, _, date_list = parse_date_range(args.date)
    except ValueError as e:
        print(f'Error: {e}')
        return 1

    warn_if_old(init_dt, 90,
        'Operational archive (class=od) typically only retains ~60-90 days. '
        'This request may fail. For historical data, use ERA5 reanalysis (class=ea) instead.')

    params_to_download = resolve_params(
        args.params, args.all_params, PRESSURE_LEVEL_PARAMETERS, COMMON_PRESSURE_LEVEL_PARAMETERS)
    if params_to_download is None:
        print('Error: No valid parameters found. Use --list-all-params to see available options.')
        return 1

    outdir   = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hh       = args.time.split(':')[0]
    file_ext = 'nc' if args.format == 'netcdf' else 'grib'

    print(f'\nDownloading {len(params_to_download)} pressure-level forecast parameters to {outdir}/')
    print(f'Parameters: {", ".join([f"{v} ({k})" for k, v in params_to_download.items()])}')
    print(f'Init date: {args.date}, Init time: {args.time}')
    print(f'Forecast step(s): {args.step}')
    print(f'Format: {args.format}')
    print(f'Grid interpolation: {args.grid}')
    print(f'Pressure levels (hPa): {args.levelist}')
    print()

    if not confirm_proceed(args.yes):
        print('Aborted by user')
        return 1

    def outfile_fn(sub, ymd, hh, code, name):
        return sub / f'ec.oper.fc.pl.{code}.{name}.regn1280sc.{ymd}T{hh}.{file_ext}'

    def retrieve_fn(code, name, date, outfile):
        return retrieve_single_variable(
            code, name, date, args.time, args.step, outfile,
            expver=args.expver, levelist=args.levelist,
            output_format=args.format, grid=args.grid,
        )

    success_count, fail_count = run_download_loop(
        date_list, hh, outdir, params_to_download, outfile_fn, retrieve_fn)

    print(f'\n{"="*60}')
    print(f'Download complete: {success_count} succeeded, {fail_count} failed')
    print(f'Output directory: {outdir.resolve()}')
    return 0 if fail_count == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
