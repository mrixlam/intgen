#!/usr/bin/env python3

"""
IntGen Download Module: ECMWF IFS Surface Analysis Data Retrieval from MARS Archive

This script allows users to download IFS surface-level analysis data from the ECMWF MARS archive. It provides a command-line interface for specifying the date range, parameters, output format, and other options for the download. The script retrieves data for each specified parameter and date, saving the output in an organized manner. It also includes functionality to list available parameters and handle errors related to data availability and MARS request issues. The script is designed to be flexible and user-friendly, making it easier for researchers and analysts to access the IFS surface-level analysis data they need for their work. 

Requirements:
    - ecmwf-api-client (provides `ecmwfapi`)

Filename (new naming convention):
    ec.oper.an.sfc.{param_code}.{param_name}.regn1280sc.{yyyymmdd}T{hh}.{ext}
    - Example: ec.oper.an.sfc.167.128.t2m.regn1280sc.20260120T00.nc

Usage examples (comprehensive):

    # 1) Single-date surface analysis (NetCDF, default)
    python ifs_an_sfc.py --start-date 2026-01-20 --time 00:00:00 --yes

    # 2) Multi-day range (3 days)
    python ifs_an_sfc.py --start-date 2026-01-18 --end-date 2026-01-20 --time 00:00:00 --yes

    # 3) Request specific parameters by code or name
    python ifs_an_sfc.py --start-date 2026-01-20 --params z sp stl1 sd msl u10 v10 t2m d2m stl2 lsm stl3 skt stl4 ci rsn sst swvl1 swvl2 swvl3 swvl4 --yes

    # 4) Download all available surface parameters
    python ifs_an_sfc.py --start-date 2026-01-20 --all-params --yes

    # 5) Output as GRIB instead of NetCDF
    python ifs_an_sfc.py --start-date 2026-01-20 --format grib --yes

    # 6) Quick test (level 0 / surface only)
    python ifs_an_sfc.py --start-date 2026-01-20 --test --yes

    # 7) List common or all parameters
    python ifs_an_sfc.py --list-params
    python ifs_an_sfc.py --list-all-params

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

SURFACE_PARAMETERS        = get_params('ifs_an_sfc')
COMMON_SURFACE_PARAMETERS = get_params('ifs_sfc_common')
IFS_AN_SFC_DESCRIPTIONS   = get_descriptions('ifs_an_sfc')


def list_available_parameters(show_all=False) -> None:
    """
    This function lists the available parameters for the IFS surface-level analysis dataset in a human-readable format. It uses the `print_parameter_table` utility to display the parameters along with their codes and descriptions. The `show_all` flag determines whether to list all available parameters or only the common subset. This allows users to easily see which parameters are available for download and understand their meanings before making requests to the MARS archive. The function does not return any value but prints the parameter information directly to the console. 

    Parameters:
        show_all: If True, lists all available surface parameters. If False, lists only commonly used parameters.

    Returns:
        None
    """
    params = SURFACE_PARAMETERS if show_all else COMMON_SURFACE_PARAMETERS
    title = f"{'All' if show_all else 'Available'} IFS Surface Parameters"
    print_parameter_table(params, title, IFS_AN_SFC_DESCRIPTIONS, show_all=show_all,
                          hint='(use --all-params to see all available parameters)')


def retrieve_single_variable(param_code: str, 
                             param_name: str, 
                             date: str, 
                             time: str, 
                             outpath: str, 
                             expver: str = '1', 
                             output_format: str = 'netcdf', 
                             grid: str = '0.25/0.25') -> bool:
    """
    This function retrieves a single variable from the ECMWF MARS archive based on the specified parameters. It constructs a MARS request with the given parameter code, date, time, and other options such as experiment version, level type, level list, output format, and grid interpolation. The function handles special cases, such as skipping geopotential on model levels due to its unavailability in the archive. It submits the request to the MARS service and saves the output to the specified path. If the retrieval is successful, it returns True; otherwise, it handles any exceptions that occur during the retrieval process and returns False. This utility is essential for downloading individual variables from the MARS archive while providing flexibility in terms of output format and grid specifications. 
    
    Parameters:
        param_code (str): The MARS code of the parameter to retrieve (e.g., '129.128' for geopotential).
        param_name (str): The short name of the parameter (e.g., 'z' for geopotential).
        date (str): The date for which to retrieve the data (YYYY-MM-DD).
        time (str): The time for which to retrieve the data (HH:MM:SS).
        outpath (str): The output file path where the retrieved data will be saved.
        expver (str): The experiment version to use in the MARS request (default: '1').
        output_format (str): The desired output format ('grib' or 'netcdf', default: 'netcdf').
        grid (str): The grid interpolation specification for the MARS request (default: '0.25/0.25').

    Returns:
        True if the retrieval was successful, False otherwise.
    """
    server = ECMWFService('mars')

    request = {
        'stream': 'oper',
        'levtype': 'sfc',
        'param': param_code,
        'expver': expver,
        'time': time,
        'date': date,
        'type': 'an',
        'class': 'od',
        'area': '90/-180/-90/180',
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
    print(f'  Date: {date}, Time: {time}')
    print(f'  Format: {output_format}')
    print('  Level type: surface')
    print(f'  Grid: {grid}')
    print(f'  Output: {outpath}')

    try:
        server.execute(request, str(outpath))
        print(f'  ✓ Download complete: {param_name}')
        return True
    except Exception as e:
        handle_ecmwf_error(param_name, e)
        return False


def main() -> int:
    """
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of IFS surface-level analysis data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process. The function supports various command-line options for customizing the download, including date range, output format, grid interpolation, and non-interactive execution. It ensures that users are informed of any issues that may arise during the MARS retrieval process and provides a clear summary of the download results. 

    Parameters:
        None

    Returns:
        0 if successful, 1 for input errors, 2 if some downloads failed
    """
    parser = build_arg_parser(
        'Download IFS surface-level analysis (one file per variable)',
        epilog=('NOTE: Operational data (class=od) is only available for recent 60-90 days. '
                'For older dates, use ERA5 reanalysis instead.'),
        default_start_date='2026-01-20',
        default_outdir='ifs_data',
        with_expver=True,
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
        start_dt, end_dt, date_list = parse_date_range(args.start_date, args.end_date)
    except ValueError as e:
        print(f'Error: {e}')
        return 1

    warn_if_old(start_dt, 90,
        'Operational archive (class=od) typically only retains ~60-90 days for surface data. '
        'This request may fail. For historical data, use ERA5 reanalysis (class=ea) instead.')

    params_to_download = resolve_params(
        args.params, args.all_params, SURFACE_PARAMETERS, COMMON_SURFACE_PARAMETERS)
    if params_to_download is None:
        print('Error: No valid parameters found. Use --list-all-params to see available options.')
        return 1

    outdir   = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hh       = args.time.split(':')[0]
    file_ext = 'nc' if args.format == 'netcdf' else 'grib'

    print(f'\nDownloading {len(params_to_download)} surface parameters to {outdir}/')
    print(f'Parameters: {", ".join([f"{v} ({k})" for k, v in params_to_download.items()])}')
    print(f'Date range: {args.start_date} to {end_dt.strftime("%Y-%m-%d")} ({len(date_list)} day(s))')
    print(f'Time: {args.time}')
    print(f'Format: {args.format}')
    print(f'Grid interpolation: {args.grid}')
    print()

    if not confirm_proceed(args.yes):
        print('Aborted by user')
        return 1

    def outfile_fn(sub, ymd, hh, code, name):
        return sub / f'ec.oper.an.sfc.{code}.{name}.regn1280sc.{ymd}T{hh}.{file_ext}'

    def retrieve_fn(code, name, date, outfile):
        return retrieve_single_variable(
            code, name, date, args.time, outfile,
            expver=args.expver, output_format=args.format, grid=args.grid,
        )

    success_count, fail_count = run_download_loop(
        date_list, hh, outdir, params_to_download, outfile_fn, retrieve_fn)

    print(f'\n{"="*60}')
    print(f'Download complete: {success_count} succeeded, {fail_count} failed')
    print(f'Output directory: {outdir.resolve()}')
    return 0 if fail_count == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
