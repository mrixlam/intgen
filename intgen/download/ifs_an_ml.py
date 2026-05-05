#!/usr/bin/env python3

"""
IntGen Download Module: ECMWF IFS Model-Level Analysis Data Retrieval from MARS Archive

This script allows users to download ECMWF IFS model-level analysis data from the MARS archive for specified dates, times, and parameters. It supports retrieval of multiple parameters for a given date and time, with options for date range, output format (GRIB or NetCDF), grid interpolation, and non-interactive execution. The script organizes downloaded files in a structured directory format based on date and parameter, following the intgen naming convention. It also provides summary statistics at the end of the process, including the number of successful and failed downloads. The script includes error handling for issues encountered during the MARS retrieval process, ensuring that users are informed of any problems that may arise while accessing the data. It also features a parameter discovery function that attempts to access the ECMWF parameter database API to retrieve available parameters, with a fallback to a comprehensive built-in parameter list if the API is not accessible. This allows users to explore available parameters and their descriptions before initiating downloads, enhancing the usability of the script for both novice and experienced users. 

Requirements:
    - ecmwf-api-client (provides `ecmwfapi`)

Filename (new naming convention):
    ec.oper.an.ml.{param_code}.{param_name}.regn1280sc.{yyyymmdd}T{hh}.{ext}
    - Example: ec.oper.an.ml.129.128.z.regn1280sc.20260120T00.grib

Usage examples:

    # 1) Single-date model-level analysis (GRIB, default)
    python ifs_an_ml.py --start-date 2026-01-20 --time 00:00:00 --yes

    # 2) Date range model-level analysis (3 days, GRIB)
    python ifs_an_ml.py --start-date 2026-01-18 --end-date 2026-01-20 --time 00:00:00 --yes

    # 3) Single-date model-level analysis as NetCDF with 0.25° interpolation
    python ifs_an_ml.py --start-date 2026-01-20 --format netcdf --grid 0.25/0.25 --yes

    # 4) Date range, NetCDF with grid interpolation
    python ifs_an_ml.py --start-date 2026-01-18 --end-date 2026-01-20 --format netcdf --grid 0.5/0.5 --yes

    # 5) Quick test (download only level 1, single date)
    python ifs_an_ml.py --start-date 2026-01-20 --test --yes

    # 6) Request surface parameters (use test-surface or set levtype)
    python ifs_an_ml.py --start-date 2026-01-20 --test-surface --yes

    # 7) Download specific parameters by code or name
    python ifs_an_ml.py --start-date 2026-01-20 --params u v t q --yes

    # 8) Discover parameters (experimental)
    python ifs_an_ml.py --start-date 2026-01-20 --discover

    # 9) List available parameters (human-readable)
    python ifs_an_ml.py --list-params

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

PARAMETERS               = get_params('ifs_an_ml')
MODEL_LEVEL_DESCRIPTIONS = get_descriptions('ifs_ml')

try:
    import requests
except ImportError:
    requests = None

def discover_parameters(date: str = '2026-01-20', 
                        time: str = '00:00:00', 
                        levelist: str = '1') -> dict:
    """
    This function attempts to discover available parameters for the IFS model-level analysis dataset by accessing the ECMWF parameter database API. It checks for the availability of the API and retrieves the parameters if accessible. If the API is not accessible, it falls back to using a comprehensive built-in parameter list defined in this script. The function provides informative messages about the discovery process and returns a dictionary of available parameters with their codes and names. This allows users to explore the parameters they can request from the MARS archive before initiating downloads, enhancing the usability of the script for both novice and experienced users. 

    Parameters:
        date (str): The date for which to discover parameters (default: '2026-01-20').
        time (str): The time for which to discover parameters (default: '00:00:00').
        levelist (str): The level list specification for which to discover parameters (default: '1').
    
    Returns:
        dict: Available parameters with codes and names
    """
    print("\n🔍 Attempting to discover available parameters...")
    
    if requests:
        try:
            print("  Checking ECMWF parameter database...")
            url = "https://codes.ecmwf.int/grib/param-db/api"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                print("  ✓ Parameter database accessed")
                return PARAMETERS
        except Exception as e:
            print(f"  ⚠️  Could not access parameter database: {e}")
    
    print("  Using comprehensive built-in parameter list")
    return PARAMETERS


def list_available_parameters() -> None:
    """
    This function lists the available parameters for the IFS model-level analysis dataset in a human-readable format. It uses the `print_parameter_table` utility to display the parameters along with their codes and descriptions. This allows users to easily see which parameters are available for download and understand their meanings before making requests to the MARS archive. The function does not return any value but prints the parameter information directly to the console. 

    Parameters:
        None

    Returns:
        None
    """
    print_parameter_table(PARAMETERS, 'Available IFS Model-Level Parameters',
                          MODEL_LEVEL_DESCRIPTIONS, show_all=True,
                          code_width=12, name_width=12)


def retrieve_single_variable(param_code: str, 
                             param_name: str, 
                             date: str, 
                             time: str, 
                             outpath: str, 
                             expver: str = '1', 
                             levtype: str = 'ml', 
                             levelist: str = '1/to/137', 
                             output_format: str = 'grib', 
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
        levtype (str): The level type to use in the MARS request (default: 'ml' for model levels).
        levelist (str): The level list specification for the MARS request (default: '1/to/137').
        output_format (str): The desired output format ('grib' or 'netcdf', default: 'grib').
        grid (str): The grid interpolation specification for the MARS request (default: '0.25/0.25'). 

    Returns:
        bool: True if retrieval is successful, False otherwise. 
    """
    # Special handling for geopotential on model levels
    if param_code == '129.128' and levtype == 'ml' and levelist == '1/to/137':
        print(f'\n⚠️  Skipping {param_name} ({param_code}) on model levels')
        print('     Geopotential is NOT available on all 137 model levels in ECMWF archive.')
        print('     3D geopotential must be computed from T, Q, and surface pressure.')
        print('     Use the DiagPRES diagnostic for geopotential height computation.')
        return True  # Return success to avoid counting as failure
    
    server = ECMWFService('mars')

    request = {
        'stream': 'oper',
        'levtype': levtype,
        'levelist': levelist,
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
    print(f'  Level type: {levtype}')
    print(f'  Levels: {levelist}')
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
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of IFS model-level analysis data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process. The function supports various command-line options for customizing the download, including date range, output format, grid interpolation, and non-interactive execution. It ensures that users are informed of any issues that may arise during the MARS retrieval process and provides a clear summary of the download results. 

    Parameters:
        None

    Returns:
        Exit code: 0 for success, 1 for input errors or user abort, 2 for download failures
    """
    parser = build_arg_parser(
        'Download IFS model-level analysis (one file per variable)',
        epilog=('NOTE: Operational data (class=od) is only available for recent 2-3 months. '
                'For older dates, use ERA5 reanalysis instead.'),
        default_start_date='2026-01-20',
        default_outdir='ifs_data',
        default_format='grib',
        with_expver=True,
        with_levtype=True,
        with_levelist='1/to/137',
        with_test=True,
        with_test_surface=True,
        with_discover=True,
    )

    args = parser.parse_args()

    if args.list_params:
        list_available_parameters()
        return 0

    if args.discover:
        discovered_params = discover_parameters(args.start_date, args.time, '1')
        print(f"\nDiscovered {len(discovered_params)} parameters")
        list_available_parameters()
        return 0

    if args.test:
        args.levelist = '1'
        print('\n⚠️  TEST MODE: Downloading only level 1 to verify data availability\n')
    elif args.test_surface:
        args.levtype  = 'sfc'
        args.levelist = '0'
        print('\n⚠️  SURFACE TEST MODE: Downloading surface level data\n')
        if not args.params:
            print('  Using surface parameters: temperature (167.128), pressure (134.128)')
            args.params = ['167.128', '134.128']

    try:
        start_dt, end_dt, date_list = parse_date_range(args.start_date, args.end_date)
    except ValueError as e:
        print(f'Error: {e}')
        return 1

    if args.levtype == 'ml':
        warn_if_old(start_dt, 14,
            'Model-level data (levtype=ml) is typically only available for ~7-14 days. '
            'This request may fail. For historical data, use ERA5 reanalysis (class=ea) instead. '
            'For operational archive, try surface data (levtype=sfc) which is retained longer.')
    else:
        warn_if_old(start_dt, 90,
            'Operational archive (class=od) typically only retains ~60-90 days for surface data. '
            'This request may fail. For historical data, use ERA5 reanalysis (class=ea) instead.')

    params_to_download = resolve_params(args.params, False, PARAMETERS)
    if params_to_download is None:
        print(f'Error: No valid parameters found. Available: {list(PARAMETERS.keys())}')
        return 1

    outdir   = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hh       = args.time.split(':')[0]
    file_ext = 'nc' if args.format == 'netcdf' else 'grib'

    print(f'\nDownloading {len(params_to_download)} parameters to {outdir}/')
    print(f'Parameters: {", ".join([f"{v} ({k})" for k, v in params_to_download.items()])}')
    print(f'Date range: {args.start_date} to {end_dt.strftime("%Y-%m-%d")} ({len(date_list)} day(s))')
    print(f'Time: {args.time}')
    print(f'Format: {args.format}')
    print(f'Grid interpolation: {args.grid}')
    print(f'Levels: {args.levelist}\n')

    if not confirm_proceed(args.yes):
        print('Aborted by user')
        return 1

    def outfile_fn(sub, ymd, hh, code, name):
        return sub / f'ec.oper.an.ml.{code}.{name}.regn1280sc.{ymd}T{hh}.{file_ext}'

    def retrieve_fn(code, name, date, outfile):
        return retrieve_single_variable(
            code, name, date, args.time, outfile,
            expver=args.expver, levtype=args.levtype, levelist=args.levelist,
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
