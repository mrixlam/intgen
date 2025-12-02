#!/usr/bin/env python3

"""
Command-line interface for building and running `intgen` processing.

This module implements a compact CLI wrapper that parses the common
options used by the application (start/end timestamps, variable
selection, data source, output directory, frequency and convenience
flags). It translates user selections into `VarDesc` descriptors via
input specs, instantiates `IntProcessor`, and runs processing over the
requested time range. A `--dry-run` mode is provided for quick
validation. The module intentionally keeps logic here minimal so the
CLI remains a thin orchestration layer and the core processing stays in
`intgen.core.processor` for easier testing.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from __future__ import annotations

import argparse
import datetime
import os
from typing import List, Optional, Dict, Any

from intgen.core.processor import IntProcessor
from intgen.core.era5_spec import InputSpecERA5
from intgen.core.spec_datetime import SpecDateTime
from intgen.core.spec_vars import VarDesc
from intgen.core import spec_output as writer
from intgen.utils import debug, set_debug


def _select_candidate(mapped: str, descriptors: List[Dict[str, Any]], group_priority: List[str]) -> Optional[Dict[str, Any]]:
    """
    Find candidate descriptors matching `mapped` and choose one by group priority.

    This combines the previous find + choose steps into a single helper for
    simplicity: it builds the candidate list by exact/substring/template
    matching and then selects the first candidate whose `group` matches the
    configured `group_priority`. If none match the priority order, returns the
    first candidate in the matched list. Returns `None` when no candidates are
    found.
    """
    cand: List[Dict[str, Any]] = []

    for d in descriptors:
        w = d.get('outVarName') or ''
        era = d.get('ERA5name') or d.get('IFSname') or ''
        tmpl = d.get('template') or ''

        w_up = w.upper()
        era_up = era.upper()
        tmpl_up = tmpl.upper()

        if mapped == w_up or mapped == era_up:
            cand.append(d)
            continue

        if mapped in w_up or mapped in era_up or mapped in tmpl_up:
            cand.append(d)

    if not cand:
        return None

    for gp in group_priority:
        for c in cand:
            if (c.get('group') or '').lower() == gp:
                return c

    return cand[0]


def _build_vars(spec: Any, isobaric: bool, requested: List[str]) -> List[VarDesc]:
    """
    The function asks the provided `spec` to generate candidate
    descriptors (via `build_intvar_descriptors`) and then filters and
    prioritizes them according to the user `requested` list, a small
    alias map and a group-priority ordering. When `requested` is empty
    it preserves the spec's ordering and returns all descriptors. The
    returned `VarDesc` list is intended for consumption by the CLI and
    `IntProcessor` to drive processing.

    Parameters:
        spec (InputSpec-like object): Object exposing `build_intvar_descriptors(isobaric: bool, dt: datetime)`.
        isobaric (bool): Whether to prefer isobaric (pressure) coordinates.
        requested (list of str): Case-insensitive list of requested WPS names.

    Returns:
        list of VarDesc: Selected `VarDesc` descriptors derived from the spec.
    """

    now = SpecDateTime.current_utc_datetime()
    descriptors = spec.build_intvar_descriptors(isobaric=isobaric, dt=now)
    vars_out: List[VarDesc] = []

    # Prefer IFS locators when the provided spec implements them exclusively.
    primary_pref = 'ifs' if (getattr(spec, 'locate_ifs_file', None) and not getattr(spec, 'locate_era5_file', None)) else 'era5'

    if not requested:
        for d in descriptors:
            era_name = d.get('ERA5name') or d.get('IFSname') or ''
            mv = VarDesc(varname=d.get('outVarName'), era5=era_name, template=d.get('template'), spec=spec, group=d.get('group'), primary_source=primary_pref, allow_isobaric_fallback=isobaric)
            vars_out.append(mv)
        return vars_out

    req_up = [r.upper() for r in requested if r]

    alias_map = {
        'T2M': 'TT',
        'GHT': 'GEOPT',
    }

    group_priority = ['common', 'isobaric', 'modlevel', 'non_isobaric']
    for r in req_up:
        mapped = alias_map.get(r, r)
        chosen = _select_candidate(mapped, descriptors, group_priority)

        if not chosen:
            continue

        era_name = chosen.get('ERA5name') or chosen.get('IFSname') or ''
        vars_out.append(VarDesc(varname=chosen.get('outVarName'), era5=era_name, template=chosen.get('template'), spec=spec, group=chosen.get('group'), primary_source=primary_pref, allow_isobaric_fallback=isobaric))

    if not vars_out:
        for d in descriptors:
            era_name = d.get('ERA5name') or d.get('IFSname') or ''
            mv = VarDesc(varname=d.get('outVarName'), era5=era_name, template=d.get('template'), spec=spec, group=d.get('group'), allow_isobaric_fallback=isobaric)
            vars_out.append(mv)

    return vars_out


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    This helper constructs an ArgumentParser, documents the accepted
    options (start/end timestamps, variable selection, data source,
    output directory, processing frequency and utility flags) and parses
    the provided `argv` list or the process arguments when `argv` is
    `None`. Passing an explicit `argv` list enables programmatic
    invocation and unit testing of the CLI.

    Parameters:
        argv (list of str or None): Optional list of command-line arguments in the same format as `sys.argv[1:]`. If `None`, the parser reads from the process `sys.argv`.

    Returns:
        argparse.Namespace: Parsed arguments namespace containing user selections and flags.
    """
    p = argparse.ArgumentParser(prog='intgen', description='intgen — ERA5 → intermediate files')
    p.add_argument('--start', help="Start timestamp 'YYYY-MM-DD_HH'", required=True)
    p.add_argument('--end', help="End timestamp 'YYYY-MM-DD_HH'", required=True)
    p.add_argument('--vars', help="Comma-separated list of WPS variable names", default='')
    p.add_argument('--source', help="Data source to process ('era5' or 'ifs')", choices=['era5', 'ifs'], default='era5')
    p.add_argument('--base-dir', help='Base directory where input files are stored', default=None)
    p.add_argument('--debug', action='store_true', help='Enable verbose debug logging')
    p.add_argument('--outdir', help='Output directory for intermediate files', default='./out')
    p.add_argument('--isobaric', action='store_true', help='Treat level coordinates as isobaric (pressure)')
    p.add_argument('--freq', type=int, default=6, help='Processing frequency in hours (default: 6)')
    p.add_argument('--dry-run', action='store_true', help='Only print parsed args and exit')
    p.add_argument('--fail-on-missing', action='store_true', help='Exit with error if ERA5 files are missing')
    p.add_argument('--verify-io', action='store_true', help='Enable verification: read back intermediate file and compare slabs')
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """
    This function parses command-line arguments, resolves variable
    descriptors from the chosen input spec, constructs an `IntProcessor`
    and executes processing for the requested time interval. A
    `--dry-run` mode performs argument validation and prints the
    inferred configuration without writing outputs. The function is
    suitable to be called programmatically from tests or as the main
    CLI entry and returns an appropriate exit code for `sys.exit`.

    Parameters:
        argv (list of str or None): Optional list of command-line arguments for programmatic invocation or testing. If omitted, the function reads arguments from `sys.argv`.

    Returns:
        int: Exit code (0 indicates success; non-zero indicates an error).
    """

    args = _parse_args(argv)

    if args.debug:
        set_debug(True)

    vars_list = [v.strip() for v in args.vars.split(',')] if args.vars else []

    print('\nConfiguration for IntGen:')
    print('  start time  :', args.start)
    print('  end time    :', args.end)
    print('  variables   :', vars_list or '(all)')
    print('  output dir  :', args.outdir)
    print('  isobaric    :', args.isobaric)
    print()

    if args.dry_run:
        print('\nDry-run complete — no processing performed.')
        return 0

    if args.source == 'era5':
        spec = InputSpecERA5(base_dir=args.base_dir)
    else:
        from intgen.core.ifs_spec import InputSpecIFS
        spec = InputSpecIFS(base_dir=args.base_dir)

    variables = _build_vars(spec, isobaric=args.isobaric, requested=vars_list)
    debug('Built {} variable descriptors (requested={}): {}', len(variables), repr(vars_list), repr([v.outVarName for v in variables]))

    for v in variables:
        try:
            v.fail_on_missing = args.fail_on_missing
        except Exception:
            pass
    if not variables:
        print('No variables selected after filtering — aborting.')
        return 2

    diagnostics = []

    # Standard diagnostics for derived products
    try:
        from intgen.diagnostics import DiagHGT, DiagRH, DiagRH2m, DiagSnow, DiagPRES
        
        # Geopotential height conversion
        diagnostics.append(DiagHGT(product_name=args.source.upper() if args.source else 'ERA5'))
        
        # Relative humidity (3D)
        diagnostics.append(DiagRH(product_name=args.source.upper() if args.source else 'ERA5'))
        
        # 2-meter relative humidity
        diagnostics.append(DiagRH2m(product_name=args.source.upper() if args.source else 'ERA5'))
        
        # Snow diagnostics
        diagnostics.append(DiagSnow(product_name=args.source.upper() if args.source else 'ERA5'))
        
        # ECMWF pressure interpolation diagnostic
        # This is critical for MPAS init_atmosphere when using model-level data
        diagnostics.append(DiagPRES(
            product_name=args.source.upper() if args.source else 'ERA5',
            interp_to_isobaric=args.isobaric,  # Interpolate to pressure levels if requested
            isobaric_levels=None  # Use default levels
        ))
        
        debug('Registered {} standard diagnostics', len(diagnostics))
    except Exception as e:
        print(f'Warning: Could not load standard diagnostics: {e}')

    if getattr(args, 'verify_io', False):
        try:
            from intgen.diagnostics.verify_io import DiagVerifyIO
            import os as _os
            _os.environ['INTGEN_VERIFY_IO'] = '1'
            diagnostics.append(DiagVerifyIO())
        except Exception:
            print('Warning: --verify-io requested but DiagVerifyIO could not be loaded')

    start_dt = SpecDateTime.compact_string_to_datetime(args.start)
    end_dt = SpecDateTime.compact_string_to_datetime(args.end)
    intvH = datetime.timedelta(hours=args.freq)

    proc = IntProcessor(args=args,
                        variables=variables, diagnostics=diagnostics,
                        dont_output=[], paths=None)

    writer.set_output_dir(args.outdir)

    try:
        proc.process_range(start_dt, end_dt, intvH, writer)
    except Exception as e:
        print('Processing failed:', e)
        return 1

    print('Processing complete')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
