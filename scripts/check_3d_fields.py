#!/usr/bin/env python3
"""
Comprehensive 3D Field Analysis for WPS Intermediate Files

This script dynamically identifies and analyzes all 3D variables in WPS intermediate
files, checking physical consistency, ordering, and validity.

Usage:
    python check_3d_fields.py <intermediate_file> [--output log.txt]
"""

import struct
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import numpy as np


@dataclass
class FieldMetadata:
    """Metadata for a single field occurrence."""
    field_name: str
    xlvl: float
    mean: float
    min: float
    max: float
    std: float
    offset: int  # Byte offset in file
    

class WPSIntermediateAnalyzer:
    """Analyzer for WPS intermediate format files."""
    
    # Expected physical ranges for validation
    PHYSICAL_RANGES = {
        'GHT': {'min': -500, 'max': 90000, 'units': 'm', 'name': 'Geometric Height'},
        'HGT': {'min': -500, 'max': 90000, 'units': 'm', 'name': 'Geometric Height'},
        'TT': {'min': 150, 'max': 350, 'units': 'K', 'name': 'Temperature'},
        'RH': {'min': 0, 'max': 105, 'units': '%', 'name': 'Relative Humidity'},
        'SPECHUMD': {'min': 0, 'max': 0.05, 'units': 'kg/kg', 'name': 'Specific Humidity'},
        'U': {'min': -200, 'max': 200, 'units': 'm/s', 'name': 'U-wind'},
        'V': {'min': -200, 'max': 200, 'units': 'm/s', 'name': 'V-wind'},
        'UU': {'min': -200, 'max': 200, 'units': 'm/s', 'name': 'U-wind (grid-relative)'},
        'VV': {'min': -200, 'max': 200, 'units': 'm/s', 'name': 'V-wind (grid-relative)'},
        'PRESSURE': {'min': 1.0, 'max': 1.3e6, 'units': 'Pa', 'name': 'Pressure'},
        'PSFC': {'min': 40000, 'max': 110000, 'units': 'Pa', 'name': 'Surface Pressure'},
        'PMSL': {'min': 85000, 'max': 110000, 'units': 'Pa', 'name': 'Mean Sea Level Pressure'},
    }
    
    # ECMWF L137 model level definitions (Pa)
    ECMWF_L137_LEVELS = {
        'TOA': 1.00,           # Top of atmosphere
        'SURFACE': 1261612.12  # Near surface
    }
    
    def __init__(self, filepath: str):
        """Initialize analyzer with file path."""
        self.filepath = Path(filepath)
        self.fields: Dict[str, List[FieldMetadata]] = defaultdict(list)
        self.log_lines: List[str] = []
        
    def log(self, msg: str, print_console: bool = True):
        """Log a message to internal buffer and optionally print."""
        self.log_lines.append(msg)
        if print_console:
            print(msg)
    
    def _read_record(self, f) -> Optional[bytes]:
        """Read a Fortran-style record with leading/trailing size markers."""
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>I', size_bytes)[0]
        data = f.read(size)
        trailing = f.read(4)
        return data if len(data) == size else None
    
    def scan_file(self) -> bool:
        """Scan the intermediate file and catalog all fields."""
        self.log(f"\n{'='*80}")
        self.log(f"Scanning WPS Intermediate File: {self.filepath.name}")
        self.log(f"{'='*80}\n")
        
        if not self.filepath.exists():
            self.log(f"ERROR: File not found: {self.filepath}")
            return False
        
        file_size = self.filepath.stat().st_size
        self.log(f"File size: {file_size / 1e9:.2f} GB\n")
        
        with open(self.filepath, 'rb') as f:
            field_count = 0
            
            while True:
                offset = f.tell()
                
                # Read IFV record
                ifv_rec = self._read_record(f)
                if not ifv_rec or len(ifv_rec) < 4:
                    break
                ifv = struct.unpack('>I', ifv_rec)[0]
                if ifv != 5:  # WPS format version 5
                    break
                
                # Read header record
                hdr_rec = self._read_record(f)
                if not hdr_rec or len(hdr_rec) < 144:
                    break
                
                # Extract field name (bytes 60-68, 9 characters)
                field_name = hdr_rec[60:69].decode('ascii', errors='ignore').strip()
                
                # Extract xlvl (bytes 140-143, float)
                xlvl = struct.unpack('>f', hdr_rec[140:144])[0]
                
                # Read projection record (skip)
                proj_rec = self._read_record(f)
                if not proj_rec:
                    break
                
                # Read flag record (skip)
                flag_rec = self._read_record(f)
                if not flag_rec:
                    break
                
                # Read data record
                data_rec = self._read_record(f)
                if not data_rec:
                    break
                
                # Parse data
                num_values = len(data_rec) // 4
                try:
                    data = np.array(struct.unpack(f'>{num_values}f', data_rec))
                    
                    # Compute statistics
                    mean_val = float(np.mean(data))
                    min_val = float(np.min(data))
                    max_val = float(np.max(data))
                    std_val = float(np.std(data))
                    
                    metadata = FieldMetadata(
                        field_name=field_name,
                        xlvl=xlvl,
                        mean=mean_val,
                        min=min_val,
                        max=max_val,
                        std=std_val,
                        offset=offset
                    )
                    
                    self.fields[field_name].append(metadata)
                    field_count += 1
                except Exception as e:
                    self.log(f"Warning: Failed to parse field at offset {offset}: {e}", print_console=False)
                    continue
        
        self.log(f"Scan complete: Found {field_count} fields")
        self.log(f"Unique field types: {len(self.fields)}\n")
        
        return field_count > 0
    
    def identify_3d_variables(self) -> List[str]:
        """Identify which fields are 3D (multi-level) variables."""
        threshold = 10  # Consider 3D if >= 10 levels
        variables_3d = []
        
        for field_name, occurrences in self.fields.items():
            if len(occurrences) >= threshold:
                variables_3d.append(field_name)
        
        return sorted(variables_3d)
    
    def analyze_height_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Analyze geopotential height or height-like field."""
        results = {
            'field_name': field_name,
            'n_levels': len(occurrences),
            'issues': [],
            'warnings': [],
            'info': []
        }
        
        # Check physical range
        expected = self.PHYSICAL_RANGES.get(field_name, {})
        if expected:
            abs_min = min(occ.min for occ in occurrences)
            abs_max = max(occ.max for occ in occurrences)
            
            if abs_min < expected.get('min', -1e9):
                results['issues'].append(
                    f"Minimum value {abs_min:.1f}{expected['units']} below physical limit {expected['min']}{expected['units']}"
                )
            if abs_max > expected.get('max', 1e9):
                results['issues'].append(
                    f"Maximum value {abs_max:.1f}{expected['units']} above physical limit {expected['max']}{expected['units']}"
                )
        
        # Check vertical ordering
        first_occ = occurrences[0]
        last_occ = occurrences[-1]
        
        results['info'].append(f"First level: xlvl={first_occ.xlvl:.2f}, mean altitude={first_occ.mean:.1f}m")
        results['info'].append(f"Last level:  xlvl={last_occ.xlvl:.2f}, mean altitude={last_occ.mean:.1f}m")
        
        # For ECMWF L137: xlvl increases from TOA to surface
        # Heights should DECREASE from TOA (high) to surface (low)
        if len(occurrences) > 100:  # Likely ECMWF L137
            if first_occ.xlvl < 10 and last_occ.xlvl > 1e6:  # xlvl: TOA -> surface
                if first_occ.mean < last_occ.mean:  # Heights: low -> high (WRONG!)
                    results['issues'].append(
                        "CRITICAL: Height ordering inverted! "
                        f"TOA (xlvl={first_occ.xlvl:.2f}) has LOW altitude ({first_occ.mean:.1f}m), "
                        f"surface (xlvl={last_occ.xlvl:.2f}) has HIGH altitude ({last_occ.mean:.1f}m). "
                        "MPAS expects surface FIRST with LOW altitude, TOA LAST with HIGH altitude."
                    )
                else:
                    results['info'].append(
                        "✓ Height decreases from TOA to surface (correct for file ordering)"
                    )
        
        # Check for monotonicity
        heights = [occ.mean for occ in occurrences]
        if all(heights[i] >= heights[i+1] for i in range(len(heights)-1)):
            results['info'].append("✓ Heights monotonically decrease through levels")
        elif all(heights[i] <= heights[i+1] for i in range(len(heights)-1)):
            results['info'].append("✓ Heights monotonically increase through levels")
        else:
            results['warnings'].append("Height profile is non-monotonic (check for data issues)")
        
        # Check altitude range adequacy
        max_height = max(occ.mean for occ in occurrences)
        if max_height < 30000:
            results['warnings'].append(
                f"Maximum altitude only {max_height:.0f}m ({max_height/1000:.1f}km). "
                "MPAS may need data up to 50-80km for upper levels."
            )
        elif max_height >= 40000:
            results['info'].append(
                f"✓ Maximum altitude {max_height:.0f}m ({max_height/1000:.1f}km) is adequate for MPAS upper levels"
            )
        
        return results
    
    def analyze_temperature_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Analyze temperature field."""
        results = {
            'field_name': field_name,
            'n_levels': len(occurrences),
            'issues': [],
            'warnings': [],
            'info': []
        }
        
        expected = self.PHYSICAL_RANGES.get(field_name, {})
        abs_min = min(occ.min for occ in occurrences)
        abs_max = max(occ.max for occ in occurrences)
        
        results['info'].append(f"Temperature range: {abs_min:.1f} to {abs_max:.1f} K")
        
        # Physical validity
        if abs_min < expected.get('min', 0):
            results['issues'].append(f"Minimum temperature {abs_min:.1f}K below physical limit")
        if abs_max > expected.get('max', 400):
            results['issues'].append(f"Maximum temperature {abs_max:.1f}K above physical limit")
        
        # Check for typical stratospheric temperatures
        if len(occurrences) > 100:
            top_levels = occurrences[:10]
            top_mean = np.mean([occ.mean for occ in top_levels])
            if top_mean < 180:
                results['warnings'].append(f"Cold upper stratosphere: {top_mean:.1f}K (expected ~200-270K)")
        
        return results
    
    def analyze_humidity_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Analyze humidity field (RH or specific humidity)."""
        results = {
            'field_name': field_name,
            'n_levels': len(occurrences),
            'issues': [],
            'warnings': [],
            'info': []
        }
        
        expected = self.PHYSICAL_RANGES.get(field_name, {})
        abs_min = min(occ.min for occ in occurrences)
        abs_max = max(occ.max for occ in occurrences)
        
        if 'RH' in field_name:
            results['info'].append(f"Relative humidity range: {abs_min:.1f}% to {abs_max:.1f}%")
            if abs_min < 0:
                results['issues'].append(f"Negative relative humidity: {abs_min:.1f}%")
            if abs_max > 105:
                results['issues'].append(f"RH exceeds 105%: {abs_max:.1f}%")
        else:  # Specific humidity
            results['info'].append(f"Specific humidity range: {abs_min:.6f} to {abs_max:.6f} kg/kg")
            if abs_min < 0:
                results['issues'].append(f"Negative specific humidity: {abs_min:.6f}")
            if abs_max > 0.06:
                results['warnings'].append(f"Very high specific humidity: {abs_max:.6f} kg/kg")
        
        return results
    
    def analyze_wind_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Analyze wind component field."""
        results = {
            'field_name': field_name,
            'n_levels': len(occurrences),
            'issues': [],
            'warnings': [],
            'info': []
        }
        
        expected = self.PHYSICAL_RANGES.get(field_name, {})
        abs_min = min(occ.min for occ in occurrences)
        abs_max = max(occ.max for occ in occurrences)
        abs_extreme = max(abs(abs_min), abs(abs_max))
        
        results['info'].append(f"Wind range: {abs_min:.1f} to {abs_max:.1f} m/s (max magnitude: {abs_extreme:.1f} m/s)")
        
        if abs_extreme > 200:
            results['warnings'].append(f"Very strong winds detected: {abs_extreme:.1f} m/s")
        if abs_extreme > 300:
            results['issues'].append(f"Unrealistic wind speeds: {abs_extreme:.1f} m/s")
        
        # Check for jet stream winds in upper levels
        if len(occurrences) > 50:
            upper_levels = occurrences[20:40]  # Mid-to-upper troposphere
            upper_max = max(max(abs(occ.min), abs(occ.max)) for occ in upper_levels)
            if upper_max > 60:
                results['info'].append(f"✓ Strong upper-level winds detected: {upper_max:.1f} m/s (jet stream)")
        
        return results
    
    def analyze_pressure_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Analyze pressure field."""
        results = {
            'field_name': field_name,
            'n_levels': len(occurrences),
            'issues': [],
            'warnings': [],
            'info': []
        }
        
        expected = self.PHYSICAL_RANGES.get(field_name, {})
        abs_min = min(occ.min for occ in occurrences)
        abs_max = max(occ.max for occ in occurrences)
        
        results['info'].append(f"Pressure range: {abs_min:.3f} to {abs_max:.1f} Pa")
        
        # For ECMWF L137 model top, 1.0 Pa (0.01 hPa) at ~80 km is standard
        if abs_min < 0.1:
            results['issues'].append(f"Minimum pressure {abs_min:.4f} Pa is unrealistically low")
        elif abs_min < 10.0:
            results['info'].append(f"✓ Model top pressure {abs_min:.3f} Pa corresponds to ~80 km altitude")
        
        if abs_max > expected.get('max', 2e6):
            results['issues'].append(f"Maximum pressure {abs_max:.1f} Pa above physical limit")
        
        # Check ordering for 3D pressure
        if len(occurrences) > 10:
            first_occ = occurrences[0]
            last_occ = occurrences[-1]
            
            # For model level pressure, should decrease from surface to TOA
            if first_occ.xlvl < last_occ.xlvl:  # xlvl increases
                if first_occ.mean < last_occ.mean:  # Pressure increases (wrong!)
                    results['warnings'].append(
                        "Pressure increases with xlvl (check vertical ordering)"
                    )
        
        return results
    
    def analyze_field(self, field_name: str, occurrences: List[FieldMetadata]) -> Dict:
        """Route field to appropriate analysis function."""
        if field_name in ['GHT', 'HGT']:
            return self.analyze_height_field(field_name, occurrences)
        elif field_name in ['TT', 'TEMPERATURE']:
            return self.analyze_temperature_field(field_name, occurrences)
        elif field_name in ['RH', 'SPECHUMD']:
            return self.analyze_humidity_field(field_name, occurrences)
        elif field_name in ['U', 'V', 'UU', 'VV']:
            return self.analyze_wind_field(field_name, occurrences)
        elif field_name in ['PRESSURE', 'PSFC', 'PMSL']:
            return self.analyze_pressure_field(field_name, occurrences)
        else:
            # Generic analysis
            return {
                'field_name': field_name,
                'n_levels': len(occurrences),
                'issues': [],
                'warnings': [],
                'info': [f"Generic field with {len(occurrences)} levels"]
            }
    
    def generate_report(self) -> str:
        """Generate comprehensive analysis report."""
        self.log(f"\n{'='*80}")
        self.log("FIELD INVENTORY")
        self.log(f"{'='*80}\n")
        
        # List all fields
        for field_name in sorted(self.fields.keys()):
            count = len(self.fields[field_name])
            expected = self.PHYSICAL_RANGES.get(field_name, {})
            var_name = expected.get('name', field_name)
            self.log(f"  {field_name:15s} : {count:4d} occurrence(s)  - {var_name}")
        
        # Identify 3D variables
        vars_3d = self.identify_3d_variables()
        
        self.log(f"\n{'='*80}")
        self.log(f"3D VARIABLE ANALYSIS ({len(vars_3d)} variables)")
        self.log(f"{'='*80}\n")
        
        if not vars_3d:
            self.log("No 3D variables detected (threshold: 10+ levels)\n")
            return "\n".join(self.log_lines)
        
        total_issues = 0
        total_warnings = 0
        
        for var_name in vars_3d:
            occurrences = self.fields[var_name]
            results = self.analyze_field(var_name, occurrences)
            
            # Print results
            self.log(f"\n{'-'*80}")
            expected = self.PHYSICAL_RANGES.get(var_name, {})
            full_name = expected.get('name', var_name)
            units = expected.get('units', '')
            self.log(f"{var_name} - {full_name} [{units}]")
            self.log(f"{'-'*80}")
            self.log(f"Number of levels: {results['n_levels']}")
            
            # Show sample levels
            if len(occurrences) >= 5:
                self.log(f"\nFirst 3 levels:")
                for i, occ in enumerate(occurrences[:3], 1):
                    self.log(f"  {i:3d}. xlvl={occ.xlvl:12.2f}, mean={occ.mean:10.3f}, range=[{occ.min:10.3f}, {occ.max:10.3f}]")
                
                self.log(f"\nLast 3 levels:")
                for i, occ in enumerate(occurrences[-3:], len(occurrences)-2):
                    self.log(f"  {i:3d}. xlvl={occ.xlvl:12.2f}, mean={occ.mean:10.3f}, range=[{occ.min:10.3f}, {occ.max:10.3f}]")
            
            # Report issues
            if results['issues']:
                self.log(f"\n❌ ISSUES ({len(results['issues'])}):")
                for issue in results['issues']:
                    self.log(f"   • {issue}")
                total_issues += len(results['issues'])
            
            if results['warnings']:
                self.log(f"\n⚠️  WARNINGS ({len(results['warnings'])}):")
                for warning in results['warnings']:
                    self.log(f"   • {warning}")
                total_warnings += len(results['warnings'])
            
            if results['info']:
                self.log(f"\nℹ️  INFO:")
                for info in results['info']:
                    self.log(f"   • {info}")
        
        # Summary
        self.log(f"\n{'='*80}")
        self.log("SUMMARY")
        self.log(f"{'='*80}\n")
        self.log(f"Total 3D variables analyzed: {len(vars_3d)}")
        self.log(f"Total issues found:          {total_issues}")
        self.log(f"Total warnings:              {total_warnings}")
        
        if total_issues == 0:
            self.log(f"\n✓ All 3D variables passed critical checks")
        else:
            self.log(f"\n✗ {total_issues} critical issue(s) require attention")
        
        self.log(f"\n{'='*80}\n")
        
        return "\n".join(self.log_lines)
    
    def save_report(self, output_file: str):
        """Save report to file."""
        with open(output_file, 'w') as f:
            f.write("\n".join(self.log_lines))
        print(f"\nReport saved to: {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Analyze 3D variables in WPS intermediate files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s intermediate_file.dat
  %(prog)s intermediate_file.dat --output analysis.log
  %(prog)s /path/to/IFS:2024-09-17_00 -o report.txt
        """
    )
    
    parser.add_argument(
        'input_file',
        help='Path to WPS intermediate file'
    )
    
    parser.add_argument(
        '-o', '--output',
        dest='output_file',
        help='Write analysis report to file (in addition to console)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress console output (only write to file if --output specified)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return 1
    
    # Create analyzer
    analyzer = WPSIntermediateAnalyzer(str(input_path))
    
    # Scan file
    if not analyzer.scan_file():
        return 1
    
    # Generate report
    if args.quiet:
        # Disable console output
        original_log = analyzer.log
        analyzer.log = lambda msg, print_console=True: original_log(msg, print_console=False)
    
    report = analyzer.generate_report()
    
    # Save to file if requested
    if args.output_file:
        analyzer.save_report(args.output_file)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
